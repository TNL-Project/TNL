// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#ifdef HAVE_HYPRE

   #include <stdexcept>
   #include <string>
   #include <type_traits>
   #include <vector>

   #include <TNL/Algorithms/parallelFor.h>
   #include <TNL/Benchmarks/Benchmark.h>
   #include <TNL/Containers/Vector.h>
   #include <TNL/Devices/GPU.h>
   #include <TNL/Devices/Host.h>
   #include <TNL/TypeInfo.h>
   #include <HYPRE.h>
   #include <TNL/Hypre.h>

   #include "Utils.h"

namespace TNL::Benchmarks::MatrixAssembly {

//! \brief Device on which the Hypre build operates (Hypre is either a CPU or a GPU library).
   #ifdef HYPRE_USING_GPU
using HypreDevice = Devices::GPU;
   #else
using HypreDevice = Devices::Host;
   #endif

//! \brief Throws an exception when a Hypre call fails.
inline void
checkHypre( HYPRE_Int error, const char* call )
{
   if( error != 0 ) {
      char message[ HYPRE_MAX_MSG_LEN ];
      HYPRE_DescribeError( error, message );
      // the error flag of Hypre is persistent
      HYPRE_ClearAllErrors();
      throw std::runtime_error( std::string( call ) + " failed: " + message );
   }
}

   #define TNL_HYPRE_CALL( call ) checkHypre( call, #call )

//! \brief Sets the memory location and the execution policy used by Hypre.
inline void
setHypreDevice( HYPRE_MemoryLocation location, HYPRE_ExecutionPolicy policy )
{
   TNL_HYPRE_CALL( HYPRE_SetMemoryLocation( location ) );
   TNL_HYPRE_CALL( HYPRE_SetExecutionPolicy( policy ) );
}

/**
 * \brief Assembles a Hypre IJ matrix with the input arrays allocated on \e ArrayDevice.
 *
 * \e memoryLocation must correspond to \e ArrayDevice. The row sizes are set only for the
 * assembly in the host memory, GPU builds of Hypre do not use them.
 */
template< typename Problem, typename ArrayDevice >
struct HypreAssembler
{
   using Index = typename Problem::IndexType;

   HypreAssembler( const Problem& problem, HYPRE_MemoryLocation memoryLocation )
   : problem( problem ),
     memoryLocation( memoryLocation )
   {}

   HypreAssembler( const HypreAssembler& ) = delete;
   HypreAssembler&
   operator=( const HypreAssembler& ) = delete;

   ~HypreAssembler()
   {
      // exceptions must not be thrown from the destructor
      if( matrix != nullptr && HYPRE_IJMatrixDestroy( matrix ) != 0 )
         HYPRE_ClearAllErrors();
   }

   void
   destroy()
   {
      HYPRE_IJMatrix destroyed = matrix;
      matrix = nullptr;
      if( destroyed != nullptr )
         TNL_HYPRE_CALL( HYPRE_IJMatrixDestroy( destroyed ) );
      diagSizes.reset();
      offdSizes.reset();
      offsets.reset();
      rowLengths.reset();
      rowIndexes.reset();
      columnIndexes.reset();
      values.reset();
   }

   //! \brief Creates and initializes the IJ matrix and allocates the input arrays.
   void
   allocate()
   {
      const Index rows = problem.getRows();
      const Index nonzeros = problem.getNonzeroElementsCount();
      // the whole matrix is owned by each rank, the benchmark does not test distributed matrices
      TNL_HYPRE_CALL( HYPRE_IJMatrixCreate( MPI_COMM_SELF, 0, rows - 1, 0, rows - 1, &matrix ) );
      TNL_HYPRE_CALL( HYPRE_IJMatrixSetObjectType( matrix, HYPRE_PARCSR ) );
      if( memoryLocation == HYPRE_MEMORY_HOST ) {
         // set the values in parallel (each row is set only once and all rows are set by one call)
         TNL_HYPRE_CALL( HYPRE_IJMatrixSetOMPFlag( matrix, 1 ) );
         diagSizes.setSize( rows );
         offdSizes.setSize( rows );
         offdSizes.setValue( 0 );
         auto diagSizesView = diagSizes.getView();
         const auto problemView = problem.template getView< Devices::Host >();
         Algorithms::parallelFor< Devices::Host >(
            0,
            rows,
            [ = ]( Index row ) mutable
            {
               diagSizesView[ row ] = problemView.getRowLength( row );
            } );
         TNL_HYPRE_CALL( HYPRE_IJMatrixSetDiagOffdSizes( matrix, diagSizes.getData(), offdSizes.getData() ) );
      }
      TNL_HYPRE_CALL( HYPRE_IJMatrixInitialize_v2( matrix, memoryLocation ) );
      offsets.setSize( rows + 1 );
      rowLengths.setSize( rows );
      rowIndexes.setSize( rows );
      columnIndexes.setSize( nonzeros );
      values.setSize( nonzeros );
   }

   //! \brief Generates the input arrays, sets the values of all rows at once and assembles the matrix.
   void
   fill()
   {
      const Index rows = problem.getRows();
      problem.computeRowOffsets( offsets );
      problem.writeCOO( offsets, (HYPRE_BigInt*) nullptr, columnIndexes.getData(), values.getData() );
      auto rowLengthsView = rowLengths.getView();
      auto rowIndexesView = rowIndexes.getView();
      const auto problemView = problem.template getView< ArrayDevice >();
      Algorithms::parallelFor< ArrayDevice >(
         0,
         rows,
         [ = ] __cuda_callable__( Index row ) mutable
         {
            rowLengthsView[ row ] = problemView.getRowLength( row );
            rowIndexesView[ row ] = row;
         } );
      setValues();
   }

   /**
    * \brief Generates new values and sets them to the matrix which has already been assembled.
    *
    * The arrays describing the structure of the matrix are reused. In the host memory, the values are written
    * directly into the matrix, see \ref refillHost.
    */
   void
   refill()
   {
      if( memoryLocation == HYPRE_MEMORY_HOST ) {
         refillHost();
         return;
      }
      TNL_HYPRE_CALL( HYPRE_IJMatrixInitialize_v2( matrix, memoryLocation ) );
      problem.writeCOO( offsets, (HYPRE_BigInt*) nullptr, (HYPRE_BigInt*) nullptr, values.getData() );
      setValues();
   }

   /**
    * \brief Writes new values directly into the diagonal block of the assembled matrix in the host memory.
    *
    * `HYPRE_IJMatrixSetValues2` on an assembled matrix in the host memory searches every column linearly
    * in its row, so its cost grows with the square of the row length (e.g. 100 s for the hierarchical FEM
    * problem with 10 million rows). In the host memory, Hypre stores the elements of each row in the order in
    * which they were set and `HYPRE_IJMatrixAssemble` swaps the diagonal element with the first element of
    * the row, so the values are written in the same way. The refill is verified by the benchmark.
    */
   void
   refillHost()
   {
      using Real = typename Problem::RealType;
      hypre_ParCSRMatrix* parcsr = nullptr;
      TNL_HYPRE_CALL( HYPRE_IJMatrixGetObject( matrix, (void**) &parcsr ) );
      hypre_CSRMatrix* diag = hypre_ParCSRMatrixDiag( parcsr );
      const HYPRE_Int* rowPointers = hypre_CSRMatrixI( diag );
      HYPRE_Complex* data = hypre_CSRMatrixData( diag );
      const auto problemView = problem.template getView< Devices::Host >();
      Algorithms::parallelFor< Devices::Host >(
         0,
         problem.getRows(),
         [ = ]( Index row ) mutable
         {
            const HYPRE_Int begin = rowPointers[ row ];
            Index diagonal = -1;
            problemView.forRowElements(
               row,
               [ & ]( Index localIdx, Index column, Real value )
               {
                  data[ begin + localIdx ] = value;
                  if( column == row )
                     diagonal = localIdx;
               } );
            if( diagonal > 0 ) {
               const HYPRE_Complex first = data[ begin ];
               data[ begin ] = data[ begin + diagonal ];
               data[ begin + diagonal ] = first;
            }
         } );
   }

   //! \brief Sets the values of all rows at once and assembles the matrix.
   void
   setValues()
   {
      TNL_HYPRE_CALL( HYPRE_IJMatrixSetValues2(
         matrix,
         problem.getRows(),
         rowLengths.getData(),
         rowIndexes.getData(),
         offsets.getData(),
         columnIndexes.getData(),
         values.getData() ) );
      TNL_HYPRE_CALL( HYPRE_IJMatrixAssemble( matrix ) );
   }

   const Problem& problem;
   const HYPRE_MemoryLocation memoryLocation;
   HYPRE_IJMatrix matrix = nullptr;
   Containers::Vector< HYPRE_Int, Devices::Host, Index > diagSizes;
   Containers::Vector< HYPRE_Int, Devices::Host, Index > offdSizes;
   Containers::Vector< Index, ArrayDevice, Index > offsets;
   Containers::Vector< HYPRE_Int, ArrayDevice, Index > rowLengths;
   Containers::Vector< HYPRE_BigInt, ArrayDevice, Index > rowIndexes;
   Containers::Vector< HYPRE_BigInt, ArrayDevice, Index > columnIndexes;
   Containers::Vector< HYPRE_Real, ArrayDevice, Index > values;
};

/**
 * \brief Copies the diagonal block of the ParCSR matrix to the host and compares it with the exact matrix.
 *
 * It also checks that the matrix is stored in the expected memory space.
 */
template< typename Problem >
std::string
compareHypreMatrix( const Problem& problem, HYPRE_IJMatrix matrix, HYPRE_MemoryLocation expectedLocation )
{
   hypre_ParCSRMatrix* parcsr = nullptr;
   TNL_HYPRE_CALL( HYPRE_IJMatrixGetObject( matrix, (void**) &parcsr ) );
   if( parcsr == nullptr )
      return "the matrix is not assembled";
   hypre_CSRMatrix* diag = hypre_ParCSRMatrixDiag( parcsr );
   hypre_CSRMatrix* offd = hypre_ParCSRMatrixOffd( parcsr );
   const HYPRE_MemoryLocation location = hypre_CSRMatrixMemoryLocation( diag );
   if( hypre_GetActualMemLocation( location ) != hypre_GetActualMemLocation( expectedLocation ) )
      return "the matrix is not in the expected memory space";
   if( hypre_CSRMatrixNumNonzeros( offd ) != 0 )
      return "the off-diagonal block is not empty";
   const HYPRE_Int rows = hypre_CSRMatrixNumRows( diag );
   const HYPRE_Int nnz = hypre_CSRMatrixNumNonzeros( diag );
   std::vector< HYPRE_Int > rowPointers( rows + 1 );
   std::vector< HYPRE_Int > columns( nnz );
   std::vector< HYPRE_Real > values( nnz );
   hypre_TMemcpy( rowPointers.data(), hypre_CSRMatrixI( diag ), HYPRE_Int, rows + 1, HYPRE_MEMORY_HOST, location );
   hypre_TMemcpy( columns.data(), hypre_CSRMatrixJ( diag ), HYPRE_Int, nnz, HYPRE_MEMORY_HOST, location );
   hypre_TMemcpy( values.data(), hypre_CSRMatrixData( diag ), HYPRE_Real, nnz, HYPRE_MEMORY_HOST, location );
   return problem.compareCSR( rows, nnz, rowPointers.data(), columns.data(), values.data() );
}

/**
 * \brief Benchmarks the assembly of a Hypre ParCSR matrix via the IJ interface on one MPI rank.
 *
 * The matrix is filled with one bulk call of `HYPRE_IJMatrixSetValues2` for all rows,
 * i.e. not element by element:
 *
 * - `assembly`: allocation (creating the IJ matrix, setting the row sizes (CPU builds only, GPU
 *   builds of Hypre do not use them), `HYPRE_IJMatrixInitialize` and allocating the input
 *   arrays for `HYPRE_IJMatrixSetValues2`) and filling (generating the input arrays on the device,
 *   `HYPRE_IJMatrixSetValues2` and `HYPRE_IJMatrixAssemble`),
 * - `refill`: on the GPU, generating new values and `HYPRE_IJMatrixInitialize`, `HYPRE_IJMatrixSetValues2` and
 *   `HYPRE_IJMatrixAssemble` on the same matrix with the same arrays of the row lengths and column indexes;
 *   in the host memory, writing new values directly into the array of values of the matrix, because
 *   `HYPRE_IJMatrixSetValues2` on an assembled matrix is quadratic in the row length there
 *   (see \ref HypreAssembler::refillHost).
 *
 * For GPU builds of Hypre, the assembly in the host memory followed by `HYPRE_IJMatrixMigrate`
 * to the device memory is measured in addition (see \ref timeHostAssemblyAndTransfer).
 *
 * The benchmark runs only for the precision Hypre was built with (\e HYPRE_Real) and on the
 * device matching the Hypre build.
 */
template< typename Real, typename Device, typename Index, typename Problem >
void
benchmarkHypre( Benchmark& benchmark, const Problem& problem, bool verify )
{
   if constexpr( std::is_same_v< Real, HYPRE_Real > && std::is_same_v< Index, HYPRE_BigInt >
                 && std::is_same_v< Device, HypreDevice > )
   {
      benchmark.setMetadataElement( { "format", "CSR" } );

   #ifdef HYPRE_USING_GPU
      const HYPRE_MemoryLocation memoryLocation = HYPRE_MEMORY_DEVICE;
      setHypreDevice( HYPRE_MEMORY_DEVICE, HYPRE_EXEC_DEVICE );
   #else
      const HYPRE_MemoryLocation memoryLocation = HYPRE_MEMORY_HOST;
   #endif

      {
         HypreAssembler< Problem, Device > assembler( problem, memoryLocation );
         auto destroy = [ & ]()
         {
            assembler.destroy();
         };
         auto allocate = [ & ]()
         {
            assembler.allocate();
         };
         auto fill = [ & ]()
         {
            assembler.fill();
         };
         auto refill = [ & ]()
         {
            assembler.refill();
         };
         auto compare = [ & ]()
         {
            return compareHypreMatrix( problem, assembler.matrix, memoryLocation );
         };

         if( timeAssembly< Device >( benchmark, "Hypre", destroy, allocate, fill ) ) {
            if( verify )
               verifyMatrix( benchmark, "Hypre", "assembly", compare );
            if( timeRefill< Device >( benchmark, "Hypre", refill ) && verify ) {
               // overwrite the values, otherwise a refill which does nothing would not be detected
               TNL_HYPRE_CALL( HYPRE_IJMatrixSetConstantValues( assembler.matrix, 0.0 ) );
               refill();
               verifyMatrix( benchmark, "Hypre", "refill", compare );
            }
         }
      }

   #ifdef HYPRE_USING_GPU
      {
         HypreAssembler< Problem, Devices::Host > assembler( problem, HYPRE_MEMORY_HOST );
         auto destroy = [ & ]()
         {
            assembler.destroy();
         };
         auto hostAssemble = [ & ]()
         {
            setHypreDevice( HYPRE_MEMORY_HOST, HYPRE_EXEC_HOST );
            assembler.allocate();
            assembler.fill();
         };
         auto transfer = [ & ]()
         {
            setHypreDevice( HYPRE_MEMORY_DEVICE, HYPRE_EXEC_DEVICE );
            TNL_HYPRE_CALL( HYPRE_IJMatrixMigrate( assembler.matrix, HYPRE_MEMORY_DEVICE ) );
         };
         auto compare = [ & ]()
         {
            return compareHypreMatrix( problem, assembler.matrix, HYPRE_MEMORY_DEVICE );
         };
         const bool transferred = timeHostAssemblyAndTransfer< Device >( benchmark, "Hypre", destroy, hostAssemble, transfer );
         // the operation might have failed in any phase
         setHypreDevice( HYPRE_MEMORY_DEVICE, HYPRE_EXEC_DEVICE );
         if( verify && transferred )
            verifyMatrix( benchmark, "Hypre", "host assembly + transfer", compare );
      }
   #endif
   }
   else {
      benchmark.addErrorMessage(
         "Hypre skipped: it was built for the precision " + getType< HYPRE_Real >() + ", the index type "
         + getType< HYPRE_BigInt >() + " and the device " + getType< HypreDevice >() );
   }
}

}  // namespace TNL::Benchmarks::MatrixAssembly

#endif  // HAVE_HYPRE
