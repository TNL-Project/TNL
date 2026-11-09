// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#if defined( __CUDACC__ ) || defined( __HIP__ )

   #include <stdexcept>
   #include <string>
   #include <type_traits>

   #if defined( __CUDACC__ )
      #include <cusparse.h>
   #else
      #include <hipsparse/hipsparse.h>
   #endif

   #include <TNL/Benchmarks/Benchmark.h>
   #include <TNL/Containers/Vector.h>
   #include <TNL/Devices/GPU.h>
   #include <TNL/Devices/Host.h>

   #include "Utils.h"

namespace TNL::Benchmarks::MatrixAssembly {

   #if defined( __CUDACC__ )
/**
 * \brief Wrapper of the cuSPARSE functions used in \ref benchmarkGPUSparse.
 *
 * hipSPARSE has the same API, see \ref Hipsparse.
 */
struct Cusparse
{
   static constexpr const char* name = "cuSPARSE";
   using Handle = cusparseHandle_t;
   using Descriptor = cusparseSpMatDescr_t;

   static void
   check( cusparseStatus_t status, const char* call )
   {
      if( status != CUSPARSE_STATUS_SUCCESS )
         throw std::runtime_error( std::string( call ) + " failed: " + cusparseGetErrorString( status ) );
   }

   static void
   create( Handle& handle )
   {
      check( cusparseCreate( &handle ), "cusparseCreate" );
   }

   static void
   destroy( Handle handle ) noexcept
   {
      cusparseDestroy( handle );
   }

   static void
   destroy( Descriptor descriptor )
   {
      check( cusparseDestroySpMat( descriptor ), "cusparseDestroySpMat" );
   }

   static void
   coo2csr( Handle handle, const int* cooRows, int nonzeros, int rows, int* rowPointers )
   {
      check( cusparseXcoo2csr( handle, cooRows, nonzeros, rows, rowPointers, CUSPARSE_INDEX_BASE_ZERO ), "cusparseXcoo2csr" );
   }

   template< typename Real >
   static void
   createCsr( Descriptor& descriptor, int rows, int nonzeros, int* rowPointers, int* columnIndexes, Real* values )
   {
      const cudaDataType valueType = std::is_same_v< Real, float > ? CUDA_R_32F : CUDA_R_64F;
      check(
         cusparseCreateCsr(
            &descriptor,
            rows,
            rows,
            nonzeros,
            rowPointers,
            columnIndexes,
            values,
            CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO,
            valueType ),
         "cusparseCreateCsr" );
   }
};

using GPUSparse = Cusparse;
   #else
/**
 * \brief Wrapper of the hipSPARSE functions used in \ref benchmarkGPUSparse.
 *
 * The API is the same as in cuSPARSE.
 */
struct Hipsparse
{
   static constexpr const char* name = "hipSPARSE";
   using Handle = hipsparseHandle_t;
   using Descriptor = hipsparseSpMatDescr_t;

   static void
   check( hipsparseStatus_t status, const char* call )
   {
      if( status != HIPSPARSE_STATUS_SUCCESS )
         throw std::runtime_error( std::string( call ) + " failed: " + hipsparseGetErrorString( status ) );
   }

   static void
   create( Handle& handle )
   {
      check( hipsparseCreate( &handle ), "hipsparseCreate" );
   }

   static void
   destroy( Handle handle ) noexcept
   {
      hipsparseDestroy( handle );
   }

   static void
   destroy( Descriptor descriptor )
   {
      check( hipsparseDestroySpMat( descriptor ), "hipsparseDestroySpMat" );
   }

   static void
   coo2csr( Handle handle, const int* cooRows, int nonzeros, int rows, int* rowPointers )
   {
      check(
         hipsparseXcoo2csr( handle, cooRows, nonzeros, rows, rowPointers, HIPSPARSE_INDEX_BASE_ZERO ), "hipsparseXcoo2csr" );
   }

   template< typename Real >
   static void
   createCsr( Descriptor& descriptor, int rows, int nonzeros, int* rowPointers, int* columnIndexes, Real* values )
   {
      const hipDataType valueType = std::is_same_v< Real, float > ? HIP_R_32F : HIP_R_64F;
      check(
         hipsparseCreateCsr(
            &descriptor,
            rows,
            rows,
            nonzeros,
            rowPointers,
            columnIndexes,
            values,
            HIPSPARSE_INDEX_32I,
            HIPSPARSE_INDEX_32I,
            HIPSPARSE_INDEX_BASE_ZERO,
            valueType ),
         "hipsparseCreateCsr" );
   }
};

using GPUSparse = Hipsparse;
   #endif

/**
 * \brief Benchmarks the assembly of a CSR matrix in the vendor sparse library (cuSPARSE or hipSPARSE).
 *
 * The libraries have no assembly routine, the matrix is assembled in the COO format and
 * converted to CSR by `cusparseXcoo2csr` or `hipsparseXcoo2csr`:
 *
 * - `assembly`: allocation (of the COO and CSR arrays) and filling (generating the COO triplets on the GPU sorted
 *   in the row-major order, so no sorting is needed, the conversion to CSR and creating the matrix descriptor),
 * - `refill`: writing new values into the array referenced by the matrix descriptor.
 *
 * The assembly of the CSR arrays on the host followed by their transfer to the GPU and
 * creating the matrix descriptor is measured in addition (see \ref timeHostAssemblyAndTransfer).
 *
 * \tparam Library is \ref Cusparse or \ref Hipsparse.
 */
template< typename Library, typename Real, typename Index, typename Problem >
void
benchmarkGPUSparse( Benchmark& benchmark, const Problem& problem, bool verify )
{
   static_assert( std::is_same_v< Index, int >, "the conversion from COO to CSR supports only 32-bit indexes" );
   using Device = Devices::GPU;
   using IndexVector = Containers::Vector< Index, Device, Index >;
   using RealVector = Containers::Vector< Real, Device, Index >;
   const std::string library = Library::name;

   benchmark.setMetadataElement( { "format", "CSR" } );

   const Index rows = problem.getRows();
   const Index nonzeros = problem.getNonzeroElementsCount();

   typename Library::Handle handle = nullptr;
   Library::create( handle );

   typename Library::Descriptor descriptor = nullptr;
   IndexVector offsets;
   IndexVector rowPointers;
   IndexVector cooRows;
   IndexVector columnIndexes;
   RealVector values;

   // destroys the descriptor and the handle also when an exception is thrown
   struct Guard
   {
      typename Library::Handle& handle;
      typename Library::Descriptor& descriptor;

      ~Guard()
      {
         try {
            if( descriptor != nullptr )
               Library::destroy( descriptor );
         }
         catch( ... ) {
         }
         Library::destroy( handle );
      }
   } guard{ handle, descriptor };

   auto destroy = [ & ]()
   {
      if( descriptor != nullptr )
         Library::destroy( descriptor );
      descriptor = nullptr;
      offsets.reset();
      rowPointers.reset();
      cooRows.reset();
      columnIndexes.reset();
      values.reset();
   };
   auto allocate = [ & ]()
   {
      offsets.setSize( rows + 1 );
      rowPointers.setSize( rows + 1 );
      cooRows.setSize( nonzeros );
      columnIndexes.setSize( nonzeros );
      values.setSize( nonzeros );
   };
   auto fill = [ & ]()
   {
      problem.computeRowOffsets( offsets );
      problem.writeCOO( offsets, cooRows.getData(), columnIndexes.getData(), values.getData() );
      Library::coo2csr( handle, cooRows.getData(), nonzeros, rows, rowPointers.getData() );
      Library::createCsr( descriptor, rows, nonzeros, rowPointers.getData(), columnIndexes.getData(), values.getData() );
   };
   auto refill = [ & ]()
   {
      // the structure of the matrix and the descriptor do not change
      problem.writeCOO( offsets, (Index*) nullptr, (Index*) nullptr, values.getData() );
   };
   auto compare = [ & ]()
   {
      Containers::Vector< Index, Devices::Host, Index > hostRowPointers( rowPointers );
      Containers::Vector< Index, Devices::Host, Index > hostColumnIndexes( columnIndexes );
      Containers::Vector< Real, Devices::Host, Index > hostValues( values );
      return problem.compareCSR(
         rows,
         hostRowPointers.getElement( rows ),
         hostRowPointers.getData(),
         hostColumnIndexes.getData(),
         hostValues.getData() );
   };

   if( timeAssembly< Device >( benchmark, library, destroy, allocate, fill ) ) {
      if( verify )
         verifyMatrix( benchmark, library, "assembly", compare );
      if( timeRefill< Device >( benchmark, library, refill ) && verify ) {
         // overwrite the values, otherwise a refill which does nothing would not be detected
         values.setValue( 0 );
         refill();
         verifyMatrix( benchmark, library, "refill", compare );
      }
   }
   destroy();

   // assembly of the CSR arrays on the host followed by the transfer to the GPU
   Containers::Vector< Index, Devices::Host, Index > hostRowPointers;
   Containers::Vector< Index, Devices::Host, Index > hostColumnIndexes;
   Containers::Vector< Real, Devices::Host, Index > hostValues;
   auto destroyAll = [ & ]()
   {
      destroy();
      hostRowPointers.reset();
      hostColumnIndexes.reset();
      hostValues.reset();
   };
   auto hostAssemble = [ & ]()
   {
      // the row offsets are the CSR row pointers
      problem.computeRowOffsets( hostRowPointers );
      hostColumnIndexes.setSize( nonzeros );
      hostValues.setSize( nonzeros );
      problem.writeCOO( hostRowPointers, (Index*) nullptr, hostColumnIndexes.getData(), hostValues.getData() );
   };
   auto transfer = [ & ]()
   {
      rowPointers = hostRowPointers;
      columnIndexes = hostColumnIndexes;
      values = hostValues;
      Library::createCsr( descriptor, rows, nonzeros, rowPointers.getData(), columnIndexes.getData(), values.getData() );
   };
   if( timeHostAssemblyAndTransfer< Device >( benchmark, library, destroyAll, hostAssemble, transfer ) && verify )
      verifyMatrix( benchmark, library, "host assembly + transfer", compare );
   destroyAll();
}

}  // namespace TNL::Benchmarks::MatrixAssembly

#endif  // __CUDACC__ || __HIP__
