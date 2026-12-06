// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#ifdef HAVE_GINKGO

   #include <cstddef>
   #include <limits>
   #include <memory>
   #include <set>
   #include <string>

   #include <ginkgo/ginkgo.hpp>

   #include <TNL/Algorithms/parallelFor.h>
   #include <TNL/Backend/Functions.h>
   #include <TNL/Benchmarks/Benchmark.h>
   #include <TNL/Containers/Vector.h>
   #include <TNL/Containers/VectorView.h>
   #include <TNL/Devices/GPU.h>
   #include <TNL/Devices/Host.h>

   #include "Utils.h"

namespace TNL::Benchmarks::MatrixAssembly {

//! \brief Creates the Ginkgo executor corresponding to the TNL device.
template< typename Device >
std::shared_ptr< gko::Executor >
getGinkgoExecutor()
{
   if constexpr( std::is_same_v< Device, Devices::Host > )
      return gko::OmpExecutor::create();
   #if defined( __CUDACC__ )
   else
      return gko::CudaExecutor::create( Backend::getDevice(), gko::OmpExecutor::create() );
   #elif defined( __HIP__ )
   else
      return gko::HipExecutor::create( Backend::getDevice(), gko::OmpExecutor::create() );
   #endif
}

/**
 * \brief Converts a Ginkgo matrix to CSR on the host and compares it with the exact matrix.
 *
 * The matrix is copied to the host first and converted there. Ginkgo converts on the executor of the source
 * matrix and Ginkgo 1.11 fails silently to convert Ell matrices with more than about 2 million rows on GPUs
 * (the grid of the kernel counting the elements per row exceeds the limit of 65535 blocks).
 */
template< typename Format, typename Problem >
std::string
compareGinkgoMatrix( const Problem& problem, const Format& matrix )
{
   using Real = typename Problem::RealType;
   using Index = typename Problem::IndexType;

   using Csr = gko::matrix::Csr< Real, Index >;
   const auto hostExec = matrix.get_executor()->get_master();
   auto hostMatrix = Format::create( hostExec );
   hostMatrix->copy_from( &matrix );
   auto csr = Csr::create( hostExec );
   hostMatrix->convert_to( csr );
   return problem.compareCSR(
      csr->get_size()[ 0 ], csr->get_num_stored_elements(), csr->get_row_ptrs(), csr->get_col_idxs(), csr->get_values() );
}

/**
 * \brief Recomputes the values of an assembled Ginkgo matrix in parallel, its structure does not change.
 *
 * Ginkgo has no function for changing only the values of a matrix from COO triplets, so they
 * are written directly into the array of values. The elements of each row are stored in the order
 * in which the matrix was assembled.
 */
template< typename Device, typename Problem, typename Real, typename Index >
void
refillGinkgoMatrix(
   gko::matrix::Csr< Real, Index >& matrix,
   const Problem& problem,
   const Containers::Vector< Index, Device, Index >& offsets )
{
   problem.writeCOO( offsets, (Index*) nullptr, (Index*) nullptr, matrix.get_values() );
}

//! \brief See the overload for \e gko::matrix::Csr. The values of Ell are stored in the column-major order.
template< typename Device, typename Problem, typename Real, typename Index >
void
refillGinkgoMatrix(
   gko::matrix::Ell< Real, Index >& matrix,
   const Problem& problem,
   const Containers::Vector< Index, Device, Index >& offsets )
{
   Real* values = matrix.get_values();
   const gko::size_type stride = matrix.get_stride();
   const auto problemView = problem.template getView< Device >();
   Algorithms::parallelFor< Device >(
      0,
      problem.getRows(),
      [ = ] __cuda_callable__( Index row ) mutable
      {
         problemView.forRowElements(
            row,
            [ & ]( Index localIdx, Index column, Real value )
            {
               values[ row + localIdx * stride ] = value;
            } );
      } );
}

//! \brief See the overload for \e gko::matrix::Csr. The values of each slice are stored in the column-major order.
template< typename Device, typename Problem, typename Real, typename Index >
void
refillGinkgoMatrix(
   gko::matrix::Sellp< Real, Index >& matrix,
   const Problem& problem,
   const Containers::Vector< Index, Device, Index >& offsets )
{
   Real* values = matrix.get_values();
   const gko::size_type* sliceSets = matrix.get_const_slice_sets();
   const gko::size_type sliceSize = matrix.get_slice_size();
   const auto problemView = problem.template getView< Device >();
   Algorithms::parallelFor< Device >(
      0,
      problem.getRows(),
      [ = ] __cuda_callable__( Index row ) mutable
      {
         const gko::size_type sliceOffset = sliceSets[ row / sliceSize ];
         const gko::size_type rowInSlice = row % sliceSize;
         problemView.forRowElements(
            row,
            [ & ]( Index localIdx, Index column, Real value )
            {
               values[ ( sliceOffset + localIdx ) * sliceSize + rowInSlice ] = value;
            } );
      } );
}

//! \brief Assembles a Ginkgo matrix from COO triplets generated on \e Device.
template< typename Device, typename Format, typename Problem >
std::unique_ptr< Format >
assembleGinkgoMatrix( const std::shared_ptr< gko::Executor >& exec, const Problem& problem )
{
   using Real = typename Problem::RealType;
   using Index = typename Problem::IndexType;

   gko::device_matrix_data< Real, Index > data(
      exec, gko::dim< 2 >( problem.getRows(), problem.getRows() ), problem.getNonzeroElementsCount() );
   Containers::Vector< Index, Device, Index > offsets;
   problem.computeRowOffsets( offsets );
   problem.writeCOO( offsets, data.get_row_idxs(), data.get_col_idxs(), data.get_values() );
   auto matrix = Format::create( exec );
   matrix->read( std::move( data ) );
   return matrix;
}

/**
 * \brief Benchmarks the assembly of a Ginkgo matrix (Csr, Ell or Sellp).
 *
 * Ginkgo matrices are assembled from \e gko::device_matrix_data, i.e. COO arrays
 * allocated on the executor:
 *
 * - `assembly`: allocation (of the COO arrays and creating an empty matrix) and filling (generating the COO
 *   triplets on the device and reading them into the matrix, i.e. the conversion to the target format
 *   including the allocation of the matrix storage by Ginkgo),
 * - `refill`: writing new values into the array of values of the assembled matrix.
 *
 * The triplets are generated sorted in the row-major order, so no sorting is needed.
 *
 * For GPU devices, the assembly on the OpenMP executor followed by `copy_from` to the GPU
 * executor is measured in addition (see \ref timeHostAssemblyAndTransfer).
 */
template< typename Real, typename Device, typename Index, typename Format, typename Problem >
void
benchmarkGinkgoFormat( Benchmark& benchmark, const Problem& problem, const std::string& format, bool verify )
{
   using DeviceData = gko::device_matrix_data< Real, Index >;

   benchmark.setMetadataElement( { "format", format } );

   // Ell pads all rows to the length of the longest row
   if( isEllpackFormat( format )
       && (long double) problem.getRows() * problem.getMaxRowLength() > std::numeric_limits< Index >::max() )
   {
      benchmark.addErrorMessage(
         "Ginkgo " + format + " skipped: the padded matrix with " + std::to_string( problem.getRows() )
         + " rows and the maximal row length " + std::to_string( problem.getMaxRowLength() ) + " is too large" );
      return;
   }

   const auto exec = getGinkgoExecutor< Device >();
   const gko::dim< 2 > size( problem.getRows(), problem.getRows() );
   const auto nonzeros = problem.getNonzeroElementsCount();

   std::unique_ptr< DeviceData > data;
   std::unique_ptr< Format > matrix;
   Containers::Vector< Index, Device, Index > offsets;

   auto allocate = [ & ]()
   {
      data = std::make_unique< DeviceData >( exec, size, nonzeros );
      matrix = Format::create( exec );
      offsets.setSize( problem.getRows() + 1 );
   };
   auto fill = [ & ]()
   {
      problem.computeRowOffsets( offsets );
      problem.writeCOO( offsets, data->get_row_idxs(), data->get_col_idxs(), data->get_values() );
      matrix->read( std::move( *data ) );
   };
   auto refill = [ & ]()
   {
      refillGinkgoMatrix( *matrix, problem, offsets );
   };
   auto compare = [ & ]()
   {
      return compareGinkgoMatrix( problem, *matrix );
   };
   auto resetAll = [ & ]()
   {
      data.reset();
      matrix.reset();
      offsets.reset();
   };

   if( timeAssembly< Device >( benchmark, "Ginkgo", resetAll, allocate, fill ) ) {
      if( verify )
         verifyMatrix( benchmark, "Ginkgo", "assembly", compare );
      if( timeRefill< Device >( benchmark, "Ginkgo", refill ) && verify ) {
         // overwrite the values, otherwise a refill which does nothing would not be detected
         Containers::VectorView< Real, Device, std::size_t >( matrix->get_values(), matrix->get_num_stored_elements() )
            .setValue( 0 );
         refill();
         verifyMatrix( benchmark, "Ginkgo", "refill", compare );
      }
   }
   resetAll();

   if constexpr( ! std::is_same_v< Device, Devices::Host > ) {
      const auto hostExec = getGinkgoExecutor< Devices::Host >();
      std::unique_ptr< Format > hostMatrix;
      auto destroy = [ & ]()
      {
         hostMatrix.reset();
         matrix.reset();
      };
      auto hostAssemble = [ & ]()
      {
         hostMatrix = assembleGinkgoMatrix< Devices::Host, Format >( hostExec, problem );
      };
      auto transfer = [ & ]()
      {
         matrix = Format::create( exec );
         matrix->copy_from( hostMatrix.get() );
      };
      if( timeHostAssemblyAndTransfer< Device >( benchmark, "Ginkgo", destroy, hostAssemble, transfer ) && verify )
         verifyMatrix( benchmark, "Ginkgo", "host assembly + transfer", compare );
   }
}

template< typename Real, typename Device, typename Index, typename Problem >
void
benchmarkGinkgo( Benchmark& benchmark, const Problem& problem, const std::set< std::string >& formats, bool verify )
{
   if( formats.count( "CSR" ) > 0 )
      benchmarkGinkgoFormat< Real, Device, Index, gko::matrix::Csr< Real, Index > >( benchmark, problem, "CSR", verify );
   if( formats.count( "Ellpack" ) > 0 )
      benchmarkGinkgoFormat< Real, Device, Index, gko::matrix::Ell< Real, Index > >( benchmark, problem, "Ellpack", verify );
   if( formats.count( "SlicedEllpack" ) > 0 )
      benchmarkGinkgoFormat< Real, Device, Index, gko::matrix::Sellp< Real, Index > >(
         benchmark, problem, "SlicedEllpack", verify );
}

}  // namespace TNL::Benchmarks::MatrixAssembly

#endif  // HAVE_GINKGO
