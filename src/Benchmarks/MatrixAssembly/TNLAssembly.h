// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <limits>
#include <string>
#include <type_traits>

#include <TNL/Algorithms/parallelFor.h>
#include <TNL/Benchmarks/Benchmark.h>
#include <TNL/Containers/Vector.h>
#include <TNL/Devices/GPU.h>
#include <TNL/Devices/Host.h>
#include <TNL/Matrices/SparseMatrix.h>

#include "Utils.h"

namespace TNL::Benchmarks::MatrixAssembly {

//! \brief Allocates the matrix: sets the dimensions and the row capacities.
template< typename Matrix, typename Problem >
void
allocateTNLMatrix( Matrix& matrix, const Problem& problem )
{
   using Device = typename Matrix::DeviceType;
   using Index = typename Matrix::IndexType;

   const Index rows = problem.getRows();
   matrix.setDimensions( rows, rows );
   Containers::Vector< Index, Device, Index > rowCapacities( rows );
   auto capacitiesView = rowCapacities.getView();
   const auto problemView = problem.template getView< Device >();
   Algorithms::parallelFor< Device >(
      0,
      rows,
      [ = ] __cuda_callable__( Index row ) mutable
      {
         capacitiesView[ row ] = problemView.getRowLength( row );
      } );
   matrix.setRowCapacities( rowCapacities );
}

//! \brief Fills an allocated matrix with the non-zero elements in parallel (one thread per row).
template< typename Matrix, typename Problem >
void
fillTNLMatrix( Matrix& matrix, const Problem& problem )
{
   using Device = typename Matrix::DeviceType;
   using Index = typename Matrix::IndexType;
   using Real = typename Matrix::RealType;
   using RowView = typename Matrix::RowView;

   const auto problemView = problem.template getView< Device >();
   matrix.forAllRows(
      [ = ] __cuda_callable__( RowView& row ) mutable
      {
         problemView.forRowElements(
            row.getRowIndex(),
            [ & ]( Index localIdx, Index column, Real value )
            {
               row.setElement( localIdx, column, value );
            } );
      } );
}

/**
 * \brief Recomputes the values of a filled matrix in parallel, the column indexes do not change.
 *
 * It differs from \ref fillTNLMatrix only by using `setValue` instead of `setElement`,
 * i.e. the column indexes are not written again.
 */
template< typename Matrix, typename Problem >
void
refillTNLMatrix( Matrix& matrix, const Problem& problem )
{
   using Device = typename Matrix::DeviceType;
   using Index = typename Matrix::IndexType;
   using Real = typename Matrix::RealType;
   using RowView = typename Matrix::RowView;

   const auto problemView = problem.template getView< Device >();
   matrix.forAllRows(
      [ = ] __cuda_callable__( RowView& row ) mutable
      {
         problemView.forRowElements(
            row.getRowIndex(),
            [ & ]( Index localIdx, Index, Real value )
            {
               row.setValue( localIdx, value );
            } );
      } );
}

/**
 * \brief Benchmarks the assembly of a TNL sparse matrix with the given segments (format).
 *
 * Measured operations:
 *
 * - `assembly`: allocation (setting the dimensions and the row capacities) and filling (writing
 *   the column indexes and the values of the non-zero elements),
 * - `refill`: writing new values into the assembled matrix.
 *
 * For GPU devices, the assembly on the host followed by the transfer to the GPU is measured
 * in addition (see \ref timeHostAssemblyAndTransfer). The operation `array transfer` measures only copying the
 * arrays of values and column indexes, which is the lower bound of the transfer time.
 */
template<
   typename Real,
   typename Device,
   typename Index,
   template< typename, typename, typename > class Segments,
   typename Problem >
void
benchmarkTNL( Benchmark& benchmark, const Problem& problem, const std::string& format, bool verify )
{
   using Matrix = Matrices::SparseMatrix< Real, Device, Index, Matrices::GeneralMatrix, Segments >;

   benchmark.setMetadataElement( { "format", format } );

   // all rows of the Ellpack format have the length of the longest row, so the number of the
   // stored elements must fit into the index type
   if( isEllpackFormat( format )
       && (long double) problem.getRows() * problem.getMaxRowLength() > std::numeric_limits< Index >::max() )
   {
      benchmark.addErrorMessage(
         "TNL " + format + " skipped: the padded matrix with " + std::to_string( problem.getRows() )
         + " rows and the maximal row length " + std::to_string( problem.getMaxRowLength() )
         + " is too large for the index type" );
      return;
   }
   Matrix matrix;

   auto resetMatrix = [ & ]()
   {
      matrix.reset();
   };
   auto allocate = [ & ]()
   {
      allocateTNLMatrix( matrix, problem );
   };
   auto fill = [ & ]()
   {
      fillTNLMatrix( matrix, problem );
   };
   auto refill = [ & ]()
   {
      refillTNLMatrix( matrix, problem );
   };
   auto compare = [ & ]()
   {
      return problem.compare( matrix );
   };

   if( timeAssembly< Device >( benchmark, "TNL", resetMatrix, allocate, fill ) ) {
      if( verify )
         verifyMatrix( benchmark, "TNL", "assembly", compare );
      if( timeRefill< Device >( benchmark, "TNL", refill ) && verify ) {
         // overwrite the values, otherwise a refill which does nothing would not be detected
         matrix.getValues().setValue( 0 );
         refill();
         verifyMatrix( benchmark, "TNL", "refill", compare );
      }
   }

   if constexpr( ! std::is_same_v< Device, Devices::Host > ) {
      using HostMatrix = Matrices::SparseMatrix< Real, Devices::Host, Index, Matrices::GeneralMatrix, Segments >;
      HostMatrix hostMatrix;

      auto resetAll = [ & ]()
      {
         hostMatrix.reset();
         matrix.reset();
      };
      auto hostAssemble = [ & ]()
      {
         allocateTNLMatrix( hostMatrix, problem );
         fillTNLMatrix( hostMatrix, problem );
      };
      auto transfer = [ & ]()
      {
         matrix = hostMatrix;
      };
      if( ! timeHostAssemblyAndTransfer< Device >( benchmark, "TNL", resetAll, hostAssemble, transfer ) )
         return;
      if( verify )
         verifyMatrix( benchmark, "TNL", "host assembly + transfer", compare );

      // lower bound of the transfer: copying only the arrays of values and column indexes
      // (the host matrix is assembled after the last loop of the previous measurement)
      Containers::Vector< Real, Device, Index > valuesCopy;
      Containers::Vector< Index, Device, Index > columnIndexesCopy;
      auto resetArrays = [ & ]()
      {
         valuesCopy.reset();
         columnIndexesCopy.reset();
      };
      auto transferArrays = [ & ]()
      {
         valuesCopy = hostMatrix.getValues();
         columnIndexesCopy = hostMatrix.getColumnIndexes();
      };
      timeOperation< Device >( benchmark, "array transfer", "TNL", resetArrays, transferArrays );
   }
}

}  // namespace TNL::Benchmarks::MatrixAssembly
