// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <type_traits>

#include <TNL/Algorithms/Segments/LaunchConfiguration.h>
#include <TNL/Algorithms/Segments/ReductionLaunchConfigurations.h>
#include <TNL/Algorithms/Segments/TraversingLaunchConfigurations.h>
#include <TNL/Algorithms/parallelFor.h>
#include <TNL/Benchmarks/Benchmark.h>
#include <TNL/Containers/Vector.h>
#include <TNL/Devices/GPU.h>
#include <TNL/Devices/Host.h>
#include <TNL/Matrices/SparseMatrix.h>
#include <TNL/Matrices/traverse.h>

#include "Utils.h"

namespace TNL::Benchmarks::MatrixAssembly {

/**
 * \brief Allocates the matrix: sets the dimensions and the row capacities.
 *
 * If \e initializeElements is `false`, the elements of the rows are not initialized (see
 * \ref Matrices::SparseMatrix::setRowCapacities), so the filling must write all of them.
 */
template< typename Matrix, typename Problem >
void
allocateTNLMatrix( Matrix& matrix, const Problem& problem, bool initializeElements = true )
{
   using Device = typename Matrix::DeviceType;
   using Index = typename Matrix::IndexType;

   const Index rows = problem.getRows();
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
   // setting the dimensions together with the capacities avoids creating empty rows first
   matrix.setDimensions( rowCapacities, rows, initializeElements );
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
   Matrices::forAllRows(
      matrix,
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
   Matrices::forAllRows(
      matrix,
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
 * \brief Fills an allocated matrix by elements, several threads can process one row.
 *
 * Every element of the matrix storage is visited by \ref Matrices::forAllElements and
 * computed independently by `getRowElement` of the problem, the elements behind the end of the row
 * (the padding elements of some formats) are set as empty. Therefore, the elements of the allocated
 * matrix need not be initialized. The mapping of the threads to the rows is given by \e launchConfig.
 */
template< typename Matrix, typename Problem >
void
fillTNLMatrixByElements( Matrix& matrix, const Problem& problem, Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using Device = typename Matrix::DeviceType;
   using Index = typename Matrix::IndexType;
   using Real = typename Matrix::RealType;

   const auto problemView = problem.template getView< Device >();
   Matrices::forAllElements(
      matrix,
      [ = ] __cuda_callable__( Index row, Index localIdx, Index& column, Real& value )
      {
         if( ! problemView.getRowElement( row, localIdx, column, value ) ) {
            column = Matrices::paddingIndex< Index >;
            value = 0;
         }
      },
      launchConfig );
}

//! \brief Recomputes the values of a filled matrix by elements, the column indexes do not change.
template< typename Matrix, typename Problem >
void
refillTNLMatrixByElements( Matrix& matrix, const Problem& problem, Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using Device = typename Matrix::DeviceType;
   using Index = typename Matrix::IndexType;
   using Real = typename Matrix::RealType;

   const auto problemView = problem.template getView< Device >();
   Matrices::forAllElements(
      matrix,
      [ = ] __cuda_callable__( Index row, Index localIdx, Index, Real& value )
      {
         Index column = 0;
         Real newValue = 0;
         if( problemView.getRowElement( row, localIdx, column, newValue ) )
            value = newValue;
      },
      launchConfig );
}

//! \brief Checks that the matrix in the given format fits into the index type, logs an error if not.
template< typename Index, typename Problem >
bool
checkTNLFormatSize( Benchmark& benchmark, const Problem& problem, const std::string& format, const std::string& performer )
{
   // all rows of the Ellpack format have the length of the longest row, so the number of the
   // stored elements must fit into the index type
   if( isEllpackFormat( format )
       && (long double) problem.getRows() * problem.getMaxRowLength() > std::numeric_limits< Index >::max() )
   {
      benchmark.addErrorMessage(
         performer + " " + format + " skipped: the padded matrix with " + std::to_string( problem.getRows() )
         + " rows and the maximal row length " + std::to_string( problem.getMaxRowLength() )
         + " is too large for the index type" );
      return false;
   }
   return true;
}

/**
 * \brief Measures the SpMV `y = A x` with an assembled matrix (operation `spmv`).
 *
 * Together with the operation `assembly`, it gives the cost of the assembly in the units of the SpMV, i.e. how many
 * products amortize a more expensive assembly of a format. The SpMV is measured with the launch configurations
 * given by \ref Algorithms::Segments::reductionLaunchConfigurations (only with the default one if \e allLaunchConfigs
 * is `false`), the performer is `TNL <launch configuration>`. If \e verify is `true`, the results of all launch
 * configurations are compared with the result of the default one. The SpMV is much faster than the assembly, so it
 * is repeated at most \e spmvLoops times, the maximal number of iterations is reset to \e loops at the end.
 */
template< typename Matrix >
void
benchmarkTNLSpMV(
   Benchmark& benchmark,
   const Matrix& matrix,
   bool verify,
   bool allLaunchConfigs,
   std::size_t spmvLoops,
   std::size_t loops )
{
   using Real = typename Matrix::RealType;
   using Device = typename Matrix::DeviceType;
   using Index = typename Matrix::IndexType;

   Containers::Vector< Real, Device, Index > x( matrix.getColumns() );
   Containers::Vector< Real, Device, Index > y( matrix.getRows() );
   Containers::Vector< Real, Device, Index > reference;
   // deterministic input vector with values of different magnitudes
   x.forAllElements(
      [] __cuda_callable__( Index i, Real & value )
      {
         value = 1 + ( i % 7 ) * Real( 0.25 );
      } );

   auto launchConfigs = Algorithms::Segments::reductionLaunchConfigurations( matrix.getSegments() );
   if( ! allLaunchConfigs )
      launchConfigs.resize( 1 );
   benchmark.setLoops( spmvLoops );
   for( const auto& [ launchConfig, configName ] : launchConfigs ) {
      const std::string performer = "TNL " + configName;
      const auto config = launchConfig;
      auto spmv = [ & ]()
      {
         matrix.vectorProduct( x, y, config );
      };
      y.setValue( 0 );
      if( ! timeOperation< Device >( benchmark, "spmv", performer, noReset, spmv ) || ! verify )
         continue;
      if( reference.getSize() == 0 ) {
         // the first configuration is the default one
         reference = y;
         continue;
      }
      const Real scale = max( abs( reference ) );
      const Real diff = max( abs( y - reference ) );
      if( diff > 1e-12 * std::max( scale, Real( 1 ) ) ) {
         failedVerifications++;
         benchmark.addErrorMessage( performer + ": the result of the SpMV differs from the default launch configuration by "
                                    + std::to_string( diff ) );
      }
   }
   benchmark.setLoops( loops );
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
 * If \e spmv is `true`, the SpMV with the assembled matrix is measured as well (see \ref benchmarkTNLSpMV).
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
benchmarkTNL(
   Benchmark& benchmark,
   const Problem& problem,
   const std::string& format,
   bool verify,
   bool spmv = false,
   bool spmvAllLaunchConfigs = false,
   std::size_t spmvLoops = 100,
   std::size_t loops = 10 )
{
   using Matrix = Matrices::SparseMatrix< Real, Device, Index, Matrices::GeneralMatrix, Segments >;

   benchmark.setMetadataElement( { "format", format } );
   if( ! checkTNLFormatSize< Index >( benchmark, problem, format, "TNL" ) )
      return;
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
      if( spmv )
         benchmarkTNLSpMV( benchmark, matrix, verify, spmvAllLaunchConfigs, spmvLoops, loops );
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

/**
 * \brief Benchmarks the assembly of a TNL sparse matrix by elements (see \ref fillTNLMatrixByElements).
 *
 * The matrix is allocated without the initialization of the elements and filled with
 * the launch configurations given by \ref Algorithms::Segments::traversingLaunchConfigurations
 * (only with the default one if \e allLaunchConfigs is `false`). The performer is
 * `TNL-elements <launch configuration>`. The operations are the same as in \ref benchmarkTNL
 * except the host assembly and transfer, which does not depend on the filling on the GPU.
 */
template<
   typename Real,
   typename Device,
   typename Index,
   template< typename, typename, typename > class Segments,
   typename Problem >
void
benchmarkTNLElements(
   Benchmark& benchmark,
   const Problem& problem,
   const std::string& format,
   bool verify,
   bool allLaunchConfigs )
{
   using Matrix = Matrices::SparseMatrix< Real, Device, Index, Matrices::GeneralMatrix, Segments >;

   benchmark.setMetadataElement( { "format", format } );
   if( ! checkTNLFormatSize< Index >( benchmark, problem, format, "TNL-elements" ) )
      return;
   Matrix matrix;

   // the launch configurations depend only on the type of the segments
   auto launchConfigs = Algorithms::Segments::traversingLaunchConfigurations( matrix.getSegments() );
   if( ! allLaunchConfigs )
      launchConfigs.resize( 1 );

   for( const auto& [ launchConfig, configName ] : launchConfigs ) {
      const std::string performer = "TNL-elements " + configName;
      const auto config = launchConfig;
      auto resetMatrix = [ & ]()
      {
         matrix.reset();
      };
      auto allocate = [ & ]()
      {
         allocateTNLMatrix( matrix, problem, false );
      };
      auto fill = [ & ]()
      {
         fillTNLMatrixByElements( matrix, problem, config );
      };
      auto refill = [ & ]()
      {
         refillTNLMatrixByElements( matrix, problem, config );
      };
      auto compare = [ & ]()
      {
         return problem.compare( matrix );
      };

      if( timeAssembly< Device >( benchmark, performer, resetMatrix, allocate, fill ) ) {
         if( verify )
            verifyMatrix( benchmark, performer, "assembly", compare );
         if( timeRefill< Device >( benchmark, performer, refill ) && verify ) {
            // overwrite the values, otherwise a refill which does nothing would not be detected
            matrix.getValues().setValue( 0 );
            refill();
            verifyMatrix( benchmark, performer, "refill", compare );
         }
      }
   }
}

}  // namespace TNL::Benchmarks::MatrixAssembly
