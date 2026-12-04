// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include <TNL/Algorithms/parallelFor.h>
#include <TNL/Algorithms/scan.h>
#include <TNL/Containers/Vector.h>
#include <TNL/Devices/Host.h>
#include <TNL/Matrices/MatrixWrapping.h>
#include <TNL/Matrices/SparseMatrix.h>
#include <TNL/Matrices/compare.h>

namespace TNL::Benchmarks::MatrixAssembly {

/**
 * \brief Common part of the problems whose matrices are assembled in the benchmark.
 *
 * A problem (the class \e Problem derived from this class) describes a sparse square matrix and must provide:
 *
 * - `getName()` and `getSizeString()` – strings used in the metadata of the benchmark,
 * - `getRows()`, `getNonzeroElementsCount()` and `getMaxRowLength()`,
 * - `template< typename Device > getView()` – a lightweight object which can be captured by value in lambda
 *   functions running on \e Device and which provides the \ref __cuda_callable__ methods
 *   `getRowLength( row )`, `getRowElement( row, localIdx, column, value )` and `forRowElements( row, f )`.
 *   `getRowElement` computes one element of the row and returns `false` if `localIdx` is out of the row,
 *   it is used when several threads assemble one row. `forRowElements` calls `f( localIdx, column, value )` for
 *   all non-zero elements of the row in ascending order of the column indexes.
 *
 * The view is the only part of the problem used in the kernels, i.e. it represents the data
 * from which the matrix is assembled (the grid or the graph).
 */
template< typename Problem, typename Real, typename Index >
struct AssemblyProblemBase
{
   using RealType = Real;
   using IndexType = Index;

   /**
    * \brief Computes the CSR row pointers (offsets of the rows in the COO/CSR arrays) on \e Device.
    *
    * \param offsets is resized to `getRows() + 1` elements and filled with the row offsets.
    */
   template< typename Device >
   void
   computeRowOffsets( Containers::Vector< Index, Device, Index >& offsets ) const
   {
      const Index rows = problem().getRows();
      offsets.setSize( rows + 1 );
      auto offsetsView = offsets.getView();
      const auto view = problem().template getView< Device >();
      Algorithms::parallelFor< Device >(
         0,
         rows,
         [ = ] __cuda_callable__( Index row ) mutable
         {
            offsetsView[ row ] = view.getRowLength( row );
         } );
      offsets.setElement( rows, 0 );
      Algorithms::inplaceExclusiveScan( offsets );
   }

   /**
    * \brief Writes the matrix elements in the COO format into the given arrays on \e Device.
    *
    * Any of the pointers \e rowIndexes, \e columnIndexes and \e values may be \e nullptr
    * in which case the corresponding array is not written. The arrays must be allocated
    * on \e Device and have at least `getNonzeroElementsCount()` elements.
    * The elements are written sorted in the row-major order.
    *
    * \param offsets are the row offsets computed by \ref computeRowOffsets.
    */
   template< typename Device, typename RowIndex, typename ColumnIndex, typename Value >
   void
   writeCOO(
      const Containers::Vector< Index, Device, Index >& offsets,
      RowIndex* rowIndexes,
      ColumnIndex* columnIndexes,
      Value* values ) const
   {
      const auto offsetsView = offsets.getConstView();
      const auto view = problem().template getView< Device >();
      Algorithms::parallelFor< Device >(
         0,
         problem().getRows(),
         [ = ] __cuda_callable__( Index row ) mutable
         {
            const Index begin = offsetsView[ row ];
            view.forRowElements(
               row,
               [ & ]( Index localIdx, Index column, Real value )
               {
                  if( rowIndexes != nullptr )
                     rowIndexes[ begin + localIdx ] = row;
                  if( columnIndexes != nullptr )
                     columnIndexes[ begin + localIdx ] = column;
                  if( values != nullptr )
                     values[ begin + localIdx ] = value;
               } );
         } );
   }

   /**
    * \brief Prepares the data of the problem for the kernels on \e Device.
    *
    * It must be called before the first use of the view for \e Device. It is not a part of the measurement.
    */
   template< typename Device >
   void
   prepare()
   {}

   /**
    * \brief Compares a TNL sparse matrix in any format and on any device with the exact matrix.
    *
    * The matrix is copied to the host. The order of the elements within each row does not matter.
    *
    * \return Empty string on success, otherwise a description of the first difference.
    */
   template< typename Matrix >
   [[nodiscard]] std::string
   compare( const Matrix& matrix ) const
   {
      const HostMatrix exactMatrix = getExactMatrix();
      HostMatrix hostMatrix;
      hostMatrix = matrix;
      // e.g. Hypre stores the diagonal element at the beginning of the row
      hostMatrix.sortColumnIndexes();
      const auto [ equal, row, column ] = Matrices::compare( hostMatrix, exactMatrix );
      if( equal )
         return "";
      if( row == Matrices::paddingIndex< Index > )
         return "wrong dimensions of the matrix";
      return "wrong element at row " + std::to_string( row ) + ", column " + std::to_string( column ) + ": "
           + std::to_string( (double) hostMatrix.getElement( row, column ) ) + " instead of "
           + std::to_string( (double) exactMatrix.getElement( row, column ) );
   }

   /**
    * \brief Compares a matrix given by CSR arrays on the host with the exact matrix.
    *
    * Unlike TNL matrices, the number of the stored elements is checked as well, i.e. explicit zeros are not allowed.
    */
   [[nodiscard]] std::string
   compareCSR( Index rows, Index nonzeros, Index* rowPointers, Index* columnIndexes, Real* values ) const
   {
      if( nonzeros != problem().getNonzeroElementsCount() )
         return "wrong number of the stored elements: " + std::to_string( nonzeros ) + " instead of "
              + std::to_string( problem().getNonzeroElementsCount() );
      return compare( Matrices::wrapCSRMatrix< Devices::Host >( rows, rows, rowPointers, values, columnIndexes ) );
   }

private:
   using HostMatrix = Matrices::SparseMatrix< Real, Devices::Host, Index >;

   //! \brief Computes the exact matrix sequentially and independently of the benchmarked methods of assembly.
   [[nodiscard]] HostMatrix
   getExactMatrix() const
   {
      const Index rows = problem().getRows();
      const auto view = problem().template getView< Devices::Host >();
      Containers::Vector< Index, Devices::Host, Index > capacities( rows );
      for( Index row = 0; row < rows; row++ )
         capacities[ row ] = view.getRowLength( row );
      HostMatrix matrix( rows, rows );
      matrix.setRowCapacities( capacities );
      for( Index row = 0; row < rows; row++ ) {
         auto matrixRow = matrix.getRow( row );
         view.forRowElements(
            row,
            [ & ]( Index localIdx, Index column, Real value )
            {
               matrixRow.setElement( localIdx, column, value );
            } );
      }
      return matrix;
   }

   [[nodiscard]] const Problem&
   problem() const
   {
      return static_cast< const Problem& >( *this );
   }
};

}  // namespace TNL::Benchmarks::MatrixAssembly
