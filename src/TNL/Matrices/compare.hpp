// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include "compare.h"

namespace TNL::Matrices {

namespace detail {

// Returns the local index of the first element at or after localIdx which is neither padding nor explicit zero.
template< typename RowView, typename Index >
__cuda_callable__
Index
skipZeros( const RowView& row, Index localIdx )
{
   while( localIdx < row.getSize() ) {
      // the values of binary matrices are not stored
      if( row.getColumnIndex( localIdx ) != paddingIndex< typename RowView::IndexType >
          && ( RowView::isBinary() || row.getValue( localIdx ) != typename RowView::RealType{ 0 } ) )
         break;
      ++localIdx;
   }
   return localIdx;
}

// Returns the column index of the first difference between the rows or the padding index if the rows are equal.
template< typename Index, typename RowView1, typename RowView2 >
__cuda_callable__
Index
findFirstDifference( const RowView1& row1, const RowView2& row2 )
{
   Index idx1 = skipZeros( row1, Index{ 0 } );
   Index idx2 = skipZeros( row2, Index{ 0 } );
   while( idx1 < row1.getSize() && idx2 < row2.getSize() ) {
      const Index column1 = row1.getColumnIndex( idx1 );
      const Index column2 = row2.getColumnIndex( idx2 );
      if( column1 != column2 )
         return column1 < column2 ? column1 : column2;
      // The binary matrix stores only the values 1. Comparing the other side with 1 also avoids
      // mixing of the types of the operands.
      if constexpr( RowView1::isBinary() && ! RowView2::isBinary() ) {
         if( row2.getValue( idx2 ) != typename RowView2::RealType{ 1 } )
            return column1;
      }
      else if constexpr( ! RowView1::isBinary() && RowView2::isBinary() ) {
         if( row1.getValue( idx1 ) != typename RowView1::RealType{ 1 } )
            return column1;
      }
      else if constexpr( ! RowView1::isBinary() ) {
         if( row1.getValue( idx1 ) != row2.getValue( idx2 ) )
            return column1;
      }
      idx1 = skipZeros( row1, idx1 + 1 );
      idx2 = skipZeros( row2, idx2 + 1 );
   }
   if( idx1 < row1.getSize() )
      return row1.getColumnIndex( idx1 );
   if( idx2 < row2.getSize() )
      return row2.getColumnIndex( idx2 );
   return paddingIndex< Index >;
}

}  // namespace detail

template< typename Matrix1, typename Matrix2 >
MatrixComparison< typename Matrix1::IndexType >
compare( const Matrix1& matrix1, const Matrix2& matrix2 )
{
   using Device = typename Matrix1::DeviceType;
   using Index = typename Matrix1::IndexType;
   static_assert(
      std::is_same_v< Device, typename Matrix2::DeviceType >, "The matrices must be allocated on the same device." );

   MatrixComparison< Index > result;
   if( matrix1.getRows() != matrix2.getRows() || matrix1.getColumns() != matrix2.getColumns() ) {
      result.equal = false;
      return result;
   }
   if( matrix1.getRows() == 0 )
      return result;

   const auto view1 = matrix1.getConstView();
   const auto view2 = matrix2.getConstView();
   auto fetch = [ = ] __cuda_callable__( Index row ) -> Index
   {
      return detail::findFirstDifference< Index >( view1.getRow( row ), view2.getRow( row ) );
   };
   // selects the first row with a difference
   auto reduction = [] __cuda_callable__( Index& a, const Index& b, Index& aIdx, const Index& bIdx )
   {
      if( b != paddingIndex< Index > && ( a == paddingIndex< Index > || bIdx < aIdx ) ) {
         a = b;
         aIdx = bIdx;
      }
   };
   const auto [ column, row ] = Algorithms::reduceWithArgument< Device >(
      static_cast< Index >( 0 ), static_cast< Index >( matrix1.getRows() ), fetch, reduction, paddingIndex< Index > );
   if( column != paddingIndex< Index > ) {
      result.equal = false;
      result.row = row;
      result.column = column;
   }
   return result;
}

}  // namespace TNL::Matrices
