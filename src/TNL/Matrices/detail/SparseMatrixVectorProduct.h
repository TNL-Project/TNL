// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Algorithms/AtomicOperations.h>
#include <TNL/Algorithms/Segments/LaunchConfiguration.h>
#include <TNL/Algorithms/Segments/reduce.h>
#include <TNL/Functional.h>
#include <TNL/Matrices/MatrixBase.h>

namespace TNL::Matrices::detail {

/*
 * Product of a sparse matrix given by its views and a vector, see SparseMatrixBase::vectorProduct.
 *
 * The column indexes are tested for the padding index only if CheckPadding is true, i.e. it may be false only for matrices
 * without padding elements. For symmetric matrices, the output vector must already be multiplied by
 * outVectorMultiplicator.
 */
template<
   bool CheckPadding,
   bool Symmetric,
   bool Binary,
   typename ComputeReal,
   typename SegmentsView,
   typename ValuesView,
   typename ColumnIndexesView,
   typename InVectorView,
   typename OutVectorView >
void
sparseMatrixVectorProduct(
   const SegmentsView& segments,
   const ValuesView& valuesView,
   const ColumnIndexesView& columnIndexesView,
   const InVectorView& inVectorView,
   OutVectorView outVectorView,
   ComputeReal matrixMultiplicator,
   ComputeReal outVectorMultiplicator,
   typename SegmentsView::IndexType begin,
   typename SegmentsView::IndexType end,
   const Algorithms::Segments::LaunchConfiguration& launchConfig )
{
   using Index = typename SegmentsView::IndexType;
   using Device = typename SegmentsView::DeviceType;
   using OutVectorReal = typename OutVectorView::RealType;

   if constexpr( Symmetric ) {
      auto fetch = [ valuesView, columnIndexesView, inVectorView, outVectorView, matrixMultiplicator ] __cuda_callable__(
                      Index row, Index localIdx, Index globalIdx ) mutable -> ComputeReal
      {
         TNL_ASSERT_GE( globalIdx, 0, "Global index must be non-negative." );
         TNL_ASSERT_LT( globalIdx, columnIndexesView.getSize(), "Global index must be smaller than the number of elements." );
         const Index column = columnIndexesView[ globalIdx ];
         if constexpr( CheckPadding ) {
            if( column == paddingIndex< Index > )
               return 0;
         }
         TNL_ASSERT_GE( column, 0, "Wrong column index, the matrix contains padding elements." );
         if( column < row ) {
            if constexpr( Binary )
               Algorithms::AtomicOperations< Device >::add(
                  outVectorView[ column ], static_cast< OutVectorReal >( matrixMultiplicator * inVectorView[ row ] ) );
            else
               Algorithms::AtomicOperations< Device >::add(
                  outVectorView[ column ],
                  static_cast< OutVectorReal >( matrixMultiplicator * valuesView[ globalIdx ] * inVectorView[ row ] ) );
         }
         if constexpr( Binary )
            return inVectorView[ column ];
         return valuesView[ globalIdx ] * inVectorView[ column ];
      };
      auto keep = [ = ] __cuda_callable__( Index row, const ComputeReal& value ) mutable
      {
         OutVectorReal aux = matrixMultiplicator * value;
         Algorithms::AtomicOperations< Device >::add( outVectorView[ row ], aux );
      };
      Algorithms::Segments::reduceSegments(
         segments, begin, end, fetch, Plus(), keep, static_cast< ComputeReal >( 0.0 ), launchConfig );
   }
   else {
      auto fetch = [ inVectorView, valuesView, columnIndexesView ] __cuda_callable__( Index globalIdx ) mutable -> ComputeReal
      {
         TNL_ASSERT_GE( globalIdx, 0, "Global index must be non-negative." );
         TNL_ASSERT_LT( globalIdx, columnIndexesView.getSize(), "Global index must be smaller than the number of elements." );
         const Index column = columnIndexesView[ globalIdx ];
         TNL_ASSERT_TRUE( column >= 0 || column == paddingIndex< Index >, "Wrong column index." );
         TNL_ASSERT_LT( column, inVectorView.getSize(), "Wrong column index." );
         if constexpr( CheckPadding ) {
            if( column == paddingIndex< Index > )
               return 0;
         }
         TNL_ASSERT_TRUE( column >= 0, "Wrong column index, the matrix contains padding elements." );
         if constexpr( Binary )
            return inVectorView[ column ];
         return valuesView[ globalIdx ] * inVectorView[ column ];
      };
      if( outVectorMultiplicator == ComputeReal{ 0 } ) {
         if( matrixMultiplicator == ComputeReal{ 1 } ) {
            auto keep = [ = ] __cuda_callable__( Index row, const ComputeReal& value ) mutable
            {
               TNL_ASSERT_GE( row, 0, "Row index must be non-negative." );
               TNL_ASSERT_LT( row, outVectorView.getSize(), "Row index must be smaller than the number of elements." );
               outVectorView[ row ] = value;
            };
            Algorithms::Segments::reduceSegments(
               segments, begin, end, fetch, Plus(), keep, static_cast< ComputeReal >( 0.0 ), launchConfig );
         }
         else {
            auto keep = [ = ] __cuda_callable__( Index row, const ComputeReal& value ) mutable
            {
               TNL_ASSERT_GE( row, 0, "Row index must be non-negative." );
               TNL_ASSERT_LT( row, outVectorView.getSize(), "Row index must be smaller than the number of elements." );
               outVectorView[ row ] = matrixMultiplicator * value;
            };
            Algorithms::Segments::reduceSegments(
               segments, begin, end, fetch, Plus(), keep, static_cast< ComputeReal >( 0.0 ), launchConfig );
         }
      }
      else {
         if( matrixMultiplicator == ComputeReal{ 1 } ) {
            auto keep = [ = ] __cuda_callable__( Index row, const ComputeReal& value ) mutable
            {
               TNL_ASSERT_GE( row, 0, "Row index must be non-negative." );
               TNL_ASSERT_LT( row, outVectorView.getSize(), "Row index must be smaller than the number of elements." );
               outVectorView[ row ] = outVectorMultiplicator * outVectorView[ row ] + value;
            };
            Algorithms::Segments::reduceSegments(
               segments, begin, end, fetch, Plus(), keep, static_cast< ComputeReal >( 0.0 ), launchConfig );
         }
         else {
            auto keep = [ = ] __cuda_callable__( Index row, const ComputeReal& value ) mutable
            {
               TNL_ASSERT_GE( row, 0, "Row index must be non-negative." );
               TNL_ASSERT_LT( row, outVectorView.getSize(), "Row index must be smaller than the number of elements." );
               outVectorView[ row ] = outVectorMultiplicator * outVectorView[ row ] + matrixMultiplicator * value;
            };
            Algorithms::Segments::reduceSegments(
               segments, begin, end, fetch, Plus(), keep, static_cast< ComputeReal >( 0.0 ), launchConfig );
         }
      }
   }
}

}  // namespace TNL::Matrices::detail
