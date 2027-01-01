// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Algorithms/Segments/ElementsOrganization.h>
#include <TNL/Algorithms/Segments/detail/FetchLambdaAdapter.h>
#include <TNL/Algorithms/detail/CudaReductionKernel.h>
#include <TNL/Backend/Functions.h>
#include <TNL/Backend/LaunchHelpers.h>

namespace TNL::Algorithms::Segments::detail {

/**
 * \brief Implementation of \ref reduceSegments_SlicedEllpack_Uniform
 * for the row-major organization.
 *
 * `ThreadsPerSegment` consecutive threads are assigned to every segment.
 * The elements of a segment are contiguous in memory,
 * so the threads process them with stride `ThreadsPerSegment`
 * and their partial results are combined by a warp-shuffle reduction.
 * The grid starts at the first segment of the slice containing `begin`,
 * so the threads of the segments before `begin` are inactive.
 */
template<
   int BlockSize,
   int ThreadsPerSegment,
   typename Segments,
   typename IndexBegin,
   typename IndexEnd,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
__device__
void
reduceSegments_SlicedEllpack_Uniform_RowMajor_impl(
   std::size_t blockOffset,
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   Fetch& fetch,
   Reduction& reduce,
   ResultStorer& store,
   const Value& identity )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   using Index = typename Segments::IndexType;
   using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
   constexpr Index SliceSize = Segments::getSliceSize();

   const Index segmentIdx =
      ( begin / SliceSize ) * SliceSize + Backend::getGlobalThreadIdx_x( blockOffset ) / ThreadsPerSegment;
   // the heavy slices are reduced by reduceSegments_SlicedEllpack_HeavySlices
   const bool active = segmentIdx >= begin && segmentIdx < end
                    && ( segments.getHeavyBlocksCount() == 0
                         || segments.getSliceSegmentSizesView()[ segmentIdx / SliceSize ]
                               <= segments.getLightSegmentSizeLimit() );

   ReturnType result = identity;
   if( active ) {
      const Index laneIdx = threadIdx.x & ( ThreadsPerSegment - 1 );  // & is cheaper than %

      const Index sliceIdx = segmentIdx / SliceSize;
      const Index segmentInSliceIdx = segmentIdx % SliceSize;
      TNL_ASSERT_LT( sliceIdx, segments.getSliceSegmentSizesView().getSize(), "" );

      const Index segmentSize = segments.getSliceSegmentSizesView()[ sliceIdx ];

      const Index beginIdx = segments.getSliceOffsetsView()[ sliceIdx ] + segmentInSliceIdx * segmentSize;
      const Index endIdx = beginIdx + segmentSize;
      TNL_ASSERT_EQ( beginIdx, segments.getGlobalIndex( segmentIdx, 0 ), "" );
      TNL_ASSERT_LE( endIdx, segments.getStorageSize(), "" );

      if constexpr( callableArgumentCount< Fetch >() == 3 ) {
         Index localIdx = laneIdx;
         for( Index globalIdx = beginIdx + laneIdx; globalIdx < endIdx; globalIdx += ThreadsPerSegment ) {
            TNL_ASSERT_EQ( globalIdx, segments.getGlobalIndex( segmentIdx, localIdx ), "" );
            TNL_ASSERT_LT( globalIdx, endIdx, "" );
            TNL_ASSERT_LT( globalIdx, segments.getStorageSize(), "" );
            result = reduce( result, fetch( segmentIdx, localIdx, globalIdx ) );
            localIdx += ThreadsPerSegment;
         }
      }
      else {
         for( Index i = beginIdx + laneIdx; i < endIdx; i += ThreadsPerSegment ) {
            result = reduce( result, fetch( i ) );
         }
      }
   }

   // Parallel reduction - all threads must participate in shuffle on HIP
   using BlockReduce = Algorithms::detail::CudaBlockReduceShfl< BlockSize, Reduction, ReturnType >;
   result = BlockReduce::template warpReduce< ThreadsPerSegment >( reduce, result );

   // Write the result
   if( active && ( threadIdx.x & ( ThreadsPerSegment - 1 ) ) == 0 ) {
      store( segmentIdx, result );
   }
#endif
}

/**
 * \brief Implementation of \ref reduceSegments_SlicedEllpack_Uniform
 * for the column-major organization.
 *
 * `SliceSize * ThreadsPerSegment` threads are assigned to every slice
 * such that neighbouring threads process neighbouring segments,
 * which gives coalesced accesses to the elements with the same local index.
 * The partial results of a segment are combined by a strided warp-shuffle reduction
 * if all threads of a slice are in one warp,
 * otherwise they are first transposed through shared memory.
 * It assumes that `SliceSize * ThreadsPerSegment` is at least the warp size,
 * otherwise one warp would be split among several slices.
 * See the comments in the code for a detailed description of the mapping.
 */
template<
   int BlockSize,
   int ThreadsPerSegment,
   typename Segments,
   typename IndexBegin,
   typename IndexEnd,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
__device__
void
reduceSegments_SlicedEllpack_Uniform_ColumnMajor_impl(
   std::size_t blockOffset,
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   Fetch& fetch,
   Reduction& reduce,
   ResultStorer& store,
   const Value& identity )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   using Index = typename Segments::IndexType;
   using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
   constexpr Index SliceSize = Segments::getSliceSize();

   static_assert(
      ThreadsPerSegment * Segments::getSliceSize() <= BlockSize,
      "There are not enough threads in the block for the given configuration (ThreadsPerSegment and SliceSize)." );
   static_assert(
      ThreadsPerSegment * Segments::getSliceSize() >= Backend::getMinWarpSize(),
      "The SliceSize is too small for given configuration (ThreadsPerSegment and warp size)." );
   /////
   // To describe this kernel we assume that the SlizeSize = 4. Then the mapping of segment elements is as follows:
   //          +----+----+----+----+
   //          |  0 |  4 |  8 | 12 |
   // Slice 0: |  1 |  5 |  9 | 13 |
   //          |  2 |  6 | 10 | 14 |
   //          |  3 |  7 | 11 | 15 |
   //          +----+----+----+----+----+
   //          | 16 | 20 | 24 | 28 | 32 |
   // Slice 1: | 17 | 21 | 25 | 29 | 33 |
   //          | 18 | 22 | 26 | 30 | 34 |
   //          | 19 | 23 | 27 | 31 | 35 |
   //          +----+----+----+----+----+
   //
   // For this kernel we assume that SliceSize * ThreadsPerSegment >= WarpSize. Otherwise, we
   // would have to split one warp between multiple segments, which would break the coalesced memory
   // access pattern.
   //
   // For the description of this kernel, we assume that ThreadsPerSegment = 2 and so we need
   // to assume that warp size is 8. The mapping of threads to segment elements is as follows:
   //
   //          +------+-----+-----+-----+
   //          |   T0 |  T4 |  T0 |  T4 |
   // Slice 0: |   T1 |  T5 |  T1 |  T5 |
   //          |   T2 |  T6 |  T2 |  T6 |
   //          |   T3 |  T7 |  T3 |  T7 |
   //          +------+-----+-----+-----+-----+
   //          |   T8 | T12 |  T8 | T12 |  T8 |
   // Slice 1: |   T9 | T13 |  T9 | T13 |  T9 |
   //          |  T10 | T14 | T10 | T14 | T10 |
   //          |  T11 | T15 | T11 | T15 | T11 |
   //          +------+-----+-----+-----+-----+
   //
   // In this case each slice is processed by one warp (Slice 0 by threads T0-T7 and Slice 1 by threads T8-T15).
   // If we had ThreadsPerSegment = 4, then each slice would be processed by two warps which is also allowed in this
   // kernel. Since we need to perform reduction over all threads processing one segment (i.e. reduction within rows),
   // in the later case we would need to perform reduction over more warps and that requires usage of shared memory.
   /////

   const Index firstSliceIdx = begin / SliceSize;
   const Index sliceIdx = firstSliceIdx + Backend::getGlobalThreadIdx_x( blockOffset ) / ( SliceSize * ThreadsPerSegment );
   const Index inSliceThreadIdx = threadIdx.x % ( SliceSize * ThreadsPerSegment );
   const Index inSliceSegmentIdx = inSliceThreadIdx % SliceSize;
   const Index segmentIdx = sliceIdx * SliceSize + inSliceSegmentIdx;
   // the heavy slices are reduced by reduceSegments_SlicedEllpack_HeavySlices
   const bool active = segmentIdx >= begin && segmentIdx < end
                    && ( segments.getHeavyBlocksCount() == 0
                         || segments.getSliceSegmentSizesView()[ sliceIdx ] <= segments.getLightSegmentSizeLimit() );
   ReturnType result = identity;
   if( active ) {
      TNL_ASSERT_LT( sliceIdx, segments.getSliceSegmentSizesView().getSize(), "" );
      TNL_ASSERT_LT( inSliceSegmentIdx, SliceSize, "" );
      TNL_ASSERT_LT( segmentIdx, segments.getSegmentCount(), "" );

      Index localIdx = inSliceThreadIdx / SliceSize;
      const Index beginIdx = segments.getSliceOffsetsView()[ sliceIdx ] + inSliceSegmentIdx + localIdx * SliceSize;
      const Index endIdx = segments.getSliceOffsetsView()[ sliceIdx + 1 ];
      TNL_ASSERT_LE( endIdx, segments.getStorageSize(), "" );  // equality is for the case when both values equal 0

      if constexpr( callableArgumentCount< Fetch >() == 3 ) {
         for( Index globalIdx = beginIdx; globalIdx < endIdx; globalIdx += ThreadsPerSegment * SliceSize ) {
            TNL_ASSERT_EQ( globalIdx, segments.getGlobalIndex( segmentIdx, localIdx ), "" );
            TNL_ASSERT_LT( globalIdx, endIdx, "" );
            TNL_ASSERT_LT( globalIdx, segments.getStorageSize(), "" );

            result = reduce( result, fetch( segmentIdx, localIdx, globalIdx ) );
            localIdx += ThreadsPerSegment;
         }
      }
      else {
         for( Index i = beginIdx; i < endIdx; i += ThreadsPerSegment * SliceSize ) {
            result = reduce( result, fetch( i ) );
         }
      }
   }

   // Parallel reduction
   if constexpr( SliceSize * ThreadsPerSegment <= Backend::getWarpSize() ) {
      /////
      // In this case, all threads participating in the reduction within one slice are in the same warp.
      // In case when ThreadsPerSegment = 2 and SliceSize = 4 warp size is 8, the mapping of threads
      // to segment elements is as follows:
      //
      //          +---------+--------+--------+--------+
      //          |   T0/W0 |  T4/W0 |  T0/W0 |  T4/W0 |
      // Slice 0: |   T1/W0 |  T5/W0 |  T1/W0 |  T5/W0 |
      //          |   T2/W0 |  T6/W0 |  T2/W0 |  T6/W0 |
      //          |   T3/W0 |  T7/W0 |  T3/W0 |  T7/W0 |
      //          +---------+--------+--------+--------+--------+
      //          |   T8/W1 | T12/W1 |  T8/W1 | T12/W1 |  T8/W1 |
      // Slice 1: |   T9/W1 | T13/W1 |  T9/W1 | T13/W1 |  T9/W1 |
      //          |  T10/W1 | T14/W1 | T10/W1 | T14/W1 | T10/W1 |
      //          |  T11/W1 | T15/W1 | T11/W1 | T15/W1 | T11/W1 |
      //          +---------+--------+--------+--------+--------+
      //
      // We can use strided warp shuffle (SliceSize stride) to perform reduction within each row (i.e. within each
      // segment).
      using BlockReduce = Algorithms::detail::CudaBlockReduceShfl< BlockSize, Reduction, ReturnType >;
      result = BlockReduce::template warpReduce< ThreadsPerSegment, SliceSize >( reduce, result );
      // Write the result
      if( inSliceThreadIdx < SliceSize && active ) {
         store( segmentIdx, result );
      }
   }
   else {  // more than one warp is involved in the reduction - use shared memory
      /////
      // In this case we first store intermediate results from each thread into shared memory
      // and then we reshufle the data in shared memory so that each row contains all
      // intermediate results for one segment. Finally, we perform reduction within each row using
      // intrawarp reduction. We demonstrate this for the case when ThreadsPerSegment = 2 and
      // SliceSize = 4 (as described above) but the warp size is just 4 (to keep the example simple).
      // In this case the mapping of threads to segment elements is as follows:
      //
      //          +---------+--------+--------+--------+
      //          |   T0/W0 |  T4/W1 |  T0/W0 |  T4/W1 |
      // Slice 0: |   T1/W0 |  T5/W1 |  T1/W0 |  T5/W1 |
      //          |   T2/W0 |  T6/W1 |  T2/W0 |  T6/W1 |
      //          |   T3/W0 |  T7/W1 |  T3/W0 |  T7/W1 |
      //          +---------+--------+--------+--------+--------+
      //          |   T8/W2 | T12/W3 |  T8/W2 | T12/W3 |  T8/W2 |
      // Slice 1: |   T9/W2 | T13/W3 |  T9/W2 | T13/W3 |  T9/W2 |
      //          |  T10/W2 | T14/W3 | T10/W2 | T14/W3 | T10/W2 |
      //          |  T11/W2 | T15/W3 | T11/W2 | T15/W3 | T11/W2 |
      //          +---------+--------+--------+--------+--------+
      //
      // Threads within the same warp have already performed reduction when fetching segment elements.
      // Now we need to perform the rest of the reduction, i.e. the following threads:
      //
      //          +---------+--------+
      //          |   T0/W0 |  T4/W1 |
      // Slice 0: |   T1/W0 |  T5/W1 |
      //          |   T2/W0 |  T6/W1 |
      //          |   T3/W0 |  T7/W1 |
      //          +---------+--------+
      //          |   T8/W2 | T12/W3 |
      // Slice 1: |   T9/W2 | T13/W3 |
      //          |  T10/W2 | T14/W3 |
      //          |  T11/W2 | T15/W3 |
      //          +---------+--------+
      //
      // This is, in fact, a 2D array having BlockSize/ThreadsPerSegment rows (we ignore the parameters `begin` and `end`
      // for simplicity) and ThreadsPerSegment columns. First, each thread writes its intermediate result into shared
      // memory at position [row][column], where where `row` and `column` are given as follows:
      /////
      const Index column = inSliceThreadIdx / SliceSize;
      const Index row = ( threadIdx.x / ( SliceSize * ThreadsPerSegment ) ) * SliceSize  // the first row of this slice
                      + inSliceThreadIdx % SliceSize;                                    // the in-slice index within the row
      TNL_ASSERT_LT( row, BlockSize / ThreadsPerSegment, "" );

      // Complex has a non-trivial default constructor, which HIP rejects for __shared__ variables
      __shared__ Backend::Uninitialized< ReturnType > sharedResults[ BlockSize ];

      if( column < ThreadsPerSegment ) {
         TNL_ASSERT_LT( row * ThreadsPerSegment + column, BlockSize, "" );
         sharedResults[ row * ThreadsPerSegment + column ] = result;
      }
      __syncthreads();

      /////
      // Now we read the values from the array in such a way that the elements which need to be reduced
      // are located in the same warp, i.e. the mapping of threads to segment elements is as follows:
      //
      //          +---------+--------+
      //          |   T0/W0 |  T1/W0 |
      // Slice 0: |   T2/W0 |  T3/W0 |
      //          |   T4/W1 |  T5/W1 |
      //          |   T6/W1 |  T7/W1 |
      //          +---------+--------+
      //          |   T8/W2 |  T9/W2 |
      // Slice 1: |  T10/W2 | T11/W2 |
      //          |  T12/W3 | T13/W3 |
      //          |  T14/W3 | T15/W3 |
      //          +---------+--------+
      /////
      result = sharedResults[ threadIdx.x ].get();
      auto warp = cg::tiled_partition< Backend::getWarpSize() >( cg::this_thread_block() );
      decltype( warp )::sync();
      using BlockReduce = Algorithms::detail::CudaBlockReduceShfl< BlockSize, Reduction, ReturnType >;
      result = BlockReduce::template warpReduce< ThreadsPerSegment >( reduce, result );

      /////
      // Finally, we write the result. The mapping of threads having the result of the reduction is as follows:
      //
      //          +---------+
      //          |   T0/W0 |
      // Slice 0: |   T2/W0 |
      //          |   T4/W1 |
      //          |   T6/W1 |
      //          +---------+
      //          |   T8/W2 |
      // Slice 1: |  T10/W2 |
      //          |  T12/W3 |
      //          |  T14/W3 |
      //          +---------+
      /////
      const Index firstSliceInBlock =
         ( Backend::getGlobalBlockIdx_x( blockOffset ) * BlockSize ) / ( SliceSize * ThreadsPerSegment );
      const Index currentSegmentIdx =
         ( begin / SliceSize ) * SliceSize + firstSliceInBlock * SliceSize + threadIdx.x / ThreadsPerSegment;

      if( ( threadIdx.x & ( ThreadsPerSegment - 1 ) ) == 0 && currentSegmentIdx >= begin && currentSegmentIdx < end
          && ( segments.getHeavyBlocksCount() == 0
                || segments.getSliceSegmentSizesView()[ currentSegmentIdx / SliceSize ] <= segments.getLightSegmentSizeLimit() ) )
         store( currentSegmentIdx, result );
   }
#endif
}

/**
 * \brief Kernel for the Uniform thread mapping,
 * reducing a contiguous range of SlicedEllpack segments.
 *
 * `ThreadsPerSegment` threads are assigned
 * to every segment of the range [`begin`, `end`).
 * All segments of a slice have the same size,
 * so only the slice offsets and the slice segment sizes are read.
 * The work is dispatched by the organization of the segments
 * to \ref reduceSegments_SlicedEllpack_Uniform_RowMajor_impl
 * or \ref reduceSegments_SlicedEllpack_Uniform_ColumnMajor_impl.
 * `ThreadsPerSegment` must not exceed the warp size.
 *
 * See \ref reduceSegments_CSR_Uniform for the paper
 * that inspired the uniform number of threads per segment.
 */
template<
   int BlockSize,
   int ThreadsPerSegment,
   typename Segments,
   typename IndexBegin,
   typename IndexEnd,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
__global__
void
reduceSegments_SlicedEllpack_Uniform(
   std::size_t blockOffset,
   const Segments segments,
   IndexBegin begin,
   IndexEnd end,
   Fetch fetch,
   Reduction reduce,
   ResultStorer store,
   const Value identity )
{
   static_assert(
      ThreadsPerSegment <= Backend::getMaxWarpSize(),
      "ThreadsPerSegment must be less than or equal to the maximum warp size." );
   if constexpr( Segments::getOrganization() == RowMajorOrder )
      reduceSegments_SlicedEllpack_Uniform_RowMajor_impl< BlockSize, ThreadsPerSegment >(
         blockOffset, segments, begin, end, fetch, reduce, store, identity );
   else
      reduceSegments_SlicedEllpack_Uniform_ColumnMajor_impl< BlockSize, ThreadsPerSegment >(
         blockOffset, segments, begin, end, fetch, reduce, store, identity );
}
}  // namespace TNL::Algorithms::Segments::detail
