// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include <TNL/Algorithms/Segments/ElementsOrganization.h>
#include <TNL/Algorithms/Segments/detail/FetchLambdaAdapter.h>
#include <TNL/Algorithms/detail/CudaReductionKernel.h>
#include <TNL/Backend/Functions.h>
#include <TNL/Backend/LaunchHelpers.h>
#include <TNL/Backend/SharedMemory.h>

namespace TNL::Algorithms::Segments::detail {

/**
 * \brief Kernel computing partial results of the segments of the heavy SlicedEllpack slices.
 *
 * The slices with segments longer than `segments.getLightSegmentSizeLimit()`
 * would make the threads of the light kernels reducing them much slower than the others.
 * Therefore, every heavy slice is reduced by several blocks
 * (see `Segments::getHeavySliceBlockOffsetsView()`), each of them reducing
 * a contiguous range of the local indexes of all segments of the slice.
 *
 * For the column-major organization, the elements of the range are contiguous
 * in memory and the threads of the block read them with coalesced accesses;
 * since `BlockSize` is a multiple of the slice size, the thread `threadIdx.x`
 * reduces only the elements of the segment `threadIdx.x % SliceSize` and the
 * partial results of the threads are combined in shared memory.
 * For the row-major organization, every warp reduces the range of several segments,
 * one after another.
 *
 * The partial results are stored in `partialResults`, `SliceSize` values per block,
 * and they are combined by \ref reduceSegments_SlicedEllpack_HeavySlicesFinal.
 */
template< int BlockSize, typename Segments, typename Index, typename Fetch, typename Reduction, typename ReturnType >
__global__
void
reduceSegments_SlicedEllpack_HeavySlices(
   std::size_t blockOffset,
   const Segments segments,
   Index begin,
   Index end,
   Fetch fetch,
   Reduction reduction,
   ReturnType* partialResults,
   const ReturnType identity )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   constexpr Index SliceSize = Segments::getSliceSize();
   static_assert( BlockSize % SliceSize == 0 || SliceSize % BlockSize == 0 );

   const Index heavyBlockIdx = Backend::getGlobalBlockIdx_x( blockOffset );
   if( heavyBlockIdx >= segments.getHeavyBlocksCount() )
      return;

   // Find the heavy slice of this block: the last one whose first block is not after this block.
   const auto blockOffsets = segments.getHeavySliceBlockOffsetsView();
   Index low = 0;
   Index high = blockOffsets.getSize() - 2;
   while( low < high ) {
      const Index middle = ( low + high + 1 ) / 2;
      if( blockOffsets[ middle ] <= heavyBlockIdx )
         low = middle;
      else
         high = middle - 1;
   }
   const Index sliceIdx = segments.getHeavySlicesView()[ low ];
   if( ( sliceIdx + 1 ) * SliceSize <= begin || sliceIdx * SliceSize >= end )
      return;
   const Index part = heavyBlockIdx - blockOffsets[ low ];
   const Index partsCount = blockOffsets[ low + 1 ] - blockOffsets[ low ];

   const Index segmentSize = segments.getSliceSegmentSizesView()[ sliceIdx ];
   const Index sliceOffset = segments.getSliceOffsetsView()[ sliceIdx ];
   // the range of the local indexes reduced by this block
   const Index firstLocalIdx = static_cast< std::int64_t >( part ) * segmentSize / partsCount;
   const Index lastLocalIdx = static_cast< std::int64_t >( part + 1 ) * segmentSize / partsCount;

   if constexpr( Segments::getOrganization() == ColumnMajorOrder && BlockSize % SliceSize == 0 ) {
      ReturnType* temp = Backend::getSharedMemory< ReturnType >();
      const Index segmentInSlice = threadIdx.x % SliceSize;
      const Index segmentIdx = sliceIdx * SliceSize + segmentInSlice;
      ReturnType result = identity;
      Index localIdx = firstLocalIdx + threadIdx.x / SliceSize;
      for( Index globalIdx = sliceOffset + firstLocalIdx * SliceSize + threadIdx.x;
           globalIdx < sliceOffset + lastLocalIdx * SliceSize;
           globalIdx += BlockSize )
      {
         if constexpr( callableArgumentCount< Fetch >() == 3 )
            result = reduction( result, fetch( segmentIdx, localIdx, globalIdx ) );
         else
            result = reduction( result, fetch( globalIdx ) );
         localIdx += BlockSize / SliceSize;
      }
      temp[ threadIdx.x ] = result;
      __syncthreads();
      for( int step = BlockSize / 2; step >= SliceSize; step >>= 1 ) {
         if( threadIdx.x < step )
            temp[ threadIdx.x ] = reduction( temp[ threadIdx.x ], temp[ threadIdx.x + step ] );
         __syncthreads();
      }
      if( threadIdx.x < SliceSize )
         partialResults[ static_cast< std::size_t >( heavyBlockIdx ) * SliceSize + threadIdx.x ] = temp[ threadIdx.x ];
   }
   else {
      // one warp per segment, the warps of the block take the segments of the slice cyclically
      constexpr int warpSize = Backend::getWarpSize();
      constexpr int warpsCount = BlockSize / warpSize;
      const int warpIdx = threadIdx.x / warpSize;
      const int laneIdx = threadIdx.x % warpSize;
      using BlockReduce = Algorithms::detail::CudaBlockReduceShfl< BlockSize, Reduction, ReturnType >;
      for( Index segmentInSlice = warpIdx; segmentInSlice < SliceSize; segmentInSlice += warpsCount ) {
         const Index segmentIdx = sliceIdx * SliceSize + segmentInSlice;
         ReturnType result = identity;
         for( Index localIdx = firstLocalIdx + laneIdx; localIdx < lastLocalIdx; localIdx += warpSize ) {
            Index globalIdx;
            if constexpr( Segments::getOrganization() == RowMajorOrder )
               globalIdx = sliceOffset + segmentInSlice * segmentSize + localIdx;
            else
               globalIdx = sliceOffset + localIdx * SliceSize + segmentInSlice;
            if constexpr( callableArgumentCount< Fetch >() == 3 )
               result = reduction( result, fetch( segmentIdx, localIdx, globalIdx ) );
            else
               result = reduction( result, fetch( globalIdx ) );
         }
         result = BlockReduce::template warpReduce< warpSize >( reduction, result );
         if( laneIdx == 0 )
            partialResults[ static_cast< std::size_t >( heavyBlockIdx ) * SliceSize + segmentInSlice ] = result;
      }
   }
#endif
}

/**
 * \brief Kernel finishing the reduction of the heavy SlicedEllpack slices.
 *
 * One block combines the partial results of the segments of one heavy slice
 * computed by \ref reduceSegments_SlicedEllpack_HeavySlices and stores the results,
 * so the storer is called exactly once for every segment.
 * The block consists of `Groups` groups of `SliceSize` threads, one thread
 * per segment in every group. The groups reduce the partial results of the blocks
 * of the slice cyclically, because a slice with very long segments may have
 * thousands of them, and then the results of the groups are combined in shared
 * memory of size `Groups * SliceSize * sizeof( ReturnType )`.
 */
template< int Groups, typename Segments, typename Index, typename Reduction, typename ResultStorer, typename ReturnType >
__global__
void
reduceSegments_SlicedEllpack_HeavySlicesFinal(
   std::size_t blockOffset,
   const Segments segments,
   Index begin,
   Index end,
   Reduction reduction,
   ResultStorer storer,
   const ReturnType* partialResults,
   const ReturnType identity )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   constexpr Index SliceSize = Segments::getSliceSize();
   const Index heavySliceIdx = Backend::getGlobalBlockIdx_x( blockOffset );
   if( heavySliceIdx >= segments.getHeavySlicesView().getSize() )
      return;
   const Index segmentInSlice = threadIdx.x % SliceSize;
   const Index group = threadIdx.x / SliceSize;
   const Index firstBlock = segments.getHeavySliceBlockOffsetsView()[ heavySliceIdx ];
   const Index lastBlock = segments.getHeavySliceBlockOffsetsView()[ heavySliceIdx + 1 ];
   ReturnType result = identity;
   for( Index block = firstBlock + group; block < lastBlock; block += Groups )
      result = reduction( result, partialResults[ static_cast< std::size_t >( block ) * SliceSize + segmentInSlice ] );

   if constexpr( Groups > 1 ) {
      ReturnType* groupResults = Backend::getSharedMemory< ReturnType >();
      groupResults[ threadIdx.x ] = result;
      __syncthreads();
      if( group != 0 )
         return;
      for( Index g = 1; g < Groups; g++ )
         result = reduction( result, groupResults[ g * SliceSize + segmentInSlice ] );
   }

   const Index segmentIdx = segments.getHeavySlicesView()[ heavySliceIdx ] * SliceSize + segmentInSlice;
   if( segmentIdx >= begin && segmentIdx < end )
      storer( segmentIdx, result );
#endif
}

}  // namespace TNL::Algorithms::Segments::detail
