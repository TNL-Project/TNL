// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include <TNL/Algorithms/Segments/detail/BiEllpack.h>
#include <TNL/Algorithms/Segments/detail/FetchLambdaAdapter.h>
#include <TNL/Backend/Functions.h>
#include <TNL/Backend/LaunchHelpers.h>
#include <TNL/Backend/SharedMemory.h>
#include <TNL/TypeTraits.h>

namespace TNL::Algorithms::Segments::detail {

/**
 * \brief Kernel computing partial results of the rows of the heavy BiEllpack strips.
 *
 * The strips with more elements than `segments.getLightStripSizeLimit()`,
 * typically the strips with very long segments, would make one warp
 * of \ref reduceSegments_BiEllpack much slower than the others.
 * Therefore, every heavy strip is reduced by several blocks
 * (see `SegmentsView::getHeavyStripBlockOffsetsView()`).
 * Each of them reduces a contiguous range of the columns of every group of the strip.
 * It works only for the column-major organization, where the elements
 * of a column of a group are stored contiguously: the elements of a group of
 * height `groupHeight` are distributed cyclically among the threads of the block,
 * so the thread `threadIdx.x` reduces only the elements of the row
 * `threadIdx.x % groupHeight`, and the partial results of the threads are then
 * combined in shared memory.
 * The partial results of the `warpSize` rows of the strip are stored in
 * `partialResults`, `warpSize` values per block, and they are combined by
 * \ref reduceSegments_BiEllpack_HeavyStripsFinal.
 * The shared memory size must be `BlockDim * sizeof( ReturnType )`.
 */
template< int BlockDim, typename SegmentsView, typename Index, typename Fetch, typename Reduction, typename ReturnType >
__global__
void
reduceSegments_BiEllpack_HeavyStrips(
   SegmentsView segments,
   std::size_t blockOffset,
   Index begin,
   Index end,
   Fetch fetch,
   Reduction reduction,
   ReturnType* partialResults,
   ReturnType identity )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   static_assert( SegmentsView::getOrganization() == Segments::ColumnMajorOrder );
   constexpr int warpSize = SegmentsView::getWarpSize();
   constexpr int groupsInStrip = SegmentsView::getLogWarpSize() + 1;
   static_assert( BlockDim % warpSize == 0 );

   const Index heavyBlockIdx = Backend::getGlobalBlockIdx_x( blockOffset );
   if( heavyBlockIdx >= segments.getHeavyBlocksCount() )
      return;

   // Find the heavy strip of this block: the last one whose first block is not after this block.
   const auto blockOffsets = segments.getHeavyStripBlockOffsetsView();
   Index low = 0;
   Index high = blockOffsets.getSize() - 2;
   while( low < high ) {
      const Index middle = ( low + high + 1 ) / 2;
      if( blockOffsets[ middle ] <= heavyBlockIdx )
         low = middle;
      else
         high = middle - 1;
   }
   const Index strip = segments.getHeavyStripsView()[ low ];
   if( ( strip + 1 ) * warpSize <= begin || strip * warpSize >= end )
      return;
   const Index part = heavyBlockIdx - blockOffsets[ low ];
   const Index partsCount = blockOffsets[ low + 1 ] - blockOffsets[ low ];

   const auto groupPointers = segments.getGroupPointersView();

   // On CUDA, where a strip has the size of a hardware warp, the lane `l` of every warp reduces only
   // the elements of the row `l % groupHeight`, so the partial results are combined by warp shuffles
   // and accumulated in registers, and the warps are combined in shared memory only once at the end.
   constexpr bool useShuffle =
   #if defined( __CUDACC__ ) && ! defined( __HIP__ )
      warpSize == 32 && is_nested_trivially_copyable_v< ReturnType >;
   #else
      false;
   #endif
   if constexpr( useShuffle ) {
      constexpr int warpsCount = BlockDim / 32;
      __shared__ Backend::Uninitialized< ReturnType > warpResults[ warpsCount * 32 ];
      const int lane = threadIdx.x % 32;
      ReturnType rowResult = identity;
      for( int group = 0; group < groupsInStrip; group++ ) {
         const Index groupBegin = groupPointers[ strip * groupsInStrip + group ];
         const Index groupEnd = groupPointers[ strip * groupsInStrip + group + 1 ];
         if( groupEnd > groupBegin ) {
            const int height = 32 >> group;
            // the range of the columns of the group reduced by this block
            const Index groupWidth = ( groupEnd - groupBegin ) / height;
            const Index firstColumn = static_cast< std::int64_t >( part ) * groupWidth / partsCount;
            const Index lastColumn = static_cast< std::int64_t >( part + 1 ) * groupWidth / partsCount;
            ReturnType result = identity;
            for( Index globalIdx = groupBegin + firstColumn * height + threadIdx.x;
                 globalIdx < groupBegin + lastColumn * height;
                 globalIdx += BlockDim )
               result = reduction( result, fetch( globalIdx ) );
            for( int offset = 16; offset >= height; offset >>= 1 )
               result = reduction( result, Backend::warp_shuffle_down( result, offset ) );
            if( lane < height )
               rowResult = reduction( rowResult, result );
         }
      }
      warpResults[ threadIdx.x ] = rowResult;
      __syncthreads();
      if( threadIdx.x < 32 ) {
         for( int w = 1; w < warpsCount; w++ )
            rowResult = reduction( rowResult, warpResults[ w * 32 + threadIdx.x ].get() );
         partialResults[ static_cast< std::size_t >( heavyBlockIdx ) * warpSize + threadIdx.x ] = rowResult;
      }
   }
   else {
      __shared__ Backend::Uninitialized< ReturnType > rowResults[ warpSize ];
      ReturnType* temp = Backend::getSharedMemory< ReturnType >();
      if( threadIdx.x < warpSize )
         rowResults[ threadIdx.x ] = identity;

      Index groupHeight = warpSize;
      for( int group = 0; group < groupsInStrip; group++ ) {
         const Index groupBegin = groupPointers[ strip * groupsInStrip + group ];
         const Index groupEnd = groupPointers[ strip * groupsInStrip + group + 1 ];
         if( groupEnd > groupBegin ) {
            // the range of the columns of the group reduced by this block
            const Index groupWidth = ( groupEnd - groupBegin ) / groupHeight;
            const Index firstColumn = static_cast< std::int64_t >( part ) * groupWidth / partsCount;
            const Index lastColumn = static_cast< std::int64_t >( part + 1 ) * groupWidth / partsCount;
            ReturnType result = identity;
            for( Index globalIdx = groupBegin + firstColumn * groupHeight + threadIdx.x;
                 globalIdx < groupBegin + lastColumn * groupHeight;
                 globalIdx += BlockDim )
               result = reduction( result, fetch( globalIdx ) );
            temp[ threadIdx.x ] = result;
            __syncthreads();
            for( int step = BlockDim / 2; step >= groupHeight; step >>= 1 ) {
               if( threadIdx.x < step )
                  temp[ threadIdx.x ] = reduction( temp[ threadIdx.x ], temp[ threadIdx.x + step ] );
               __syncthreads();
            }
            if( threadIdx.x < groupHeight )
               rowResults[ threadIdx.x ] = reduction( rowResults[ threadIdx.x ].get(), temp[ threadIdx.x ] );
            __syncthreads();
         }
         groupHeight /= 2;
      }
      if( threadIdx.x < warpSize )
         partialResults[ static_cast< std::size_t >( heavyBlockIdx ) * warpSize + threadIdx.x ] =
            rowResults[ threadIdx.x ].get();
   }
#endif
}

/**
 * \brief Kernel finishing the reduction of the heavy BiEllpack strips.
 *
 * One block of `Groups` groups of `warpSize` threads processes one heavy strip.
 * Every thread of a group combines the partial results of one row of the strip
 * computed by \ref reduceSegments_BiEllpack_HeavyStrips,
 * the groups take the blocks of the strip cyclically, because a strip
 * with a very long segment may have hundreds of them.
 * Then the results of the groups are combined and the results of the rows are
 * stored for the segments of the strip according to the segments permutation.
 */
template< int Groups, typename SegmentsView, typename Index, typename Reduction, typename ResultStorer, typename ReturnType >
__global__
void
reduceSegments_BiEllpack_HeavyStripsFinal(
   SegmentsView segments,
   std::size_t blockOffset,
   Index begin,
   Index end,
   Reduction reduction,
   ResultStorer storer,
   const ReturnType* partialResults,
   ReturnType identity )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   constexpr int warpSize = SegmentsView::getWarpSize();
   const Index heavyStripIdx = Backend::getGlobalBlockIdx_x( blockOffset );
   if( heavyStripIdx >= segments.getHeavyStripsView().getSize() )
      return;
   const Index strip = segments.getHeavyStripsView()[ heavyStripIdx ];

   __shared__ Backend::Uninitialized< ReturnType > rowResults[ Groups * warpSize ];
   const Index row = threadIdx.x % warpSize;
   const Index group = threadIdx.x / warpSize;
   const Index firstBlock = segments.getHeavyStripBlockOffsetsView()[ heavyStripIdx ];
   const Index lastBlock = segments.getHeavyStripBlockOffsetsView()[ heavyStripIdx + 1 ];
   ReturnType result = identity;
   for( Index block = firstBlock + group; block < lastBlock; block += Groups )
      result = reduction( result, partialResults[ static_cast< std::size_t >( block ) * warpSize + row ] );
   rowResults[ threadIdx.x ] = result;
   __syncthreads();

   // The first group reads the results of the other groups and overwrites only its own ones.
   if( group == 0 ) {
      for( Index g = 1; g < Groups; g++ )
         result = reduction( result, rowResults[ g * warpSize + row ].get() );
      rowResults[ row ] = result;
   }
   __syncthreads();

   const Index segmentIdx = strip * warpSize + row;
   if( group == 0 && segmentIdx >= begin && segmentIdx < end )
      storer( segmentIdx, rowResults[ segments.getSegmentsPermutationView()[ segmentIdx ] - strip * warpSize ].get() );
#endif
}

/**
 * \brief Implementation of \ref reduceSegments_BiEllpack
 * for `fetch` taking the segment index, the local index and the global index.
 *
 * One thread is assigned to every segment of the range [`begin`, `end`)
 * and it sequentially reduces the elements of its segment
 * in all groups of its strip it occupies.
 */
template<
   int BlockDim,
   typename SegmentsView,
   typename Index,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
__device__
void
reduceSegments_BiEllpack_WithAllParameters_impl(
   SegmentsView segments,
   std::size_t blockOffset,
   Index begin,
   Index end,
   Fetch fetch,
   Reduction reduction,
   ResultStorer storer,
   Value identity )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
   const Index segmentIdx = Backend::getGlobalBlockIdx_x( blockOffset ) * blockDim.x + threadIdx.x + begin;
   const bool active = ( segmentIdx < end );

   ReturnType result = identity;
   if( active ) {
      const Index strip = segmentIdx / SegmentsView::getWarpSize();
      const Index firstGroupInStrip = strip * ( SegmentsView::getLogWarpSize() + 1 );
      const Index segmentStripPerm = segments.getSegmentsPermutationView()[ segmentIdx ] - strip * SegmentsView::getWarpSize();
      const Index groupsCount = Segments::detail::
         BiEllpack< Index, typename SegmentsView::DeviceType, SegmentsView::getOrganization(), SegmentsView::getWarpSize() >::
            getActiveGroupsCountDirect( segments.getSegmentsPermutationView(), segmentIdx );
      Index groupHeight = SegmentsView::getWarpSize();
      Index localIdx = 0;
      for( Index groupIdx = firstGroupInStrip; groupIdx < firstGroupInStrip + groupsCount; groupIdx++ ) {
         Index groupOffset = segments.getGroupPointersView()[ groupIdx ];
         const Index groupSize = segments.getGroupPointersView()[ groupIdx + 1 ] - groupOffset;
         if( groupSize ) {
            const Index groupWidth = groupSize / groupHeight;
            for( Index i = 0; i < groupWidth; i++ ) {
               if constexpr( SegmentsView::getOrganization() == Segments::RowMajorOrder )
                  result = reduction( result, fetch( segmentIdx, localIdx, groupOffset + segmentStripPerm * groupWidth + i ) );
               else
                  result = reduction( result, fetch( segmentIdx, localIdx, groupOffset + segmentStripPerm + i * groupHeight ) );
               localIdx++;
            }
         }
         groupHeight /= 2;
      }
   }
   if( active )
      storer( segmentIdx, result );
#endif
}

/**
 * \brief Implementation of \ref reduceSegments_BiEllpack
 * for `fetch` taking only the global index.
 *
 * Every warp processes one strip;
 * the group pointers of the strips of the block are first loaded into shared memory.
 * In every group, each of the `groupHeight` threads reduces one row of the group.
 * For the row-major organization, a row is a contiguous part of one segment,
 * so the partial result can be accumulated directly.
 * For the column-major organization,
 * the warp reads the group with coalesced accesses
 * and the partial results of the rows of the group
 * are combined by a reduction in shared memory.
 * The results are finally reordered by the segments permutation.
 */
template<
   int BlockDim,
   typename SegmentsView,
   typename Index,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
__device__
void
reduceSegments_BiEllpack_impl(
   SegmentsView segments,
   std::size_t blockOffset,
   Index begin,
   Index end,
   Fetch fetch,
   Reduction reduction,
   ResultStorer storer,
   Value identity )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
   // Every block processes BlockDim / warpSize whole strips aligned like in the reduction of all
   // segments, which the shared group pointers and the permutation of the results rely on,
   // so the threads start at `begin` rounded down to a multiple of BlockDim.
   const Index firstSegment = begin - begin % BlockDim;
   Index segmentIdx = Backend::getGlobalBlockIdx_x( blockOffset ) * blockDim.x + threadIdx.x + firstSegment;

   const Index strip = segmentIdx >> SegmentsView::getLogWarpSize();
   const Index warpStart = strip << SegmentsView::getLogWarpSize();
   const Index inWarpIdx = segmentIdx & ( SegmentsView::getWarpSize() - 1 );

   const bool active = ( warpStart < end );

   const int warpsCount = BlockDim / SegmentsView::getWarpSize();
   constexpr int groupsInStrip = SegmentsView::getLogWarpSize() + 1;
   // Each warp processes one strip, so the number of strips per block equals
   // the number of warps. The groupPointers array is divided into chunks of
   // stripsPerBlock strips; this thread's chunk starts at firstGroupInBlock.
   const int stripsPerBlock = warpsCount;
   Index firstGroupInBlock = stripsPerBlock * ( strip / stripsPerBlock ) * groupsInStrip;
   Index groupHeight = SegmentsView::getWarpSize();

   // Allocate shared memory
   // Complex has a non-trivial default constructor, which HIP rejects for __shared__ variables
   __shared__ Backend::Uninitialized< ReturnType > results[ BlockDim ];
   results[ threadIdx.x ] = identity;
   __shared__ Index sharedGroupPointers[ groupsInStrip * warpsCount + 1 ];

   // Fetch group pointers to shared memory
   if( threadIdx.x <= warpsCount * groupsInStrip
       && firstGroupInBlock + threadIdx.x < segments.getGroupPointersView().getSize() )
   {
      sharedGroupPointers[ threadIdx.x ] = segments.getGroupPointersView()[ firstGroupInBlock + threadIdx.x ];
   }
   // Offset of this warp's strip within the shared group pointers array.
   // strip % stripsPerBlock gives the strip's position within its block,
   // but integer arithmetic (strip - strip/stripsPerBlock*stripsPerBlock)
   // avoids a potentially expensive modulo on GPU.
   const Index sharedGroupOffset = ( strip - strip / stripsPerBlock * stripsPerBlock ) * groupsInStrip;
   __syncthreads();

   // The heavy strips are reduced by reduceSegments_BiEllpack_HeavyStrips (column-major organization only).
   bool heavy = false;
   if constexpr( SegmentsView::getOrganization() == Segments::ColumnMajorOrder )
      heavy = sharedGroupPointers[ sharedGroupOffset + groupsInStrip ] - sharedGroupPointers[ sharedGroupOffset ]
            > segments.getLightStripSizeLimit();

   // Perform the reduction
   if constexpr( SegmentsView::getOrganization() == Segments::RowMajorOrder ) {
      if( active ) {
         for( Index group = 0; group < SegmentsView::getLogWarpSize() + 1; group++ ) {
            Index groupBegin = sharedGroupPointers[ sharedGroupOffset + group ];
            Index groupEnd = sharedGroupPointers[ sharedGroupOffset + group + 1 ];
            TNL_ASSERT_LE( groupBegin, segments.getStorageSize(), "" );
            TNL_ASSERT_LE( groupEnd, segments.getStorageSize(), "" );
            if( groupEnd - groupBegin > 0 ) {
               if( inWarpIdx < groupHeight ) {
                  const Index groupWidth = ( groupEnd - groupBegin ) / groupHeight;
                  Index globalIdx = groupBegin + inWarpIdx * groupWidth;
                  ReturnType result = results[ threadIdx.x ].get();
                  for( Index i = 0; i < groupWidth; i++ ) {
                     TNL_ASSERT_LT( globalIdx, segments.getStorageSize(), "" );
                     result = reduction( result, fetch( globalIdx++ ) );
                  }
                  results[ threadIdx.x ] = result;
               }
            }
            groupHeight >>= 1;
         }
      }
   }
   else {
      // With the column-major organization, the element `k` of a group of height `h` belongs to the row `k % h`,
      // so the lane `l` of the warp reads only the elements of the row `l % h`, because `h` divides the warp size.
      // On CUDA, where a strip is processed by a whole hardware warp, the partial results of the lanes are combined
      // by warp shuffles and the result of every row is accumulated in a register of its lane.
      constexpr bool useShuffle =
   #if defined( __CUDACC__ ) && ! defined( __HIP__ )
         SegmentsView::getWarpSize() == 32 && is_nested_trivially_copyable_v< ReturnType >;
   #else
         false;
   #endif
      if constexpr( useShuffle ) {
         if( active && ! heavy ) {
            ReturnType rowResult = identity;
            for( int group = 0; group < groupsInStrip; group++ ) {
               const Index groupBegin = sharedGroupPointers[ sharedGroupOffset + group ];
               const Index groupEnd = sharedGroupPointers[ sharedGroupOffset + group + 1 ];
               if( groupEnd - groupBegin > 0 ) {
                  ReturnType result = identity;
                  for( Index globalIdx = groupBegin + inWarpIdx; globalIdx < groupEnd; globalIdx += 32 )
                     result = reduction( result, fetch( globalIdx ) );
                  const int height = 32 >> group;
                  for( int offset = 16; offset >= height; offset >>= 1 )
                     result = reduction( result, Backend::warp_shuffle_down( result, offset ) );
                  if( inWarpIdx < height )
                     rowResult = reduction( rowResult, result );
               }
            }
            results[ threadIdx.x ] = rowResult;
         }
      }
      else if( active && ! heavy ) {
         ReturnType* temp = Backend::getSharedMemory< ReturnType >();
         auto warp = cg::tiled_partition< SegmentsView::getWarpSize() >( cg::this_thread_block() );
         for( Index group = 0; group < SegmentsView::getLogWarpSize() + 1; group++ ) {
            Index groupBegin = sharedGroupPointers[ sharedGroupOffset + group ];
            Index groupEnd = sharedGroupPointers[ sharedGroupOffset + group + 1 ];
            if( groupEnd - groupBegin > 0 ) {
               ReturnType result = identity;
               Index globalIdx = groupBegin + inWarpIdx;
               while( globalIdx < groupEnd ) {
                  result = reduction( result, fetch( globalIdx ) );
                  globalIdx += SegmentsView::getWarpSize();
               }
               temp[ threadIdx.x ] = result;

               warp.sync();
   #pragma unroll
               for( int step = 0; step < SegmentsView::getLogWarpSize(); step++ ) {
                  const int threshold = SegmentsView::getWarpSize() >> ( step + 1 );
                  if( group > step && inWarpIdx < threshold )
                     temp[ threadIdx.x ] = reduction( temp[ threadIdx.x ], temp[ threadIdx.x + threshold ] );
                  warp.sync();
               }

               if( inWarpIdx < groupHeight )
                  results[ threadIdx.x ] = reduction( results[ threadIdx.x ].get(), temp[ threadIdx.x ] );
            }
            groupHeight >>= 1;
         }
      }
   }
   __syncthreads();

   // Store the results - only active threads with valid segment index
   const bool storeActive = active && ! heavy && warpStart + inWarpIdx >= begin && warpStart + inWarpIdx < end;
   if( storeActive ) {
      storer(
         warpStart + inWarpIdx,
         results[ segments.getSegmentsPermutationView()[ warpStart + inWarpIdx ] & ( blockDim.x - 1 ) ].get() );
   }
#endif
}

/**
 * \brief Kernel reducing a contiguous range of BiEllpack segments.
 *
 * The segments are grouped into strips of `warpSize` segments sorted
 * by their sizes (see \ref TNL::Algorithms::Segments::BiEllpack),
 * and each strip is divided into `log2( warpSize ) + 1` groups
 * whose heights halve from `warpSize` to 1.
 * A segment consists of its elements in the first groups of its strip,
 * the number of which depends on its position within the sorted strip.
 *
 * It calls \ref reduceSegments_BiEllpack_impl,
 * which processes each strip by a warp, if `fetch` takes only the global index,
 * and \ref reduceSegments_BiEllpack_WithAllParameters_impl,
 * which uses one thread per segment, otherwise.
 *
 * On CUDA, the kernel is limited to the number of registers which allows
 * 2048 threads per multiprocessor, because the reduction is memory bound
 * and its performance drops noticeably with a lower occupancy.
 */
template<
   typename SegmentsView,
   typename Index,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value,
   int BlockDim >
__global__
#if defined( __CUDACC__ ) && ! defined( __HIP__ )
__launch_bounds__( BlockDim, 2048 / BlockDim )
#endif
   void reduceSegments_BiEllpack(
      SegmentsView segments,
      std::size_t blockOffset,
      Index begin,
      Index end,
      Fetch fetch,
      Reduction reduction,
      ResultStorer storer,
      Value identity )
{
   if constexpr( callableArgumentCount< Fetch >() == 3 )
      reduceSegments_BiEllpack_WithAllParameters_impl< BlockDim >(
         segments, blockOffset, begin, end, fetch, reduction, storer, identity );
   else
      reduceSegments_BiEllpack_impl< BlockDim >( segments, blockOffset, begin, end, fetch, reduction, storer, identity );
}

/**
 * \brief Kernel reducing the BiEllpack segments given explicitly
 * by `segmentIndexes`.
 *
 * One thread is assigned to every entry of `segmentIndexes`
 * and it reduces the elements of its segment sequentially,
 * like \ref reduceSegments_BiEllpack_WithAllParameters_impl.
 */
template<
   typename SegmentsView,
   typename ArrayView,
   typename Index,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value,
   int BlockDim >
__global__
void
reduceSegments_BiEllpack_WithIndexes(
   SegmentsView segments,
   ArrayView segmentIndexes,
   std::size_t blockOffset,
   Fetch fetch,
   Reduction reduction,
   ResultStorer storer,
   Value identity )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
   const Index segmentIdx_idx = Backend::getGlobalBlockIdx_x( blockOffset ) * blockDim.x + threadIdx.x;
   const bool active = ( segmentIdx_idx < segmentIndexes.getSize() );

   ReturnType result = identity;
   if( active ) {
      TNL_ASSERT_LT( segmentIdx_idx, segmentIndexes.getSize(), "" );
      const Index segmentIdx = segmentIndexes[ segmentIdx_idx ];
      const Index strip = segmentIdx / SegmentsView::getWarpSize();
      const Index firstGroupInStrip = strip * ( SegmentsView::getLogWarpSize() + 1 );
      const Index segmentStripPerm = segments.getSegmentsPermutationView()[ segmentIdx ] - strip * SegmentsView::getWarpSize();
      const Index groupsCount = Segments::detail::
         BiEllpack< Index, typename SegmentsView::DeviceType, SegmentsView::getOrganization(), SegmentsView::getWarpSize() >::
            getActiveGroupsCountDirect( segments.getSegmentsPermutationView(), segmentIdx );
      Index groupHeight = SegmentsView::getWarpSize();
      Index localIdx = 0;
      for( Index groupIdx = firstGroupInStrip; groupIdx < firstGroupInStrip + groupsCount; groupIdx++ ) {
         Index groupOffset = segments.getGroupPointersView()[ groupIdx ];
         const Index groupSize = segments.getGroupPointersView()[ groupIdx + 1 ] - groupOffset;
         if( groupSize ) {
            const Index groupWidth = groupSize / groupHeight;
            for( Index i = 0; i < groupWidth; i++ ) {
               if constexpr( SegmentsView::getOrganization() == Segments::RowMajorOrder )
                  result = reduction(
                     result,
                     FetchLambdaAdapter< Index, Fetch >::call(
                        fetch, segmentIdx, localIdx, groupOffset + segmentStripPerm * groupWidth + i ) );
               else
                  result = reduction(
                     result,
                     FetchLambdaAdapter< Index, Fetch >::call(
                        fetch, segmentIdx, localIdx, groupOffset + segmentStripPerm + i * groupHeight ) );
               localIdx++;
            }
         }
         groupHeight /= 2;
      }
      storer( segmentIdx_idx, segmentIdx, result );
   }
#endif
}

/**
 * \brief Implementation of \ref reduceSegments_BiEllpack_WithArgument.
 *
 * One thread is assigned to every segment of the range [`begin`, `end`)
 * and it sequentially reduces the elements of its segment together
 * with the local index of the partial result,
 * like \ref reduceSegments_BiEllpack_WithAllParameters_impl.
 */
template<
   int BlockDim,
   typename SegmentsView,
   typename Index,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
__device__
void
reduceSegments_BiEllpack_WithAllParameters_WithArgument_impl(
   SegmentsView segments,
   std::size_t blockOffset,
   Index begin,
   Index end,
   Fetch fetch,
   Reduction reduction,
   ResultStorer storer,
   Value identity )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
   const Index segmentIdx = Backend::getGlobalBlockIdx_x( blockOffset ) * blockDim.x + threadIdx.x + begin;
   const bool active = ( segmentIdx < end );

   Index argument = 0;
   ReturnType result = identity;
   if( active ) {
      const Index strip = segmentIdx / SegmentsView::getWarpSize();
      const Index firstGroupInStrip = strip * ( SegmentsView::getLogWarpSize() + 1 );
      const Index segmentStripPerm = segments.getSegmentsPermutationView()[ segmentIdx ] - strip * SegmentsView::getWarpSize();
      const Index groupsCount = Segments::detail::
         BiEllpack< Index, typename SegmentsView::DeviceType, SegmentsView::getOrganization(), SegmentsView::getWarpSize() >::
            getActiveGroupsCountDirect( segments.getSegmentsPermutationView(), segmentIdx );
      Index groupHeight = SegmentsView::getWarpSize();
      Index localIdx = 0;
      for( Index groupIdx = firstGroupInStrip; groupIdx < firstGroupInStrip + groupsCount; groupIdx++ ) {
         Index groupOffset = segments.getGroupPointersView()[ groupIdx ];
         const Index groupSize = segments.getGroupPointersView()[ groupIdx + 1 ] - groupOffset;
         if( groupSize ) {
            const Index groupWidth = groupSize / groupHeight;
            for( Index i = 0; i < groupWidth; i++ ) {
               if constexpr( SegmentsView::getOrganization() == Segments::RowMajorOrder )
                  reduction(
                     result,
                     detail::FetchLambdaAdapter< Index, Fetch >::call(
                        fetch, segmentIdx, localIdx, groupOffset + segmentStripPerm * groupWidth + i ),
                     argument,
                     localIdx );
               else
                  reduction(
                     result,
                     detail::FetchLambdaAdapter< Index, Fetch >::call(
                        fetch, segmentIdx, localIdx, groupOffset + segmentStripPerm + i * groupHeight ),
                     argument,
                     localIdx );
               localIdx++;
            }
         }
         groupHeight /= 2;
      }
   }
   if( active ) {
      bool emptySegment = false;
      storer( segmentIdx, argument, result, emptySegment );
   }
#endif
}

/**
 * \brief Kernel reducing a contiguous range of BiEllpack segments with argument.
 *
 * It always uses one thread per segment,
 * see \ref reduceSegments_BiEllpack_WithAllParameters_WithArgument_impl.
 */
template<
   typename SegmentsView,
   typename Index,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value,
   int BlockDim >
__global__
void
reduceSegments_BiEllpack_WithArgument(
   SegmentsView segments,
   std::size_t blockOffset,
   Index begin,
   Index end,
   Fetch fetch,
   Reduction reduction,
   ResultStorer storer,
   Value identity )
{
   //Currently we do not have specialized kernel for short fetch with argument
   reduceSegments_BiEllpack_WithAllParameters_WithArgument_impl< BlockDim >(
      segments, blockOffset, begin, end, fetch, reduction, storer, identity );
}

/**
 * \brief Kernel reducing the BiEllpack segments given explicitly
 * by `segmentIndexes` with argument.
 *
 * One thread is assigned to every entry of `segmentIndexes`
 * and it reduces the elements of its segment sequentially together
 * with the local index of the partial result.
 */
template<
   typename SegmentsView,
   typename ArrayView,
   typename Index,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value,
   int BlockDim >
__global__
void
reduceSegments_BiEllpack_WithIndexesAndArgument(
   SegmentsView segments,
   ArrayView segmentIndexes,
   std::size_t blockOffset,
   Fetch fetch,
   Reduction reduction,
   ResultStorer storer,
   Value identity )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
   const Index segmentIdx_idx = Backend::getGlobalBlockIdx_x( blockOffset ) * blockDim.x + threadIdx.x;
   const bool active = ( segmentIdx_idx < segmentIndexes.getSize() );

   ReturnType result = identity;
   Index argument = 0;
   if( active ) {
      TNL_ASSERT_LT( segmentIdx_idx, segmentIndexes.getSize(), "" );
      const Index segmentIdx = segmentIndexes[ segmentIdx_idx ];
      const Index strip = segmentIdx / SegmentsView::getWarpSize();
      const Index firstGroupInStrip = strip * ( SegmentsView::getLogWarpSize() + 1 );
      const Index segmentStripPerm = segments.getSegmentsPermutationView()[ segmentIdx ] - strip * SegmentsView::getWarpSize();
      const Index groupsCount = Segments::detail::
         BiEllpack< Index, typename SegmentsView::DeviceType, SegmentsView::getOrganization(), SegmentsView::getWarpSize() >::
            getActiveGroupsCountDirect( segments.getSegmentsPermutationView(), segmentIdx );
      Index groupHeight = SegmentsView::getWarpSize();
      Index localIdx = 0;
      for( Index groupIdx = firstGroupInStrip; groupIdx < firstGroupInStrip + groupsCount; groupIdx++ ) {
         Index groupOffset = segments.getGroupPointersView()[ groupIdx ];
         const Index groupSize = segments.getGroupPointersView()[ groupIdx + 1 ] - groupOffset;
         if( groupSize ) {
            const Index groupWidth = groupSize / groupHeight;
            for( Index i = 0; i < groupWidth; i++ ) {
               if constexpr( SegmentsView::getOrganization() == Segments::RowMajorOrder )
                  reduction(
                     result,
                     FetchLambdaAdapter< Index, Fetch >::call(
                        fetch, segmentIdx, localIdx, groupOffset + segmentStripPerm * groupWidth + i ),
                     argument,
                     localIdx );
               else
                  reduction(
                     result,
                     FetchLambdaAdapter< Index, Fetch >::call(
                        fetch, segmentIdx, localIdx, groupOffset + segmentStripPerm + i * groupHeight ),
                     argument,
                     localIdx );
               localIdx++;
            }
         }
         groupHeight /= 2;
      }
      bool emptySegment = false;
      storer( segmentIdx_idx, segmentIdx, argument, result, emptySegment );
   }
#endif
}

}  // namespace TNL::Algorithms::Segments::detail
