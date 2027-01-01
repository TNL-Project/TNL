// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include <TNL/Algorithms/Segments/detail/ChunkedEllpack.h>
#include <TNL/Algorithms/Segments/detail/FetchLambdaAdapter.h>
#include <TNL/Backend/LaunchHelpers.h>
#include <TNL/Backend/SharedMemory.h>

namespace TNL::Algorithms::Segments::detail {

/**
 * \brief Kernel reducing a contiguous range of ChunkedEllpack segments.
 *
 * The ChunkedEllpack format
 * (see \ref TNL::Algorithms::Segments::ChunkedEllpack) splits the segments
 * into slices of `chunksInSlice` chunks
 * and every segment of a slice occupies one or more chunks of the same size.
 * One block processes `blockDim.x / chunksInSlice` consecutive slices
 * (one slice when `blockDim.x == chunksInSlice`)
 * and every thread of the block one chunk:
 * it reduces the elements of its chunk
 * (contiguous for the row-major organization,
 * strided by `chunksInSlice` for the column-major organization)
 * and stores the partial result in shared memory.
 * Then one thread per segment of the slice reduces the partial
 * results of the chunks of its segment.
 * When a slice fits in a warp, its threads are synchronized
 * only within the warp on CUDA.
 * The heavy slices (see `SegmentsView::getMaxLightChunkSize()`) are skipped,
 * they are reduced by \ref reduceSegments_ChunkedEllpack_HeavySlices.
 * The shared memory size must be `blockDim.x * sizeof( ReturnType )`.
 */
template< typename SegmentsView, typename Index, typename Fetch, typename Reduction, typename ResultStorer, typename Value >
__global__
void
reduceSegments_ChunkedEllpack(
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

   const Index firstSlice = segments.getSegmentToSliceMappingView()[ begin ];
   const Index lastSlice = segments.getSegmentToSliceMappingView()[ end - 1 ];

   // One block reduces blockDim.x / chunksInSlice consecutive slices, each by chunksInSlice consecutive threads,
   // one thread per chunk. The threads of a slice synchronize only among themselves.
   const Index chunksInSlice = segments.getChunksInSlice();
   const Index slicesPerBlock = blockDim.x / chunksInSlice;
   const Index localSlice = threadIdx.x / chunksInSlice;
   const Index lane = threadIdx.x % chunksInSlice;  // the index of the chunk within the slice
   const Index blockFirstSlice = firstSlice + Backend::getGlobalBlockIdx_x( blockOffset ) * slicesPerBlock;
   if( blockFirstSlice > lastSlice )
      return;
   const Index sliceIdx = blockFirstSlice + localSlice;

   ReturnType* chunksResults = Backend::getSharedMemory< ReturnType >() + localSlice * chunksInSlice;

   // All threads must reach the barrier below, the threads of the slices after the last one and of the heavy
   // slices (reduced by reduceSegments_ChunkedEllpack_HeavySlices) are only inactive.
   bool active = sliceIdx <= lastSlice;
   Segments::detail::ChunkedEllpackSliceInfo< Index > sliceInfo{};
   if( active ) {
      sliceInfo = segments.getSlicesView()[ sliceIdx ];
      active = sliceInfo.chunkSize <= SegmentsView::getMaxLightChunkSize();
   }
   const Index sliceOffset = sliceInfo.pointer;
   const Index chunkSize = sliceInfo.chunkSize;

   // The partial result of the chunk is accumulated in a register, the shared
   // memory is written only once.
   ReturnType chunkResult = identity;
   if( active ) {
      if constexpr( callableArgumentCount< Fetch >() == 3 ) {
         const Index chunkIdx = sliceIdx * chunksInSlice + lane;
         const Index segmentIdx = segments.getChunksToSegmentsMappingView()[ chunkIdx ];
         Index firstChunkOfSegment = 0;
         if( segmentIdx != sliceInfo.firstSegment )
            firstChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx - 1 ];
         Index localIdx = ( lane - firstChunkOfSegment ) * chunkSize;

         if constexpr( SegmentsView::getOrganization() == Segments::RowMajorOrder ) {
            const Index begin = sliceOffset + lane * chunkSize;
            const Index end = begin + chunkSize;
            for( Index j = begin; j < end; j++ )
               chunkResult = reduction( chunkResult, fetch( segmentIdx, localIdx++, j ) );
         }
         else {
            const Index begin = sliceOffset + lane;
            const Index end = begin + chunksInSlice * chunkSize;
            for( Index j = begin; j < end; j += chunksInSlice )
               chunkResult = reduction( chunkResult, fetch( segmentIdx, localIdx++, j ) );
         }
      }
      else {
         if constexpr( SegmentsView::getOrganization() == Segments::RowMajorOrder ) {
            const Index begin = sliceOffset + lane * chunkSize;
            const Index end = begin + chunkSize;
            for( Index j = begin; j < end; j++ )
               chunkResult = reduction( chunkResult, fetch( j ) );
         }
         else {
            const Index begin = sliceOffset + lane;
            const Index end = begin + chunksInSlice * chunkSize;
            for( Index j = begin; j < end; j += chunksInSlice )
               chunkResult = reduction( chunkResult, fetch( j ) );
         }
      }
   }
   chunksResults[ lane ] = chunkResult;

   #if defined( __CUDACC__ )
   if( chunksInSlice <= warpSize )
      __syncwarp();
   else
      __syncthreads();
   #else
   __syncthreads();
   #endif

   if( active && lane < sliceInfo.size ) {
      const Index segment = sliceInfo.firstSegment + lane;
      Index chunkIndex = 0;
      if( lane != 0 )
         chunkIndex = segments.getSegmentToChunkMappingView()[ segment - 1 ];
      const Index lastChunk = segments.getSegmentToChunkMappingView()[ segment ];
      ReturnType result = identity;
      while( chunkIndex < lastChunk )
         result = reduction( result, chunksResults[ chunkIndex++ ] );
      if( segment >= begin && segment < end )
         storer( segment, result );
   }
#endif
}

/**
 * \brief Kernel computing partial results of the chunks of the heavy ChunkedEllpack slices.
 *
 * The slices with chunks larger than `SegmentsView::getMaxLightChunkSize()`,
 * typically the slices with very long segments, would make one block
 * of \ref reduceSegments_ChunkedEllpack much slower than the others.
 * Therefore, every heavy slice is reduced by several blocks
 * (see `SegmentsView::getHeavySliceBlockOffsetsView()`).
 * Each of them reduces a contiguous part of every chunk of the slice,
 * one thread per chunk, and stores the partial results of the chunks
 * in `partialResults`, `chunksInSlice` values per block.
 * They are combined by \ref reduceSegments_ChunkedEllpack_HeavySlicesFinal.
 */
template< typename SegmentsView, typename Index, typename Fetch, typename Reduction, typename ReturnType >
__global__
void
reduceSegments_ChunkedEllpack_HeavySlices(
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
   if( sliceIdx < segments.getSegmentToSliceMappingView()[ begin ]
       || sliceIdx > segments.getSegmentToSliceMappingView()[ end - 1 ] )
      return;

   const Index part = heavyBlockIdx - blockOffsets[ low ];
   const Index partsCount = blockOffsets[ low + 1 ] - blockOffsets[ low ];
   const Index sliceOffset = segments.getSlicesView()[ sliceIdx ].pointer;
   const Index chunkSize = segments.getSlicesView()[ sliceIdx ].chunkSize;
   const Index chunksInSlice = segments.getChunksInSlice();
   // the part of the chunk reduced by this block
   const Index firstElement = static_cast< std::int64_t >( part ) * chunkSize / partsCount;
   const Index lastElement = static_cast< std::int64_t >( part + 1 ) * chunkSize / partsCount;

   ReturnType result = identity;
   if constexpr( callableArgumentCount< Fetch >() == 3 ) {
      const Index segmentIdx = segments.getChunksToSegmentsMappingView()[ sliceIdx * chunksInSlice + threadIdx.x ];
      Index firstChunkOfSegment = 0;
      if( segmentIdx != segments.getSlicesView()[ sliceIdx ].firstSegment )
         firstChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx - 1 ];
      Index localIdx = ( threadIdx.x - firstChunkOfSegment ) * chunkSize + firstElement;
      if constexpr( SegmentsView::getOrganization() == Segments::RowMajorOrder ) {
         const Index begin = sliceOffset + threadIdx.x * chunkSize;  // threadIdx.x = chunkIdx within the slice
         for( Index j = begin + firstElement; j < begin + lastElement; j++ )
            result = reduction( result, fetch( segmentIdx, localIdx++, j ) );
      }
      else {
         const Index begin = sliceOffset + threadIdx.x;  // threadIdx.x = chunkIdx within the slice
         for( Index j = begin + firstElement * chunksInSlice; j < begin + lastElement * chunksInSlice; j += chunksInSlice )
            result = reduction( result, fetch( segmentIdx, localIdx++, j ) );
      }
   }
   else {
      if constexpr( SegmentsView::getOrganization() == Segments::RowMajorOrder ) {
         const Index begin = sliceOffset + threadIdx.x * chunkSize;  // threadIdx.x = chunkIdx within the slice
         for( Index j = begin + firstElement; j < begin + lastElement; j++ )
            result = reduction( result, fetch( j ) );
      }
      else {
         const Index begin = sliceOffset + threadIdx.x;  // threadIdx.x = chunkIdx within the slice
         for( Index j = begin + firstElement * chunksInSlice; j < begin + lastElement * chunksInSlice; j += chunksInSlice )
            result = reduction( result, fetch( j ) );
      }
   }
   partialResults[ static_cast< std::size_t >( heavyBlockIdx ) * chunksInSlice + threadIdx.x ] = result;
#endif
}

/**
 * \brief Kernel finishing the reduction of the heavy ChunkedEllpack slices.
 *
 * One block processes one heavy slice and every thread of the block one chunk:
 * it combines the partial results of the chunk computed by
 * \ref reduceSegments_ChunkedEllpack_HeavySlices
 * and stores the result in shared memory.
 * Then one thread per segment of the slice reduces the results
 * of the chunks of its segment, as in \ref reduceSegments_ChunkedEllpack.
 * The shared memory size must be `blockDim.x * sizeof( ReturnType )`.
 */
template< typename SegmentsView, typename Index, typename Reduction, typename ResultStorer, typename ReturnType >
__global__
void
reduceSegments_ChunkedEllpack_HeavySlicesFinal(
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
   const Index heavySliceIdx = Backend::getGlobalBlockIdx_x( blockOffset );
   if( heavySliceIdx >= segments.getHeavySlicesView().getSize() )
      return;
   const Index sliceIdx = segments.getHeavySlicesView()[ heavySliceIdx ];
   if( sliceIdx < segments.getSegmentToSliceMappingView()[ begin ]
       || sliceIdx > segments.getSegmentToSliceMappingView()[ end - 1 ] )
      return;

   ReturnType* chunksResults = Backend::getSharedMemory< ReturnType >();
   const Index chunksInSlice = segments.getChunksInSlice();
   const Index firstBlock = segments.getHeavySliceBlockOffsetsView()[ heavySliceIdx ];
   const Index lastBlock = segments.getHeavySliceBlockOffsetsView()[ heavySliceIdx + 1 ];
   ReturnType chunkResult = identity;
   for( Index block = firstBlock; block < lastBlock; block++ )
      chunkResult =
         reduction( chunkResult, partialResults[ static_cast< std::size_t >( block ) * chunksInSlice + threadIdx.x ] );
   chunksResults[ threadIdx.x ] = chunkResult;
   __syncthreads();

   const Index sliceSize = segments.getSlicesView()[ sliceIdx ].size;
   const Index firstSegment = segments.getSlicesView()[ sliceIdx ].firstSegment;
   if( threadIdx.x < sliceSize ) {
      const Index segment = firstSegment + threadIdx.x;
      Index chunkIndex = 0;
      if( threadIdx.x != 0 )
         chunkIndex = segments.getSegmentToChunkMappingView()[ segment - 1 ];
      const Index lastChunk = segments.getSegmentToChunkMappingView()[ segment ];
      ReturnType result = identity;
      while( chunkIndex < lastChunk )
         result = reduction( result, chunksResults[ chunkIndex++ ] );
      if( segment >= begin && segment < end )
         storer( segment, result );
   }
#endif
}

/**
 * \brief Kernel reducing the ChunkedEllpack segments given explicitly
 * by `segmentIndexes`.
 *
 * Unlike \ref reduceSegments_ChunkedEllpack,
 * one thread is assigned to every entry of `segmentIndexes`
 * and it sequentially reduces all chunks of its segment,
 * since the given segments are not grouped into slices.
 */
template<
   typename SegmentsView,
   typename ArrayView,
   typename Index,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
__global__
void
reduceSegments_ChunkedEllpack_WithIndexes(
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
   if( segmentIdx_idx >= segmentIndexes.getSize() )
      return;
   TNL_ASSERT_LT( segmentIdx_idx, segmentIndexes.getSize(), "" );
   const Index segmentIdx = segmentIndexes[ segmentIdx_idx ];
   const Index sliceIdx = segments.getSegmentToSliceMappingView()[ segmentIdx ];

   Index firstChunkOfSegment( 0 );
   if( segmentIdx != segments.getSlicesView()[ sliceIdx ].firstSegment ) {
      firstChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx - 1 ];
   }

   const Index lastChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx ];
   const Index segmentChunksCount = lastChunkOfSegment - firstChunkOfSegment;
   const Index sliceOffset = segments.getSlicesView()[ sliceIdx ].pointer;
   const Index chunkSize = segments.getSlicesView()[ sliceIdx ].chunkSize;

   const Index segmentSize = segmentChunksCount * chunkSize;
   ReturnType result = identity;
   if( SegmentsView::getOrganization() == RowMajorOrder ) {
      Index begin = sliceOffset + firstChunkOfSegment * chunkSize;
      Index end = begin + segmentSize;
      Index localIdx = 0;
      for( Index j = begin; j < end; j++ )
         result = reduction( result, FetchLambdaAdapter< Index, Fetch >::call( fetch, segmentIdx, localIdx++, j ) );
   }
   else {
      Index localIdx = 0;
      for( Index chunkIdx = 0; chunkIdx < segmentChunksCount; chunkIdx++ ) {
         Index begin = sliceOffset + firstChunkOfSegment + chunkIdx;
         Index end = begin + segments.getChunksInSlice() * chunkSize;
         for( Index j = begin; j < end; j += segments.getChunksInSlice() ) {
            result = reduction( result, FetchLambdaAdapter< Index, Fetch >::call( fetch, segmentIdx, localIdx++, j ) );
         }
      }
   }
   storer( segmentIdx_idx, segmentIdx, result );
#endif
}

/**
 * \brief Kernel reducing a contiguous range of ChunkedEllpack segments
 * with argument.
 *
 * It works the same way as \ref reduceSegments_ChunkedEllpack,
 * but every thread also stores the local index of the partial result of its chunk
 * in shared memory, right after the partial results,
 * so the shared memory size must account for both arrays.
 */
template< typename SegmentsView, typename Index, typename Fetch, typename Reduction, typename ResultStorer, typename Value >
__global__
void
reduceSegments_ChunkedEllpack_WithArgument(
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

   const Index firstSlice = segments.getSegmentToSliceMappingView()[ begin ];
   const Index lastSlice = segments.getSegmentToSliceMappingView()[ end - 1 ];

   const Index sliceIdx = firstSlice + Backend::getGlobalBlockIdx_x( blockOffset );
   if( sliceIdx > lastSlice )
      return;

   ReturnType* chunksResults = Backend::getSharedMemory< ReturnType >();
   // Align the arguments array to alignof(Index) since sizeof(ReturnType) may
   // not be a multiple of Index alignment (e.g. sizeof(float)=4 but alignof(long)=8).
   // Round up to the next aligned boundary: (value + align-1) rounds up, & ~(align-1)
   // clears the low bits to produce a multiple of align.
   const std::size_t argumentsOffset = ( blockDim.x * sizeof( ReturnType ) + alignof( Index ) - 1 ) & ~( alignof( Index ) - 1 );
   Index* chunksArguments = reinterpret_cast< Index* >( reinterpret_cast< unsigned char* >( chunksResults ) + argumentsOffset );
   __shared__ Segments::detail::ChunkedEllpackSliceInfo< Index > sliceInfo;

   if( threadIdx.x == 0 )
      sliceInfo = segments.getSlicesView()[ sliceIdx ];
   chunksResults[ threadIdx.x ] = identity;
   chunksArguments[ threadIdx.x ] = 0;
   __syncthreads();

   const Index sliceOffset = sliceInfo.pointer;
   const Index chunkSize = sliceInfo.chunkSize;

   const Index chunkIdx = sliceIdx * segments.getChunksInSlice() + threadIdx.x;
   const Index segmentIdx = segments.getChunksToSegmentsMappingView()[ chunkIdx ];
   Index firstChunkOfSegment = 0;
   if( segmentIdx != sliceInfo.firstSegment )
      firstChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx - 1 ];
   Index localIdx = ( threadIdx.x - firstChunkOfSegment ) * chunkSize;

   if constexpr( SegmentsView::getOrganization() == Segments::RowMajorOrder ) {
      Index begin = sliceOffset + threadIdx.x * chunkSize;  // threadIdx.x = chunkIdx within the slice
      Index end = begin + chunkSize;
      for( Index j = begin; j < end; j++, localIdx++ )
         reduction(
            chunksResults[ threadIdx.x ],
            detail::FetchLambdaAdapter< Index, Fetch >::call( fetch, segmentIdx, localIdx, j ),
            chunksArguments[ threadIdx.x ],
            localIdx );
   }
   else {
      const Index begin = sliceOffset + threadIdx.x;  // threadIdx.x = chunkIdx within the slice
      const Index end = begin + segments.getChunksInSlice() * chunkSize;
      for( Index j = begin; j < end; j += segments.getChunksInSlice(), localIdx++ )
         reduction(
            chunksResults[ threadIdx.x ],
            detail::FetchLambdaAdapter< Index, Fetch >::call( fetch, segmentIdx, localIdx, j ),
            chunksArguments[ threadIdx.x ],
            localIdx );
   }

   __syncthreads();

   if( threadIdx.x < sliceInfo.size ) {
      const Index segment = sliceInfo.firstSegment + threadIdx.x;
      Index chunkIndex = 0;
      if( threadIdx.x != 0 )
         chunkIndex = segments.getSegmentToChunkMappingView()[ segment - 1 ];
      const Index lastChunk = segments.getSegmentToChunkMappingView()[ segment ];
      ReturnType result = identity;
      Index argument = 0;
      while( chunkIndex < lastChunk ) {
         reduction( result, chunksResults[ chunkIndex ], argument, chunksArguments[ chunkIndex ] );
         chunkIndex++;
      }
      if( segment >= begin && segment < end ) {
         bool emptySegment = ( chunkSize == 0 );
         storer( segment, argument, result, emptySegment );
      }
   }
#endif
}

/**
 * \brief Kernel reducing the ChunkedEllpack segments given explicitly
 * by `segmentIndexes` with argument.
 *
 * One thread is assigned to every entry of `segmentIndexes`
 * and it sequentially reduces all chunks of its segment together
 * with the local index of the partial result,
 * like \ref reduceSegments_ChunkedEllpack_WithIndexes.
 */
template<
   typename SegmentsView,
   typename ArrayView,
   typename Index,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
__global__
void
reduceSegments_ChunkedEllpack_WithIndexesAndArgument(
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
   if( segmentIdx_idx >= segmentIndexes.getSize() )
      return;
   TNL_ASSERT_LT( segmentIdx_idx, segmentIndexes.getSize(), "" );
   const Index segmentIdx = segmentIndexes[ segmentIdx_idx ];
   const Index sliceIdx = segments.getSegmentToSliceMappingView()[ segmentIdx ];

   Index firstChunkOfSegment( 0 );
   if( segmentIdx != segments.getSlicesView()[ sliceIdx ].firstSegment ) {
      firstChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx - 1 ];
   }

   const Index lastChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx ];
   const Index segmentChunksCount = lastChunkOfSegment - firstChunkOfSegment;
   const Index sliceOffset = segments.getSlicesView()[ sliceIdx ].pointer;
   const Index chunkSize = segments.getSlicesView()[ sliceIdx ].chunkSize;

   const Index segmentSize = segmentChunksCount * chunkSize;
   ReturnType result = identity;
   Index argument = 0;
   if( SegmentsView::getOrganization() == RowMajorOrder ) {
      Index begin = sliceOffset + firstChunkOfSegment * chunkSize;
      Index end = begin + segmentSize;
      Index localIdx = 0;
      for( Index j = begin; j < end; j++ ) {
         reduction( result, FetchLambdaAdapter< Index, Fetch >::call( fetch, segmentIdx, localIdx, j ), argument, localIdx );
         localIdx++;
      }
   }
   else {
      Index localIdx = 0;
      for( Index chunkIdx = 0; chunkIdx < segmentChunksCount; chunkIdx++ ) {
         Index begin = sliceOffset + firstChunkOfSegment + chunkIdx;
         Index end = begin + segments.getChunksInSlice() * chunkSize;
         for( Index j = begin; j < end; j += segments.getChunksInSlice() ) {
            reduction( result, FetchLambdaAdapter< Index, Fetch >::call( fetch, segmentIdx, localIdx, j ), argument, localIdx );
            localIdx++;
         }
      }
   }
   bool emptySegment = ( chunkSize == 0 );
   storer( segmentIdx_idx, segmentIdx, argument, result, emptySegment );
#endif
}

}  // namespace TNL::Algorithms::Segments::detail
