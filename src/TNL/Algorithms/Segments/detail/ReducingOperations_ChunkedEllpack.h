// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Algorithms/CudaReductionBuffer.h>
#include <TNL/Algorithms/Segments/ChunkedEllpackView.h>
#include <TNL/Algorithms/Segments/ChunkedEllpack.h>
#include "LaunchConfiguration.h"
#include "FetchLambdaAdapter.h"
#include "ReducingKernels_ChunkedEllpack.h"
#include "ReducingOperationsBase.h"

namespace TNL::Algorithms::Segments::detail {

template< typename Device, typename Index, ElementsOrganization Organization >
struct ReducingOperations< ChunkedEllpackView< Device, Index, Organization > >
: public ReducingOperationsBase< ChunkedEllpackView< Device, Index, Organization > >
{
   using SegmentsViewType = ChunkedEllpackView< Device, Index, Organization >;
   using ConstViewType = typename SegmentsViewType::ConstViewType;
   using DeviceType = Device;
   using IndexType = std::remove_const_t< Index >;
   using ConstOffsetsView = typename SegmentsViewType::ConstOffsetsView;

   template<
      typename IndexBegin,
      typename IndexEnd,
      typename Fetch,
      typename Reduction,
      typename ResultStorer,
      typename Value = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType >
   static void
   reduceSegments(
      const ConstViewType& segments,
      IndexBegin begin,
      IndexEnd end,
      Fetch&& fetch,
      Reduction&& reduction,
      ResultStorer&& storer,
      const Value& identity,
      const LaunchConfiguration& launchConfig )
   {
      detail::checkDefaultThreadsToSegmentsMapping< DeviceType >( launchConfig, "ChunkedEllpack" );
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
      if constexpr( std::is_same_v< DeviceType, Devices::Host > || std::is_same_v< DeviceType, Devices::Sequential > ) {
         for( IndexType segmentIdx = begin; segmentIdx < end; segmentIdx++ ) {
            const IndexType sliceIndex = segments.getSegmentToSliceMappingView()[ segmentIdx ];
            TNL_ASSERT_LE( sliceIndex, segments.getSegmentCount(), "" );
            IndexType firstChunkOfSegment = 0;
            if( segmentIdx != segments.getSlicesView()[ sliceIndex ].firstSegment )
               firstChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx - 1 ];

            const IndexType lastChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx ];
            const IndexType segmentChunksCount = lastChunkOfSegment - firstChunkOfSegment;
            const IndexType sliceOffset = segments.getSlicesView()[ sliceIndex ].pointer;
            const IndexType chunkSize = segments.getSlicesView()[ sliceIndex ].chunkSize;

            ReturnType aux = identity;
            IndexType localIdx = 0;
            if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder ) {
               const IndexType segmentSize = segmentChunksCount * chunkSize;
               IndexType begin = sliceOffset + firstChunkOfSegment * chunkSize;
               IndexType end = begin + segmentSize;
               for( IndexType globalIdx = begin; globalIdx < end; globalIdx++ )
                  aux = reduction(
                     aux, detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx++, globalIdx ) );
            }
            else {
               for( IndexType chunkIdx = 0; chunkIdx < segmentChunksCount; chunkIdx++ ) {
                  IndexType begin = sliceOffset + firstChunkOfSegment + chunkIdx;
                  IndexType end = begin + segments.getChunksInSlice() * chunkSize;
                  for( IndexType globalIdx = begin; globalIdx < end; globalIdx += segments.getChunksInSlice() )
                     aux = reduction(
                        aux, detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx++, globalIdx ) );
               }
            }
            storer( segmentIdx, aux );
         }
      }
      if constexpr( std::is_same_v< DeviceType, Devices::GPU > ) {
         Backend::LaunchConfiguration launch_config;
         // const IndexType chunksCount = segments.getNumberOfSlices() * segments.getChunksInSlice();
         //  TODO: This ignores parameters begin and end
         // One block reduces several slices when the slices are small, see reduceSegments_ChunkedEllpack.
         constexpr IndexType BlockSize = 256;
         const IndexType chunksInSlice = segments.getChunksInSlice();
         const IndexType slicesPerBlock = chunksInSlice < BlockSize ? BlockSize / chunksInSlice : 1;
         const IndexType blocksCount = roundUpDivision( segments.getNumberOfSlices(), slicesPerBlock );
         launch_config.blockSize.x = slicesPerBlock * chunksInSlice;
         launch_config.dynamicSharedMemorySize = launch_config.blockSize.x * sizeof( ReturnType );

         const std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
         for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( blocksCount ); blockOffset += maxGridSize )
         {
            launch_config.gridSize.x = Backend::getGridSize( blocksCount, blockOffset, maxGridSize );
            using ConstSegmentsView = typename SegmentsViewType::ConstViewType;
            constexpr auto kernel = reduceSegments_ChunkedEllpack<
               ConstSegmentsView,
               IndexType,
               std::remove_reference_t< Fetch >,
               std::remove_reference_t< Reduction >,
               std::remove_reference_t< ResultStorer >,
               Value >;
            Backend::launchKernelAsync(
               kernel, launch_config, segments.getConstView(), blockOffset, begin, end, fetch, reduction, storer, identity );
         }
         if( segments.getHeavyBlocksCount() > 0 && begin < end )
            reduceHeavySlices( segments, begin, end, fetch, reduction, storer, identity );
         Backend::streamSynchronize( launch_config.stream );
      }
   }

   //! \brief Reduces the heavy slices skipped by \ref reduceSegments_ChunkedEllpack on GPU.
   template< typename Fetch, typename Reduction, typename ResultStorer, typename Value >
   static void
   reduceHeavySlices(
      const ConstViewType& segments,
      IndexType begin,
      IndexType end,
      Fetch& fetch,
      Reduction& reduction,
      ResultStorer& storer,
      const Value& identity )
   {
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
      using ConstSegmentsView = typename SegmentsViewType::ConstViewType;
      const IndexType heavyBlocksCount = segments.getHeavyBlocksCount();
      const IndexType heavySlicesCount = segments.getHeavySlicesView().getSize();

      // The partial results of the chunks computed by the blocks of the heavy slices.
      const std::size_t bufferSize =
         static_cast< std::size_t >( heavyBlocksCount ) * segments.getChunksInSlice() * sizeof( ReturnType );
      CudaReductionBuffer& buffer = CudaReductionBuffer::getInstance();
      buffer.setSize( bufferSize );
      ReturnType* partialResults = buffer.template getData< ReturnType >();

      Backend::LaunchConfiguration launch_config;
      launch_config.blockSize.x = segments.getChunksInSlice();
      const std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
      for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( heavyBlocksCount );
           blockOffset += maxGridSize )
      {
         launch_config.gridSize.x = Backend::getGridSize( heavyBlocksCount, blockOffset, maxGridSize );
         constexpr auto kernel = reduceSegments_ChunkedEllpack_HeavySlices<
            ConstSegmentsView,
            IndexType,
            std::remove_reference_t< Fetch >,
            std::remove_reference_t< Reduction >,
            ReturnType >;
         Backend::launchKernelAsync(
            kernel,
            launch_config,
            segments.getConstView(),
            blockOffset,
            begin,
            end,
            fetch,
            reduction,
            partialResults,
            static_cast< ReturnType >( identity ) );
      }

      launch_config.dynamicSharedMemorySize = launch_config.blockSize.x * sizeof( ReturnType );
      for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( heavySlicesCount );
           blockOffset += maxGridSize )
      {
         launch_config.gridSize.x = Backend::getGridSize( heavySlicesCount, blockOffset, maxGridSize );
         constexpr auto kernel = reduceSegments_ChunkedEllpack_HeavySlicesFinal<
            ConstSegmentsView,
            IndexType,
            std::remove_reference_t< Reduction >,
            std::remove_reference_t< ResultStorer >,
            ReturnType >;
         Backend::launchKernelAsync(
            kernel,
            launch_config,
            segments.getConstView(),
            blockOffset,
            begin,
            end,
            reduction,
            storer,
            static_cast< const ReturnType* >( partialResults ),
            static_cast< ReturnType >( identity ) );
      }
   }

   template<
      typename Array,
      typename Fetch,
      typename Reduction,
      typename ResultStorer,
      typename Value = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType >
   static void
   reduceSegmentsWithSegmentIndexes(
      const ConstViewType& segments,
      const Array& segmentIndexes,
      Fetch&& fetch,
      Reduction&& reduction,
      ResultStorer&& storer,
      const Value& identity,
      const LaunchConfiguration& launchConfig )
   {
      detail::checkDefaultThreadsToSegmentsMapping< DeviceType >( launchConfig, "ChunkedEllpack" );
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
      using ArrayView = typename Array::ConstViewType;
      if constexpr( std::is_same_v< DeviceType, Devices::Host > || std::is_same_v< DeviceType, Devices::Sequential > ) {
         for( IndexType segmentIdx_idx = 0; segmentIdx_idx < segmentIndexes.getSize(); segmentIdx_idx++ ) {
            TNL_ASSERT_LT( segmentIdx_idx, segmentIndexes.getSize(), "" );
            const Index segmentIdx = segmentIndexes[ segmentIdx_idx ];
            const IndexType sliceIndex = segments.getSegmentToSliceMappingView()[ segmentIdx ];
            TNL_ASSERT_LE( sliceIndex, segments.getSegmentCount(), "" );
            IndexType firstChunkOfSegment = 0;
            if( segmentIdx != segments.getSlicesView()[ sliceIndex ].firstSegment )
               firstChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx - 1 ];

            const IndexType lastChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx ];
            const IndexType segmentChunksCount = lastChunkOfSegment - firstChunkOfSegment;
            const IndexType sliceOffset = segments.getSlicesView()[ sliceIndex ].pointer;
            const IndexType chunkSize = segments.getSlicesView()[ sliceIndex ].chunkSize;

            ReturnType result = identity;
            IndexType localIdx = 0;
            if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder ) {
               const IndexType segmentSize = segmentChunksCount * chunkSize;
               IndexType begin = sliceOffset + firstChunkOfSegment * chunkSize;
               IndexType end = begin + segmentSize;
               for( IndexType globalIdx = begin; globalIdx < end; globalIdx++ )
                  result = reduction(
                     result, detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx++, globalIdx ) );
            }
            else {
               for( IndexType chunkIdx = 0; chunkIdx < segmentChunksCount; chunkIdx++ ) {
                  IndexType begin = sliceOffset + firstChunkOfSegment + chunkIdx;
                  IndexType end = begin + segments.getChunksInSlice() * chunkSize;
                  for( IndexType globalIdx = begin; globalIdx < end; globalIdx += segments.getChunksInSlice() )
                     result = reduction(
                        result,
                        detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx++, globalIdx ) );
               }
            }
            storer( segmentIdx_idx, segmentIdx, result );
         }
      }
      else {
         Backend::LaunchConfiguration launch_config;
         // const IndexType chunksCount = segments.getNumberOfSlices() * segments.getChunksInSlice();
         //  TODO: This ignores parameters the size of segmentIndexes
         const IndexType blocksCount = segments.getNumberOfSlices();
         launch_config.blockSize.x = segments.getChunksInSlice();
         launch_config.dynamicSharedMemorySize = launch_config.blockSize.x * sizeof( ReturnType );

         const std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
         for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( blocksCount ); blockOffset += maxGridSize )
         {
            launch_config.gridSize.x = Backend::getGridSize( blocksCount, blockOffset, maxGridSize );
            using ConstSegmentsView = typename SegmentsViewType::ConstViewType;
            constexpr auto kernel = reduceSegments_ChunkedEllpack_WithIndexes<
               ConstSegmentsView,
               ArrayView,
               IndexType,
               std::remove_reference_t< Fetch >,
               std::remove_reference_t< Reduction >,
               std::remove_reference_t< ResultStorer >,
               Value >;
            Backend::launchKernelAsync(
               kernel,
               launch_config,
               segments.getConstView(),
               segmentIndexes.getConstView(),
               blockOffset,
               fetch,
               reduction,
               storer,
               identity );
         }
         Backend::streamSynchronize( launch_config.stream );
      }
   }

   template<
      typename IndexBegin,
      typename IndexEnd,
      typename Fetch,
      typename Reduction,
      typename ResultStorer,
      typename Value = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType >
   static void
   reduceSegmentsWithArgument(
      const ConstViewType& segments,
      IndexBegin begin,
      IndexEnd end,
      Fetch&& fetch,
      Reduction&& reduction,
      ResultStorer&& storer,
      const Value& identity,
      const LaunchConfiguration& launchConfig )
   {
      detail::checkDefaultThreadsToSegmentsMapping< DeviceType >( launchConfig, "ChunkedEllpack" );
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
      if constexpr( std::is_same_v< DeviceType, Devices::Host > || std::is_same_v< DeviceType, Devices::Sequential > ) {
         for( IndexType segmentIdx = begin; segmentIdx < end; segmentIdx++ ) {
            const IndexType sliceIndex = segments.getSegmentToSliceMappingView()[ segmentIdx ];
            TNL_ASSERT_LE( sliceIndex, segments.getSegmentCount(), "" );
            IndexType firstChunkOfSegment = 0;
            if( segmentIdx != segments.getSlicesView()[ sliceIndex ].firstSegment )
               firstChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx - 1 ];

            const IndexType lastChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx ];
            const IndexType segmentChunksCount = lastChunkOfSegment - firstChunkOfSegment;
            const IndexType sliceOffset = segments.getSlicesView()[ sliceIndex ].pointer;
            const IndexType chunkSize = segments.getSlicesView()[ sliceIndex ].chunkSize;

            ReturnType result = identity;
            IndexType argument = 0;
            IndexType localIdx = 0;
            if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder ) {
               const IndexType segmentSize = segmentChunksCount * chunkSize;
               IndexType begin = sliceOffset + firstChunkOfSegment * chunkSize;
               IndexType end = begin + segmentSize;
               for( IndexType globalIdx = begin; globalIdx < end; globalIdx++, localIdx++ )
                  reduction(
                     result,
                     detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx, globalIdx ),
                     argument,
                     localIdx );
            }
            else {
               for( IndexType chunkIdx = 0; chunkIdx < segmentChunksCount; chunkIdx++ ) {
                  IndexType begin = sliceOffset + firstChunkOfSegment + chunkIdx;
                  IndexType end = begin + segments.getChunksInSlice() * chunkSize;
                  for( IndexType globalIdx = begin; globalIdx < end; globalIdx += segments.getChunksInSlice(), localIdx++ )
                     reduction(
                        result,
                        detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx, globalIdx ),
                        argument,
                        localIdx );
               }
            }
            bool emptySegment = ( segmentChunksCount == 0 );
            storer( segmentIdx, argument, result, emptySegment );
         }
      }
      else {
         Backend::LaunchConfiguration launch_config;
         // const IndexType chunksCount = segments.getNumberOfSlices() * segments.getChunksInSlice();
         //  TODO: This ignores parameters begin and end
         const IndexType blocksCount = segments.getNumberOfSlices();
         launch_config.blockSize.x = segments.getChunksInSlice();

         // Must match the alignment padding in reduceSegments_ChunkedEllpack_WithArgument
         // (value + align-1) rounds up, & ~(align-1) clears low bits to align boundary
         const std::size_t resultsBytes = launch_config.blockSize.x * sizeof( ReturnType );
         const std::size_t argumentsOffset = ( resultsBytes + alignof( IndexType ) - 1 ) & ~( alignof( IndexType ) - 1 );
         launch_config.dynamicSharedMemorySize = argumentsOffset + launch_config.blockSize.x * sizeof( IndexType );

         const std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
         for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( blocksCount ); blockOffset += maxGridSize )
         {
            launch_config.gridSize.x = Backend::getGridSize( blocksCount, blockOffset, maxGridSize );
            using ConstSegmentsView = typename SegmentsViewType::ConstViewType;
            constexpr auto kernel = reduceSegments_ChunkedEllpack_WithArgument<
               ConstSegmentsView,
               IndexType,
               std::remove_reference_t< Fetch >,
               std::remove_reference_t< Reduction >,
               std::remove_reference_t< ResultStorer >,
               Value >;
            Backend::launchKernelAsync(
               kernel, launch_config, segments.getConstView(), blockOffset, begin, end, fetch, reduction, storer, identity );
         }
         Backend::streamSynchronize( launch_config.stream );
      }
   }

   template<
      typename Array,
      typename Fetch,
      typename Reduction,
      typename ResultStorer,
      typename Value = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType >
   static void
   reduceSegmentsWithSegmentIndexesAndArgument(
      const ConstViewType& segments,
      const Array& segmentIndexes,
      Fetch&& fetch,
      Reduction&& reduction,
      ResultStorer&& storer,
      const Value& identity,
      const LaunchConfiguration& launchConfig )
   {
      detail::checkDefaultThreadsToSegmentsMapping< DeviceType >( launchConfig, "ChunkedEllpack" );
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
      using ArrayView = typename Array::ConstViewType;
      if constexpr( std::is_same_v< DeviceType, Devices::Host > || std::is_same_v< DeviceType, Devices::Sequential > ) {
         for( IndexType segmentIdx_idx = 0; segmentIdx_idx < segmentIndexes.getSize(); segmentIdx_idx++ ) {
            TNL_ASSERT_LT( segmentIdx_idx, segmentIndexes.getSize(), "" );
            const Index segmentIdx = segmentIndexes[ segmentIdx_idx ];
            const IndexType sliceIndex = segments.getSegmentToSliceMappingView()[ segmentIdx ];
            TNL_ASSERT_LE( sliceIndex, segments.getSegmentCount(), "" );
            IndexType firstChunkOfSegment = 0;
            if( segmentIdx != segments.getSlicesView()[ sliceIndex ].firstSegment )
               firstChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx - 1 ];

            const IndexType lastChunkOfSegment = segments.getSegmentToChunkMappingView()[ segmentIdx ];
            const IndexType segmentChunksCount = lastChunkOfSegment - firstChunkOfSegment;
            const IndexType sliceOffset = segments.getSlicesView()[ sliceIndex ].pointer;
            const IndexType chunkSize = segments.getSlicesView()[ sliceIndex ].chunkSize;

            ReturnType result = identity;
            IndexType localIdx = 0;
            IndexType argument = 0;
            if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder ) {
               const IndexType segmentSize = segmentChunksCount * chunkSize;
               IndexType begin = sliceOffset + firstChunkOfSegment * chunkSize;
               IndexType end = begin + segmentSize;
               for( IndexType globalIdx = begin; globalIdx < end; globalIdx++, localIdx++ )
                  reduction(
                     result,
                     detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx, globalIdx ),
                     argument,
                     localIdx );
            }
            else {
               for( IndexType chunkIdx = 0; chunkIdx < segmentChunksCount; chunkIdx++ ) {
                  IndexType begin = sliceOffset + firstChunkOfSegment + chunkIdx;
                  IndexType end = begin + segments.getChunksInSlice() * chunkSize;
                  for( IndexType globalIdx = begin; globalIdx < end; globalIdx += segments.getChunksInSlice(), localIdx++ )
                     reduction(
                        result,
                        detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx, globalIdx ),
                        argument,
                        localIdx );
               }
            }
            bool emptySegment = ( segmentChunksCount == 0 );
            storer( segmentIdx_idx, segmentIdx, argument, result, emptySegment );
         }
      }
      else {
         Backend::LaunchConfiguration launch_config;
         // const IndexType chunksCount = segments.getNumberOfSlices() * segments.getChunksInSlice();
         //  TODO: This ignores parameters begin and end
         const IndexType blocksCount = segments.getNumberOfSlices();
         launch_config.blockSize.x = segments.getChunksInSlice();
         launch_config.dynamicSharedMemorySize = launch_config.blockSize.x * sizeof( ReturnType );

         const std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
         for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( blocksCount ); blockOffset += maxGridSize )
         {
            launch_config.gridSize.x = Backend::getGridSize( blocksCount, blockOffset, maxGridSize );
            using ConstSegmentsView = typename SegmentsViewType::ConstViewType;
            constexpr auto kernel = reduceSegments_ChunkedEllpack_WithIndexesAndArgument<
               ConstSegmentsView,
               ArrayView,
               IndexType,
               std::remove_reference_t< Fetch >,
               std::remove_reference_t< Reduction >,
               std::remove_reference_t< ResultStorer >,
               Value >;
            Backend::launchKernelAsync(
               kernel,
               launch_config,
               segments.getConstView(),
               segmentIndexes.getConstView(),
               blockOffset,
               fetch,
               reduction,
               storer,
               identity );
         }
         Backend::streamSynchronize( launch_config.stream );
      }
   }
};

}  // namespace TNL::Algorithms::Segments::detail
