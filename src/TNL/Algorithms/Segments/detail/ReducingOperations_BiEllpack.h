// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Algorithms/CudaReductionBuffer.h>
#include <TNL/Algorithms/Segments/BiEllpackView.h>
#include <TNL/Algorithms/Segments/BiEllpack.h>
#include "LaunchConfiguration.h"
#include "FetchLambdaAdapter.h"
#include "ReducingKernels_BiEllpack.h"
#include "ReducingOperationsBase.h"

namespace TNL::Algorithms::Segments::detail {

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
struct ReducingOperations< BiEllpackView< Device, Index, Organization, WarpSize > >
: public ReducingOperationsBase< BiEllpackView< Device, Index, Organization, WarpSize > >
{
   using SegmentsViewType = BiEllpackView< Device, Index, Organization, WarpSize >;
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
      detail::checkDefaultThreadsToSegmentsMapping< DeviceType >( launchConfig, "BiEllpack" );
      if( end <= begin )
         return;
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
      if constexpr( std::is_same_v< DeviceType, Devices::Host > || std::is_same_v< DeviceType, Devices::Sequential > ) {
         for( IndexType segmentIdx = begin; segmentIdx < end; segmentIdx++ ) {
            const IndexType stripIdx = segmentIdx / SegmentsViewType::getWarpSize();
            const IndexType groupIdx = stripIdx * ( SegmentsViewType::getLogWarpSize() + 1 );
            const IndexType inStripIdx =
               segments.getSegmentsPermutationView()[ segmentIdx ] - stripIdx * SegmentsViewType::getWarpSize();
            const IndexType groupsCount = Segments::detail::
               BiEllpack< IndexType, DeviceType, SegmentsViewType::getOrganization(), SegmentsViewType::getWarpSize() >::
                  getActiveGroupsCount( segments.getSegmentsPermutationView(), segmentIdx );
            IndexType globalIdx = segments.getGroupPointersView()[ groupIdx ];
            IndexType groupHeight = SegmentsViewType::getWarpSize();
            IndexType localIdx = 0;
            ReturnType result = identity;
            for( IndexType group = 0; group < groupsCount; group++ ) {
               const IndexType groupSize = Segments::detail::
                  BiEllpack< IndexType, DeviceType, SegmentsViewType::getOrganization(), SegmentsViewType::getWarpSize() >::
                     getGroupSize( segments.getGroupPointersView(), stripIdx, group );
               IndexType groupWidth = groupSize / groupHeight;
               const IndexType globalIdxBack = globalIdx;
               if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder )
                  globalIdx += inStripIdx * groupWidth;
               else
                  globalIdx += inStripIdx;
               for( IndexType j = 0; j < groupWidth; j++ ) {
                  result = reduction(
                     result, detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx++, globalIdx ) );
                  if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder )
                     globalIdx++;
                  else
                     globalIdx += groupHeight;
               }
               globalIdx = globalIdxBack + groupSize;
               groupHeight /= 2;
            }
            storer( segmentIdx, result );
         }
      }
      else {
         Backend::LaunchConfiguration launch_config;
         constexpr int BlockDim = 256;
         launch_config.blockSize.x = BlockDim;
         // The kernel for fetch taking only the global index processes whole blocks of strips,
         // so its threads start at `begin` rounded down to a multiple of BlockDim.
         const IndexType firstSegment = callableArgumentCount< std::remove_reference_t< Fetch > >() == 3
                                         ? begin
                                         : static_cast< IndexType >( begin - begin % BlockDim );
         const IndexType blocksCount = begin < end ? roundUpDivision(
                                                        static_cast< IndexType >( end - firstSegment ),
                                                        static_cast< IndexType >( launch_config.blockSize.x ) )
                                                   : 0;
         if( SegmentsViewType::getOrganization() == Segments::ColumnMajorOrder )
            launch_config.dynamicSharedMemorySize = launch_config.blockSize.x * sizeof( ReturnType );

         const std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
         for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( blocksCount ); blockOffset += maxGridSize )
         {
            launch_config.gridSize.x = Backend::getGridSize( blocksCount, blockOffset, maxGridSize );
            using ConstSegmentsView = typename SegmentsViewType::ConstViewType;
            constexpr auto kernel = reduceSegments_BiEllpack<
               ConstSegmentsView,
               IndexType,
               std::remove_reference_t< Fetch >,
               std::remove_reference_t< Reduction >,
               std::remove_reference_t< ResultStorer >,
               Value,
               BlockDim >;
            Backend::launchKernelAsync(
               kernel, launch_config, segments.getConstView(), blockOffset, begin, end, fetch, reduction, storer, identity );
         }
         // The heavy strips are skipped by reduceSegments_BiEllpack only for the column-major
         // organization and for fetch taking only the global index.
         if constexpr( SegmentsViewType::getOrganization() == Segments::ColumnMajorOrder
                       && callableArgumentCount< std::remove_reference_t< Fetch > >() != 3 )
         {
            if( segments.getHeavyBlocksCount() > 0 )
               reduceHeavyStrips< BlockDim >( segments, begin, end, fetch, reduction, storer, identity );
         }
         Backend::streamSynchronize( launch_config.stream );
      }
   }

   //! \brief Reduces the heavy strips skipped by \ref reduceSegments_BiEllpack on GPU.
   template< int BlockDim, typename Fetch, typename Reduction, typename ResultStorer, typename Value >
   static void
   reduceHeavyStrips(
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
      const IndexType heavyStripsCount = segments.getHeavyStripsView().getSize();

      // The partial results of the rows computed by the blocks of the heavy strips.
      const std::size_t bufferSize =
         static_cast< std::size_t >( heavyBlocksCount ) * SegmentsViewType::getWarpSize() * sizeof( ReturnType );
      CudaReductionBuffer& buffer = CudaReductionBuffer::getInstance();
      buffer.setSize( bufferSize );
      ReturnType* partialResults = buffer.template getData< ReturnType >();

      Backend::LaunchConfiguration launch_config;
      launch_config.blockSize.x = BlockDim;
      launch_config.dynamicSharedMemorySize = BlockDim * sizeof( ReturnType );
      std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
      for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( heavyBlocksCount );
           blockOffset += maxGridSize )
      {
         launch_config.gridSize.x = Backend::getGridSize( heavyBlocksCount, blockOffset, maxGridSize );
         constexpr auto kernel = reduceSegments_BiEllpack_HeavyStrips<
            BlockDim,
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

      // one block per heavy strip, the groups of warpSize threads reduce the partial results in parallel
      constexpr int FinalGroups = 8;
      launch_config.blockSize.x = FinalGroups * SegmentsViewType::getWarpSize();
      launch_config.dynamicSharedMemorySize = 0;
      maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
      for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( heavyStripsCount );
           blockOffset += maxGridSize )
      {
         launch_config.gridSize.x = Backend::getGridSize( heavyStripsCount, blockOffset, maxGridSize );
         constexpr auto kernel = reduceSegments_BiEllpack_HeavyStripsFinal<
            FinalGroups,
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
      detail::checkDefaultThreadsToSegmentsMapping< DeviceType >( launchConfig, "BiEllpack" );
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
      using ArrayView = typename Array::ConstViewType;
      if constexpr( std::is_same_v< DeviceType, Devices::Host > || std::is_same_v< DeviceType, Devices::Sequential > ) {
         for( IndexType segmentIdx_idx = 0; segmentIdx_idx < segmentIndexes.getSize(); segmentIdx_idx++ ) {
            TNL_ASSERT_LT( segmentIdx_idx, segmentIndexes.getSize(), "" );
            const IndexType segmentIdx = segmentIndexes[ segmentIdx_idx ];
            const IndexType stripIdx = segmentIdx / SegmentsViewType::getWarpSize();
            const IndexType groupIdx = stripIdx * ( SegmentsViewType::getLogWarpSize() + 1 );
            const IndexType inStripIdx =
               segments.getSegmentsPermutationView()[ segmentIdx ] - stripIdx * SegmentsViewType::getWarpSize();
            const IndexType groupsCount = Segments::detail::
               BiEllpack< IndexType, DeviceType, SegmentsViewType::getOrganization(), SegmentsViewType::getWarpSize() >::
                  getActiveGroupsCount( segments.getSegmentsPermutationView(), segmentIdx );
            IndexType globalIdx = segments.getGroupPointersView()[ groupIdx ];
            IndexType groupHeight = SegmentsViewType::getWarpSize();
            IndexType localIdx = 0;
            ReturnType result = identity;
            for( IndexType group = 0; group < groupsCount; group++ ) {
               const IndexType groupSize = Segments::detail::
                  BiEllpack< IndexType, DeviceType, SegmentsViewType::getOrganization(), SegmentsViewType::getWarpSize() >::
                     getGroupSize( segments.getGroupPointersView(), stripIdx, group );
               IndexType groupWidth = groupSize / groupHeight;
               const IndexType globalIdxBack = globalIdx;
               if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder )
                  globalIdx += inStripIdx * groupWidth;
               else
                  globalIdx += inStripIdx;
               for( IndexType j = 0; j < groupWidth; j++ ) {
                  result = reduction(
                     result, detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx++, globalIdx ) );
                  if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder )
                     globalIdx++;
                  else
                     globalIdx += groupHeight;
               }
               globalIdx = globalIdxBack + groupSize;
               groupHeight /= 2;
            }
            storer( segmentIdx_idx, segmentIdx, result );
         }
      }
      else {
         Backend::LaunchConfiguration launch_config;
         constexpr int BlockDim = 256;
         launch_config.blockSize.x = BlockDim;
         const IndexType stripsCount = roundUpDivision(
            static_cast< IndexType >( segmentIndexes.getSize() ), static_cast< IndexType >( SegmentsViewType::getWarpSize() ) );
         const IndexType blocksCount = roundUpDivision(
            static_cast< IndexType >( stripsCount * SegmentsViewType::getWarpSize() ),
            static_cast< IndexType >( launch_config.blockSize.x ) );
         if( SegmentsViewType::getOrganization() == Segments::ColumnMajorOrder )
            launch_config.dynamicSharedMemorySize = launch_config.blockSize.x * sizeof( ReturnType );

         const std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
         for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( blocksCount ); blockOffset += maxGridSize )
         {
            launch_config.gridSize.x = Backend::getGridSize( blocksCount, blockOffset, maxGridSize );
            using ConstSegmentsView = typename SegmentsViewType::ConstViewType;
            constexpr auto kernel = reduceSegments_BiEllpack_WithIndexes<
               ConstSegmentsView,
               ArrayView,
               IndexType,
               std::remove_reference_t< Fetch >,
               std::remove_reference_t< Reduction >,
               std::remove_reference_t< ResultStorer >,
               Value,
               BlockDim >;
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
      detail::checkDefaultThreadsToSegmentsMapping< DeviceType >( launchConfig, "BiEllpack" );
      if( end <= begin )
         return;
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
      if constexpr( std::is_same_v< DeviceType, Devices::Host > || std::is_same_v< DeviceType, Devices::Sequential > ) {
         for( IndexType segmentIdx = begin; segmentIdx < end; segmentIdx++ ) {
            const IndexType stripIdx = segmentIdx / SegmentsViewType::getWarpSize();
            const IndexType groupIdx = stripIdx * ( SegmentsViewType::getLogWarpSize() + 1 );
            const IndexType inStripIdx =
               segments.getSegmentsPermutationView()[ segmentIdx ] - stripIdx * SegmentsViewType::getWarpSize();
            const IndexType groupsCount = Segments::detail::
               BiEllpack< IndexType, DeviceType, SegmentsViewType::getOrganization(), SegmentsViewType::getWarpSize() >::
                  getActiveGroupsCount( segments.getSegmentsPermutationView(), segmentIdx );
            IndexType globalIdx = segments.getGroupPointersView()[ groupIdx ];
            IndexType groupHeight = SegmentsViewType::getWarpSize();
            IndexType localIdx = 0;
            ReturnType result = identity;
            IndexType argument = 0;
            for( IndexType group = 0; group < groupsCount; group++ ) {
               const IndexType groupSize = Segments::detail::
                  BiEllpack< IndexType, DeviceType, SegmentsViewType::getOrganization(), SegmentsViewType::getWarpSize() >::
                     getGroupSize( segments.getGroupPointersView(), stripIdx, group );
               IndexType groupWidth = groupSize / groupHeight;
               const IndexType globalIdxBack = globalIdx;
               if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder )
                  globalIdx += inStripIdx * groupWidth;
               else
                  globalIdx += inStripIdx;
               for( IndexType j = 0; j < groupWidth; j++ ) {
                  reduction(
                     result,
                     detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx, globalIdx ),
                     argument,
                     localIdx );
                  if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder )
                     globalIdx++;
                  else
                     globalIdx += groupHeight;
                  localIdx++;
               }
               globalIdx = globalIdxBack + groupSize;
               groupHeight /= 2;
            }
            bool emptySegment = ( groupsCount == 0 );
            storer( segmentIdx, argument, result, emptySegment );
         }
      }
      else {
         Backend::LaunchConfiguration launch_config;
         constexpr int BlockDim = 256;
         launch_config.blockSize.x = BlockDim;
         const IndexType stripsCount = roundUpDivision(
            static_cast< IndexType >( end - begin ), static_cast< IndexType >( SegmentsViewType::getWarpSize() ) );
         const IndexType blocksCount = roundUpDivision(
            static_cast< IndexType >( stripsCount * SegmentsViewType::getWarpSize() ),
            static_cast< IndexType >( launch_config.blockSize.x ) );
         if( SegmentsViewType::getOrganization() == Segments::ColumnMajorOrder )
            launch_config.dynamicSharedMemorySize = launch_config.blockSize.x * sizeof( ReturnType );

         const std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
         for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( blocksCount ); blockOffset += maxGridSize )
         {
            launch_config.gridSize.x = Backend::getGridSize( blocksCount, blockOffset, maxGridSize );
            using ConstSegmentsView = typename SegmentsViewType::ConstViewType;
            constexpr auto kernel = reduceSegments_BiEllpack_WithArgument<
               ConstSegmentsView,
               IndexType,
               std::remove_reference_t< Fetch >,
               std::remove_reference_t< Reduction >,
               std::remove_reference_t< ResultStorer >,
               Value,
               BlockDim >;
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
      detail::checkDefaultThreadsToSegmentsMapping< DeviceType >( launchConfig, "BiEllpack" );
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;
      using ArrayView = typename Array::ConstViewType;
      if constexpr( std::is_same_v< DeviceType, Devices::Host > || std::is_same_v< DeviceType, Devices::Sequential > ) {
         for( IndexType segmentIdx_idx = 0; segmentIdx_idx < segmentIndexes.getSize(); segmentIdx_idx++ ) {
            TNL_ASSERT_LT( segmentIdx_idx, segmentIndexes.getSize(), "" );
            const IndexType segmentIdx = segmentIndexes[ segmentIdx_idx ];
            const IndexType stripIdx = segmentIdx / SegmentsViewType::getWarpSize();
            const IndexType groupIdx = stripIdx * ( SegmentsViewType::getLogWarpSize() + 1 );
            const IndexType inStripIdx =
               segments.getSegmentsPermutationView()[ segmentIdx ] - stripIdx * SegmentsViewType::getWarpSize();
            const IndexType groupsCount = Segments::detail::
               BiEllpack< IndexType, DeviceType, SegmentsViewType::getOrganization(), SegmentsViewType::getWarpSize() >::
                  getActiveGroupsCount( segments.getSegmentsPermutationView(), segmentIdx );
            IndexType globalIdx = segments.getGroupPointersView()[ groupIdx ];
            IndexType groupHeight = SegmentsViewType::getWarpSize();
            IndexType localIdx = 0;
            ReturnType result = identity;
            IndexType argument = 0;
            for( IndexType group = 0; group < groupsCount; group++ ) {
               const IndexType groupSize = Segments::detail::
                  BiEllpack< IndexType, DeviceType, SegmentsViewType::getOrganization(), SegmentsViewType::getWarpSize() >::
                     getGroupSize( segments.getGroupPointersView(), stripIdx, group );
               IndexType groupWidth = groupSize / groupHeight;
               const IndexType globalIdxBack = globalIdx;
               if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder )
                  globalIdx += inStripIdx * groupWidth;
               else
                  globalIdx += inStripIdx;
               for( IndexType j = 0; j < groupWidth; j++ ) {
                  reduction(
                     result,
                     detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx, globalIdx ),
                     argument,
                     localIdx );
                  if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder )
                     globalIdx++;
                  else
                     globalIdx += groupHeight;
                  localIdx++;
               }
               globalIdx = globalIdxBack + groupSize;
               groupHeight /= 2;
            }
            bool emptySegment = ( groupsCount == 0 );
            storer( segmentIdx_idx, segmentIdx, argument, result, emptySegment );
         }
      }
      else {
         Backend::LaunchConfiguration launch_config;
         constexpr int BlockDim = 256;
         launch_config.blockSize.x = BlockDim;
         const IndexType stripsCount = roundUpDivision(
            static_cast< IndexType >( segmentIndexes.getSize() ), static_cast< IndexType >( SegmentsViewType::getWarpSize() ) );
         const IndexType blocksCount = roundUpDivision(
            static_cast< IndexType >( stripsCount * SegmentsViewType::getWarpSize() ),
            static_cast< IndexType >( launch_config.blockSize.x ) );
         if( SegmentsViewType::getOrganization() == Segments::ColumnMajorOrder )
            launch_config.dynamicSharedMemorySize = launch_config.blockSize.x * sizeof( ReturnType );

         const std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
         for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( blocksCount ); blockOffset += maxGridSize )
         {
            launch_config.gridSize.x = Backend::getGridSize( blocksCount, blockOffset, maxGridSize );
            using ConstSegmentsView = typename SegmentsViewType::ConstViewType;
            constexpr auto kernel = reduceSegments_BiEllpack_WithIndexesAndArgument<
               ConstSegmentsView,
               ArrayView,
               IndexType,
               std::remove_reference_t< Fetch >,
               std::remove_reference_t< Reduction >,
               std::remove_reference_t< ResultStorer >,
               Value,
               BlockDim >;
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
