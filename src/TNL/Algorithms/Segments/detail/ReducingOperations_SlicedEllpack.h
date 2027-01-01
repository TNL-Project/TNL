// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Algorithms/CudaReductionBuffer.h>
#include <TNL/Algorithms/Segments/SlicedEllpackView.h>
#include <TNL/Algorithms/Segments/SlicedEllpack.h>
#include "LaunchConfiguration.h"
#include "FetchLambdaAdapter.h"
#include "ReducingOperationsBase.h"
#include "ReducingKernels_SlicedEllpack_Uniform.h"
#include "ReducingKernels_SlicedEllpack_Heavy.h"

namespace TNL::Algorithms::Segments::detail {

template< typename Segments, int ThreadsPerSegment, int BlockSize >
static constexpr bool
SlicedEllpackReductionSupported()
{
   return ThreadsPerSegment <= Backend::getMaxWarpSize()
       && ( Segments::getOrganization() == ElementsOrganization::RowMajorOrder
            || ( Segments::getSliceSize() * ThreadsPerSegment <= BlockSize && Segments::getSliceSize() * ThreadsPerSegment >= Backend::getMinWarpSize() ) );
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
struct ReducingOperations< SlicedEllpackView< Device, Index, Organization, SliceSize > >
: public ReducingOperationsBase< SlicedEllpackView< Device, Index, Organization, SliceSize > >
{
   using SegmentsViewType = SlicedEllpackView< Device, Index, Organization, SliceSize >;
   using ConstViewType = typename SegmentsViewType::ConstViewType;
   using DeviceType = Device;
   using IndexType = std::remove_const_t< Index >;
   using ConstOffsetsView = typename SegmentsViewType::ConstOffsetsView;

   /**
    * \brief Resolves the `Default` mapping of `launchConfig` in place
    * and rejects the mappings without a GPU reduction kernel.
    *
    * The `Default` mapping resolves to the `Uniform` mapping
    * with one thread per segment.
    */
   static void
   resolveLaunchConfiguration( LaunchConfiguration& launchConfig )
   {
      switch( launchConfig.getThreadsToSegmentsMapping() ) {
         case ThreadsToSegmentsMapping::Default:
            launchConfig.setThreadsToSegmentsMapping( ThreadsToSegmentsMapping::Uniform );
            launchConfig.setThreadsPerSegmentCount( 1 );
            break;
         case ThreadsToSegmentsMapping::Uniform:
            break;
         default:
            throw std::invalid_argument(
               "Unsupported threads to segments mapping for the reduction of Sliced Ellpack segments." );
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
   reduceSegmentsSequential(
      const ConstViewType& segments,
      IndexBegin begin,
      IndexEnd end,
      Fetch&& fetch,
      Reduction&& reduction,
      ResultStorer&& storer,
      const Value& identity,
      const LaunchConfiguration& launchConfig,
      bool skipHeavySlices = false )
   {
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;

      const auto sliceSegmentSizes = segments.getSliceSegmentSizesView();
      const auto sliceOffsets = segments.getSliceOffsetsView();
      const IndexType lightSegmentSizeLimit = segments.getLightSegmentSizeLimit();

      auto l = [ sliceOffsets,
                 sliceSegmentSizes,
                 fetch,
                 reduction,
                 storer,
                 identity,
                 skipHeavySlices,
                 lightSegmentSizeLimit ] __cuda_callable__( const IndexType segmentIdx ) mutable
      {
         const IndexType sliceIdx = segmentIdx / SegmentsViewType::getSliceSize();
         // the heavy slices are reduced by reduceSegments_SlicedEllpack_HeavySlices
         if( skipHeavySlices && sliceSegmentSizes[ sliceIdx ] > lightSegmentSizeLimit )
            return;
         const IndexType segmentInSliceIdx = segmentIdx % SegmentsViewType::getSliceSize();
         ReturnType aux = identity;
         IndexType localIdx = 0;

         if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder ) {
            const IndexType segmentSize = sliceSegmentSizes[ sliceIdx ];
            const IndexType begin = sliceOffsets[ sliceIdx ] + segmentInSliceIdx * segmentSize;
            const IndexType end = begin + segmentSize;

            for( IndexType globalIdx = begin; globalIdx < end; globalIdx++ )
               aux = reduction(
                  aux, detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx++, globalIdx ) );
         }
         else {
            (void) sliceSegmentSizes;  // ignore warning due to unused capture - let the compiler optimize it out...
            const IndexType begin = sliceOffsets[ sliceIdx ] + segmentInSliceIdx;
            const IndexType end = sliceOffsets[ sliceIdx + 1 ];

            for( IndexType globalIdx = begin; globalIdx < end; globalIdx += SegmentsViewType::getSliceSize() )
               aux = reduction(
                  aux, detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx++, globalIdx ) );
         }
         storer( segmentIdx, aux );
      };

      Algorithms::parallelFor< Device >( begin, end, l );
   }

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
      LaunchConfiguration launchConfig )
   {
      if constexpr( std::is_same_v< Device, TNL::Devices::Host > || std::is_same_v< Device, TNL::Devices::Sequential > ) {
         reduceSegmentsSequential(
            segments,
            begin,
            end,
            std::forward< Fetch >( fetch ),
            std::forward< Reduction >( reduction ),
            std::forward< ResultStorer >( storer ),
            identity,
            launchConfig );
      }
      else {
         const int warpSize = Backend::getWarpSize( Backend::getDevice() );
         resolveLaunchConfiguration( launchConfig );
         if( end <= begin )
            return;
         if( launchConfig.getThreadsToSegmentsMapping() == ThreadsToSegmentsMapping::Uniform
             && launchConfig.getThreadsPerSegmentCount() == 1 )
         {
            reduceSegmentsSequential(
               segments, begin, end, fetch, reduction, storer, identity, launchConfig, segments.getHeavyBlocksCount() > 0 );
            if( segments.getHeavyBlocksCount() > 0 )
               reduceHeavySlices( segments, begin, end, fetch, reduction, storer, identity );
            Backend::streamSynchronize( Backend::LaunchConfiguration().stream );
            return;
         }
         std::size_t sliceCount = end / SliceSize + ( end % SliceSize != 0 ) - begin / SliceSize;
         TNL_ASSERT_LE( sliceCount, (std::size_t) segments.getSliceSegmentSizesView().getSize(), "Too many slices." );
         std::size_t threadsCount = sliceCount * ConstViewType::getSliceSize();
         if( launchConfig.getThreadsToSegmentsMapping() == ThreadsToSegmentsMapping::Uniform )
            threadsCount *= static_cast< std::size_t >( launchConfig.getThreadsPerSegmentCount() );

         Backend::LaunchConfiguration launch_config;
         launch_config.blockSize.x = 256;
         const std::size_t blocksCount =
            max( static_cast< std::size_t >( 1 ), Backend::getNumberOfBlocks( threadsCount, launch_config.blockSize.x ) );
         const std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
         for( std::size_t blockOffset = 0; blockOffset < blocksCount; blockOffset += maxGridSize ) {
            launch_config.gridSize.x = Backend::getGridSize( blocksCount, blockOffset, maxGridSize );
            if( launchConfig.getThreadsToSegmentsMapping() == ThreadsToSegmentsMapping::Uniform ) {
               dispatchThreadsPerSegment< 2, 4, 8, 16, 32, 64 >(
                  launchConfig.getThreadsPerSegmentCount(),
                  [ & ]( auto threadsPerSegment )
                  {
                     constexpr int TPS = decltype( threadsPerSegment )::value;
                     if constexpr( SlicedEllpackReductionSupported< ConstViewType, TPS, 256 >() ) {
                        if( TPS <= warpSize ) {
                           constexpr auto kernel = reduceSegments_SlicedEllpack_Uniform<
                              256,
                              TPS,
                              ConstViewType,
                              IndexType,
                              IndexType,
                              std::remove_reference_t< Fetch >,
                              std::remove_reference_t< Reduction >,
                              std::remove_reference_t< ResultStorer >,
                              Value >;
                           Backend::launchKernelAsync(
                              kernel,
                              launch_config,
                              blockOffset,
                              segments.getConstView(),
                              begin,
                              end,
                              fetch,
                              reduction,
                              storer,
                              identity );
                           return;
                        }
                     }
                     throw std::invalid_argument(
                        "Unsupported threads per segment count ( " + std::to_string( TPS )
                        + " ) for Sliced Ellpack segments with "
                        + std::string(
                           SegmentsViewType::getOrganization() == Segments::RowMajorOrder ? "RowMajorOrder"
                                                                                          : "ColumnMajorOrder" )
                        + ", slice size " + std::to_string( SegmentsViewType::getSliceSize() ) + " and warp size "
                        + std::to_string( warpSize ) + "." );
                  },
                  "Sliced Ellpack" );
            }
         }
         if( segments.getHeavyBlocksCount() > 0 )
            reduceHeavySlices( segments, begin, end, fetch, reduction, storer, identity );
         Backend::streamSynchronize( launch_config.stream );
      }
   }

   //! \brief Reduces the heavy slices skipped by the light kernels on GPU.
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
      constexpr int BlockSize = 256;
      const IndexType heavyBlocksCount = segments.getHeavyBlocksCount();
      const IndexType heavySlicesCount = segments.getHeavySlicesView().getSize();

      // The partial results of the segments computed by the blocks of the heavy slices.
      const std::size_t bufferSize = static_cast< std::size_t >( heavyBlocksCount ) * SliceSize * sizeof( ReturnType );
      CudaReductionBuffer& buffer = CudaReductionBuffer::getInstance();
      buffer.setSize( bufferSize );
      ReturnType* partialResults = buffer.template getData< ReturnType >();

      Backend::LaunchConfiguration launch_config;
      launch_config.blockSize.x = BlockSize;
      launch_config.dynamicSharedMemorySize = BlockSize * sizeof( ReturnType );
      std::size_t maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
      for( std::size_t blockOffset = 0; blockOffset < static_cast< std::size_t >( heavyBlocksCount );
           blockOffset += maxGridSize )
      {
         launch_config.gridSize.x = Backend::getGridSize( heavyBlocksCount, blockOffset, maxGridSize );
         constexpr auto kernel = reduceSegments_SlicedEllpack_HeavySlices<
            BlockSize,
            ConstViewType,
            IndexType,
            std::remove_reference_t< Fetch >,
            std::remove_reference_t< Reduction >,
            ReturnType >;
         Backend::launchKernelAsync(
            kernel,
            launch_config,
            blockOffset,
            segments.getConstView(),
            begin,
            end,
            fetch,
            reduction,
            partialResults,
            static_cast< ReturnType >( identity ) );
      }

      // one block per heavy slice, the groups of SliceSize threads reduce the partial results in parallel
      constexpr int FinalGroups = SliceSize < BlockSize ? BlockSize / SliceSize : 1;
      launch_config.blockSize.x = FinalGroups * SliceSize;
      launch_config.dynamicSharedMemorySize = FinalGroups > 1 ? launch_config.blockSize.x * sizeof( ReturnType ) : 0;
      maxGridSize = Backend::getMaxGridXSize( launch_config.blockSize.x );
      const std::size_t blocksCount = heavySlicesCount;
      for( std::size_t blockOffset = 0; blockOffset < blocksCount; blockOffset += maxGridSize ) {
         launch_config.gridSize.x = Backend::getGridSize( blocksCount, blockOffset, maxGridSize );
         constexpr auto kernel = reduceSegments_SlicedEllpack_HeavySlicesFinal<
            FinalGroups,
            ConstViewType,
            IndexType,
            std::remove_reference_t< Reduction >,
            std::remove_reference_t< ResultStorer >,
            ReturnType >;
         Backend::launchKernelAsync(
            kernel,
            launch_config,
            blockOffset,
            segments.getConstView(),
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
      LaunchConfiguration launchConfig )
   {
      // There is a single kernel for this operation,
      // so the launch configuration is only checked for an unsupported mapping.
      if constexpr( std::is_same_v< Device, Devices::GPU > )
         resolveLaunchConfiguration( launchConfig );
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;

      const auto sliceSegmentSizes = segments.getSliceSegmentSizesView();
      const auto sliceOffsets = segments.getSliceOffsetsView();
      auto segmentIndexes_view = segmentIndexes.getConstView();

      auto l = [ sliceOffsets, segmentIndexes_view, sliceSegmentSizes, fetch, reduction, storer, identity ] __cuda_callable__(
                  const IndexType segmentIdx_idx ) mutable
      {
         TNL_ASSERT_LT( segmentIdx_idx, segmentIndexes_view.getSize(), "" );
         const IndexType segmentIdx = segmentIndexes_view[ segmentIdx_idx ];
         const IndexType sliceIdx = segmentIdx / SegmentsViewType::getSliceSize();
         const IndexType segmentInSliceIdx = segmentIdx % SegmentsViewType::getSliceSize();
         ReturnType result = identity;
         IndexType localIdx = 0;

         if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder ) {
            const IndexType segmentSize = sliceSegmentSizes[ sliceIdx ];
            const IndexType begin = sliceOffsets[ sliceIdx ] + segmentInSliceIdx * segmentSize;
            const IndexType end = begin + segmentSize;

            for( IndexType globalIdx = begin; globalIdx < end; globalIdx++ )
               result = reduction(
                  result, detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx++, globalIdx ) );
         }
         else {
            (void) sliceSegmentSizes;  // ignore warning due to unused capture - let the compiler
                                       // optimize it out...
            const IndexType begin = sliceOffsets[ sliceIdx ] + segmentInSliceIdx;
            const IndexType end = sliceOffsets[ sliceIdx + 1 ];

            for( IndexType globalIdx = begin; globalIdx < end; globalIdx += SegmentsViewType::getSliceSize() )
               result = reduction(
                  result, detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx++, globalIdx ) );
         }
         storer( segmentIdx_idx, segmentIdx, result );
      };

      Algorithms::parallelFor< Device >( 0, segmentIndexes.getSize(), l );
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
      LaunchConfiguration launchConfig )
   {
      // There is a single kernel for this operation,
      // so the launch configuration is only checked for an unsupported mapping.
      if constexpr( std::is_same_v< Device, Devices::GPU > )
         resolveLaunchConfiguration( launchConfig );
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;

      const auto sliceSegmentSizes = segments.getSliceSegmentSizesView();
      const auto sliceOffsets = segments.getSliceOffsetsView();

      auto l = [ sliceOffsets, sliceSegmentSizes, fetch, reduction, storer, identity ] __cuda_callable__(
                  const IndexType segmentIdx ) mutable
      {
         const IndexType sliceIdx = segmentIdx / SegmentsViewType::getSliceSize();
         const IndexType segmentInSliceIdx = segmentIdx % SegmentsViewType::getSliceSize();
         ReturnType result = identity;
         IndexType argument = 0;
         IndexType localIdx = 0;

         if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder ) {
            const IndexType segmentSize = sliceSegmentSizes[ sliceIdx ];
            const IndexType begin = sliceOffsets[ sliceIdx ] + segmentInSliceIdx * segmentSize;
            const IndexType end = begin + segmentSize;

            for( IndexType globalIdx = begin; globalIdx < end; globalIdx++, localIdx++ )
               reduction(
                  result,
                  detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx, globalIdx ),
                  argument,
                  localIdx );
            bool emptySegment = ( segmentSize == 0 );
            storer( segmentIdx, argument, result, emptySegment );
         }
         else {
            const IndexType begin = sliceOffsets[ sliceIdx ] + segmentInSliceIdx;
            const IndexType end = sliceOffsets[ sliceIdx + 1 ];

            for( IndexType globalIdx = begin; globalIdx < end; globalIdx += SegmentsViewType::getSliceSize(), localIdx++ )
               reduction(
                  result,
                  detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx, globalIdx ),
                  argument,
                  localIdx );
            bool emptySegment = ( sliceSegmentSizes[ sliceIdx ] == 0 );
            storer( segmentIdx, argument, result, emptySegment );
         }
      };

      Algorithms::parallelFor< Device >( begin, end, l );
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
      LaunchConfiguration launchConfig )
   {
      // There is a single kernel for this operation,
      // so the launch configuration is only checked for an unsupported mapping.
      if constexpr( std::is_same_v< Device, Devices::GPU > )
         resolveLaunchConfiguration( launchConfig );
      using ReturnType = typename detail::FetchLambdaAdapter< Index, Fetch >::ReturnType;

      const auto sliceSegmentSizes = segments.getSliceSegmentSizesView();
      const auto sliceOffsets = segments.getSliceOffsetsView();
      auto segmentIndexes_view = segmentIndexes.getConstView();

      auto l = [ sliceOffsets, segmentIndexes_view, sliceSegmentSizes, fetch, reduction, storer, identity ] __cuda_callable__(
                  const IndexType segmentIdx_idx ) mutable
      {
         TNL_ASSERT_LT( segmentIdx_idx, segmentIndexes_view.getSize(), "" );
         const IndexType segmentIdx = segmentIndexes_view[ segmentIdx_idx ];
         const IndexType sliceIdx = segmentIdx / SegmentsViewType::getSliceSize();
         const IndexType segmentInSliceIdx = segmentIdx % SegmentsViewType::getSliceSize();
         ReturnType result = identity;
         IndexType argument = 0;
         IndexType localIdx = 0;

         if constexpr( SegmentsViewType::getOrganization() == Segments::RowMajorOrder ) {
            const IndexType segmentSize = sliceSegmentSizes[ sliceIdx ];
            const IndexType begin = sliceOffsets[ sliceIdx ] + segmentInSliceIdx * segmentSize;
            const IndexType end = begin + segmentSize;

            for( IndexType globalIdx = begin; globalIdx < end; globalIdx++, localIdx++ )
               reduction(
                  result,
                  detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx, globalIdx ),
                  argument,
                  localIdx );
            bool emptySegment = ( segmentSize == 0 );
            storer( segmentIdx_idx, segmentIdx, argument, result, emptySegment );
         }
         else {
            const IndexType begin = sliceOffsets[ sliceIdx ] + segmentInSliceIdx;
            const IndexType end = sliceOffsets[ sliceIdx + 1 ];

            for( IndexType globalIdx = begin; globalIdx < end; globalIdx += SegmentsViewType::getSliceSize(), localIdx++ )
               reduction(
                  result,
                  detail::FetchLambdaAdapter< IndexType, Fetch >::call( fetch, segmentIdx, localIdx, globalIdx ),
                  argument,
                  localIdx );
            bool emptySegment = ( sliceSegmentSizes[ sliceIdx ] == 0 );
            storer( segmentIdx_idx, segmentIdx, argument, result, emptySegment );
         }
      };

      Algorithms::parallelFor< Device >( 0, segmentIndexes.getSize(), l );
   }
};

}  // namespace TNL::Algorithms::Segments::detail
