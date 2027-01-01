// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <TNL/Algorithms/reduce.h>
#include <TNL/Algorithms/scan.h>
#include <TNL/DiscreteMath.h>

#include "ChunkedEllpack.h"

namespace TNL::Algorithms::Segments {

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::ChunkedEllpack( const ChunkedEllpack& segments )
: segmentToChunkMapping( segments.segmentToChunkMapping ),
  segmentToSliceMapping( segments.segmentToSliceMapping ),
  chunksToSegmentsMapping( segments.chunksToSegmentsMapping ),
  segmentPointers( segments.segmentPointers ),
  slices( segments.slices ),
  heavySlices( segments.heavySlices ),
  heavySliceBlockOffsets( segments.heavySliceBlockOffsets )
{
   // update the base
   Base::bind(
      segments.getElementCount(),
      segments.getStorageSize(),
      segments.getNumberOfSlices(),
      segments.getChunksInSlice(),
      segments.getDesiredChunkSize(),
      this->segmentToChunkMapping.getView(),
      this->segmentToSliceMapping.getView(),
      this->chunksToSegmentsMapping.getView(),
      this->segmentPointers.getView(),
      this->slices.getView(),
      segments.getHeavyBlocksCount(),
      this->heavySlices.getView(),
      this->heavySliceBlockOffsets.getView() );
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
template< typename SizesContainer, std::enable_if_t< IsArrayType< SizesContainer >::value, bool > >
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::ChunkedEllpack( const SizesContainer& segmentsSizes )
{
   this->setSegmentsSizes( segmentsSizes );
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
template< typename ListIndex >
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::ChunkedEllpack(
   const std::initializer_list< ListIndex >& segmentsSizes )
{
   this->setSegmentsSizes( OffsetsContainer( segmentsSizes ) );
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
ChunkedEllpack< Device, Index, IndexAllocator, Organization >&
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::operator=( const ChunkedEllpack& segments )
{
   this->segmentToChunkMapping = segments.segmentToChunkMapping;
   this->segmentToSliceMapping = segments.segmentToSliceMapping;
   this->segmentPointers = segments.segmentPointers;
   this->chunksToSegmentsMapping = segments.chunksToSegmentsMapping;
   this->slices = segments.slices;
   this->heavySlices = segments.heavySlices;
   this->heavySliceBlockOffsets = segments.heavySliceBlockOffsets;
   // update the base
   Base::bind(
      segments.getElementCount(),
      segments.getStorageSize(),
      segments.getNumberOfSlices(),
      segments.getChunksInSlice(),
      segments.getDesiredChunkSize(),
      this->segmentToChunkMapping.getView(),
      this->segmentToSliceMapping.getView(),
      this->chunksToSegmentsMapping.getView(),
      this->segmentPointers.getView(),
      this->slices.getView(),
      segments.getHeavyBlocksCount(),
      this->heavySlices.getView(),
      this->heavySliceBlockOffsets.getView() );
   return *this;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
ChunkedEllpack< Device, Index, IndexAllocator, Organization >&
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::operator=( ChunkedEllpack&& segments ) noexcept( false )
{
   this->segmentToChunkMapping = std::move( segments.segmentToChunkMapping );
   this->segmentToSliceMapping = std::move( segments.segmentToSliceMapping );
   this->segmentPointers = std::move( segments.segmentPointers );
   this->chunksToSegmentsMapping = std::move( segments.chunksToSegmentsMapping );
   this->slices = std::move( segments.slices );
   this->heavySlices = std::move( segments.heavySlices );
   this->heavySliceBlockOffsets = std::move( segments.heavySliceBlockOffsets );
   // update the base
   Base::bind(
      segments.getElementCount(),
      segments.getStorageSize(),
      segments.getNumberOfSlices(),
      segments.getChunksInSlice(),
      segments.getDesiredChunkSize(),
      this->segmentToChunkMapping.getView(),
      this->segmentToSliceMapping.getView(),
      this->chunksToSegmentsMapping.getView(),
      this->segmentPointers.getView(),
      this->slices.getView(),
      segments.getHeavyBlocksCount(),
      this->heavySlices.getView(),
      this->heavySliceBlockOffsets.getView() );
   return *this;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
template< typename Device_, typename Index_, typename IndexAllocator_, ElementsOrganization Organization_ >
ChunkedEllpack< Device, Index, IndexAllocator, Organization >&
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::operator=(
   const ChunkedEllpack< Device_, Index_, IndexAllocator_, Organization_ >& segments )
{
   this->segmentToChunkMapping = segments.getSegmentToChunkMappingView();
   this->segmentToSliceMapping = segments.getSegmentToSliceMappingView();
   this->segmentPointers = segments.getSegmentPointersView();
   this->chunksToSegmentsMapping = segments.getChunksToSegmentsMappingView();
   this->slices = segments.getSlicesView();
   this->heavySlices = segments.getHeavySlicesView();
   this->heavySliceBlockOffsets = segments.getHeavySliceBlockOffsetsView();
   // update the base
   Base::bind(
      segments.getElementCount(),
      segments.getStorageSize(),
      segments.getNumberOfSlices(),
      segments.getChunksInSlice(),
      segments.getDesiredChunkSize(),
      this->segmentToChunkMapping.getView(),
      this->segmentToSliceMapping.getView(),
      this->chunksToSegmentsMapping.getView(),
      this->segmentPointers.getView(),
      this->slices.getView(),
      segments.getHeavyBlocksCount(),
      this->heavySlices.getView(),
      this->heavySliceBlockOffsets.getView() );
   return *this;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
typename ChunkedEllpack< Device, Index, IndexAllocator, Organization >::ViewType
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::getView()
{
   return {
      this->getElementCount(),
      this->getStorageSize(),
      this->getNumberOfSlices(),
      this->getChunksInSlice(),
      this->getDesiredChunkSize(),
      this->getSegmentToChunkMappingView(),
      this->getSegmentToSliceMappingView(),
      this->getChunksToSegmentsMappingView(),
      this->getSegmentPointersView(),
      this->getSlicesView(),
      this->getHeavyBlocksCount(),
      this->getHeavySlicesView(),
      this->getHeavySliceBlockOffsetsView(),
   };
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
auto
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::getConstView() const -> ConstViewType
{
   return {
      this->getElementCount(),
      this->getStorageSize(),
      this->getNumberOfSlices(),
      this->getChunksInSlice(),
      this->getDesiredChunkSize(),
      this->getSegmentToChunkMappingView(),
      this->getSegmentToSliceMappingView(),
      this->getChunksToSegmentsMappingView(),
      this->getSegmentPointersView(),
      this->getSlicesView(),
      this->getHeavyBlocksCount(),
      this->getHeavySlicesView(),
      this->getHeavySliceBlockOffsetsView(),
   };
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
template< typename SizesContainer >
void
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::setSegmentsSizes( const SizesContainer& segmentsSizes )
{
   if constexpr( std::is_same_v< Device, Devices::Host > ) {
      // The number of elements saturates instead of overflowing, the overflow is
      // detected later since the storage size is not smaller.
      auto saturatingPlus = [] __cuda_callable__( Index a, Index b ) -> Index
      {
         return saturatingAdd( a, b );
      };
      this->size = Algorithms::reduce( segmentsSizes, saturatingPlus, static_cast< Index >( 0 ) );
      const Index segmentsCount = segmentsSizes.getSize();
      this->slices.setSize( segmentsCount );
      this->segmentToChunkMapping.setSize( segmentsCount );
      this->segmentToSliceMapping.setSize( segmentsCount );
      this->segmentPointers.setSize( segmentsCount + 1 );

      this->resolveSliceSizes( segmentsSizes );
      this->segmentPointers.setElement( 0, 0 );
      this->storageSize = 0;
      for( Index sliceIndex = 0; sliceIndex < this->numberOfSlices; sliceIndex++ )
         this->setSlice( segmentsSizes, sliceIndex, this->storageSize );
      inplaceInclusiveScan( this->segmentPointers );

      Index chunksCount = this->numberOfSlices * this->chunksInSlice;
      this->chunksToSegmentsMapping.setSize( chunksCount );
      Index chunkIdx = 0;
      for( Index segmentIdx = 0; segmentIdx < segmentsCount; segmentIdx++ ) {
         const Index& sliceIdx = segmentToSliceMapping[ segmentIdx ];
         Index firstChunkOfSegment = 0;
         if( segmentIdx != slices[ sliceIdx ].firstSegment )
            firstChunkOfSegment = segmentToChunkMapping[ segmentIdx - 1 ];

         const Index lastChunkOfSegment = segmentToChunkMapping[ segmentIdx ];
         const Index segmentChunksCount = lastChunkOfSegment - firstChunkOfSegment;
         for( Index i = 0; i < segmentChunksCount; i++ )
            this->chunksToSegmentsMapping[ chunkIdx++ ] = segmentIdx;
      }
      this->setHeavySlices();

      // update the base
      Base::bind(
         this->size,
         this->storageSize,
         this->numberOfSlices,
         this->chunksInSlice,
         this->desiredChunkSize,
         this->segmentToChunkMapping.getView(),
         this->segmentToSliceMapping.getView(),
         this->chunksToSegmentsMapping.getView(),
         this->segmentPointers.getView(),
         this->slices.getView(),
         this->heavyBlocksCount,
         this->heavySlices.getView(),
         this->heavySliceBlockOffsets.getView() );
   }
   else {
      ChunkedEllpack<
         Devices::Host,
         Index,
         typename Allocators::Default< Devices::Host >::template Allocator< Index >,
         Organization >
         hostSegments;
      hostSegments.setChunksInSlice( this->chunksInSlice );
      hostSegments.setDesiredChunkSize( this->desiredChunkSize );
      Containers::Vector< Index, Devices::Host, Index > hostSegmentsSizes;
      hostSegmentsSizes = segmentsSizes;
      hostSegments.setSegmentsSizes( hostSegmentsSizes );
      *this = hostSegments;
   }
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
void
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::setChunksInSlice( typename Base::IndexType chunksInSlice )
{
   // The reduction kernels on GPU need the slices fitting in whole warps or blocks.
   if( chunksInSlice != 32 && chunksInSlice != 64 && chunksInSlice != 128 && chunksInSlice != 256 )
      throw std::invalid_argument(
         "The number of chunks in a slice must be 32, 64, 128 or 256, got " + std::to_string( chunksInSlice ) + "." );
   this->chunksInSlice = chunksInSlice;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
void
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::setDesiredChunkSize( typename Base::IndexType desiredChunkSize )
{
   if( desiredChunkSize <= 0 )
      throw std::invalid_argument( "The desired chunk size must be positive, got " + std::to_string( desiredChunkSize ) + "." );
   this->desiredChunkSize = desiredChunkSize;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
void
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::reset()
{
   this->segmentToChunkMapping.reset();
   this->segmentToSliceMapping.reset();
   this->chunksToSegmentsMapping.reset();
   this->segmentPointers.reset();
   this->slices.reset();
   this->heavySlices.reset();
   this->heavySliceBlockOffsets.reset();
   this->heavyBlocksCount = 0;

   // update the base
   Base::bind(
      0,
      0,
      0,
      this->getChunksInSlice(),
      this->getDesiredChunkSize(),
      this->segmentToChunkMapping.getView(),
      this->segmentToSliceMapping.getView(),
      this->chunksToSegmentsMapping.getView(),
      this->segmentPointers.getView(),
      this->slices.getView(),
      0,
      this->heavySlices.getView(),
      this->heavySliceBlockOffsets.getView() );
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
void
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::save( File& file ) const
{
   file.save( &this->size );
   file.save( &this->storageSize );
   file.save( &this->numberOfSlices );
   file.save( &this->chunksInSlice );
   file.save( &this->desiredChunkSize );
   file << this->segmentToChunkMapping << this->segmentToSliceMapping << this->chunksToSegmentsMapping << this->segmentPointers
        << this->slices;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
void
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::load( File& file )
{
   file.load( &this->size );
   file.load( &this->storageSize );
   file.load( &this->numberOfSlices );
   file.load( &this->chunksInSlice );
   file.load( &this->desiredChunkSize );
   file >> this->segmentToChunkMapping >> this->segmentToSliceMapping >> this->chunksToSegmentsMapping >> this->segmentPointers
      >> this->slices;
   this->setHeavySlices();

   // update the base
   Base::bind(
      this->size,
      this->storageSize,
      this->numberOfSlices,
      this->chunksInSlice,
      this->desiredChunkSize,
      this->segmentToChunkMapping.getView(),
      this->segmentToSliceMapping.getView(),
      this->chunksToSegmentsMapping.getView(),
      this->segmentPointers.getView(),
      this->slices.getView(),
      this->heavyBlocksCount,
      this->heavySlices.getView(),
      this->heavySliceBlockOffsets.getView() );
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
template< typename SegmentsSizes >
void
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::resolveSliceSizes( SegmentsSizes& segmentsSizes )
{
   // Iterate over the segments and add them to the current slice until it
   // holds the desired number of elements. Every segment of a slice occupies
   // at least one chunk and all chunks of the slice have the same size, so we
   // keep the smallest chunk size for which the segments of the slice fit into
   // its chunks. A segment is not added if this would make the slice store
   // too many padding elements, e.g. a short segment that would need a whole
   // chunk next to a long segment that needs many chunks, or a long segment
   // that would enlarge the chunks of many short segments. The chunks which
   // are not occupied yet are not counted, since the next segments may fill
   // them.
   const std::int64_t desiredElementsInSlice = static_cast< std::int64_t >( this->chunksInSlice ) * this->desiredChunkSize;
   // The number of padding elements tolerated in the chunks occupied by the
   // segments of a slice. It allows e.g. empty segments, which need a whole chunk.
   const std::int64_t paddingTolerance = this->chunksInSlice;

   const Index segmentsCount = segmentsSizes.getSize();
   // The number of chunks needed by the segments [first, last) for the given chunk size.
   auto getChunksCount = [ & ]( Index first, Index last, Index chunkSize ) -> std::int64_t
   {
      std::int64_t chunks = 0;
      for( Index i = first; i < last; i++ )
         chunks += TNL::max( roundUpDivision( segmentsSizes[ i ], chunkSize ), static_cast< Index >( 1 ) );
      return chunks;
   };
   // The smallest chunk size not smaller than `lower` for which the segments [first, last) fit into one slice.
   auto getMinimalChunkSize = [ & ]( Index first, Index last, Index lower ) -> Index
   {
      Index upper = lower;
      for( Index i = first; i < last; i++ )
         upper = TNL::max( upper, segmentsSizes[ i ] );
      // with chunk size `upper`, every segment occupies exactly one chunk
      while( lower < upper ) {
         const Index middle = lower + ( upper - lower ) / 2;
         if( getChunksCount( first, last, middle ) <= this->chunksInSlice )
            upper = middle;
         else
            lower = middle + 1;
      }
      return lower;
   };

   this->numberOfSlices = 0;
   Index first = 0;
   while( first < segmentsCount ) {
      Index chunkSize = TNL::max( roundUpDivision( segmentsSizes[ first ], this->chunksInSlice ), static_cast< Index >( 1 ) );
      std::int64_t elements = segmentsSizes[ first ];
      std::int64_t usedChunks = getChunksCount( first, first + 1, chunkSize );
      Index last = first + 1;
      while( last < segmentsCount && last - first < this->chunksInSlice && elements < desiredElementsInSlice ) {
         const Index segmentSize = segmentsSizes[ last ];
         Index newChunkSize = chunkSize;
         std::int64_t newUsedChunks = usedChunks + getChunksCount( last, last + 1, chunkSize );
         if( newUsedChunks > this->chunksInSlice ) {
            newChunkSize = getMinimalChunkSize( first, last + 1, chunkSize + 1 );
            newUsedChunks = getChunksCount( first, last + 1, newChunkSize );
         }
         const std::int64_t usedStorage = static_cast< std::int64_t >( newChunkSize ) * newUsedChunks;
         if( usedStorage > elements + segmentSize + paddingTolerance )
            break;
         chunkSize = newChunkSize;
         usedChunks = newUsedChunks;
         elements += segmentSize;
         last++;
      }
      TNL_ASSERT_LE( usedChunks, this->chunksInSlice, "" );
      this->slices[ this->numberOfSlices ].size = last - first;
      this->slices[ this->numberOfSlices ].firstSegment = first;
      this->slices[ this->numberOfSlices ].chunkSize = chunkSize;  // this is only temporary, it is finished in setSlice
      this->slices[ this->numberOfSlices ].pointer = 0;
      this->numberOfSlices++;
      first = last;
   }
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
template< typename SizesContainer >
bool
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::setSlice(
   SizesContainer& segmentsSizes,
   Index sliceIndex,
   Index& elementsToAllocation )
{
   /* Now, compute the number of chunks per each segment. resolveSliceSizes
    * stored the smallest chunk size for which all segments of the slice fit
    * into its chunks. Each segment gets the number of chunks it needs for this
    * chunk size (at least one), the remaining chunks are given to the longest
    * segments.
    */
   const Index sliceSize = this->slices[ sliceIndex ].size;
   const Index sliceBegin = this->slices[ sliceIndex ].firstSegment;
   const Index sliceEnd = sliceBegin + sliceSize;
   const Index chunkSize = this->slices[ sliceIndex ].chunkSize;
   TNL_ASSERT_GT( chunkSize, 0, "" );

   Index freeChunks = this->chunksInSlice;
   Index maxSegmentLength( segmentsSizes[ sliceBegin ] );
   for( Index i = sliceBegin; i < sliceEnd; i++ ) {
      const Index chunks = TNL::max( roundUpDivision( segmentsSizes[ i ], chunkSize ), static_cast< Index >( 1 ) );
      this->segmentToChunkMapping[ i ] = chunks;
      freeChunks -= chunks;
      if( maxSegmentLength < segmentsSizes[ i ] )
         maxSegmentLength = segmentsSizes[ i ];
   }
   TNL_ASSERT_GE( freeChunks, 0, "" );
   while( freeChunks )
      for( Index i = sliceBegin; i < sliceEnd && freeChunks; i++ )
         if( segmentsSizes[ i ] == maxSegmentLength ) {
            this->segmentToChunkMapping[ i ]++;
            freeChunks--;
         }

   // Compute the chunk size
   Index maxChunkInSlice = 0;
   for( Index i = sliceBegin; i < sliceEnd; i++ ) {
      TNL_ASSERT_NE( this->segmentToChunkMapping[ i ], 0, "" );
      maxChunkInSlice = TNL::max( maxChunkInSlice, roundUpDivision( segmentsSizes[ i ], this->segmentToChunkMapping[ i ] ) );
   }

   // Set up the slice info.
   this->slices[ sliceIndex ].chunkSize = maxChunkInSlice;
   this->slices[ sliceIndex ].pointer = elementsToAllocation;
   if( integerMultiplyOverflow( this->chunksInSlice, maxChunkInSlice )
       || integerAddOverflow( elementsToAllocation, this->chunksInSlice * maxChunkInSlice ) )
      throw( std::overflow_error(
         "ChunkedEllpack: overflow - the storage size required for the segments is larger "
         "than the maximal value of used index type." ) );
   elementsToAllocation += this->chunksInSlice * maxChunkInSlice;

   for( Index i = sliceBegin; i < sliceEnd; i++ )
      this->segmentToSliceMapping[ i ] = sliceIndex;

   for( Index i = sliceBegin; i < sliceEnd; i++ ) {
      this->segmentPointers[ i + 1 ] = maxChunkInSlice * segmentToChunkMapping[ i ];
      TNL_ASSERT_GE( this->segmentPointers[ i ], 0, "" );
      TNL_ASSERT_GE( this->segmentPointers[ i + 1 ], 0, "" );
   }

   // Finish the segment to chunk mapping by computing the prefix sum.
   for( Index j = sliceBegin + 1; j < sliceEnd; j++ )
      segmentToChunkMapping[ j ] += segmentToChunkMapping[ j - 1 ];
   return true;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization >
void
ChunkedEllpack< Device, Index, IndexAllocator, Organization >::setHeavySlices()
{
   std::vector< Index > heavy;
   std::vector< Index > offsets;
   Base::computeHeavySlices( this->slices.getConstView(), this->numberOfSlices, heavy, offsets );
   this->heavySlices = heavy;
   this->heavySliceBlockOffsets = offsets;
   this->heavyBlocksCount = offsets.back();
}

}  // namespace TNL::Algorithms::Segments
