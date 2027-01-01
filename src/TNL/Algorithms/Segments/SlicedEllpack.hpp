// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <limits>
#include <stdexcept>
#include <vector>

#include <TNL/Algorithms/reduce.h>
#include <TNL/Algorithms/scan.h>
#include <TNL/Algorithms/SegmentsReductionKernels/EllpackKernel.h>
#include <TNL/DiscreteMath.h>

#include "Ellpack.h"
#include "SlicedEllpack.h"
#include "reduce.h"

namespace TNL::Algorithms::Segments {

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::SlicedEllpack( const SlicedEllpack& segments )
: sliceOffsets( segments.sliceOffsets ),
  sliceSegmentSizes( segments.sliceSegmentSizes ),
  heavySlices( segments.heavySlices ),
  heavySliceBlockOffsets( segments.heavySliceBlockOffsets )
{
   this->lightSegmentSizeLimit = segments.getLightSegmentSizeLimit();
   this->bindBase( segments.getElementCount(), segments.getStorageSize(), segments.getSegmentCount() );
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
template< typename SizesContainer, std::enable_if_t< IsArrayType< SizesContainer >::value, bool > >
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::SlicedEllpack( const SizesContainer& segmentsSizes )
{
   this->setSegmentsSizes( segmentsSizes );
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
template< typename ListIndex >
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::SlicedEllpack(
   const std::initializer_list< ListIndex >& segmentsSizes )
{
   this->setSegmentsSizes( OffsetsContainer( segmentsSizes ) );
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >&
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::operator=( const SlicedEllpack& segments )
{
   this->sliceOffsets = segments.sliceOffsets;
   this->sliceSegmentSizes = segments.sliceSegmentSizes;
   this->heavySlices = segments.heavySlices;
   this->heavySliceBlockOffsets = segments.heavySliceBlockOffsets;
   this->lightSegmentSizeLimit = segments.getLightSegmentSizeLimit();
   this->bindBase( segments.getElementCount(), segments.getStorageSize(), segments.getSegmentCount() );
   return *this;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >&
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::operator=( SlicedEllpack&& segments ) noexcept( false )
{
   this->sliceOffsets = std::move( segments.sliceOffsets );
   this->sliceSegmentSizes = std::move( segments.sliceSegmentSizes );
   this->heavySlices = std::move( segments.heavySlices );
   this->heavySliceBlockOffsets = std::move( segments.heavySliceBlockOffsets );
   this->lightSegmentSizeLimit = segments.getLightSegmentSizeLimit();
   this->bindBase( segments.getElementCount(), segments.getStorageSize(), segments.getSegmentCount() );
   return *this;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
template< typename Device_, typename Index_, typename IndexAllocator_, ElementsOrganization Organization_ >
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >&
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::operator=(
   const SlicedEllpack< Device_, Index_, IndexAllocator_, Organization_, SliceSize >& segments )
{
   this->sliceOffsets = segments.getSliceOffsetsView();
   this->sliceSegmentSizes = segments.getSliceSegmentSizesView();
   this->heavySlices = segments.getHeavySlicesView();
   this->heavySliceBlockOffsets = segments.getHeavySliceBlockOffsetsView();
   this->lightSegmentSizeLimit = segments.getLightSegmentSizeLimit();
   this->bindBase( segments.getElementCount(), segments.getStorageSize(), segments.getSegmentCount() );
   return *this;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
typename SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::ViewType
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::getView()
{
   return { this->getElementCount(),          this->getStorageSize(),
            this->getSegmentCount(),          this->getSliceOffsetsView(),
            this->getSliceSegmentSizesView(), this->getHeavyBlocksCount(),
            this->getHeavySlicesView(),       this->getHeavySliceBlockOffsetsView(),
            this->getLightSegmentSizeLimit() };
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
auto
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::getConstView() const -> ConstViewType
{
   return { this->getElementCount(),          this->getStorageSize(),
            this->getSegmentCount(),          this->getSliceOffsetsView(),
            this->getSliceSegmentSizesView(), this->getHeavyBlocksCount(),
            this->getHeavySlicesView(),       this->getHeavySliceBlockOffsetsView(),
            this->getLightSegmentSizeLimit() };
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
template< typename SizesHolder >
void
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::setSegmentsSizes( const SizesHolder& sizes )
{
   const Index slicesCount = roundUpDivision( sizes.getSize(), static_cast< Index >( Base::getSliceSize() ) );
   this->sliceOffsets.setSize( slicesCount + 1 );
   this->sliceOffsets = 0;
   this->sliceSegmentSizes.setSize( slicesCount );
   Ellpack< Device, Index, IndexAllocator, RowMajorOrder > ellpack;
   ellpack.setSegmentsSizes( slicesCount, SliceSize );

   const Index size = sizes.getSize();
   const auto sizes_view = sizes.getConstView();
   auto slices_view = this->sliceOffsets.getView();
   auto slice_segment_size_view = this->sliceSegmentSizes.getView();
   auto fetch = [ = ] __cuda_callable__( Index segmentIdx, Index localIdx, Index globalIdx ) -> Index
   {
      if( globalIdx < size )
         return sizes_view[ globalIdx ];
      return 0;
   };
   // The storage sizes of the slices saturate at the maximal value of the index
   // type instead of overflowing, so the overflow can be detected for any index
   // type, including std::int64_t.
   auto keep = [ = ] __cuda_callable__( Index i, Index res ) mutable
   {
      slices_view[ i ] = saturatingMultiply( res, static_cast< Index >( SliceSize ) );
      slice_segment_size_view[ i ] = res;
   };
   reduceAllSegments( ellpack, fetch, TNL::Max{}, keep );

   // The storage size is the sum of the sizes of the slices. The last element
   // of sliceOffsets is zero, so the whole array can be reduced. The sum
   // saturates as well, so it equals the maximal value of the index type if
   // any slice saturated or if the sum itself overflows.
   auto saturatingPlus = [] __cuda_callable__( Index a, Index b ) -> Index
   {
      return saturatingAdd( a, b );
   };
   const Index storageSize = Algorithms::reduce( this->sliceOffsets, saturatingPlus, static_cast< Index >( 0 ) );
   if( storageSize == std::numeric_limits< Index >::max() )
      throw( std::overflow_error(
         "SlicedEllpack: overflow - the storage size required for the segments is larger "
         "than the maximal value of used index type." ) );
   Algorithms::inplaceExclusiveScan( this->sliceOffsets );

   this->setHeavySlices();
   this->bindBase( sum( sizes ), this->sliceOffsets.getElement( slicesCount ), sizes.getSize() );
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
void
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::reset()
{
   this->sliceOffsets.reset();
   this->sliceSegmentSizes.reset();
   this->heavySlices.reset();
   this->heavySliceBlockOffsets.reset();
   this->lightSegmentSizeLimit = std::numeric_limits< Index >::max();
   this->bindBase( 0, 0, 0 );
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
void
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::save( File& file ) const
{
   file.save( &this->size );
   file.save( &this->storageSize );
   file.save( &this->segmentsCount );
   file << this->sliceOffsets;
   file << this->sliceSegmentSizes;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
void
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::load( File& file )
{
   file.load( &this->size );
   file.load( &this->storageSize );
   file.load( &this->segmentsCount );
   file >> this->sliceOffsets;
   file >> this->sliceSegmentSizes;

   this->setHeavySlices();
   this->bindBase( this->size, this->storageSize, this->segmentsCount );
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
void
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::setHeavySlices()
{
   std::vector< Index > heavy;
   std::vector< Index > offsets;
   Base::computeHeavySlices( this->sliceSegmentSizes.getConstView(), this->lightSegmentSizeLimit, heavy, offsets );
   this->heavySlices = heavy;
   this->heavySliceBlockOffsets = offsets;
}

template< typename Device, typename Index, typename IndexAllocator, ElementsOrganization Organization, int SliceSize >
void
SlicedEllpack< Device, Index, IndexAllocator, Organization, SliceSize >::bindBase(
   Index size,
   Index storageSize,
   Index segmentsCount )
{
   // the number of the blocks reducing the heavy slices is the last offset of their blocks
   const Index heavyBlocksCount = this->heavySliceBlockOffsets.getSize() > 0
                                   ? this->heavySliceBlockOffsets.getElement( this->heavySliceBlockOffsets.getSize() - 1 )
                                   : 0;
   Base::bind(
      size,
      storageSize,
      segmentsCount,
      this->sliceOffsets.getView(),
      this->sliceSegmentSizes.getView(),
      heavyBlocksCount,
      this->heavySlices.getView(),
      this->heavySliceBlockOffsets.getView(),
      this->lightSegmentSizeLimit );
}

}  // namespace TNL::Algorithms::Segments
