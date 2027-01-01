// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include "SlicedEllpackView.h"

namespace TNL::Algorithms::Segments {

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
SlicedEllpackView< Device, Index, Organization, SliceSize >::SlicedEllpackView(
   Index size,
   Index alignedSize,
   Index segmentsCount,
   typename Base::OffsetsView sliceOffsets,
   typename Base::OffsetsView sliceSegmentSizes,
   Index heavyBlocksCount,
   typename Base::OffsetsView heavySlices,
   typename Base::OffsetsView heavySliceBlockOffsets,
   Index lightSegmentSizeLimit )
: Base(
     size,
     alignedSize,
     segmentsCount,
     std::move( sliceOffsets ),
     std::move( sliceSegmentSizes ),
     heavyBlocksCount,
     std::move( heavySlices ),
     std::move( heavySliceBlockOffsets ),
     lightSegmentSizeLimit )
{}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
void
SlicedEllpackView< Device, Index, Organization, SliceSize >::bind( SlicedEllpackView view )
{
   Base::bind(
      view.getElementCount(),
      view.getStorageSize(),
      view.getSegmentCount(),
      view.getSliceOffsetsView(),
      view.getSliceSegmentSizesView(),
      view.getHeavyBlocksCount(),
      view.getHeavySlicesView(),
      view.getHeavySliceBlockOffsetsView(),
      view.getLightSegmentSizeLimit() );
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
typename SlicedEllpackView< Device, Index, Organization, SliceSize >::ViewType
SlicedEllpackView< Device, Index, Organization, SliceSize >::getView()
{
   return { this->getElementCount(),          this->getStorageSize(),
            this->getSegmentCount(),          this->getSliceOffsetsView(),
            this->getSliceSegmentSizesView(), this->getHeavyBlocksCount(),
            this->getHeavySlicesView(),       this->getHeavySliceBlockOffsetsView(),
            this->getLightSegmentSizeLimit() };
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackView< Device, Index, Organization, SliceSize >::getConstView() const -> ConstViewType
{
   return { this->getElementCount(),          this->getStorageSize(),
            this->getSegmentCount(),          this->getSliceOffsetsView(),
            this->getSliceSegmentSizesView(), this->getHeavyBlocksCount(),
            this->getHeavySlicesView(),       this->getHeavySliceBlockOffsetsView(),
            this->getLightSegmentSizeLimit() };
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
void
SlicedEllpackView< Device, Index, Organization, SliceSize >::save( File& file ) const
{
   file.save( &this->size );
   file.save( &this->storageSize );
   file.save( &this->segmentsCount );
   file << this->sliceOffsets;
   file << this->sliceSegmentSizes;
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
void
SlicedEllpackView< Device, Index, Organization, SliceSize >::load( File& file )
{
   file.load( &this->size );
   file.load( &this->storageSize );
   file.load( &this->segmentsCount );
   file >> this->sliceOffsets;
   file >> this->sliceSegmentSizes;
   this->updateHeavySlices();
}

}  // namespace TNL::Algorithms::Segments
