// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include "BiEllpackView.h"

namespace TNL::Algorithms::Segments {

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
BiEllpackView< Device, Index, Organization, WarpSize >::BiEllpackView(
   Index size,
   Index storageSize,
   typename Base::OffsetsView segmentsPermutation,
   typename Base::OffsetsView groupPointers,
   Index heavyBlocksCount,
   typename Base::OffsetsView heavyStrips,
   typename Base::OffsetsView heavyStripBlockOffsets,
   Index lightStripSizeLimit )
: Base(
     size,
     storageSize,
     std::move( segmentsPermutation ),
     std::move( groupPointers ),
     heavyBlocksCount,
     std::move( heavyStrips ),
     std::move( heavyStripBlockOffsets ),
     lightStripSizeLimit )
{}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
void
BiEllpackView< Device, Index, Organization, WarpSize >::bind( BiEllpackView view )
{
   this->size = view.size;
   this->storageSize = view.storageSize;
   this->segmentsPermutation.bind( std::move( view.segmentsPermutation ) );
   this->groupPointers.bind( std::move( view.groupPointers ) );
   this->heavyBlocksCount = view.heavyBlocksCount;
   this->heavyStrips.bind( std::move( view.heavyStrips ) );
   this->heavyStripBlockOffsets.bind( std::move( view.heavyStripBlockOffsets ) );
   this->lightStripSizeLimit = view.lightStripSizeLimit;
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
typename BiEllpackView< Device, Index, Organization, WarpSize >::ViewType
BiEllpackView< Device, Index, Organization, WarpSize >::getView()
{
   return { this->getElementCount(),
            this->getStorageSize(),
            this->getSegmentsPermutationView(),
            this->getGroupPointersView(),
            this->getHeavyBlocksCount(),
            this->getHeavyStripsView(),
            this->getHeavyStripBlockOffsetsView(),
            this->getLightStripSizeLimit() };
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackView< Device, Index, Organization, WarpSize >::getConstView() const -> ConstViewType
{
   return { this->getElementCount(),
            this->getStorageSize(),
            this->getSegmentsPermutationView(),
            this->getGroupPointersView(),
            this->getHeavyBlocksCount(),
            this->getHeavyStripsView(),
            this->getHeavyStripBlockOffsetsView(),
            this->getLightStripSizeLimit() };
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
void
BiEllpackView< Device, Index, Organization, WarpSize >::save( File& file ) const
{
   file.save( &this->size );
   file.save( &this->storageSize );
   file << this->segmentsPermutation << this->groupPointers;
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
void
BiEllpackView< Device, Index, Organization, WarpSize >::load( File& file )
{
   file.load( &this->size );
   file.load( &this->storageSize );
   file >> this->segmentsPermutation >> this->groupPointers;
   this->updateHeavyStrips();
}

}  // namespace TNL::Algorithms::Segments
