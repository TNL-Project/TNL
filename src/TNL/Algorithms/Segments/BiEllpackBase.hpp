// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <stdexcept>

#include <TNL/Algorithms/parallelFor.h>
#include <TNL/Containers/Vector.h>
#include <TNL/DiscreteMath.h>

#include "BiEllpackBase.h"
#include "detail/BiEllpack.h"

namespace TNL::Algorithms::Segments {

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
void
BiEllpackBase< Device, Index, Organization, WarpSize >::bind(
   IndexType size,
   IndexType storageSize,
   OffsetsView segmentsPermutation,
   OffsetsView groupPointers,
   IndexType heavyBlocksCount,
   OffsetsView heavyStrips,
   OffsetsView heavyStripBlockOffsets )
{
   this->size = size;
   this->storageSize = storageSize;
   this->segmentsPermutation.bind( std::move( segmentsPermutation ) );
   this->groupPointers.bind( std::move( groupPointers ) );
   this->heavyBlocksCount = heavyBlocksCount;
   this->heavyStrips.bind( std::move( heavyStrips ) );
   this->heavyStripBlockOffsets.bind( std::move( heavyStripBlockOffsets ) );
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
BiEllpackBase< Device, Index, Organization, WarpSize >::BiEllpackBase(
   IndexType size,
   IndexType storageSize,
   OffsetsView segmentsPermutation,
   OffsetsView groupPointers,
   IndexType heavyBlocksCount,
   OffsetsView heavyStrips,
   OffsetsView heavyStripBlockOffsets,
   IndexType lightStripSizeLimit )
: size( size ),
  storageSize( storageSize ),
  segmentsPermutation( std::move( segmentsPermutation ) ),
  groupPointers( std::move( groupPointers ) ),
  heavyBlocksCount( heavyBlocksCount ),
  heavyStrips( std::move( heavyStrips ) ),
  heavyStripBlockOffsets( std::move( heavyStripBlockOffsets ) ),
  lightStripSizeLimit( lightStripSizeLimit )
{}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getLightStripSizeLimit() const -> IndexType
{
   return lightStripSizeLimit;
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
std::string
BiEllpackBase< Device, Index, Organization, WarpSize >::getSerializationType()
{
   return "BiEllpack< " + TNL::getSerializationType< IndexType >() + ", " + TNL::getSerializationType( Organization ) + ", "
        + std::to_string( WarpSize ) + " >";
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
std::string
BiEllpackBase< Device, Index, Organization, WarpSize >::getSegmentsType()
{
   return "BiEllpack";
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getSegmentCount() const -> IndexType
{
   return this->segmentsPermutation.getSize();
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getSegmentsCount() const -> IndexType
{
   return this->getSegmentCount();
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getSegmentSize( IndexType segmentIdx ) const -> IndexType
{
   if constexpr( std::is_same_v< DeviceType, Devices::GPU > ) {
#if defined( __CUDA_ARCH__ ) || defined( __HIP_DEVICE_COMPILE__ )
      return detail::BiEllpack< IndexType, DeviceType, Organization, WarpSize >::getSegmentSizeDirect(
         segmentsPermutation, groupPointers, segmentIdx );
#else
      return detail::BiEllpack< IndexType, DeviceType, Organization, WarpSize >::getSegmentSize(
         segmentsPermutation, groupPointers, segmentIdx );
#endif
   }
   else {
      return detail::BiEllpack< IndexType, DeviceType, Organization, WarpSize >::getSegmentSizeDirect(
         segmentsPermutation, groupPointers, segmentIdx );
   }
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getSize() const -> IndexType
{
   return this->getElementCount();
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getElementCount() const -> IndexType
{
   return this->size;
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getStorageSize() const -> IndexType
{
   return this->storageSize;
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getGlobalIndex( Index segmentIdx, Index localIdx ) const -> IndexType
{
   if constexpr( std::is_same_v< DeviceType, Devices::GPU > ) {
#if defined( __CUDA_ARCH__ ) || defined( __HIP_DEVICE_COMPILE__ )
      return detail::BiEllpack< IndexType, DeviceType, Organization, WarpSize >::getGlobalIndexDirect(
         segmentsPermutation, groupPointers, segmentIdx, localIdx );
#else
      return detail::BiEllpack< IndexType, DeviceType, Organization, WarpSize >::getGlobalIndex(
         segmentsPermutation, groupPointers, segmentIdx, localIdx );
#endif
   }
   else {
      return detail::BiEllpack< IndexType, DeviceType, Organization, WarpSize >::getGlobalIndexDirect(
         segmentsPermutation, groupPointers, segmentIdx, localIdx );
   }
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getSegmentView( IndexType segmentIdx ) const -> SegmentViewType
{
   if constexpr( std::is_same_v< DeviceType, Devices::GPU > ) {
#if defined( __CUDA_ARCH__ ) || defined( __HIP_DEVICE_COMPILE__ )
      return detail::BiEllpack< IndexType, DeviceType, Organization, WarpSize >::getSegmentViewDirect(
         segmentsPermutation, groupPointers, segmentIdx );
#else
      return detail::BiEllpack< IndexType, DeviceType, Organization, WarpSize >::getSegmentView(
         segmentsPermutation, groupPointers, segmentIdx );
#endif
   }
   else {
      return detail::BiEllpack< IndexType, DeviceType, Organization, WarpSize >::getSegmentViewDirect(
         segmentsPermutation, groupPointers, segmentIdx );
   }
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getSegmentsPermutationView() -> OffsetsView
{
   return segmentsPermutation.getView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getSegmentsPermutationView() const -> ConstOffsetsView
{
   return segmentsPermutation.getConstView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getGroupPointersView() -> OffsetsView
{
   return groupPointers.getView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getGroupPointersView() const -> ConstOffsetsView
{
   return groupPointers.getConstView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getHeavyBlocksCount() const -> IndexType
{
   return heavyBlocksCount;
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getHeavyStripsView() -> OffsetsView
{
   return heavyStrips.getView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getHeavyStripsView() const -> ConstOffsetsView
{
   return heavyStrips.getConstView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getHeavyStripBlockOffsetsView() -> OffsetsView
{
   return heavyStripBlockOffsets.getView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getHeavyStripBlockOffsetsView() const -> ConstOffsetsView
{
   return heavyStripBlockOffsets.getConstView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
void
BiEllpackBase< Device, Index, Organization, WarpSize >::computeHeavyStrips(
   ConstOffsetsView groupPointers,
   IndexType& lightStripSizeLimit,
   std::vector< IndexType >& heavyStrips,
   std::vector< IndexType >& heavyStripBlockOffsets )
{
   // A heavy strip with `stripSize` elements is reduced by
   // ceil( stripSize / getHeavyPartStripSize() ) blocks on GPU.
   // Only the reduction of the column-major organization supports it.
   heavyStrips.clear();
   heavyStripBlockOffsets.assign( 1, 0 );
   lightStripSizeLimit = std::numeric_limits< IndexType >::max();
   if constexpr( Organization == ColumnMajorOrder ) {
      if( groupPointers.getSize() == 0 )
         return;
      auto compute = [ & ]( const auto& groupPointersView )
      {
         constexpr IndexType groupsInStrip = getLogWarpSize() + 1;
         const IndexType strips = ( groupPointersView.getSize() - 1 ) / groupsInStrip;
         if( strips == 0 )
            return;
         std::vector< IndexType > stripSizes( strips );
         for( IndexType strip = 0; strip < strips; strip++ )
            stripSizes[ strip ] =
               groupPointersView[ ( strip + 1 ) * groupsInStrip ] - groupPointersView[ strip * groupsInStrip ];
         // Splitting the strips pays off only for the strips much larger than the typical ones.
         // If no strip is larger than getMinHeavyStripSize(), the light kernel reduces all
         // strips fast enough and the additional kernels for the heavy strips would only cost time.
         if( *std::max_element( stripSizes.begin(), stripSizes.end() ) <= getMinHeavyStripSize() )
            return;
         // The strips larger than getMinHeavyStripSize() are always heavy, because when there are
         // only a few strips, e.g. for a matrix with few long rows, they would be reduced by too few warps.
         std::vector< IndexType > sortedSizes( stripSizes );
         auto median = sortedSizes.begin() + sortedSizes.size() / 2;
         std::nth_element( sortedSizes.begin(), median, sortedSizes.end() );
         const IndexType medianLimit = *median > getMinHeavyStripSize() / getLightStripSizeMedianFactor()
                                        ? getMinHeavyStripSize()
                                        : *median * getLightStripSizeMedianFactor();
         lightStripSizeLimit = std::max( getMaxLightStripSize(), medianLimit );
         for( IndexType strip = 0; strip < strips; strip++ ) {
            const IndexType stripSize = stripSizes[ strip ];
            if( stripSize > lightStripSizeLimit ) {
               heavyStrips.push_back( strip );
               heavyStripBlockOffsets.push_back(
                  heavyStripBlockOffsets.back() + roundUpDivision( stripSize, getHeavyPartStripSize() ) );
            }
         }
      };
      if constexpr( std::is_same_v< DeviceType, Devices::Host > || std::is_same_v< DeviceType, Devices::Sequential > )
         compute( groupPointers );
      else {
         Containers::Vector< IndexType, Devices::Host, IndexType > hostGroupPointers;
         hostGroupPointers = groupPointers;
         compute( hostGroupPointers.getConstView() );
      }
   }
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
void
BiEllpackBase< Device, Index, Organization, WarpSize >::updateHeavyStrips()
{
   std::vector< IndexType > newHeavyStrips;
   std::vector< IndexType > newHeavyStripBlockOffsets;
   IndexType newLimit = 0;
   computeHeavyStrips( this->groupPointers.getConstView(), newLimit, newHeavyStrips, newHeavyStripBlockOffsets );
   if( newHeavyStrips.empty() && this->heavyStrips.getSize() == 0 ) {
      // the offsets are not used when there are no heavy strips
      this->heavyBlocksCount = 0;
      this->lightStripSizeLimit = newLimit;
      return;
   }
   if( static_cast< std::size_t >( this->heavyStrips.getSize() ) != newHeavyStrips.size()
       || static_cast< std::size_t >( this->heavyStripBlockOffsets.getSize() ) != newHeavyStripBlockOffsets.size() )
      throw std::runtime_error(
         "BiEllpack: the loaded segments have a different number of heavy strips than the view, "
         "load them into the segments instead of the view" );
   this->heavyStrips =
      Containers::ArrayView< const IndexType, Devices::Host, IndexType >( newHeavyStrips.data(), newHeavyStrips.size() );
   this->heavyStripBlockOffsets = Containers::ArrayView< const IndexType, Devices::Host, IndexType >(
      newHeavyStripBlockOffsets.data(), newHeavyStripBlockOffsets.size() );
   this->heavyBlocksCount = newHeavyStripBlockOffsets.back();
   this->lightStripSizeLimit = newLimit;
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getVirtualSegments() const -> IndexType
{
   return this->getVirtualSegments( this->getSegmentCount() );
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
__cuda_callable__
auto
BiEllpackBase< Device, Index, Organization, WarpSize >::getVirtualSegments( IndexType segmentsCount ) const -> IndexType
{
   if( segmentsCount % getWarpSize() != 0 )
      return segmentsCount + getWarpSize() - ( segmentsCount % getWarpSize() );
   return segmentsCount;
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
template< typename Function >
void
BiEllpackBase< Device, Index, Organization, WarpSize >::forElements( IndexType begin, IndexType end, Function&& function ) const
{
   const auto segmentsPermutationView = this->segmentsPermutation.getConstView();
   const auto groupPointersView = this->groupPointers.getConstView();
   auto work = [ segmentsPermutationView, groupPointersView, function ] __cuda_callable__( IndexType segmentIdx ) mutable
   {
      const IndexType strip = segmentIdx / getWarpSize();
      const IndexType firstGroupInStrip = strip * ( getLogWarpSize() + 1 );
      const IndexType segmentStripPerm = segmentsPermutationView[ segmentIdx ] - strip * getWarpSize();
      const IndexType groupsCount =
         detail::BiEllpack< IndexType, DeviceType, Organization, getWarpSize() >::getActiveGroupsCountDirect(
            segmentsPermutationView, segmentIdx );
      IndexType groupHeight = getWarpSize();
      IndexType localIdx = 0;
      for( IndexType groupIdx = firstGroupInStrip; groupIdx < firstGroupInStrip + groupsCount; groupIdx++ ) {
         IndexType groupOffset = groupPointersView[ groupIdx ];
         const IndexType groupSize = groupPointersView[ groupIdx + 1 ] - groupOffset;
         if( groupSize ) {
            const IndexType groupWidth = groupSize / groupHeight;
            for( IndexType i = 0; i < groupWidth; i++ ) {
               if constexpr( Organization == RowMajorOrder ) {
                  function( segmentIdx, localIdx, groupOffset + segmentStripPerm * groupWidth + i );
               }
               else {
                  function( segmentIdx, localIdx, groupOffset + segmentStripPerm + i * groupHeight );
               }
               localIdx++;
            }
         }
         groupHeight /= 2;
      }
   };
   Algorithms::parallelFor< DeviceType >( begin, end, work );
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
template< typename Function >
void
BiEllpackBase< Device, Index, Organization, WarpSize >::forAllElements( Function&& function ) const
{
   this->forElements( 0, this->getSegmentCount(), function );
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
template< typename Array, typename Function >
void
BiEllpackBase< Device, Index, Organization, WarpSize >::forElements(
   const Array& segmentIndexes,
   Index begin,
   Index end,
   Function function ) const
{
   const auto segmentsPermutationView = this->segmentsPermutation.getConstView();
   const auto groupPointersView = this->groupPointers.getConstView();
   auto segmentIndexesView = segmentIndexes.getConstView();
   auto work =
      [ segmentIndexesView, segmentsPermutationView, groupPointersView, function ] __cuda_callable__( IndexType idx ) mutable
   {
      const IndexType segmentIdx = segmentIndexesView[ idx ];
      const IndexType strip = segmentIdx / getWarpSize();
      const IndexType firstGroupInStrip = strip * ( getLogWarpSize() + 1 );
      const IndexType segmentStripPerm = segmentsPermutationView[ segmentIdx ] - strip * getWarpSize();
      const IndexType groupsCount =
         detail::BiEllpack< IndexType, DeviceType, Organization, getWarpSize() >::getActiveGroupsCountDirect(
            segmentsPermutationView, segmentIdx );
      IndexType groupHeight = getWarpSize();
      IndexType localIdx = 0;
      for( IndexType groupIdx = firstGroupInStrip; groupIdx < firstGroupInStrip + groupsCount; groupIdx++ ) {
         IndexType groupOffset = groupPointersView[ groupIdx ];
         const IndexType groupSize = groupPointersView[ groupIdx + 1 ] - groupOffset;
         if( groupSize ) {
            const IndexType groupWidth = groupSize / groupHeight;
            for( IndexType i = 0; i < groupWidth; i++ ) {
               if constexpr( Organization == RowMajorOrder ) {
                  function( segmentIdx, localIdx, groupOffset + segmentStripPerm * groupWidth + i );
               }
               else {
                  function( segmentIdx, localIdx, groupOffset + segmentStripPerm + i * groupHeight );
               }
               localIdx++;
            }
         }
         groupHeight /= 2;
      }
   };
   Algorithms::parallelFor< DeviceType >( begin, end, work );
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
template< typename Array, typename Function >
void
BiEllpackBase< Device, Index, Organization, WarpSize >::forElements( const Array& segmentIndexes, Function function ) const
{
   this->forElements( segmentIndexes, 0, segmentIndexes.getSize(), function );
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
template< typename Condition, typename Function >
void
BiEllpackBase< Device, Index, Organization, WarpSize >::forElementsIf(
   IndexType begin,
   IndexType end,
   Condition condition,
   Function function ) const
{
   const auto segmentsPermutationView = this->segmentsPermutation.getConstView();
   const auto groupPointersView = this->groupPointers.getConstView();
   auto work =
      [ segmentsPermutationView, groupPointersView, condition, function ] __cuda_callable__( IndexType segmentIdx ) mutable
   {
      if( ! condition( segmentIdx ) )
         return;
      const IndexType strip = segmentIdx / getWarpSize();
      const IndexType firstGroupInStrip = strip * ( getLogWarpSize() + 1 );
      const IndexType segmentStripPerm = segmentsPermutationView[ segmentIdx ] - strip * getWarpSize();
      const IndexType groupsCount =
         detail::BiEllpack< IndexType, DeviceType, Organization, getWarpSize() >::getActiveGroupsCountDirect(
            segmentsPermutationView, segmentIdx );
      IndexType groupHeight = getWarpSize();
      IndexType localIdx = 0;
      for( IndexType groupIdx = firstGroupInStrip; groupIdx < firstGroupInStrip + groupsCount; groupIdx++ ) {
         IndexType groupOffset = groupPointersView[ groupIdx ];
         const IndexType groupSize = groupPointersView[ groupIdx + 1 ] - groupOffset;
         if( groupSize ) {
            const IndexType groupWidth = groupSize / groupHeight;
            for( IndexType i = 0; i < groupWidth; i++ ) {
               if constexpr( Organization == RowMajorOrder ) {
                  function( segmentIdx, localIdx, groupOffset + segmentStripPerm * groupWidth + i );
               }
               else {
                  function( segmentIdx, localIdx, groupOffset + segmentStripPerm + i * groupHeight );
               }
               localIdx++;
            }
         }
         groupHeight /= 2;
      }
   };
   Algorithms::parallelFor< DeviceType >( begin, end, work );
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
template< typename Condition, typename Function >
void
BiEllpackBase< Device, Index, Organization, WarpSize >::forAllElementsIf( Condition condition, Function function ) const
{
   this->forElementsIf( 0, this->getSegmentCount(), condition, function );
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
template< typename Function >
void
BiEllpackBase< Device, Index, Organization, WarpSize >::forSegments( IndexType begin, IndexType end, Function&& function ) const
{
   const auto& self = *this;
   auto f = [ = ] __cuda_callable__( IndexType segmentIdx ) mutable
   {
      auto segment = self.getSegmentView( segmentIdx );
      function( segment );
   };
   TNL::Algorithms::parallelFor< DeviceType >( begin, end, f );
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
template< typename Function >
void
BiEllpackBase< Device, Index, Organization, WarpSize >::forAllSegments( Function&& function ) const
{
   this->forSegments( 0, this->getSegmentCount(), function );
}

template< typename Device, typename Index, ElementsOrganization Organization, int WarpSize >
void
BiEllpackBase< Device, Index, Organization, WarpSize >::printStructure( std::ostream& str ) const
{
   const IndexType stripsCount = roundUpDivision( this->getElementCount(), static_cast< IndexType >( getWarpSize() ) );
   for( IndexType stripIdx = 0; stripIdx < stripsCount; stripIdx++ ) {
      str << "Strip: " << stripIdx << '\n';
      const IndexType firstGroupIdx = stripIdx * ( getLogWarpSize() + 1 );
      const IndexType lastGroupIdx = firstGroupIdx + getLogWarpSize() + 1;
      IndexType groupHeight = getWarpSize();
      for( IndexType groupIdx = firstGroupIdx; groupIdx < lastGroupIdx; groupIdx++ ) {
         const IndexType groupSize = groupPointers.getElement( groupIdx + 1 ) - groupPointers.getElement( groupIdx );
         const IndexType groupWidth = groupSize / groupHeight;
         str << "\tGroup: " << groupIdx << " size = " << groupSize << " width = " << groupWidth << " height = " << groupHeight
             << " offset = " << groupPointers.getElement( groupIdx ) << '\n';
         groupHeight /= 2;
      }
   }
}

}  // namespace TNL::Algorithms::Segments
