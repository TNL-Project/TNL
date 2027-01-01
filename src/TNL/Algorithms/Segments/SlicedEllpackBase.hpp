// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <stdexcept>

#include <TNL/Algorithms/parallelFor.h>
#include <TNL/Containers/Vector.h>
#include <TNL/DiscreteMath.h>

#include "SlicedEllpackBase.h"

namespace TNL::Algorithms::Segments {

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
void
SlicedEllpackBase< Device, Index, Organization, SliceSize >::bind(
   IndexType size,
   IndexType storageSize,
   IndexType segmentsCount,
   OffsetsView sliceOffsets,
   OffsetsView sliceSegmentSizes,
   IndexType heavyBlocksCount,
   OffsetsView heavySlices,
   OffsetsView heavySliceBlockOffsets,
   IndexType lightSegmentSizeLimit )
{
   this->size = size;
   this->storageSize = storageSize;
   this->segmentsCount = segmentsCount;
   this->sliceOffsets.bind( std::move( sliceOffsets ) );
   this->sliceSegmentSizes.bind( std::move( sliceSegmentSizes ) );
   this->heavyBlocksCount = heavyBlocksCount;
   this->heavySlices.bind( std::move( heavySlices ) );
   this->heavySliceBlockOffsets.bind( std::move( heavySliceBlockOffsets ) );
   this->lightSegmentSizeLimit = lightSegmentSizeLimit;
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
SlicedEllpackBase< Device, Index, Organization, SliceSize >::SlicedEllpackBase(
   IndexType size,
   IndexType storageSize,
   IndexType segmentsCount,
   OffsetsView&& sliceOffsets,
   OffsetsView&& sliceSegmentSizes,
   IndexType heavyBlocksCount,
   OffsetsView&& heavySlices,
   OffsetsView&& heavySliceBlockOffsets,
   IndexType lightSegmentSizeLimit )
: size( size ),
  storageSize( storageSize ),
  segmentsCount( segmentsCount ),
  sliceOffsets( std::move( sliceOffsets ) ),
  sliceSegmentSizes( std::move( sliceSegmentSizes ) ),
  heavyBlocksCount( heavyBlocksCount ),
  heavySlices( std::move( heavySlices ) ),
  heavySliceBlockOffsets( std::move( heavySliceBlockOffsets ) ),
  lightSegmentSizeLimit( lightSegmentSizeLimit )
{}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getLightSegmentSizeLimit() const -> IndexType
{
   return this->lightSegmentSizeLimit;
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getHeavyBlocksCount() const -> IndexType
{
   return this->heavyBlocksCount;
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getHeavySlicesView() -> OffsetsView
{
   return this->heavySlices.getView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getHeavySlicesView() const -> ConstOffsetsView
{
   return this->heavySlices.getConstView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getHeavySliceBlockOffsetsView() -> OffsetsView
{
   return this->heavySliceBlockOffsets.getView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getHeavySliceBlockOffsetsView() const -> ConstOffsetsView
{
   return this->heavySliceBlockOffsets.getConstView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
void
SlicedEllpackBase< Device, Index, Organization, SliceSize >::computeHeavySlices(
   ConstOffsetsView sliceSegmentSizes,
   IndexType& lightSegmentSizeLimit,
   std::vector< IndexType >& heavySlices,
   std::vector< IndexType >& heavySliceBlockOffsets )
{
   // A heavy slice with the segment size `segmentSize` is reduced by
   // ceil( segmentSize / getHeavyPartSegmentSize() ) blocks on GPU.
   heavySlices.clear();
   heavySliceBlockOffsets.assign( 1, 0 );
   lightSegmentSizeLimit = getMaxLightSegmentSize();
   auto compute = [ & ]( const auto& sizesView )
   {
      if( sizesView.getSize() == 0 )
         return;
      // Splitting the slices pays off only for the slices much longer than the typical ones,
      // a matrix with uniformly long rows is reduced faster by the light kernels.
      // If no slice is longer than getMinHeavySegmentSize(), the light kernels reduce all
      // slices fast enough and the additional kernels for the heavy slices would only cost time.
      std::vector< IndexType > sizes( sizesView.getData(), sizesView.getData() + sizesView.getSize() );
      if( *std::max_element( sizes.begin(), sizes.end() ) <= getMinHeavySegmentSize() ) {
         lightSegmentSizeLimit = std::numeric_limits< IndexType >::max();
         return;
      }
      // The slices longer than getMinHeavySegmentSize() are always heavy, because when there are
      // only a few slices, e.g. for a matrix with few long rows, they would be reduced by too few blocks.
      auto median = sizes.begin() + sizes.size() / 2;
      std::nth_element( sizes.begin(), median, sizes.end() );
      const IndexType medianLimit = *median > getMinHeavySegmentSize() / getLightSegmentSizeMedianFactor()
                                     ? getMinHeavySegmentSize()
                                     : *median * getLightSegmentSizeMedianFactor();
      lightSegmentSizeLimit = std::max( lightSegmentSizeLimit, medianLimit );
      for( IndexType sliceIdx = 0; sliceIdx < sizesView.getSize(); sliceIdx++ ) {
         const IndexType segmentSize = sizesView[ sliceIdx ];
         if( segmentSize > lightSegmentSizeLimit ) {
            heavySlices.push_back( sliceIdx );
            heavySliceBlockOffsets.push_back(
               heavySliceBlockOffsets.back() + roundUpDivision( segmentSize, getHeavyPartSegmentSize() ) );
         }
      }
   };
   if constexpr( std::is_same_v< DeviceType, Devices::Host > || std::is_same_v< DeviceType, Devices::Sequential > )
      compute( sliceSegmentSizes );
   else {
      Containers::Vector< IndexType, Devices::Host, IndexType > hostSizes;
      hostSizes = sliceSegmentSizes;
      compute( hostSizes.getConstView() );
   }
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
void
SlicedEllpackBase< Device, Index, Organization, SliceSize >::updateHeavySlices()
{
   std::vector< IndexType > newHeavySlices;
   std::vector< IndexType > newHeavySliceBlockOffsets;
   IndexType newLimit = 0;
   computeHeavySlices( this->sliceSegmentSizes.getConstView(), newLimit, newHeavySlices, newHeavySliceBlockOffsets );
   if( newHeavySlices.empty() && this->heavySlices.getSize() == 0 ) {
      // the offsets are not used when there are no heavy slices
      this->heavyBlocksCount = 0;
      this->lightSegmentSizeLimit = newLimit;
      return;
   }
   if( static_cast< std::size_t >( this->heavySlices.getSize() ) != newHeavySlices.size()
       || static_cast< std::size_t >( this->heavySliceBlockOffsets.getSize() ) != newHeavySliceBlockOffsets.size() )
      throw std::runtime_error(
         "SlicedEllpack: the loaded segments have a different number of heavy slices than the view, "
         "load them into the segments instead of the view" );
   this->heavySlices =
      Containers::ArrayView< const IndexType, Devices::Host, IndexType >( newHeavySlices.data(), newHeavySlices.size() );
   this->heavySliceBlockOffsets = Containers::ArrayView< const IndexType, Devices::Host, IndexType >(
      newHeavySliceBlockOffsets.data(), newHeavySliceBlockOffsets.size() );
   this->heavyBlocksCount = newHeavySliceBlockOffsets.back();
   this->lightSegmentSizeLimit = newLimit;
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
std::string
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getSerializationType()
{
   return "SlicedEllpack< " + TNL::getSerializationType< IndexType >() + ", " + TNL::getSerializationType( Organization ) + ", "
        + std::to_string( SliceSize ) + " >";
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
std::string
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getSegmentsType()
{
   return ( getOrganization() == RowMajorOrder ? "RowMajor " : "ColumnMajor " ) + std::string( "SlicedEllpack " )
        + std::to_string( SliceSize );
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getSegmentCount() const -> IndexType
{
   return this->segmentsCount;
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getSegmentsCount() const -> IndexType
{
   return this->getSegmentCount();
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getSegmentSize( const IndexType segmentIdx ) const -> IndexType
{
   const Index sliceIdx = segmentIdx / SliceSize;
   TNL_ASSERT_LT( sliceIdx, this->sliceSegmentSizes.getSize(), "" );
   if constexpr( std::is_same_v< DeviceType, Devices::Host > ) {
      return this->sliceSegmentSizes[ sliceIdx ];
   }
   else {
#if defined( __CUDA_ARCH__ ) || defined( __HIP_DEVICE_COMPILE__ )
      return this->sliceSegmentSizes[ sliceIdx ];
#else
      return this->sliceSegmentSizes.getElement( sliceIdx );
#endif
   }
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getSize() const -> IndexType
{
   return this->getElementCount();
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getElementCount() const -> IndexType
{
   return this->size;
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getStorageSize() const -> IndexType
{
   return this->storageSize;
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getGlobalIndex( const Index segmentIdx, const Index localIdx )
   const -> IndexType
{
   const IndexType sliceIdx = segmentIdx / SliceSize;
   const IndexType segmentInSliceIdx = segmentIdx % SliceSize;
   IndexType sliceOffset;
   IndexType segmentSize;
   TNL_ASSERT_LT( sliceIdx, this->sliceOffsets.getSize(), "" );
   if constexpr( std::is_same_v< DeviceType, Devices::Host > ) {
      sliceOffset = this->sliceOffsets[ sliceIdx ];
      segmentSize = this->sliceSegmentSizes[ sliceIdx ];
   }
   else {
#if defined( __CUDA_ARCH__ ) || defined( __HIP_DEVICE_COMPILE__ )
      sliceOffset = this->sliceOffsets[ sliceIdx ];
      segmentSize = this->sliceSegmentSizes[ sliceIdx ];
#else
      sliceOffset = this->sliceOffsets.getElement( sliceIdx );
      segmentSize = this->sliceSegmentSizes.getElement( sliceIdx );
#endif
   }
   if constexpr( Organization == RowMajorOrder )
      return sliceOffset + segmentInSliceIdx * segmentSize + localIdx;
   else
      return sliceOffset + segmentInSliceIdx + SliceSize * localIdx;
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getSegmentView( const IndexType segmentIdx ) const
   -> SegmentViewType
{
   const IndexType sliceIdx = segmentIdx / SliceSize;
   const IndexType segmentInSliceIdx = segmentIdx % SliceSize;
   const IndexType& sliceOffset = this->sliceOffsets[ sliceIdx ];
   const IndexType& segmentSize = this->sliceSegmentSizes[ sliceIdx ];

   if constexpr( Organization == RowMajorOrder )
      return SegmentViewType( segmentIdx, sliceOffset + segmentInSliceIdx * segmentSize, segmentSize );
   else
      return SegmentViewType( segmentIdx, sliceOffset + segmentInSliceIdx, segmentSize, SliceSize );
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getSliceSegmentSizesView() -> OffsetsView
{
   return sliceSegmentSizes.getView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getSliceSegmentSizesView() const -> ConstOffsetsView
{
   return sliceSegmentSizes.getConstView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getSliceOffsetsView() -> OffsetsView
{
   return sliceOffsets.getView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
__cuda_callable__
auto
SlicedEllpackBase< Device, Index, Organization, SliceSize >::getSliceOffsetsView() const -> ConstOffsetsView
{
   return sliceOffsets.getConstView();
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
template< typename Function >
void
SlicedEllpackBase< Device, Index, Organization, SliceSize >::forElements( IndexType begin, IndexType end, Function&& function )
   const
{
   const auto sliceSegmentSizes_view = this->sliceSegmentSizes.getConstView();
   const auto sliceOffsets_view = this->sliceOffsets.getConstView();
   if constexpr( Organization == RowMajorOrder ) {
      auto l = [ = ] __cuda_callable__( const IndexType segmentIdx ) mutable
      {
         const IndexType sliceIdx = segmentIdx / SliceSize;
         const IndexType segmentInSliceIdx = segmentIdx % SliceSize;
         const IndexType segmentSize = sliceSegmentSizes_view[ sliceIdx ];
         const IndexType begin = sliceOffsets_view[ sliceIdx ] + segmentInSliceIdx * segmentSize;
         const IndexType end = begin + segmentSize;
         IndexType localIdx( 0 );
         for( IndexType globalIdx = begin; globalIdx < end; globalIdx++ ) {
            function( segmentIdx, localIdx++, globalIdx );
         }
      };
      Algorithms::parallelFor< Device >( begin, end, l );
   }
   else {
      auto l = [ = ] __cuda_callable__( const IndexType segmentIdx ) mutable
      {
         const IndexType sliceIdx = segmentIdx / SliceSize;
         const IndexType segmentInSliceIdx = segmentIdx % SliceSize;
         const IndexType begin = sliceOffsets_view[ sliceIdx ] + segmentInSliceIdx;
         const IndexType end = sliceOffsets_view[ sliceIdx + 1 ];
         IndexType localIdx( 0 );
         for( IndexType globalIdx = begin; globalIdx < end; globalIdx += SliceSize ) {
            function( segmentIdx, localIdx++, globalIdx );
         }
      };
      Algorithms::parallelFor< Device >( begin, end, l );
   }
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
template< typename Function >
void
SlicedEllpackBase< Device, Index, Organization, SliceSize >::forAllElements( Function&& function ) const
{
   this->forElements( 0, this->getSegmentCount(), function );
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
template< typename Array, typename Function >
void
SlicedEllpackBase< Device, Index, Organization, SliceSize >::forElements(
   const Array& segmentIndexes,
   Index begin,
   Index end,
   Function function ) const
{
   auto segmentIndexes_view = segmentIndexes.getConstView();
   const auto sliceSegmentSizes_view = this->sliceSegmentSizes.getConstView();
   const auto sliceOffsets_view = this->sliceOffsets.getConstView();
   if constexpr( Organization == RowMajorOrder ) {
      auto l = [ = ] __cuda_callable__( const IndexType idx ) mutable
      {
         const IndexType segmentIdx = segmentIndexes_view[ idx ];
         const IndexType sliceIdx = segmentIdx / SliceSize;
         const IndexType segmentInSliceIdx = segmentIdx % SliceSize;
         const IndexType segmentSize = sliceSegmentSizes_view[ sliceIdx ];
         const IndexType begin = sliceOffsets_view[ sliceIdx ] + segmentInSliceIdx * segmentSize;
         const IndexType end = begin + segmentSize;
         IndexType localIdx( 0 );
         for( IndexType globalIdx = begin; globalIdx < end; globalIdx++ ) {
            function( segmentIdx, localIdx++, globalIdx );
         }
      };
      Algorithms::parallelFor< Device >( begin, end, l );
   }
   else {
      auto l = [ = ] __cuda_callable__( const IndexType idx ) mutable
      {
         const IndexType segmentIdx = segmentIndexes_view[ idx ];
         const IndexType sliceIdx = segmentIdx / SliceSize;
         const IndexType segmentInSliceIdx = segmentIdx % SliceSize;
         const IndexType begin = sliceOffsets_view[ sliceIdx ] + segmentInSliceIdx;
         const IndexType end = sliceOffsets_view[ sliceIdx + 1 ];
         IndexType localIdx( 0 );
         for( IndexType globalIdx = begin; globalIdx < end; globalIdx += SliceSize ) {
            function( segmentIdx, localIdx++, globalIdx );
         }
      };
      Algorithms::parallelFor< Device >( begin, end, l );
   }
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
template< typename Array, typename Function >
void
SlicedEllpackBase< Device, Index, Organization, SliceSize >::forElements( const Array& segmentIndexes, Function function ) const
{
   this->forElements( segmentIndexes, 0, segmentIndexes.getSize(), function );
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
template< typename Condition, typename Function >
void
SlicedEllpackBase< Device, Index, Organization, SliceSize >::forElementsIf(
   IndexType begin,
   IndexType end,
   Condition condition,
   Function function ) const
{
   const auto sliceSegmentSizes_view = this->sliceSegmentSizes.getConstView();
   const auto sliceOffsets_view = this->sliceOffsets.getConstView();
   if constexpr( Organization == RowMajorOrder ) {
      auto l = [ = ] __cuda_callable__( const IndexType segmentIdx ) mutable
      {
         if( ! condition( segmentIdx ) )
            return;
         const IndexType sliceIdx = segmentIdx / SliceSize;
         const IndexType segmentInSliceIdx = segmentIdx % SliceSize;
         const IndexType segmentSize = sliceSegmentSizes_view[ sliceIdx ];
         const IndexType begin = sliceOffsets_view[ sliceIdx ] + segmentInSliceIdx * segmentSize;
         const IndexType end = begin + segmentSize;
         IndexType localIdx( 0 );
         for( IndexType globalIdx = begin; globalIdx < end; globalIdx++ ) {
            function( segmentIdx, localIdx++, globalIdx );
         }
      };
      Algorithms::parallelFor< Device >( begin, end, l );
   }
   else {
      auto l = [ = ] __cuda_callable__( const IndexType segmentIdx ) mutable
      {
         if( ! condition( segmentIdx ) )
            return;
         const IndexType sliceIdx = segmentIdx / SliceSize;
         const IndexType segmentInSliceIdx = segmentIdx % SliceSize;
         const IndexType begin = sliceOffsets_view[ sliceIdx ] + segmentInSliceIdx;
         const IndexType end = sliceOffsets_view[ sliceIdx + 1 ];
         IndexType localIdx( 0 );
         for( IndexType globalIdx = begin; globalIdx < end; globalIdx += SliceSize ) {
            function( segmentIdx, localIdx++, globalIdx );
         }
      };
      Algorithms::parallelFor< Device >( begin, end, l );
   }
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
template< typename Condition, typename Function >
void
SlicedEllpackBase< Device, Index, Organization, SliceSize >::forAllElementsIf( Condition condition, Function function ) const
{
   this->forElementsIf( 0, this->getSegmentCount(), condition, function );
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
template< typename Function >
void
SlicedEllpackBase< Device, Index, Organization, SliceSize >::forSegments( IndexType begin, IndexType end, Function&& function )
   const
{
   const auto& self = *this;
   auto f = [ = ] __cuda_callable__( IndexType segmentIdx ) mutable
   {
      auto segment = self.getSegmentView( segmentIdx );
      function( segment );
   };
   Algorithms::parallelFor< DeviceType >( begin, end, f );
}

template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
template< typename Function >
void
SlicedEllpackBase< Device, Index, Organization, SliceSize >::forAllSegments( Function&& function ) const
{
   this->forSegments( 0, this->getSegmentCount(), function );
}

}  // namespace TNL::Algorithms::Segments
