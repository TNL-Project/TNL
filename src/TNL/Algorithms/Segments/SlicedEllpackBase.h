// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <limits>
#include <type_traits>
#include <vector>

#include <TNL/Containers/VectorView.h>

#include "ElementsOrganization.h"
#include "SegmentView.h"

namespace TNL::Algorithms::Segments {

/**
 * \brief `SlicedEllpackBase` serves as a base class for \ref TNL::Algorithms::Segments::SlicedEllpack and \ref
 * TNL::Algorithms::Segments::SlicedEllpackView.
 *
 * \tparam Device is type of device where the segments will be operating.
 * \tparam Index is type for indexing of the elements managed by the segments.
 * \tparam Organization is the organization of the elements in the segments—either row-major or column-major order.
 * \tparam SliceSize is the size of each slice.
 */
template< typename Device, typename Index, ElementsOrganization Organization, int SliceSize >
class SlicedEllpackBase
{
public:
   //! \brief The device where the segments are operating.
   using DeviceType = Device;

   //! \brief The type used for indexing of segments elements.
   using IndexType = std::remove_const_t< Index >;

   //! \brief The type for representing the vector view with segment offsets.
   using OffsetsView = Containers::VectorView< Index, DeviceType, IndexType >;

   //! \brief The type for representing the constant vector view with segment
   //! offsets.
   using ConstOffsetsView = typename OffsetsView::ConstViewType;

   //! \brief Accessor type for one particular segment.
   using SegmentViewType = SegmentView< IndexType, Organization >;

   //! \brief Returns the size of each slice.
   [[nodiscard]] static constexpr int
   getSliceSize()
   {
      return SliceSize;
   }

   //! \brief Returns the data layout.
   [[nodiscard]] static constexpr ElementsOrganization
   getOrganization()
   {
      return Organization;
   }

   //! \brief This function denotes that the SlicedEllpack format use padding elements.
   [[nodiscard]] static constexpr bool
   havePadding()
   {
      return true;
   }

   //! \brief Default constructor with no parameters to create empty segments view.
   __cuda_callable__
   SlicedEllpackBase() = default;

   //! \brief Copy constructor.
   __cuda_callable__
   SlicedEllpackBase( const SlicedEllpackBase& ) = default;

   //! \brief Move constructor.
   __cuda_callable__
   SlicedEllpackBase( SlicedEllpackBase&& ) noexcept = default;

   //! \brief Constructor that initializes segments based on all necessary data.
   __cuda_callable__
   SlicedEllpackBase(
      IndexType size,
      IndexType storageSize,
      IndexType segmentsCount,
      OffsetsView&& sliceOffsets,
      OffsetsView&& sliceSegmentSizes,
      IndexType heavyBlocksCount = 0,
      OffsetsView&& heavySlices = OffsetsView(),
      OffsetsView&& heavySliceBlockOffsets = OffsetsView(),
      IndexType lightSegmentSizeLimit = std::numeric_limits< IndexType >::max() );

   //! \brief Copy-assignment operator.
   SlicedEllpackBase&
   operator=( const SlicedEllpackBase& ) = delete;

   //! \brief Move-assignment operator.
   SlicedEllpackBase&
   operator=( SlicedEllpackBase&& ) = delete;

   /**
    * \brief Returns string with the serialization type.
    *
    * \par Example
    * \include Algorithms/Segments/SegmentsExample_getSerializationType.cpp
    * \par Output
    * \include SegmentsExample_getSerializationType.out
    */
   [[nodiscard]] static std::string
   getSerializationType();

   /**
    * \brief Returns string with the segments type.
    *
    * \par Example
    * \include Algorithms/Segments/SegmentsExample_getSegmentsType.cpp
    * \par Output
    * \include SegmentsExample_getSegmentsType.out
    */
   [[nodiscard]] static std::string
   getSegmentsType();

   //! \brief Returns the number of segments.
   [[nodiscard]] __cuda_callable__
   IndexType
   getSegmentCount() const;

   //! \brief Returns the number of segments. Deprecated, use getSegmentCount().
   [[deprecated( "Use getSegmentCount() instead." )]] [[nodiscard]] __cuda_callable__
   IndexType
   getSegmentsCount() const;

   //! \brief Returns the size of a particular segment denoted by `segmentIdx`.
   [[nodiscard]] __cuda_callable__
   IndexType
   getSegmentSize( IndexType segmentIdx ) const;

   //! \brief Returns the number of elements managed by all segments.
   [[deprecated( "Use getElementCount() instead." )]] [[nodiscard]] __cuda_callable__
   IndexType
   getSize() const;

   //! \brief Returns the number of elements managed by all segments.
   [[nodiscard]] __cuda_callable__
   IndexType
   getElementCount() const;

   //! \brief Returns number of elements that needs to be allocated by a
   //! container connected to this segments.
   [[nodiscard]] __cuda_callable__
   IndexType
   getStorageSize() const;

   /**
    * \brief Computes the global index of an element managed by the segments.
    *
    * The global index serves as a reference to the element within its container.
    *
    * \param segmentIdx The index of the segment containing the element.
    * \param localIdx The local index of the element within the segment.
    * \return The global index of the element.
    */
   [[nodiscard]] __cuda_callable__
   IndexType
   getGlobalIndex( Index segmentIdx, Index localIdx ) const;

   /**
    * \brief Returns a segment view (i.e., a segment accessor) for the specified segment index.
    *
    * \param segmentIdx The index of the requested segment.
    * \return The segment view of the specified segment.
    *
    * \par Example
    * \include Algorithms/Segments/SegmentsExample_getSegmentView.cpp
    * \par Output
    * \include SegmentsExample_getSegmentView.out
    */
   [[nodiscard]] __cuda_callable__
   SegmentViewType
   getSegmentView( IndexType segmentIdx ) const;

   //! \brief Returns a modifiable vector view with the segment sizes in particular slices.
   [[nodiscard]] __cuda_callable__
   OffsetsView
   getSliceSegmentSizesView();

   //! \brief Returns a constant vector view with the segment sizes in particular slices.
   [[nodiscard]] __cuda_callable__
   ConstOffsetsView
   getSliceSegmentSizesView() const;

   //! \brief Returns a modifiable vector view with the offsets of particular slices.
   [[nodiscard]] __cuda_callable__
   OffsetsView
   getSliceOffsetsView();

   //! \brief Returns a constant vector view with the offsets of particular slices.
   [[nodiscard]] __cuda_callable__
   ConstOffsetsView
   getSliceOffsetsView() const;

   /**
    * \brief Returns the smallest limit of the segment size of the light slices, see \ref getLightSegmentSizeLimit.
    */
   [[nodiscard]] __cuda_callable__
   static constexpr IndexType
   getMaxLightSegmentSize()
   {
      return 128;
   }

   //! \brief Returns the number of the local indexes of a heavy slice reduced by one block on GPU.
   [[nodiscard]] __cuda_callable__
   static constexpr IndexType
   getHeavyPartSegmentSize()
   {
      return 256;
   }

   /**
    * \brief Returns the factor of the median segment size of the slices defining the light slices,
    * see \ref getLightSegmentSizeLimit.
    */
   [[nodiscard]] __cuda_callable__
   static constexpr IndexType
   getLightSegmentSizeMedianFactor()
   {
      return 8;
   }

   /**
    * \brief Returns the segment size which the longest slice must exceed to make any slice heavy,
    * see \ref getLightSegmentSizeLimit.
    */
   [[nodiscard]] __cuda_callable__
   static constexpr IndexType
   getMinHeavySegmentSize()
   {
      return 1024;
   }

   /**
    * \brief Returns the largest segment size of a slice which is reduced by a single block on GPU.
    *
    * The slices with longer segments, the heavy slices, are reduced by several blocks,
    * each of them reducing a contiguous range of the local indexes of all segments of the slice.
    * The limit is the larger of \ref getMaxLightSegmentSize and \ref getLightSegmentSizeMedianFactor
    * times the median segment size of the slices, but at most \ref getMinHeavySegmentSize,
    * so that only the slices much longer than the typical ones and the very long slices are heavy. It is the maximal value of
    * the index type, i.e. there are no heavy slices, when no slice is longer than \ref getMinHeavySegmentSize or when the
    * segments were not set up by \ref SlicedEllpack.
    */
   [[nodiscard]] __cuda_callable__
   IndexType
   getLightSegmentSizeLimit() const;

   //! \brief Returns the number of GPU blocks reducing the heavy slices, see \ref getLightSegmentSizeLimit.
   [[nodiscard]] __cuda_callable__
   IndexType
   getHeavyBlocksCount() const;

   //! \brief Returns a view of the indexes of the heavy slices, see \ref getLightSegmentSizeLimit.
   [[nodiscard]] __cuda_callable__
   OffsetsView
   getHeavySlicesView();

   //! \brief Returns a constant view of the indexes of the heavy slices, see \ref getLightSegmentSizeLimit.
   [[nodiscard]] __cuda_callable__
   ConstOffsetsView
   getHeavySlicesView() const;

   /**
    * \brief Returns a view of the offsets of the blocks reducing the heavy slices.
    *
    * The heavy slice `getHeavySlicesView()[ i ]` is reduced by the blocks
    * `getHeavySliceBlockOffsetsView()[ i ]`, ..., `getHeavySliceBlockOffsetsView()[ i + 1 ] - 1`.
    */
   [[nodiscard]] __cuda_callable__
   OffsetsView
   getHeavySliceBlockOffsetsView();

   //! \brief Returns a constant view of the offsets of the blocks reducing the heavy slices.
   [[nodiscard]] __cuda_callable__
   ConstOffsetsView
   getHeavySliceBlockOffsetsView() const;

   template< typename Function >
   void
   forElements( IndexType begin, IndexType end, Function&& function ) const;

   template< typename Function >
   [[deprecated( "Use TNL::Algorithms::Segments::forElements instead" )]] void
   forAllElements( Function&& function ) const;

   template< typename Array, typename Function >
   [[deprecated( "Use TNL::Algorithms::Segments::forElements instead" )]] void
   forElements( const Array& segmentIndexes, Index begin, Index end, Function function ) const;

   template< typename Array, typename Function >
   [[deprecated( "Use TNL::Algorithms::Segments::forElements instead" )]] void
   forElements( const Array& segmentIndexes, Function function ) const;

   template< typename Condition, typename Function >
   [[deprecated( "Use TNL::Algorithms::Segments::forElementsIf instead" )]] void
   forElementsIf( IndexType begin, IndexType end, Condition condition, Function function ) const;

   template< typename Condition, typename Function >
   [[deprecated( "Use TNL::Algorithms::Segments::forAllElementsIf instead" )]] void
   forAllElementsIf( Condition condition, Function function ) const;

   template< typename Function >
   [[deprecated( "Use TNL::Algorithms::Segments::forSegments instead" )]] void
   forSegments( IndexType begin, IndexType end, Function&& function ) const;

   template< typename Function >
   [[deprecated( "Use TNL::Algorithms::Segments::forAllSegments instead" )]] void
   forAllSegments( Function&& function ) const;

protected:
   IndexType size = 0;
   IndexType storageSize = 0;
   IndexType segmentsCount = 0;

   OffsetsView sliceOffsets;
   OffsetsView sliceSegmentSizes;

   //! \brief The number of GPU blocks reducing the heavy slices.
   IndexType heavyBlocksCount = 0;

   //! \brief Indexes of the slices with segments longer than \ref getLightSegmentSizeLimit.
   OffsetsView heavySlices;

   //! \brief Offsets of the GPU blocks reducing the heavy slices.
   OffsetsView heavySliceBlockOffsets;

   //! \brief The largest segment size of the light slices, see \ref getLightSegmentSizeLimit.
   IndexType lightSegmentSizeLimit = std::numeric_limits< IndexType >::max();

   /**
    * \brief Computes the limit of the segment size of the light slices, the indexes of the heavy slices
    * and the offsets of the GPU blocks reducing them.
    */
   static void
   computeHeavySlices(
      ConstOffsetsView sliceSegmentSizes,
      IndexType& lightSegmentSizeLimit,
      std::vector< IndexType >& heavySlices,
      std::vector< IndexType >& heavySliceBlockOffsets );

   /**
    * \brief Recomputes the heavy slices in place after the slices were changed, e.g. loaded by a view.
    *
    * \throws std::runtime_error if the new number of heavy slices differs, since
    * the arrays of heavy slices cannot be resized in place.
    */
   void
   updateHeavySlices();

   /**
    * \brief Re-initializes the internal attributes of the base class.
    *
    * Note that this function is `protected` to ensure that the user cannot
    * modify the base class of segments. For the same reason, in future code
    * development we also need to make sure that all non-const functions in
    * the base class return by value and not by reference.
    */
   __cuda_callable__
   void
   bind(
      IndexType size,
      IndexType storageSize,
      IndexType segmentsCount,
      OffsetsView sliceOffsets,
      OffsetsView sliceSegmentSizes,
      IndexType heavyBlocksCount,
      OffsetsView heavySlices,
      OffsetsView heavySliceBlockOffsets,
      IndexType lightSegmentSizeLimit );
};

}  // namespace TNL::Algorithms::Segments

#include "SlicedEllpackBase.hpp"
#include "print.h"  // IWYU pragma: keep
