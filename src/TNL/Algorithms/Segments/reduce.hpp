// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

#include <TNL/Containers/Array.h>
#include <TNL/Algorithms/reduce.h>
#include "reduce.h"
#include "detail/ReducingOperations.h"  // IWYU pragma: keep

namespace TNL::Algorithms::Segments {

template< typename Segments, typename Fetch, typename Reduction, typename ResultStorer, typename Value >
static void
reduceAllSegments(
   const Segments& segments,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   const Value& identity,
   LaunchConfiguration launchConfig )
{
   using IndexType = Segments::IndexType;
   reduceSegments(
      segments,
      static_cast< IndexType >( 0 ),
      segments.getSegmentCount(),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      identity,
      launchConfig );
}

template< typename Segments, typename Fetch, typename Reduction, typename ResultStorer >
static void
reduceAllSegments(
   const Segments& segments,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   LaunchConfiguration launchConfig )
{
   using IndexType = Segments::IndexType;
   using Value = detail::FetchLambdaAdapter< typename Segments::IndexType, Fetch >::ReturnType;
   reduceSegments(
      segments,
      static_cast< IndexType >( 0 ),
      segments.getSegmentCount(),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      std::decay_t< Reduction >::template getIdentity< Value >(),
      launchConfig );
}

template<
   typename Segments,
   typename IndexBegin,
   typename IndexEnd,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
static void
reduceSegments(
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   const Value& identity,
   LaunchConfiguration launchConfig )
{
   detail::ReducingOperations< typename Segments::ConstViewType >::reduceSegments(
      segments.getConstView(),
      begin,
      end,
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      identity,
      launchConfig );
}

template< typename Segments, typename IndexBegin, typename IndexEnd, typename Fetch, typename Reduction, typename ResultStorer >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
static void
reduceSegments(
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   LaunchConfiguration launchConfig )
{
   using Value = detail::FetchLambdaAdapter< typename Segments::IndexType, Fetch >::ReturnType;
   detail::ReducingOperations< typename Segments::ConstViewType >::reduceSegments(
      segments.getConstView(),
      begin,
      end,
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      std::decay_t< Reduction >::template getIdentity< Value >(),
      launchConfig );
}

template< typename Segments, typename Array, typename Fetch, typename Reduction, typename ResultStorer, typename Value >
   requires( IsArrayType< Array >::value )
static void
reduceSegments(
   const Segments& segments,
   const Array& segmentIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   const Value& identity,
   LaunchConfiguration launchConfig )
{
   detail::ReducingOperations< typename Segments::ConstViewType >::reduceSegmentsWithSegmentIndexes(
      segments.getConstView(),
      segmentIndexes,
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      identity,
      launchConfig );
}

template< typename Segments, typename Array, typename Fetch, typename Reduction, typename ResultStorer >
   requires( IsArrayType< Array >::value )
static void
reduceSegments(
   const Segments& segments,
   const Array& segmentIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   LaunchConfiguration launchConfig )
{
   using Value = detail::FetchLambdaAdapter< typename Segments::IndexType, Fetch >::ReturnType;
   detail::ReducingOperations< typename Segments::ConstViewType >::reduceSegmentsWithSegmentIndexes(
      segments.getConstView(),
      segmentIndexes,
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      std::decay_t< Reduction >::template getIdentity< Value >(),
      launchConfig );
}

template< typename Segments, typename Condition, typename Fetch, typename Reduction, typename ResultStorer, typename Value >
static Segments::IndexType
reduceAllSegmentsIf(
   const Segments& segments,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   const Value& identity,
   LaunchConfiguration launchConfig )
{
   using IndexType = Segments::IndexType;
   return reduceSegmentsIf(
      segments,
      static_cast< IndexType >( 0 ),
      segments.getSegmentCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      identity,
      launchConfig );
}

template< typename Segments, typename Condition, typename Fetch, typename Reduction, typename ResultStorer >
static Segments::IndexType
reduceAllSegmentsIf(
   const Segments& segments,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   LaunchConfiguration launchConfig )
{
   using IndexType = Segments::IndexType;
   using Value = detail::FetchLambdaAdapter< typename Segments::IndexType, Fetch >::ReturnType;
   return reduceSegmentsIf(
      segments,
      static_cast< IndexType >( 0 ),
      segments.getSegmentCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      std::decay_t< Reduction >::template getIdentity< Value >(),
      launchConfig );
}

template<
   typename Segments,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
static Segments::IndexType
reduceSegmentsIf(
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   const Value& identity,
   LaunchConfiguration launchConfig )
{
   return detail::ReducingOperations< typename Segments::ConstViewType >::reduceSegmentsIf(
      segments.getConstView(),
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      identity,
      launchConfig );
}

template<
   typename Segments,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename ResultStorer >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
static Segments::IndexType
reduceSegmentsIf(
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   LaunchConfiguration launchConfig )
{
   using Value = detail::FetchLambdaAdapter< typename Segments::IndexType, Fetch >::ReturnType;
   return reduceSegmentsIf(
      segments.getConstView(),
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      std::decay_t< Reduction >::template getIdentity< Value >(),
      launchConfig );
}

template< typename Segments, typename Fetch, typename Reduction, typename ResultStorer, typename Value >
static void
reduceAllSegmentsWithArgument(
   const Segments& segments,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   const Value& identity,
   LaunchConfiguration launchConfig )
{
   using IndexType = Segments::IndexType;
   reduceSegmentsWithArgument(
      segments,
      static_cast< IndexType >( 0 ),
      segments.getSegmentCount(),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      identity,
      launchConfig );
}

template< typename Segments, typename Fetch, typename Reduction, typename ResultStorer >
static void
reduceAllSegmentsWithArgument(
   const Segments& segments,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   LaunchConfiguration launchConfig )
{
   using IndexType = Segments::IndexType;
   using Value = detail::FetchLambdaAdapter< typename Segments::IndexType, Fetch >::ReturnType;
   reduceSegmentsWithArgument(
      segments,
      static_cast< IndexType >( 0 ),
      segments.getSegmentCount(),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      std::decay_t< Reduction >::template getIdentity< Value >(),
      launchConfig );
}

template<
   typename Segments,
   typename IndexBegin,
   typename IndexEnd,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
static void
reduceSegmentsWithArgument(
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   const Value& identity,
   LaunchConfiguration launchConfig )
{
   detail::ReducingOperations< typename Segments::ConstViewType >::reduceSegmentsWithArgument(
      segments.getConstView(),
      begin,
      end,
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      identity,
      launchConfig );
}

template< typename Segments, typename IndexBegin, typename IndexEnd, typename Fetch, typename Reduction, typename ResultStorer >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
static void
reduceSegmentsWithArgument(
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   LaunchConfiguration launchConfig )
{
   using Value = detail::FetchLambdaAdapter< typename Segments::IndexType, Fetch >::ReturnType;
   detail::ReducingOperations< typename Segments::ConstViewType >::reduceSegmentsWithArgument(
      segments.getConstView(),
      begin,
      end,
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      std::decay_t< Reduction >::template getIdentity< Value >(),
      launchConfig );
}

template< typename Segments, typename Array, typename Fetch, typename Reduction, typename ResultStorer, typename Value >
   requires( IsArrayType< Array >::value )
static void
reduceSegmentsWithArgument(
   const Segments& segments,
   const Array& segmentIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   const Value& identity,
   LaunchConfiguration launchConfig )
{
   detail::ReducingOperations< typename Segments::ConstViewType >::reduceSegmentsWithSegmentIndexesAndArgument(
      segments.getConstView(),
      segmentIndexes,
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      identity,
      launchConfig );
}

template< typename Segments, typename Array, typename Fetch, typename Reduction, typename ResultStorer >
   requires( IsArrayType< Array >::value )
static void
reduceSegmentsWithArgument(
   const Segments& segments,
   const Array& segmentIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   LaunchConfiguration launchConfig )
{
   using Value = detail::FetchLambdaAdapter< typename Segments::IndexType, Fetch >::ReturnType;
   detail::ReducingOperations< typename Segments::ConstViewType >::reduceSegmentsWithSegmentIndexesAndArgument(
      segments.getConstView(),
      segmentIndexes,
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      std::decay_t< Reduction >::template getIdentity< Value >(),
      launchConfig );
}

template< typename Segments, typename Condition, typename Fetch, typename Reduction, typename ResultStorer, typename Value >
static Segments::IndexType
reduceAllSegmentsWithArgumentIf(
   const Segments& segments,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   const Value& identity,
   LaunchConfiguration launchConfig )
{
   using IndexType = Segments::IndexType;
   return reduceSegmentsWithArgumentIf(
      segments,
      static_cast< IndexType >( 0 ),
      segments.getSegmentCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      identity,
      launchConfig );
}

template< typename Segments, typename Condition, typename Fetch, typename Reduction, typename ResultStorer >
static Segments::IndexType
reduceAllSegmentsWithArgumentIf(
   const Segments& segments,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   LaunchConfiguration launchConfig )
{
   using IndexType = Segments::IndexType;
   using Value = detail::FetchLambdaAdapter< typename Segments::IndexType, Fetch >::ReturnType;
   return reduceSegmentsWithArgumentIf(
      segments,
      static_cast< IndexType >( 0 ),
      segments.getSegmentCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      std::decay_t< Reduction >::template getIdentity< Value >(),
      launchConfig );
}

template<
   typename Segments,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename ResultStorer,
   typename Value >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
static Segments::IndexType
reduceSegmentsWithArgumentIf(
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   const Value& identity,
   LaunchConfiguration launchConfig )
{
   return detail::ReducingOperations< typename Segments::ConstViewType >::reduceSegmentsWithArgumentIf(
      segments.getConstView(),
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      identity,
      launchConfig );
}

template<
   typename Segments,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename ResultStorer >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
static Segments::IndexType
reduceSegmentsWithArgumentIf(
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   ResultStorer&& storer,
   LaunchConfiguration launchConfig )
{
   using Value = detail::FetchLambdaAdapter< typename Segments::IndexType, Fetch >::ReturnType;
   return reduceSegmentsWithArgumentIf(
      segments.getConstView(),
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      std::forward< Reduction >( reduction ),
      std::forward< ResultStorer >( storer ),
      std::decay_t< Reduction >::template getIdentity< Value >(),
      launchConfig );
}

template<
   typename Segments,
   typename SegmentFetch,
   typename SegmentReduction,
   typename FinalFetch,
   typename FinalReduction,
   typename SegmentsReductionValue,
   typename FinalReductionValue >
static FinalReductionValue
reduceAll(
   const Segments& segments,
   SegmentFetch&& segmentFetch,
   SegmentReduction&& segmentReduction,
   FinalFetch&& finalFetch,
   FinalReduction&& finalReduction,
   const SegmentsReductionValue& segmentsReductionIdentity,
   const FinalReductionValue& finalReductionIdentity,
   LaunchConfiguration launchConfig )
{
   return reduce(
      segments,
      static_cast< Segments::IndexType >( 0 ),
      segments.getSegmentCount(),
      std::forward< SegmentFetch >( segmentFetch ),
      std::forward< SegmentReduction >( segmentReduction ),
      std::forward< FinalFetch >( finalFetch ),
      std::forward< FinalReduction >( finalReduction ),
      segmentsReductionIdentity,
      finalReductionIdentity,
      launchConfig );
}

template< typename Segments, typename SegmentFetch, typename SegmentReduction, typename FinalFetch, typename FinalReduction >
static detail::FetchLambdaAdapter< typename Segments::IndexType, FinalFetch >::ReturnType
reduceAll(
   const Segments& segments,
   SegmentFetch&& segmentFetch,
   SegmentReduction&& segmentReduction,
   FinalFetch&& finalFetch,
   FinalReduction&& finalReduction,
   LaunchConfiguration launchConfig )
{
   using SegmentValue = detail::FetchLambdaAdapter< typename Segments::IndexType, SegmentFetch >::ReturnType;
   using FinalValue = detail::FetchLambdaAdapter< typename Segments::IndexType, FinalFetch >::ReturnType;
   return reduce(
      segments,
      static_cast< Segments::IndexType >( 0 ),
      segments.getSegmentCount(),
      std::forward< SegmentFetch >( segmentFetch ),
      std::forward< SegmentReduction >( segmentReduction ),
      std::forward< FinalFetch >( finalFetch ),
      std::forward< FinalReduction >( finalReduction ),
      std::decay_t< SegmentReduction >::template getIdentity< SegmentValue >(),
      std::decay_t< FinalReduction >::template getIdentity< FinalValue >(),
      launchConfig );
}

template<
   typename Segments,
   typename IndexBegin,
   typename IndexEnd,
   typename SegmentFetch,
   typename SegmentReduction,
   typename FinalFetch,
   typename FinalReduction,
   typename SegmentsReductionValue,
   typename FinalReductionValue >
   requires( isSegments_v< Segments > )
static FinalReductionValue
reduce(
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   SegmentFetch&& segmentFetch,
   SegmentReduction&& segmentReduction,
   FinalFetch&& finalFetch,
   FinalReduction&& finalReduction,
   const SegmentsReductionValue& segmentsReductionIdentity,
   const FinalReductionValue& finalReductionIdentity,
   LaunchConfiguration launchConfig )
{
   using IndexType = Segments::IndexType;
   using DeviceType = Segments::DeviceType;

   if( end <= begin )
      return finalReductionIdentity;

   // Allocate array for segment results
   Containers::Vector< SegmentsReductionValue, DeviceType, IndexType > segmentResults( end - begin );
   auto segmentResultsView = segmentResults.getView();

   // First reduce within segments
   reduceSegments(
      segments,
      begin,
      end,
      std::forward< SegmentFetch >( segmentFetch ),
      std::forward< SegmentReduction >( segmentReduction ),
      [ begin, segmentResultsView ] __cuda_callable__( IndexType segmentIdx, const SegmentsReductionValue& value ) mutable
      {
         segmentResultsView[ segmentIdx - begin ] = value;
      },
      segmentsReductionIdentity,
      launchConfig );

   // Then reduce segment results using the result fetch and reduction
   return TNL::Algorithms::reduce< DeviceType >(
      static_cast< IndexType >( 0 ),
      segmentResults.getSize(),
      [ segmentResultsView, finalFetch ] __cuda_callable__( IndexType idx ) mutable
      {
         return finalFetch( segmentResultsView[ idx ] );
      },
      std::forward< FinalReduction >( finalReduction ),
      finalReductionIdentity );
}

template<
   typename Segments,
   typename IndexBegin,
   typename IndexEnd,
   typename SegmentFetch,
   typename SegmentReduction,
   typename FinalFetch,
   typename FinalReduction >
   requires( isSegments_v< Segments > )
static detail::FetchLambdaAdapter< typename Segments::IndexType, SegmentFetch >::ReturnType
reduce(
   const Segments& segments,
   IndexBegin begin,
   IndexEnd end,
   SegmentFetch&& segmentFetch,
   SegmentReduction&& segmentReduction,
   FinalFetch&& finalFetch,
   FinalReduction&& finalReduction,
   LaunchConfiguration launchConfig )
{
   using SegmentValue = detail::FetchLambdaAdapter< typename Segments::IndexType, SegmentFetch >::ReturnType;
   using FinalValue = detail::FetchLambdaAdapter< typename Segments::IndexType, FinalFetch >::ReturnType;
   return reduce(
      segments,
      begin,
      end,
      std::forward< SegmentFetch >( segmentFetch ),
      std::forward< SegmentReduction >( segmentReduction ),
      std::forward< FinalFetch >( finalFetch ),
      std::forward< FinalReduction >( finalReduction ),
      std::decay_t< SegmentReduction >::template getIdentity< SegmentValue >(),
      std::decay_t< FinalReduction >::template getIdentity< FinalValue >(),
      launchConfig );
}

}  // namespace TNL::Algorithms::Segments
