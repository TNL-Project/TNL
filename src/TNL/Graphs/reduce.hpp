// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

#include "reduce.h"
#include "detail/ReductionOperations.h"

namespace TNL::Graphs {
template< typename Graph, typename Fetch, typename Reduction, typename Store, typename FetchValue >
void
reduceAllVertices(
   Graph& graph,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   reduceVertices(
      graph,
      0,
      graph.getVertexCount(),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Fetch, typename Reduction, typename Store, typename FetchValue >
void
reduceAllVertices(
   const Graph& graph,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using IndexType = Graph::IndexType;
   reduceVertices(
      graph,
      static_cast< IndexType >( 0 ),
      graph.getVertexCount(),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Fetch, typename Reduction, typename Store >
void
reduceAllVertices(
   Graph& graph,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using IndexType = Graph::IndexType;
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVertices(
      graph,
      static_cast< IndexType >( 0 ),
      graph.getVertexCount(),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename Fetch, typename Reduction, typename Store >
void
reduceAllVertices(
   const Graph& graph,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using IndexType = Graph::IndexType;
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVertices(
      graph,
      static_cast< IndexType >( 0 ),
      graph.getVertexCount(),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Fetch,
   typename Reduction,
   typename Store,
   typename FetchValue >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
reduceVertices(
   Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   auto graph_view = graph.getView();
   detail::ReductionOperations< typename Graph::ViewType >::reduceVertices(
      graph_view,
      begin,
      end,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Fetch,
   typename Reduction,
   typename Store,
   typename FetchValue >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
reduceVertices(
   const Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::ReductionOperations< typename Graph::ConstViewType >::reduceVertices(
      graph.getConstView(),
      begin,
      end,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename IndexBegin, typename IndexEnd, typename Fetch, typename Reduction, typename Store >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
reduceVertices(
   Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVertices(
      graph,
      begin,
      end,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename IndexBegin, typename IndexEnd, typename Fetch, typename Reduction, typename Store >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
reduceVertices(
   const Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVertices(
      graph,
      begin,
      end,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename Array, typename Fetch, typename Reduction, typename Store, typename FetchValue >
   requires( IsArrayType< Array >::value )
void
reduceVertices(
   Graph& graph,
   const Array& vertexIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   auto graph_view = graph.getView();
   detail::ReductionOperations< typename Graph::ViewType >::reduceVertices(
      graph_view,
      vertexIndexes,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Array, typename Fetch, typename Reduction, typename Store, typename FetchValue >
   requires( IsArrayType< Array >::value )
void
reduceVertices(
   const Graph& graph,
   const Array& vertexIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::ReductionOperations< typename Graph::ConstViewType >::reduceVertices(
      graph.getConstView(),
      vertexIndexes,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Array, typename Fetch, typename Reduction, typename Store >
   requires( IsArrayType< Array >::value )
void
reduceVertices(
   Graph& graph,
   const Array& vertexIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVertices(
      graph,
      vertexIndexes,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename Array, typename Fetch, typename Reduction, typename Store >
   requires( IsArrayType< Array >::value )
void
reduceVertices(
   const Graph& graph,
   const Array& vertexIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVertices(
      graph.getConstView(),
      vertexIndexes,
      0,
      vertexIndexes.getSize(),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename Condition, typename Fetch, typename Reduction, typename Store, typename FetchValue >
Graph::IndexType
reduceAllVerticesIf(
   Graph& graph,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   return reduceVerticesIf(
      graph,
      static_cast< decltype( graph.getVertexCount() ) >( 0 ),
      graph.getVertexCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Condition, typename Fetch, typename Reduction, typename Store, typename FetchValue >
Graph::IndexType
reduceAllVerticesIf(
   const Graph& graph,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   return reduceVerticesIf(
      graph,
      static_cast< decltype( graph.getVertexCount() ) >( 0 ),
      graph.getVertexCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Condition, typename Fetch, typename Reduction, typename Store >
Graph::IndexType
reduceAllVerticesIf(
   Graph& graph,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   return reduceVerticesIf(
      graph,
      static_cast< decltype( graph.getVertexCount() ) >( 0 ),
      graph.getVertexCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename Condition, typename Fetch, typename Reduction, typename Store >
Graph::IndexType
reduceAllVerticesIf(
   const Graph& graph,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   return reduceVerticesIf(
      graph,
      static_cast< decltype( graph.getVertexCount() ) >( 0 ),
      graph.getVertexCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename Store,
   typename FetchValue >
Graph::IndexType
reduceVerticesIf(
   Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   auto graph_view = graph.getView();
   return detail::ReductionOperations< typename Graph::ViewType >::reduceVerticesIf(
      graph_view,
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename Store,
   typename FetchValue >
Graph::IndexType
reduceVerticesIf(
   const Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   return detail::ReductionOperations< typename Graph::ConstViewType >::reduceVerticesIf(
      graph.getConstView(),
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename Store >
Graph::IndexType
reduceVerticesIf(
   Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   return reduceVerticesIf(
      graph,
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename Store >
Graph::IndexType
reduceVerticesIf(
   const Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   return reduceVerticesIf(
      graph,
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename Fetch, typename Reduction, typename Store, typename FetchValue >
void
reduceAllVerticesWithArgument(
   Graph& graph,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   reduceVerticesWithArgument(
      graph,
      0,
      graph.getVertexCount(),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Fetch, typename Reduction, typename Store, typename FetchValue >
void
reduceAllVerticesWithArgument(
   const Graph& graph,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   reduceVerticesWithArgument(
      graph,
      0,
      graph.getVertexCount(),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Fetch, typename Reduction, typename Store >
void
reduceAllVerticesWithArgument(
   Graph& graph,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVerticesWithArgument(
      graph,
      0,
      graph.getVertexCount(),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename Fetch, typename Reduction, typename Store >
void
reduceAllVerticesWithArgument(
   const Graph& graph,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVerticesWithArgument(
      graph,
      0,
      graph.getVertexCount(),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Fetch,
   typename Reduction,
   typename Store,
   typename FetchValue >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
reduceVerticesWithArgument(
   Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   auto graph_view = graph.getView();
   detail::ReductionOperations< typename Graph::ViewType >::reduceVerticesWithArgument(
      graph_view,
      begin,
      end,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Fetch,
   typename Reduction,
   typename Store,
   typename FetchValue >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
reduceVerticesWithArgument(
   const Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::ReductionOperations< typename Graph::ConstViewType >::reduceVerticesWithArgument(
      graph.getConstView(),
      begin,
      end,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename IndexBegin, typename IndexEnd, typename Fetch, typename Reduction, typename Store >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
reduceVerticesWithArgument(
   Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVerticesWithArgument(
      graph,
      begin,
      end,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename IndexBegin, typename IndexEnd, typename Fetch, typename Reduction, typename Store >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
reduceVerticesWithArgument(
   const Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVerticesWithArgument(
      graph.getConstView(),
      begin,
      end,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename Array, typename Fetch, typename Reduction, typename Store, typename FetchValue >
   requires( IsArrayType< Array >::value )
void
reduceVerticesWithArgument(
   Graph& graph,
   const Array& vertexIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   auto graph_view = graph.getView();
   detail::ReductionOperations< typename Graph::ViewType >::reduceVerticesWithArgument(
      graph_view,
      vertexIndexes,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Array, typename Fetch, typename Reduction, typename Store, typename FetchValue >
   requires( IsArrayType< Array >::value )
void
reduceVerticesWithArgument(
   const Graph& graph,
   const Array& vertexIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::ReductionOperations< typename Graph::ConstViewType >::reduceVerticesWithArgument(
      graph.getConstView(),
      vertexIndexes,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Array, typename Fetch, typename Reduction, typename Store >
   requires( IsArrayType< Array >::value )
void
reduceVerticesWithArgument(
   Graph& graph,
   const Array& vertexIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVerticesWithArgument(
      graph,
      vertexIndexes,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename Array, typename Fetch, typename Reduction, typename Store >
   requires( IsArrayType< Array >::value )
void
reduceVerticesWithArgument(
   const Graph& graph,
   const Array& vertexIndexes,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   reduceVerticesWithArgument(
      graph,
      vertexIndexes,
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename Condition, typename Fetch, typename Reduction, typename Store, typename FetchValue >
Graph::IndexType
reduceAllVerticesWithArgumentIf(
   Graph& graph,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   return reduceVerticesWithArgumentIf(
      graph,
      static_cast< decltype( graph.getVertexCount() ) >( 0 ),
      graph.getVertexCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Condition, typename Fetch, typename Reduction, typename Store, typename FetchValue >
Graph::IndexType
reduceAllVerticesWithArgumentIf(
   const Graph& graph,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   return reduceVerticesWithArgumentIf(
      graph,
      static_cast< decltype( graph.getVertexCount() ) >( 0 ),
      graph.getVertexCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template< typename Graph, typename Condition, typename Fetch, typename Reduction, typename Store >
Graph::IndexType
reduceAllVerticesWithArgumentIf(
   Graph& graph,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   return reduceVerticesWithArgumentIf(
      graph,
      static_cast< decltype( graph.getVertexCount() ) >( 0 ),
      graph.getVertexCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template< typename Graph, typename Condition, typename Fetch, typename Reduction, typename Store >
Graph::IndexType
reduceAllVerticesWithArgumentIf(
   const Graph& graph,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   return reduceVerticesWithArgumentIf(
      graph,
      static_cast< decltype( graph.getVertexCount() ) >( 0 ),
      graph.getVertexCount(),
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename Store,
   typename FetchValue >
Graph::IndexType
reduceVerticesWithArgumentIf(
   Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   auto graph_view = graph.getView();
   return detail::ReductionOperations< typename Graph::ViewType >::reduceVerticesWithArgumentIf(
      graph_view,
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename Store,
   typename FetchValue >
Graph::IndexType
reduceVerticesWithArgumentIf(
   const Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   const FetchValue& identity,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   return detail::ReductionOperations< typename Graph::ConstViewType >::reduceVerticesWithArgumentIf(
      graph.getConstView(),
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      identity,
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename Store >
Graph::IndexType
reduceVerticesWithArgumentIf(
   Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   return reduceVerticesWithArgumentIf(
      graph,
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

template<
   typename Graph,
   typename IndexBegin,
   typename IndexEnd,
   typename Condition,
   typename Fetch,
   typename Reduction,
   typename Store >
Graph::IndexType
reduceVerticesWithArgumentIf(
   const Graph& graph,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Fetch&& fetch,
   Reduction&& reduction,
   Store&& store,
   TNL::Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using FetchValue =
      decltype( fetch( typename Graph::IndexType(), typename Graph::IndexType(), typename Graph::ValueType() ) );
   return reduceVerticesWithArgumentIf(
      graph.getConstView(),
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Fetch >( fetch ),
      reduction,
      std::forward< Store >( store ),
      std::decay_t< Reduction >::template getIdentity< FetchValue >(),
      launchConfig );
}

}  // namespace TNL::Graphs
