// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Assert.h>

#include "detail/TraversingOperations.h"
#include "detail/RowSelection.h"

namespace TNL::Matrices {

template< typename Matrix, typename IndexBegin, typename IndexEnd, typename Function >
void
forElements(
   Matrix& matrix,
   IndexBegin begin,
   IndexEnd end,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   TNL_ASSERT_GE( begin, 0, "Parameter 'begin' must be non-negative." );
   TNL_ASSERT_LE( begin, end, "Parameter 'begin' must be lower or equal to the parameter 'end'." );
   TNL_ASSERT_LE( end, matrix.getRows(), "Parameter 'end' must be lower or equal to the number of matrix rows." );
   auto matrix_view = matrix.getView();
   detail::TraversingOperations< typename Matrix::ViewType >::forElements(
      matrix_view, begin, end, std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename IndexBegin, typename IndexEnd, typename Function >
void
forElements(
   const Matrix& matrix,
   IndexBegin begin,
   IndexEnd end,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   TNL_ASSERT_GE( begin, 0, "Parameter 'begin' must be non-negative." );
   TNL_ASSERT_LE( begin, end, "Parameter 'begin' must be lower or equal to the parameter 'end'." );
   TNL_ASSERT_LE( end, matrix.getRows(), "Parameter 'end' must be lower or equal to the number of matrix rows." );
   detail::TraversingOperations< typename Matrix::ConstViewType >::forElements(
      matrix.getConstView(), begin, end, std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename Function >
void
forAllElements( Matrix& matrix, Function&& function, Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using IndexType = Matrix::IndexType;
   auto matrix_view = matrix.getView();
   detail::TraversingOperations< typename Matrix::ViewType >::forElements(
      matrix_view, static_cast< IndexType >( 0 ), matrix.getRows(), std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename Function >
void
forAllElements( const Matrix& matrix, Function&& function, Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using IndexType = Matrix::IndexType;
   detail::TraversingOperations< typename Matrix::ConstViewType >::forElements(
      matrix.getConstView(),
      static_cast< IndexType >( 0 ),
      matrix.getRows(),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename IndexBegin, typename IndexEnd, typename Function >
void
forElements(
   Matrix& matrix,
   const Array& rowIndexes,
   IndexBegin begin,
   IndexEnd end,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   auto matrix_view = matrix.getView();
   detail::TraversingOperations< typename Matrix::ViewType >::forElements(
      matrix_view, rowIndexes, begin, end, std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename Array, typename IndexBegin, typename IndexEnd, typename Function >
void
forElements(
   const Matrix& matrix,
   const Array& rowIndexes,
   IndexBegin begin,
   IndexEnd end,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   detail::TraversingOperations< typename Matrix::ConstViewType >::forElements(
      matrix.getConstView(), rowIndexes, begin, end, std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename Array, typename Function >
void
forElements(
   Matrix& matrix,
   const Array& rowIndexes,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   using IndexType = Matrix::IndexType;
   auto matrix_view = matrix.getView();
   detail::TraversingOperations< typename Matrix::ViewType >::forElements(
      matrix_view,
      rowIndexes,
      static_cast< IndexType >( 0 ),
      rowIndexes.getSize(),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename Function >
void
forElements(
   const Matrix& matrix,
   const Array& rowIndexes,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   using IndexType = Matrix::IndexType;
   detail::TraversingOperations< typename Matrix::ConstViewType >::forElements(
      matrix.getConstView(),
      rowIndexes,
      static_cast< IndexType >( 0 ),
      rowIndexes.getSize(),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename IndexBegin, typename IndexEnd, typename Condition, typename Function >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forElementsIf(
   Matrix& matrix,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   TNL_ASSERT_GE( begin, 0, "Parameter 'begin' must be non-negative." );
   TNL_ASSERT_LE( begin, end, "Parameter 'begin' must be lower or equal to the parameter 'end'." );
   TNL_ASSERT_LE( end, matrix.getRows(), "Parameter 'end' must be lower or equal to the number of matrix rows." );
   auto matrix_view = matrix.getView();
   detail::TraversingOperations< typename Matrix::ViewType >::forElementsIf(
      matrix_view, begin, end, std::forward< Condition >( condition ), std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename IndexBegin, typename IndexEnd, typename Condition, typename Function >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forElementsIf(
   const Matrix& matrix,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   TNL_ASSERT_GE( begin, 0, "Parameter 'begin' must be non-negative." );
   TNL_ASSERT_LE( begin, end, "Parameter 'begin' must be lower or equal to the parameter 'end'." );
   TNL_ASSERT_LE( end, matrix.getRows(), "Parameter 'end' must be lower or equal to the number of matrix rows." );
   detail::TraversingOperations< typename Matrix::ConstViewType >::forElementsIf(
      matrix.getConstView(),
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Condition, typename Function >
void
forAllElementsIf(
   Matrix& matrix,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using IndexType = Matrix::IndexType;
   auto matrix_view = matrix.getView();
   detail::TraversingOperations< typename Matrix::ViewType >::forElementsIf(
      matrix_view,
      static_cast< IndexType >( 0 ),
      matrix.getRows(),
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Condition, typename Function >
void
forAllElementsIf(
   const Matrix& matrix,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using IndexType = Matrix::IndexType;
   detail::TraversingOperations< typename Matrix::ConstViewType >::forElementsIf(
      matrix.getConstView(),
      static_cast< IndexType >( 0 ),
      matrix.getRows(),
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename IndexBegin, typename IndexEnd, typename Condition, typename Function >
   requires( IsArrayType< Array >::value && std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forElementsIf(
   Matrix& matrix,
   const Array& rowIndexes,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   auto matrix_view = matrix.getView();
   detail::TraversingOperations< typename Matrix::ViewType >::forElementsIf(
      matrix_view,
      rowIndexes,
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename IndexBegin, typename IndexEnd, typename Condition, typename Function >
   requires( IsArrayType< Array >::value && std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forElementsIf(
   const Matrix& matrix,
   const Array& rowIndexes,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   detail::TraversingOperations< typename Matrix::ConstViewType >::forElementsIf(
      matrix.getConstView(),
      rowIndexes,
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename Condition, typename Function >
   requires( IsArrayType< Array >::value )
void
forElementsIf(
   Matrix& matrix,
   const Array& rowIndexes,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   forElementsIf(
      matrix,
      rowIndexes,
      static_cast< Matrix::IndexType >( 0 ),
      rowIndexes.getSize(),
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename Condition, typename Function >
   requires( IsArrayType< Array >::value )
void
forElementsIf(
   const Matrix& matrix,
   const Array& rowIndexes,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   forElementsIf(
      matrix,
      rowIndexes,
      static_cast< Matrix::IndexType >( 0 ),
      rowIndexes.getSize(),
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename IndexBegin, typename IndexEnd, typename Function >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forRows(
   Matrix& matrix,
   IndexBegin begin,
   IndexEnd end,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   TNL_ASSERT_GE( begin, 0, "Parameter 'begin' must be non-negative." );
   TNL_ASSERT_LE( begin, end, "Parameter 'begin' must be lower or equal to the parameter 'end'." );
   TNL_ASSERT_LE( end, matrix.getRows(), "Parameter 'end' must be lower or equal to the number of matrix rows." );
   auto matrix_view = matrix.getView();
   detail::TraversingOperations< typename Matrix::ViewType >::forRows(
      matrix_view, begin, end, std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename IndexBegin, typename IndexEnd, typename Function >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forRows(
   const Matrix& matrix,
   IndexBegin begin,
   IndexEnd end,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   TNL_ASSERT_GE( begin, 0, "Parameter 'begin' must be non-negative." );
   TNL_ASSERT_LE( begin, end, "Parameter 'begin' must be lower or equal to the parameter 'end'." );
   TNL_ASSERT_LE( end, matrix.getRows(), "Parameter 'end' must be lower or equal to the number of matrix rows." );
   detail::TraversingOperations< typename Matrix::ConstViewType >::forRows(
      matrix.getConstView(), begin, end, std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename Function >
void
forAllRows( Matrix& matrix, Function&& function, Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using IndexType = Matrix::IndexType;
   auto matrix_view = matrix.getView();
   forRows( matrix_view, static_cast< IndexType >( 0 ), matrix.getRows(), std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename Function >
void
forAllRows( const Matrix& matrix, Function&& function, Algorithms::Segments::LaunchConfiguration launchConfig )
{
   using IndexType = Matrix::IndexType;
   forRows(
      matrix.getConstView(),
      static_cast< IndexType >( 0 ),
      matrix.getRows(),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename IndexBegin, typename IndexEnd, typename Function >
   requires( IsArrayType< Array >::value && std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forRows(
   Matrix& matrix,
   const Array& rowIndexes,
   IndexBegin begin,
   IndexEnd end,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   auto matrix_view = matrix.getView();
   detail::TraversingOperations< typename Matrix::ViewType >::forRows(
      matrix_view, rowIndexes, begin, end, std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename Array, typename IndexBegin, typename IndexEnd, typename Function >
   requires( IsArrayType< Array >::value && std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forRows(
   const Matrix& matrix,
   const Array& rowIndexes,
   IndexBegin begin,
   IndexEnd end,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   detail::TraversingOperations< typename Matrix::ConstViewType >::forRows(
      matrix.getConstView(), rowIndexes, begin, end, std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename Array, typename Function >
   requires( IsArrayType< Array >::value )
void
forRows( Matrix& matrix, const Array& rowIndexes, Function&& function, Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   using IndexType = Matrix::IndexType;
   auto matrix_view = matrix.getView();
   forRows(
      matrix_view,
      rowIndexes,
      static_cast< IndexType >( 0 ),
      rowIndexes.getSize(),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename Function >
   requires( IsArrayType< Array >::value )
void
forRows(
   const Matrix& matrix,
   const Array& rowIndexes,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   using IndexType = Matrix::IndexType;
   forRows(
      matrix,
      rowIndexes,
      static_cast< IndexType >( 0 ),
      rowIndexes.getSize(),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename IndexBegin, typename IndexEnd, typename Condition, typename Function >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forRowsIf(
   Matrix& matrix,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   TNL_ASSERT_GE( begin, 0, "Parameter 'begin' must be non-negative." );
   TNL_ASSERT_LE( begin, end, "Parameter 'begin' must be lower or equal to the parameter 'end'." );
   TNL_ASSERT_LE( end, matrix.getRows(), "Parameter 'end' must be lower or equal to the number of matrix rows." );
   auto matrix_view = matrix.getView();
   detail::TraversingOperations< typename Matrix::ViewType >::forRowsIf(
      matrix_view, begin, end, std::forward< Condition >( condition ), std::forward< Function >( function ), launchConfig );
}

template< typename Matrix, typename IndexBegin, typename IndexEnd, typename Condition, typename Function >
   requires( std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forRowsIf(
   const Matrix& matrix,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   TNL_ASSERT_GE( begin, 0, "Parameter 'begin' must be non-negative." );
   TNL_ASSERT_LE( begin, end, "Parameter 'begin' must be lower or equal to the parameter 'end'." );
   TNL_ASSERT_LE( end, matrix.getRows(), "Parameter 'end' must be lower or equal to the number of matrix rows." );
   detail::TraversingOperations< typename Matrix::ConstViewType >::forRowsIf(
      matrix.getConstView(),
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Condition, typename Function >
void
forAllRowsIf(
   Matrix& matrix,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   forRowsIf(
      matrix,
      static_cast< Matrix::IndexType >( 0 ),
      matrix.getRows(),
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Condition, typename Function >
void
forAllRowsIf(
   const Matrix& matrix,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   forRowsIf(
      matrix,
      static_cast< Matrix::IndexType >( 0 ),
      matrix.getRows(),
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename IndexBegin, typename IndexEnd, typename Condition, typename Function >
   requires( IsArrayType< Array >::value && std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forRowsIf(
   Matrix& matrix,
   const Array& rowIndexes,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   auto matrix_view = matrix.getView();
   detail::TraversingOperations< typename Matrix::ViewType >::forRowsIf(
      matrix_view,
      rowIndexes,
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename IndexBegin, typename IndexEnd, typename Condition, typename Function >
   requires( IsArrayType< Array >::value && std::is_integral_v< IndexBegin > && std::is_integral_v< IndexEnd > )
void
forRowsIf(
   const Matrix& matrix,
   const Array& rowIndexes,
   IndexBegin begin,
   IndexEnd end,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   detail::checkRowIndexesDevice< typename Matrix::DeviceType, Array >();
   detail::TraversingOperations< typename Matrix::ConstViewType >::forRowsIf(
      matrix.getConstView(),
      rowIndexes,
      begin,
      end,
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename Condition, typename Function >
   requires( IsArrayType< Array >::value )
void
forRowsIf(
   Matrix& matrix,
   const Array& rowIndexes,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   forRowsIf(
      matrix,
      rowIndexes,
      static_cast< Matrix::IndexType >( 0 ),
      rowIndexes.getSize(),
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

template< typename Matrix, typename Array, typename Condition, typename Function >
   requires( IsArrayType< Array >::value )
void
forRowsIf(
   const Matrix& matrix,
   const Array& rowIndexes,
   Condition&& condition,
   Function&& function,
   Algorithms::Segments::LaunchConfiguration launchConfig )
{
   forRowsIf(
      matrix,
      rowIndexes,
      static_cast< Matrix::IndexType >( 0 ),
      rowIndexes.getSize(),
      std::forward< Condition >( condition ),
      std::forward< Function >( function ),
      launchConfig );
}

}  // namespace TNL::Matrices
