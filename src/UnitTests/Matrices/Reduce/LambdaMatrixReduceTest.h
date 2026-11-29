// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Matrices/LambdaMatrix.h>
#include <TNL/Matrices/reduce.h>
#include <TNL/Containers/Vector.h>
#include <TNL/Functional.h>
#include <gtest/gtest.h>

template< typename Real, typename Device, typename Index >
struct LambdaMatrixReduceTestType
{
   using RealType = Real;
   using DeviceType = Device;
   using IndexType = Index;
};

using LambdaMatrixReduceTypes = ::testing::Types<
#if ! defined( __CUDACC__ ) && ! defined( __HIP__ )
   LambdaMatrixReduceTestType< double, TNL::Devices::Host, int >,
   LambdaMatrixReduceTestType< float, TNL::Devices::Host, long >
#elif defined( __CUDACC__ )
   LambdaMatrixReduceTestType< double, TNL::Devices::Cuda, int >,
   LambdaMatrixReduceTestType< float, TNL::Devices::Cuda, long >
#elif defined( __HIP__ )
   LambdaMatrixReduceTestType< double, TNL::Devices::Hip, int >,
   LambdaMatrixReduceTestType< float, TNL::Devices::Hip, long >
#endif
   >;
namespace detail {

// Stateless functors replacing __cuda_callable__ lambdas.
// nvcc (CUDA 13.3) rejects extended __host__ __device__ lambdas inside
// functions with deduced return type, so the lambdas are lifted to
// namespace-scope functors and the helpers get explicit trailing return types.

template< typename Index >
struct AntiDiagonalRowLengths
{
   __cuda_callable__
   Index
   operator()( Index rows, Index columns, Index rowIdx ) const
   {
      return 1;
   }
};

template< typename Real, typename Index >
struct AntiDiagonalMatrixElements
{
   __cuda_callable__
   void
   operator()( Index rows, Index columns, Index rowIdx, Index localIdx, Index& columnIdx, Real& value ) const
   {
      columnIdx = columns - 1 - rowIdx;
      value = static_cast< Real >( columnIdx + 1 );
   }
};

template< typename Index >
struct UpperTriangularWithEmptyRowsRowLengths
{
   __cuda_callable__
   Index
   operator()( Index rows, Index columns, Index rowIdx ) const
   {
      // Row has elements only for columns strictly above the diagonal
      if( rowIdx >= columns - 1 )
         return 0;
      // Rows 2 and 4 are artificially made empty
      if( rowIdx == 2 )
         return 0;
      return columns - 1 - rowIdx;
   }
};

template< typename Real, typename Index >
struct UpperTriangularWithEmptyRowsMatrixElements
{
   __cuda_callable__
   void
   operator()( Index rows, Index columns, Index rowIdx, Index localIdx, Index& columnIdx, Real& value ) const
   {
      columnIdx = rowIdx + 1 + localIdx;
      value = static_cast< Real >( rowIdx * 10 + columnIdx );
   }
};

}  // namespace detail

template< typename TestType >
auto
createAntiDiagonalMatrix( typename TestType::IndexType size ) -> TNL::Matrices::LambdaMatrix<
   detail::AntiDiagonalMatrixElements< typename TestType::RealType, typename TestType::IndexType >,
   detail::AntiDiagonalRowLengths< typename TestType::IndexType >,
   typename TestType::RealType,
   typename TestType::DeviceType,
   typename TestType::IndexType >
{
   using Real = typename TestType::RealType;
   using Device = typename TestType::DeviceType;
   using Index = typename TestType::IndexType;

   detail::AntiDiagonalRowLengths< Index > rowLengths;
   detail::AntiDiagonalMatrixElements< Real, Index > matrixElements;

   return TNL::Matrices::LambdaMatrixFactory< Real, Device, Index >::create( size, size, matrixElements, rowLengths );
}
/**
 * Creates a 5x5 upper-triangular matrix with zero diagonal:
 *
 *    /  0  1  2  3  4 \
 *    |  0  0 12 13 14 |
 *    |  0  0  0  0  0 |   <- empty row (no elements)
 *    |  0  0  0  0 34 |
 *    \  0  0  0  0  0 /   <- empty row (no elements)
 *
 * Element values are computed as rowIdx * 10 + columnIdx.
 * Rows 2 and 4 are empty, which tests the empty-row behavior.
 */
template< typename TestType >
auto
createUpperTriangularMatrixWithEmptyRows( typename TestType::IndexType size ) -> TNL::Matrices::LambdaMatrix<
   detail::UpperTriangularWithEmptyRowsMatrixElements< typename TestType::RealType, typename TestType::IndexType >,
   detail::UpperTriangularWithEmptyRowsRowLengths< typename TestType::IndexType >,
   typename TestType::RealType,
   typename TestType::DeviceType,
   typename TestType::IndexType >
{
   using Real = typename TestType::RealType;
   using Device = typename TestType::DeviceType;
   using Index = typename TestType::IndexType;

   detail::UpperTriangularWithEmptyRowsRowLengths< Index > rowLengths;
   detail::UpperTriangularWithEmptyRowsMatrixElements< Real, Index > matrixElements;

   return TNL::Matrices::LambdaMatrixFactory< Real, Device, Index >::create( size, size, matrixElements, rowLengths );
}
template< typename TestType >
void
test_reduceRows()
{
   using Real = typename TestType::RealType;
   using Index = typename TestType::IndexType;
   using Device = typename TestType::DeviceType;
   using VectorType = TNL::Containers::Vector< Real, Device, Index >;

   const Index size = 5;
   auto matrix = createAntiDiagonalMatrix< TestType >( size );

   VectorType rowSums( size, 0 );
   auto rowSumsView = rowSums.getView();

   auto fetch = [ = ] __cuda_callable__( Index row, Index columnIdx, const Real& value ) -> Real
   {
      // A wrong column index spoils the result, which is checked on the host.
      return columnIdx == size - 1 - row ? value : static_cast< Real >( -1000 );
   };
   auto keep = [ = ] __cuda_callable__( Index row, const Real& value ) mutable
   {
      rowSumsView[ row ] = value;
   };

   // Pass the identity explicitly to exercise the overload with the identity parameter.
   TNL::Matrices::reduceRows(
      matrix, static_cast< Index >( 1 ), static_cast< Index >( 4 ), fetch, TNL::Plus(), keep, static_cast< Real >( 0 ) );

   EXPECT_EQ( rowSums.getElement( 0 ), 0 );
   EXPECT_EQ( rowSums.getElement( 1 ), 4 );
   EXPECT_EQ( rowSums.getElement( 2 ), 3 );
   EXPECT_EQ( rowSums.getElement( 3 ), 2 );
   EXPECT_EQ( rowSums.getElement( 4 ), 0 );

   const auto constMatrix = matrix;
   rowSums = 0;

   TNL::Matrices::reduceRows(
      constMatrix, static_cast< Index >( 1 ), static_cast< Index >( 4 ), fetch, TNL::Plus(), keep, static_cast< Real >( 0 ) );

   EXPECT_EQ( rowSums.getElement( 0 ), 0 );
   EXPECT_EQ( rowSums.getElement( 1 ), 4 );
   EXPECT_EQ( rowSums.getElement( 2 ), 3 );
   EXPECT_EQ( rowSums.getElement( 3 ), 2 );
   EXPECT_EQ( rowSums.getElement( 4 ), 0 );
}

template< typename TestType >
void
test_reduceAllRows_explicit_identity()
{
   using Real = typename TestType::RealType;
   using Index = typename TestType::IndexType;
   using Device = typename TestType::DeviceType;
   using VectorType = TNL::Containers::Vector< Real, Device, Index >;

   const Index size = 5;
   auto matrix = createAntiDiagonalMatrix< TestType >( size );

   VectorType rowSums( size, 0 );
   auto rowSumsView = rowSums.getView();

   auto fetch = [ = ] __cuda_callable__( Index row, Index columnIdx, const Real& value ) -> Real
   {
      // A wrong column index spoils the result, which is checked on the host.
      return columnIdx == size - 1 - row ? value : static_cast< Real >( -1000 );
   };
   auto keep = [ = ] __cuda_callable__( Index row, const Real& value ) mutable
   {
      rowSumsView[ row ] = value;
   };

   // Pass the identity explicitly to exercise the overload with the identity parameter,
   // even though TNL::Plus could deduce it (see test_reduceAllRows_deduced_identity).
   TNL::Matrices::reduceAllRows( matrix, fetch, TNL::Plus(), keep, static_cast< Real >( 0 ) );

   EXPECT_EQ( rowSums.getElement( 0 ), 5 );
   EXPECT_EQ( rowSums.getElement( 1 ), 4 );
   EXPECT_EQ( rowSums.getElement( 2 ), 3 );
   EXPECT_EQ( rowSums.getElement( 3 ), 2 );
   EXPECT_EQ( rowSums.getElement( 4 ), 1 );

   const auto constMatrix = matrix;
   rowSums = 0;

   TNL::Matrices::reduceAllRows( constMatrix, fetch, TNL::Plus(), keep, static_cast< Real >( 0 ) );

   EXPECT_EQ( rowSums.getElement( 0 ), 5 );
   EXPECT_EQ( rowSums.getElement( 1 ), 4 );
   EXPECT_EQ( rowSums.getElement( 2 ), 3 );
   EXPECT_EQ( rowSums.getElement( 3 ), 2 );
   EXPECT_EQ( rowSums.getElement( 4 ), 1 );
}

template< typename TestType >
void
test_reduceAllRows_deduced_identity()
{
   using Real = typename TestType::RealType;
   using Index = typename TestType::IndexType;
   using Device = typename TestType::DeviceType;
   using VectorType = TNL::Containers::Vector< Real, Device, Index >;

   const Index size = 5;
   auto matrix = createAntiDiagonalMatrix< TestType >( size );

   VectorType rowSums( size, 0 );
   auto rowSumsView = rowSums.getView();

   auto fetch = [ = ] __cuda_callable__( Index row, Index columnIdx, const Real& value ) -> Real
   {
      // A wrong column index spoils the result, which is checked on the host.
      return columnIdx == size - 1 - row ? value : static_cast< Real >( -1000 );
   };
   auto keep = [ = ] __cuda_callable__( Index row, const Real& value ) mutable
   {
      rowSumsView[ row ] = value;
   };

   TNL::Matrices::reduceAllRows( matrix, fetch, TNL::Plus(), keep );

   EXPECT_EQ( rowSums.getElement( 0 ), 5 );
   EXPECT_EQ( rowSums.getElement( 1 ), 4 );
   EXPECT_EQ( rowSums.getElement( 2 ), 3 );
   EXPECT_EQ( rowSums.getElement( 3 ), 2 );
   EXPECT_EQ( rowSums.getElement( 4 ), 1 );

   const auto constMatrix = matrix;
   rowSums = 0;

   TNL::Matrices::reduceAllRows( constMatrix, fetch, TNL::Plus(), keep );

   EXPECT_EQ( rowSums.getElement( 0 ), 5 );
   EXPECT_EQ( rowSums.getElement( 1 ), 4 );
   EXPECT_EQ( rowSums.getElement( 2 ), 3 );
   EXPECT_EQ( rowSums.getElement( 3 ), 2 );
   EXPECT_EQ( rowSums.getElement( 4 ), 1 );
}

template< typename TestType >
void
test_reduceRowsWithArgument()
{
   using Real = typename TestType::RealType;
   using Index = typename TestType::IndexType;
   using Device = typename TestType::DeviceType;
   using VectorType = TNL::Containers::Vector< Real, Device, Index >;
   using IndexVectorType = TNL::Containers::Vector< Index, Device, Index >;

   const Index size = 5;
   auto matrix = createAntiDiagonalMatrix< TestType >( size );

   VectorType maxValues( size, 0 );
   IndexVectorType maxColumns( size, -1 );
   auto maxValuesView = maxValues.getView();
   auto maxColumnsView = maxColumns.getView();

   auto fetch = [ = ] __cuda_callable__( Index row, Index columnIdx, const Real& value ) -> Real
   {
      return value;
   };
   auto store = [ = ] __cuda_callable__( Index row, Index localIdx, Index columnIdx, const Real& value, bool emptyRow ) mutable
   {
      maxValuesView[ row ] = value;
      if( ! emptyRow )
         maxColumnsView[ row ] = columnIdx;
   };

   // reduceAllRowsWithArgument — each row has one element on the anti-diagonal
   // Row 0 -> col 4 value 5, Row 1 -> col 3 value 4, etc.
   // Pass the identity explicitly to exercise the overload with the identity parameter.
   TNL::Matrices::reduceAllRowsWithArgument( matrix, fetch, TNL::MaxWithArg{}, store, static_cast< Real >( 0 ) );

   EXPECT_EQ( maxValues.getElement( 0 ), 5 );
   EXPECT_EQ( maxColumns.getElement( 0 ), 4 );
   EXPECT_EQ( maxValues.getElement( 1 ), 4 );
   EXPECT_EQ( maxColumns.getElement( 1 ), 3 );
   EXPECT_EQ( maxValues.getElement( 2 ), 3 );
   EXPECT_EQ( maxColumns.getElement( 2 ), 2 );
   EXPECT_EQ( maxValues.getElement( 3 ), 2 );
   EXPECT_EQ( maxColumns.getElement( 3 ), 1 );
   EXPECT_EQ( maxValues.getElement( 4 ), 1 );
   EXPECT_EQ( maxColumns.getElement( 4 ), 0 );

   // reduceRowsWithArgument (range)
   const auto constMatrix = matrix;
   maxValues = 0;
   maxColumns = -1;
   TNL::Matrices::reduceRowsWithArgument(
      constMatrix,
      static_cast< Index >( 1 ),
      static_cast< Index >( 4 ),
      fetch,
      TNL::MaxWithArg{},
      store,
      static_cast< Real >( 0 ) );

   EXPECT_EQ( maxValues.getElement( 0 ), 0 );  // skipped by range
   EXPECT_EQ( maxValues.getElement( 1 ), 4 );
   EXPECT_EQ( maxColumns.getElement( 1 ), 3 );
   EXPECT_EQ( maxValues.getElement( 2 ), 3 );
   EXPECT_EQ( maxColumns.getElement( 2 ), 2 );
   EXPECT_EQ( maxValues.getElement( 3 ), 2 );
   EXPECT_EQ( maxColumns.getElement( 3 ), 1 );
   EXPECT_EQ( maxValues.getElement( 4 ), 0 );  // skipped by range
}

template< typename TestType >
void
test_reduceRowsIf()
{
   using Real = typename TestType::RealType;
   using Index = typename TestType::IndexType;
   using Device = typename TestType::DeviceType;
   using VectorType = TNL::Containers::Vector< Real, Device, Index >;
   using IndexVectorType = TNL::Containers::Vector< Index, Device, Index >;

   const Index size = 5;
   auto matrix = createAntiDiagonalMatrix< TestType >( size );

   VectorType rowSums( size, 0 );
   auto rowSumsView = rowSums.getView();

   auto fetch = [ = ] __cuda_callable__( Index row, Index columnIdx, const Real& value ) -> Real
   {
      return value;
   };
   auto condition = [] __cuda_callable__( Index rowIdx ) -> bool
   {
      return rowIdx % 2 == 0;  // Process only even rows: 0, 2, 4
   };
   auto store = [ = ] __cuda_callable__( Index rank, Index rowIdx, const Real& value ) mutable
   {
      rowSumsView[ rowIdx ] = value;
   };

   // reduceAllRowsIf (range-based condition)
   // Pass the identity explicitly to exercise the overload with the identity parameter.
   TNL::Matrices::reduceAllRowsIf( matrix, condition, fetch, TNL::Plus(), store, static_cast< Real >( 0 ) );

   EXPECT_EQ( rowSums.getElement( 0 ), 5 );  // processed
   EXPECT_EQ( rowSums.getElement( 1 ), 0 );  // skipped
   EXPECT_EQ( rowSums.getElement( 2 ), 3 );  // processed
   EXPECT_EQ( rowSums.getElement( 3 ), 0 );  // skipped
   EXPECT_EQ( rowSums.getElement( 4 ), 1 );  // processed

   // reduceRowsIf (range)
   const auto constMatrix = matrix;
   rowSums = 0;
   TNL::Matrices::reduceRowsIf(
      constMatrix,
      static_cast< Index >( 1 ),
      static_cast< Index >( 5 ),
      condition,
      fetch,
      TNL::Plus(),
      store,
      static_cast< Real >( 0 ) );

   EXPECT_EQ( rowSums.getElement( 0 ), 0 );  // skipped by range
   EXPECT_EQ( rowSums.getElement( 1 ), 0 );  // skipped by condition
   EXPECT_EQ( rowSums.getElement( 2 ), 3 );  // processed
   EXPECT_EQ( rowSums.getElement( 3 ), 0 );  // skipped by condition
   EXPECT_EQ( rowSums.getElement( 4 ), 1 );  // processed

   // reduceRowsIf (array) — condition receives the row index, not the position
   rowSums = 0;
   IndexVectorType rowIndexes{ 0, 1, 2, 4 };
   TNL::Matrices::reduceRowsIf(
      constMatrix,
      rowIndexes,
      static_cast< Index >( 0 ),
      rowIndexes.getSize(),
      condition,
      fetch,
      TNL::Plus(),
      store,
      static_cast< Real >( 0 ) );

   EXPECT_EQ( rowSums.getElement( 0 ), 5 );  // processed (rowIdx=0, even)
   EXPECT_EQ( rowSums.getElement( 1 ), 0 );  // skipped by condition (rowIdx=1, odd)
   EXPECT_EQ( rowSums.getElement( 2 ), 3 );  // processed (rowIdx=2, even)
   EXPECT_EQ( rowSums.getElement( 3 ), 0 );  // not in array
   EXPECT_EQ( rowSums.getElement( 4 ), 1 );  // processed (rowIdx=4, even)
}

template< typename TestType >
void
test_reduceRowsWithArgumentIf()
{
   using Real = typename TestType::RealType;
   using Index = typename TestType::IndexType;
   using Device = typename TestType::DeviceType;
   using VectorType = TNL::Containers::Vector< Real, Device, Index >;
   using IndexVectorType = TNL::Containers::Vector< Index, Device, Index >;

   const Index size = 5;
   auto matrix = createAntiDiagonalMatrix< TestType >( size );

   VectorType maxValues( size, 0 );
   IndexVectorType maxColumns( size, -1 );
   auto maxValuesView = maxValues.getView();
   auto maxColumnsView = maxColumns.getView();

   auto fetch = [ = ] __cuda_callable__( Index row, Index columnIdx, const Real& value ) -> Real
   {
      return value;
   };
   auto condition = [] __cuda_callable__( Index rowIdx ) -> bool
   {
      return rowIdx >= 2;  // Process only rows with index >= 2
   };
   auto store = [ = ] __cuda_callable__(
                   Index rank, Index row, Index localIdx, Index columnIdx, const Real& value, bool emptyRow ) mutable
   {
      maxValuesView[ row ] = value;
      if( ! emptyRow )
         maxColumnsView[ row ] = columnIdx;
   };

   // reduceAllRowsWithArgumentIf
   // Pass the identity explicitly to exercise the overload with the identity parameter.
   TNL::Matrices::reduceAllRowsWithArgumentIf( matrix, condition, fetch, TNL::MaxWithArg{}, store, static_cast< Real >( 0 ) );

   EXPECT_EQ( maxValues.getElement( 0 ), 0 );  // skipped by condition
   EXPECT_EQ( maxColumns.getElement( 0 ), -1 );
   EXPECT_EQ( maxValues.getElement( 1 ), 0 );  // skipped by condition
   EXPECT_EQ( maxColumns.getElement( 1 ), -1 );
   EXPECT_EQ( maxValues.getElement( 2 ), 3 );  // processed
   EXPECT_EQ( maxColumns.getElement( 2 ), 2 );
   EXPECT_EQ( maxValues.getElement( 3 ), 2 );  // processed
   EXPECT_EQ( maxColumns.getElement( 3 ), 1 );
   EXPECT_EQ( maxValues.getElement( 4 ), 1 );  // processed
   EXPECT_EQ( maxColumns.getElement( 4 ), 0 );

   // reduceRowsWithArgumentIf (array) — condition receives the row index
   const auto constMatrix = matrix;
   maxValues = 0;
   maxColumns = -1;
   IndexVectorType rowIndexes{ 0, 2, 4 };
   TNL::Matrices::reduceRowsWithArgumentIf(
      constMatrix,
      rowIndexes,
      static_cast< Index >( 0 ),
      rowIndexes.getSize(),
      condition,
      fetch,
      TNL::MaxWithArg{},
      store,
      static_cast< Real >( 0 ) );

   EXPECT_EQ( maxValues.getElement( 0 ), 0 );  // skipped by condition (rowIdx=0)
   EXPECT_EQ( maxValues.getElement( 1 ), 0 );  // not in array
   EXPECT_EQ( maxValues.getElement( 2 ), 3 );  // processed
   EXPECT_EQ( maxColumns.getElement( 2 ), 2 );
   EXPECT_EQ( maxValues.getElement( 3 ), 0 );  // not in array
   EXPECT_EQ( maxValues.getElement( 4 ), 1 );  // processed
   EXPECT_EQ( maxColumns.getElement( 4 ), 0 );
}

template< typename TestType >
void
test_emptyRows()
{
   using Real = typename TestType::RealType;
   using Index = typename TestType::IndexType;
   using Device = typename TestType::DeviceType;
   using VectorType = TNL::Containers::Vector< Real, Device, Index >;

   const Index size = 5;
   auto matrix = createUpperTriangularMatrixWithEmptyRows< TestType >( size );

   VectorType rowSums( size, -1 );
   auto rowSumsView = rowSums.getView();

   auto fetch = [ = ] __cuda_callable__( Index row, Index columnIdx, const Real& value ) -> Real
   {
      return value;
   };
   auto keep = [ = ] __cuda_callable__( Index row, const Real& value ) mutable
   {
      rowSumsView[ row ] = value;
   };

   // Basic reduction: empty rows should get the identity value (0)
   // Pass the identity explicitly to exercise the overload with the identity parameter.
   TNL::Matrices::reduceAllRows( matrix, fetch, TNL::Plus(), keep, static_cast< Real >( 0 ) );

   // Row 0: cols 1,2,3,4 -> values 1,2,3,4 -> sum = 10
   EXPECT_EQ( rowSums.getElement( 0 ), 10 );
   // Row 1: cols 2,3,4 -> values 12,13,14 -> sum = 39
   EXPECT_EQ( rowSums.getElement( 1 ), 39 );
   // Row 2: empty -> identity = 0
   EXPECT_EQ( rowSums.getElement( 2 ), 0 );
   // Row 3: col 4 -> value 34 -> sum = 34
   EXPECT_EQ( rowSums.getElement( 3 ), 34 );
   // Row 4: empty -> identity = 0
   EXPECT_EQ( rowSums.getElement( 4 ), 0 );

   // WithArgument reduction: empty rows should get emptyRow = true
   VectorType maxValues( size, -1 );
   auto maxValuesView = maxValues.getView();
   auto store = [ = ] __cuda_callable__( Index row, Index localIdx, Index columnIdx, const Real& value, bool emptyRow ) mutable
   {
      if( emptyRow )
         maxValuesView[ row ] = -1;  // signal that emptyRow was true
      else
         maxValuesView[ row ] = value;
   };

   TNL::Matrices::reduceAllRowsWithArgument( matrix, fetch, TNL::MaxWithArg{}, store, static_cast< Real >( 0 ) );

   EXPECT_EQ( maxValues.getElement( 0 ), 4 );  // max of {1,2,3,4}
   EXPECT_EQ( maxValues.getElement( 1 ), 14 );  // max of {12,13,14}
   EXPECT_EQ( maxValues.getElement( 2 ), -1 );  // empty row
   EXPECT_EQ( maxValues.getElement( 3 ), 34 );  // max of {34}
   EXPECT_EQ( maxValues.getElement( 4 ), -1 );  // empty row
}

// Test fixture
template< typename TestType >
class LambdaMatrixReduceTest : public ::testing::Test
{
protected:
   using TestType_ = TestType;
};

TYPED_TEST_SUITE_P( LambdaMatrixReduceTest );

TYPED_TEST_P( LambdaMatrixReduceTest, reduceRows )
{
   test_reduceRows< TypeParam >();
}

TYPED_TEST_P( LambdaMatrixReduceTest, reduceAllRows_explicit_identity )
{
   test_reduceAllRows_explicit_identity< TypeParam >();
}

TYPED_TEST_P( LambdaMatrixReduceTest, reduceAllRows_deduced_identity )
{
   test_reduceAllRows_deduced_identity< TypeParam >();
}

TYPED_TEST_P( LambdaMatrixReduceTest, reduceRowsWithArgument )
{
   test_reduceRowsWithArgument< TypeParam >();
}

TYPED_TEST_P( LambdaMatrixReduceTest, reduceRowsIf )
{
   test_reduceRowsIf< TypeParam >();
}

TYPED_TEST_P( LambdaMatrixReduceTest, reduceRowsWithArgumentIf )
{
   test_reduceRowsWithArgumentIf< TypeParam >();
}

TYPED_TEST_P( LambdaMatrixReduceTest, emptyRows )
{
   test_emptyRows< TypeParam >();
}

REGISTER_TYPED_TEST_SUITE_P(
   LambdaMatrixReduceTest,
   reduceRows,
   reduceAllRows_explicit_identity,
   reduceAllRows_deduced_identity,
   reduceRowsWithArgument,
   reduceRowsIf,
   reduceRowsWithArgumentIf,
   emptyRows );

INSTANTIATE_TYPED_TEST_SUITE_P( LambdaMatrix, LambdaMatrixReduceTest, LambdaMatrixReduceTypes );

#include "../../main.h"
