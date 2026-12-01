#pragma once

#include <TNL/Algorithms/Segments/BiEllpack.h>
#include <TNL/Algorithms/Segments/CSR.h>
#include <TNL/Algorithms/Segments/Ellpack.h>
#include <TNL/Algorithms/Segments/SlicedEllpack.h>
#include <TNL/Algorithms/Segments/SortedSegments.h>
#include <TNL/Matrices/SparseMatrix.h>
#include <TNL/Matrices/compare.h>

#include <gtest/gtest.h>

template< typename Matrix >
class MatrixComparisonTest : public ::testing::Test
{
protected:
   using MatrixType = Matrix;
};

#if defined( __CUDACC__ )
using TestDevice = TNL::Devices::Cuda;
#elif defined( __HIP__ )
using TestDevice = TNL::Devices::Hip;
#else
using TestDevice = TNL::Devices::Host;
#endif

using TNL::Matrices::GeneralMatrix;
using TNL::Matrices::SparseMatrix;

template< typename Device, typename Index, typename IndexAllocator >
using DefaultEllpack = TNL::Algorithms::Segments::Ellpack< Device, Index, IndexAllocator >;

template< typename Device, typename Index, typename IndexAllocator >
using DefaultSlicedEllpack = TNL::Algorithms::Segments::SlicedEllpack< Device, Index, IndexAllocator >;

template< typename Device, typename Index, typename IndexAllocator >
using DefaultBiEllpack = TNL::Algorithms::Segments::BiEllpack< Device, Index, IndexAllocator >;

template< typename Device, typename Index, typename IndexAllocator >
using DefaultSortedSlicedEllpack = TNL::Algorithms::Segments::SortedSlicedEllpack< Device, Index, IndexAllocator >;

using MatrixTypes = ::testing::Types<
   SparseMatrix< double, TestDevice, int >,
   SparseMatrix< float, TestDevice, long >,
   SparseMatrix< int, TestDevice, int, GeneralMatrix, DefaultEllpack >,
   SparseMatrix< double, TestDevice, int, GeneralMatrix, DefaultSlicedEllpack >,
   SparseMatrix< double, TestDevice, long, GeneralMatrix, DefaultBiEllpack >,
   SparseMatrix< double, TestDevice, int, GeneralMatrix, DefaultSortedSlicedEllpack > >;

TYPED_TEST_SUITE( MatrixComparisonTest, MatrixTypes );

template< typename Matrix1, typename Matrix2 >
void
expectEqual( const Matrix1& a, const Matrix2& b )
{
   using Index = typename Matrix1::IndexType;
   const auto [ equal, row, column ] = TNL::Matrices::compare( a, b );
   EXPECT_TRUE( equal );
   EXPECT_EQ( row, TNL::Matrices::paddingIndex< Index > );
   EXPECT_EQ( column, TNL::Matrices::paddingIndex< Index > );
   EXPECT_TRUE( a == b );
}

template< typename Matrix1, typename Matrix2 >
void
expectDifferent( const Matrix1& a, const Matrix2& b, int expectedRow, int expectedColumn )
{
   const auto result = TNL::Matrices::compare( a, b );
   EXPECT_FALSE( result.equal );
   EXPECT_EQ( result.row, expectedRow );
   EXPECT_EQ( result.column, expectedColumn );
   // the comparison is symmetric
   const auto [ equal, row, column ] = TNL::Matrices::compare( b, a );
   EXPECT_FALSE( equal );
   EXPECT_EQ( row, expectedRow );
   EXPECT_EQ( column, expectedColumn );
   EXPECT_FALSE( a == b );
}

TYPED_TEST( MatrixComparisonTest, equalMatrices )
{
   using Matrix = typename TestFixture::MatrixType;
   const Matrix empty;
   expectEqual( empty, empty );

   const Matrix a( 4, 4, { { 0, 0, 1 }, { 0, 3, 2 }, { 2, 1, 3 }, { 2, 2, 4 }, { 3, 3, 5 } } );
   expectEqual( a, a );
   expectEqual( a, a.getConstView() );

   // explicitly stored zeros are ignored
   const Matrix zeros( 4, 4, { { 0, 0, 1 }, { 0, 1, 0 }, { 0, 3, 2 }, { 1, 2, 0 }, { 2, 1, 3 }, { 2, 2, 4 }, { 3, 3, 5 } } );
   expectEqual( a, zeros );
   expectEqual( zeros, a );
}

TYPED_TEST( MatrixComparisonTest, differentDimensions )
{
   using Matrix = typename TestFixture::MatrixType;
   const Matrix a( 2, 2, { { 0, 0, 1 } } );
   const Matrix moreRows( 3, 2, { { 0, 0, 1 } } );
   const Matrix moreColumns( 2, 3, { { 0, 0, 1 } } );
   expectDifferent( a, moreRows, -1, -1 );
   expectDifferent( a, moreColumns, -1, -1 );
}

TYPED_TEST( MatrixComparisonTest, differentElements )
{
   using Matrix = typename TestFixture::MatrixType;
   const Matrix a( 4, 4, { { 0, 0, 1 }, { 0, 3, 2 }, { 2, 1, 3 }, { 2, 2, 4 }, { 3, 3, 5 } } );

   // different value
   const Matrix value( 4, 4, { { 0, 0, 1 }, { 0, 3, 2 }, { 2, 1, 3 }, { 2, 2, 7 }, { 3, 3, 5 } } );
   expectDifferent( a, value, 2, 2 );

   // missing and extra elements
   const Matrix first( 4, 4, { { 0, 0, 1 }, { 0, 3, 2 }, { 2, 2, 4 }, { 3, 3, 5 } } );
   expectDifferent( a, first, 2, 1 );
   const Matrix last( 4, 4, { { 0, 0, 1 }, { 0, 3, 2 }, { 2, 1, 3 }, { 3, 3, 5 } } );
   expectDifferent( a, last, 2, 2 );
   const Matrix emptyRow( 4, 4, { { 0, 0, 1 }, { 0, 3, 2 }, { 1, 2, 9 }, { 2, 1, 3 }, { 2, 2, 4 }, { 3, 3, 5 } } );
   expectDifferent( a, emptyRow, 1, 2 );

   // the first of several differences is found
   const Matrix several( 4, 4, { { 0, 0, 1 }, { 0, 3, 2 }, { 2, 1, 8 }, { 2, 2, 8 }, { 3, 3, 8 } } );
   expectDifferent( a, several, 2, 1 );
   const Matrix lastRow( 4, 4, { { 0, 0, 1 }, { 0, 3, 2 }, { 2, 1, 3 }, { 2, 2, 4 }, { 3, 3, 8 } } );
   expectDifferent( a, lastRow, 3, 3 );
}

// nvcc does not allow lambdas in the methods of tests
template< typename Matrix >
void
setBidiagonal( Matrix& matrix )
{
   using RowView = typename Matrix::RowView;
   const auto rows = matrix.getRows();
   matrix.forAllRows(
      [ = ] __cuda_callable__( RowView& row ) mutable
      {
         row.setElement( 0, row.getRowIndex(), 1 );
         if( row.getRowIndex() < rows - 1 )
            row.setElement( 1, row.getRowIndex() + 1, 2 );
      } );
}

// The reduction on the host is blocked and on the GPU it has several phases, so larger matrices must be tested as well.
TYPED_TEST( MatrixComparisonTest, largeMatrices )
{
   using Matrix = typename TestFixture::MatrixType;
   using CSRMatrix = SparseMatrix< typename Matrix::RealType, TestDevice, typename Matrix::IndexType >;
   const int rows = 5000;
   Matrix a;
   a.setDimensions( rows, rows );
   TNL::Containers::Vector< typename Matrix::IndexType, TestDevice, typename Matrix::IndexType > capacities( rows, 2 );
   a.setRowCapacities( capacities );
   setBidiagonal( a );
   CSRMatrix b;
   b = a;
   expectEqual( a, b );
   b.setElement( 4999, 4999, 5 );
   expectDifferent( a, b, 4999, 4999 );
   b.setElement( 1234, 1235, 5 );
   expectDifferent( a, b, 1234, 1235 );
   b.setElement( 0, 0, 5 );
   expectDifferent( a, b, 0, 0 );
}

TEST( BinaryMatrixComparisonTest, binaryMatrices )
{
   using Binary = SparseMatrix< bool, TestDevice, int >;
   using General = SparseMatrix< double, TestDevice, int >;
   const Binary a( 2, 3, { { 0, 0, true }, { 1, 1, true }, { 1, 2, true } } );
   const Binary b( 2, 3, { { 0, 0, true }, { 1, 2, true } } );
   expectEqual( a, a );
   expectDifferent( a, b, 1, 1 );
   const General c( 2, 3, { { 0, 0, 1 }, { 1, 1, 1 }, { 1, 2, 1 } } );
   const General d( 2, 3, { { 0, 0, 1 }, { 1, 1, 1 }, { 1, 2, 3 } } );
   expectEqual( a, c );
   expectDifferent( a, d, 1, 2 );
}

#include "../main.h"
