#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include <TNL/Algorithms/Segments/CSR.h>
#include <TNL/Algorithms/Segments/Ellpack.h>
#include <TNL/Containers/Vector.h>
#include <TNL/Matrices/MatrixType.h>
#include <TNL/Matrices/SparseMatrix.h>
#include <TNL/Matrices/SparseOperations.h>

// Tests of the flag telling that a sparse matrix contains no padding elements (SparseMatrixBase::isPaddingFree),
// which lets the matrix-vector product skip the test of the padding elements.

template< typename Device, typename Index, typename IndexAllocator >
using EllpackSegments = TNL::Algorithms::Segments::Ellpack< Device, Index, IndexAllocator >;

template< typename Matrix >
class SparseMatrixPaddingFreeTest : public ::testing::Test
{
protected:
   using MatrixType = Matrix;
};

using MatrixTypes = ::testing::Types<
   TNL::Matrices::SparseMatrix< double, TNL::Devices::Host, int, TNL::Matrices::GeneralMatrix, TNL::Algorithms::Segments::CSR >,
   TNL::Matrices::
      SparseMatrix< double, TNL::Devices::Host, int, TNL::Matrices::SymmetricMatrix, TNL::Algorithms::Segments::CSR >,
   TNL::Matrices::SparseMatrix< double, TNL::Devices::Host, int, TNL::Matrices::GeneralMatrix, EllpackSegments >
#if defined( __CUDACC__ ) || defined( __HIP__ )
   ,
   TNL::Matrices::SparseMatrix< double, TNL::Devices::Cuda, int, TNL::Matrices::GeneralMatrix, TNL::Algorithms::Segments::CSR >,
   TNL::Matrices::
      SparseMatrix< double, TNL::Devices::Cuda, int, TNL::Matrices::SymmetricMatrix, TNL::Algorithms::Segments::CSR >,
   TNL::Matrices::SparseMatrix< double, TNL::Devices::Cuda, int, TNL::Matrices::GeneralMatrix, EllpackSegments >
#endif
   >;

TYPED_TEST_SUITE( SparseMatrixPaddingFreeTest, MatrixTypes );

/*
 * Sets up the lower part of the 4x4 matrix (the whole matrix is symmetric, the general matrices store the lower part only)
 *
 *    /  1             \
 *    |  2  3          |
 *    |     4  5       |
 *    \  6     7  8    /
 *
 * with the row capacities increased by `extraCapacity`, i.e. with `extraCapacity` padding elements at the end of each row.
 */
template< typename Matrix >
void
setupMatrix( Matrix& matrix, int extraCapacity )
{
   // the matrix is set up directly, since the assignment from another type would compact the rows
   matrix.setDimensions( 4, 4 );
   matrix.setRowCapacities(
      TNL::Containers::Vector< int, TNL::Devices::Host, int >{
         1 + extraCapacity,
         2 + extraCapacity,
         2 + extraCapacity,
         3 + extraCapacity,
      } );
   matrix.setElement( 0, 0, 1 );
   matrix.setElement( 1, 0, 2 );
   matrix.setElement( 1, 1, 3 );
   matrix.setElement( 2, 1, 4 );
   matrix.setElement( 2, 2, 5 );
   matrix.setElement( 3, 0, 6 );
   matrix.setElement( 3, 2, 7 );
   matrix.setElement( 3, 3, 8 );
}

// Result of the product of the matrix and the vector ( 1, 2, 3, 4 ).
template< typename Matrix >
TNL::Containers::Vector< double, TNL::Devices::Host, int >
expectedProduct()
{
   if constexpr( Matrix::isSymmetric() )
      return { 1 + 2 * 2 + 6 * 4, 2 + 3 * 2 + 4 * 3, 4 * 2 + 5 * 3 + 7 * 4, 6 + 7 * 3 + 8 * 4 };
   else
      return { 1, 2 + 3 * 2, 4 * 2 + 5 * 3, 6 + 7 * 3 + 8 * 4 };
}

template< typename Matrix >
void
checkProduct( const Matrix& matrix )
{
   using Vector = TNL::Containers::Vector< double, typename Matrix::DeviceType, int >;
   Vector x{ 1, 2, 3, 4 };
   Vector y( 4, -1 );
   matrix.vectorProduct( x, y );
   EXPECT_EQ( y, expectedProduct< Matrix >() );
   // with the multiplicators
   y = 1;
   matrix.vectorProduct( x, y, 2.0, 1.0 );
   TNL::Containers::Vector< double, TNL::Devices::Host, int > expected = expectedProduct< Matrix >();
   expected = 2 * expected + 1;
   EXPECT_EQ( y, expected );
}

TYPED_TEST( SparseMatrixPaddingFreeTest, defaultAndDetection )
{
   using Matrix = typename TestFixture::MatrixType;
   Matrix matrix;
   EXPECT_FALSE( matrix.isPaddingFree() );

   // exact row capacities: CSR has no padding elements, Ellpack has the padding of its segments
   setupMatrix( matrix, 0 );
   EXPECT_FALSE( matrix.isPaddingFree() );
   const bool expected = ! Matrix::SegmentsType::havePadding();
   EXPECT_EQ( matrix.detectPaddingFree(), expected );
   EXPECT_EQ( matrix.isPaddingFree(), expected );
   checkProduct( matrix );

   // row capacities larger than the numbers of the elements: padding elements in all formats
   setupMatrix( matrix, 1 );
   EXPECT_FALSE( matrix.detectPaddingFree() );
   EXPECT_FALSE( matrix.isPaddingFree() );
   checkProduct( matrix );
}

TYPED_TEST( SparseMatrixPaddingFreeTest, productWithoutPaddingTest )
{
   using Matrix = typename TestFixture::MatrixType;
   Matrix matrix;
   setupMatrix( matrix, 0 );
   if( ! matrix.detectPaddingFree() )
      return;
   checkProduct( matrix );
   matrix.setPaddingFree( false );
   checkProduct( matrix );
}

TYPED_TEST( SparseMatrixPaddingFreeTest, resetByStructuralChanges )
{
   using Matrix = typename TestFixture::MatrixType;
   Matrix matrix;
   setupMatrix( matrix, 0 );

   matrix.setPaddingFree( true );
   matrix.setRowCapacities( TNL::Containers::Vector< int, TNL::Devices::Host, int >{ 2, 2, 2, 2 } );
   EXPECT_FALSE( matrix.isPaddingFree() );

   matrix.setPaddingFree( true );
   matrix.setDimensions( 5, 5 );
   EXPECT_FALSE( matrix.isPaddingFree() );

   matrix.setPaddingFree( true );
   matrix.reset();
   EXPECT_FALSE( matrix.isPaddingFree() );
}

TYPED_TEST( SparseMatrixPaddingFreeTest, copiesAndViews )
{
   using Matrix = typename TestFixture::MatrixType;
   for( bool flag : { false, true } ) {
      Matrix matrix;
      setupMatrix( matrix, 0 );
      matrix.setPaddingFree( flag );

      Matrix copy( matrix );
      EXPECT_EQ( copy.isPaddingFree(), flag );
      Matrix assigned;
      assigned = matrix;
      EXPECT_EQ( assigned.isPaddingFree(), flag );
      Matrix moved;
      moved = std::move( copy );
      EXPECT_EQ( moved.isPaddingFree(), flag );

      auto view = matrix.getView();
      EXPECT_EQ( view.isPaddingFree(), flag );
      EXPECT_EQ( view.getView().isPaddingFree(), flag );
      EXPECT_EQ( view.getConstView().isPaddingFree(), flag );
      const auto constView = matrix.getConstView();
      EXPECT_EQ( constView.isPaddingFree(), flag );
      auto boundView = matrix.getView();
      boundView.bind( view );
      EXPECT_EQ( boundView.isPaddingFree(), flag );

      // the views use the flag in the product
      if( ! flag || matrix.detectPaddingFree() ) {
         checkProduct( view );
         checkProduct( constView );
      }
      matrix.setPaddingFree( flag );
   }
}

TYPED_TEST( SparseMatrixPaddingFreeTest, copyAcrossDevices )
{
   using Matrix = typename TestFixture::MatrixType;
   using HostMatrix = typename Matrix::template Self< typename Matrix::RealType, TNL::Devices::Host >;
   for( bool flag : { false, true } ) {
      Matrix matrix;
      setupMatrix( matrix, 0 );
      matrix.setPaddingFree( flag && matrix.detectPaddingFree() );
      // the copy of a matrix with the same layout keeps the flag, the conversion of other formats resets it
      HostMatrix hostMatrix;
      hostMatrix = matrix;
      Matrix copy;
      copy = hostMatrix;
      if constexpr( std::is_same_v<
                       typename HostMatrix::SegmentsType::ViewType,
                       typename Matrix::SegmentsType::template ViewTemplate< TNL::Devices::Host, int > > )
      {
         EXPECT_EQ( hostMatrix.isPaddingFree(), matrix.isPaddingFree() );
         EXPECT_EQ( copy.isPaddingFree(), matrix.isPaddingFree() );
      }
      else {
         EXPECT_FALSE( copy.isPaddingFree() );
      }
      checkProduct( copy );
   }
}

TYPED_TEST( SparseMatrixPaddingFreeTest, compressSparseMatrix )
{
   using Matrix = typename TestFixture::MatrixType;
   Matrix matrix;
   setupMatrix( matrix, 1 );
   EXPECT_FALSE( matrix.isPaddingFree() );
   // the compression does not detect the flag, it is the responsibility of the user
   TNL::Matrices::compressSparseMatrix( matrix );
   EXPECT_FALSE( matrix.isPaddingFree() );
   EXPECT_EQ( matrix.detectPaddingFree(), ! Matrix::SegmentsType::havePadding() );
   checkProduct( matrix );

   // explicit zeros are removed as well
   matrix.setElement( 3, 2, 0 );
   TNL::Matrices::compressSparseMatrix( matrix );
   EXPECT_FALSE( matrix.isPaddingFree() );
   EXPECT_EQ( matrix.detectPaddingFree(), ! Matrix::SegmentsType::havePadding() );
   if constexpr( ! Matrix::SegmentsType::havePadding() ) {
      EXPECT_EQ( matrix.getRowCapacity( 3 ), 2 );
   }
}

#include "../main.h"
