#pragma once

#include "SparseMatrixVectorProductTest.hpp"
#include "../MultipleGrids.h"

#include <gtest/gtest.h>

// The root header of the test defines TestMatrixType and MatrixTypes before
// including this file. When the header is parsed on its own (e.g. by
// clang-tidy), fall back to a representative instantiation.
#if defined( __INCLUDE_LEVEL__ ) && __INCLUDE_LEVEL__ == 0
   #include <TNL/Algorithms/Segments/CSR.h>
   #include <TNL/Matrices/SparseMatrix.h>

template< typename Real, typename Device, typename Index >
struct TestMatrixType
{
   using MatrixType =
      TNL::Matrices::SparseMatrix< Real, Device, Index, TNL::Matrices::GeneralMatrix, TNL::Algorithms::Segments::CSR >;
};

using MatrixTypes = ::testing::Types< TestMatrixType< double, TNL::Devices::Host, int > >;
#endif

// test fixture for typed tests
template< typename T >
class MatrixTest : public ::testing::Test
{
protected:
   using MatrixType = typename T::MatrixType;
};

TYPED_TEST_SUITE( MatrixTest, MatrixTypes );

TYPED_TEST( MatrixTest, vectorProductTest_zeroMatrix )
{
   using MatrixType = typename TestFixture::MatrixType;

   runWithMultipleGrids< typename MatrixType::DeviceType >( test_VectorProduct_zeroMatrix< MatrixType > );
}

TYPED_TEST( MatrixTest, vectorProductTest_smallMatrix1 )
{
   using MatrixType = typename TestFixture::MatrixType;

   runWithMultipleGrids< typename MatrixType::DeviceType >( test_VectorProduct_smallMatrix1< MatrixType > );
}

TYPED_TEST( MatrixTest, vectorProductTest_smallMatrix2 )
{
   using MatrixType = typename TestFixture::MatrixType;

   runWithMultipleGrids< typename MatrixType::DeviceType >( test_VectorProduct_smallMatrix2< MatrixType > );
}

TYPED_TEST( MatrixTest, vectorProductTest_smallMatrix3 )
{
   using MatrixType = typename TestFixture::MatrixType;

   runWithMultipleGrids< typename MatrixType::DeviceType >( test_VectorProduct_smallMatrix3< MatrixType > );
}

TYPED_TEST( MatrixTest, vectorProductTest_mediumSizeMatrix1 )
{
   using MatrixType = typename TestFixture::MatrixType;

   runWithMultipleGrids< typename MatrixType::DeviceType >( test_VectorProduct_mediumSizeMatrix1< MatrixType > );
}

TYPED_TEST( MatrixTest, vectorProductTest_mediumSizeMatrix2 )
{
   using MatrixType = typename TestFixture::MatrixType;

   runWithMultipleGrids< typename MatrixType::DeviceType >( test_VectorProduct_mediumSizeMatrix2< MatrixType > );
}

TYPED_TEST( MatrixTest, vectorProductTest_largeMatrix )
{
   using MatrixType = typename TestFixture::MatrixType;

   runWithMultipleGrids< typename MatrixType::DeviceType >( test_VectorProduct_largeMatrix< MatrixType > );
}

TYPED_TEST( MatrixTest, vectorProductTest_longRowsMatrix )
{
   using MatrixType = typename TestFixture::MatrixType;

   runWithMultipleGrids< typename MatrixType::DeviceType >( test_VectorProduct_longRowsMatrix< MatrixType > );
}
