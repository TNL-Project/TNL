#include <gtest/gtest.h>
#include <iostream>
#include <TNL/Matrices/SparseMatrix.h>
#include "SymmetricSparseMatrixTest.hpp"

// The root header of the test defines MatrixTypes and saveAndLoadTestFileName
// before including this file. When the header is parsed on its own (e.g. by
// clang-tidy), fall back to a representative instantiation.
#if defined( __INCLUDE_LEVEL__ ) && __INCLUDE_LEVEL__ == 0
   #include <TNL/Algorithms/Segments/CSR.h>

const char* saveAndLoadTestFileName = "test_SymmetricSparseMatrixTest_CSR_segments";
using MatrixTypes = ::testing::Types<
   TNL::Matrices::
      SparseMatrix< double, TNL::Devices::Host, int, TNL::Matrices::SymmetricMatrix, TNL::Algorithms::Segments::CSR > >;
#endif

// test fixture for typed tests
template< typename Matrix >
class MatrixTest : public ::testing::Test
{
protected:
   using MatrixType = Matrix;
};

TYPED_TEST_SUITE( MatrixTest, MatrixTypes );

TYPED_TEST( MatrixTest, setDimensionsTest )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_SetDimensions< MatrixType >();
}

TYPED_TEST( MatrixTest, setRowCapacitiesTest )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_SetRowCapacities< MatrixType >();
}

TYPED_TEST( MatrixTest, setLikeTest )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_SetLike< MatrixType, MatrixType >();
}

TYPED_TEST( MatrixTest, getNonzeroElementsCount )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_GetNonzeroElementsCount< MatrixType >();
}

TYPED_TEST( MatrixTest, setElementsTest )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_SetElements< MatrixType >();
}

TYPED_TEST( MatrixTest, resetTest )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_Reset< MatrixType >();
}

TYPED_TEST( MatrixTest, getRowTest )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_GetRow< MatrixType >();
}

TYPED_TEST( MatrixTest, setElementTest )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_SetElement< MatrixType >();
}

TYPED_TEST( MatrixTest, addElementTest )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_AddElement< MatrixType >();
}

TYPED_TEST( MatrixTest, vectorProductTest )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_VectorProduct< MatrixType >();
}

TYPED_TEST( MatrixTest, reduceRows )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_reduceRows< MatrixType >();
}

TYPED_TEST( MatrixTest, saveAndLoadTest )
{
   using MatrixType = typename TestFixture::MatrixType;

   test_SaveAndLoad< MatrixType >( saveAndLoadTestFileName );
}
