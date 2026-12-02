#include <TNL/Algorithms/Segments/AdaptiveCSR.h>
#include <TNL/Matrices/SparseMatrix.h>

#include "BinarySparseMatrixTest.hpp"

#include <gtest/gtest.h>

// test fixture for typed tests
template< typename Matrix >
class BinaryMatrixTest_CSR : public ::testing::Test
{
protected:
   using CSRMatrixType = Matrix;
};

// types for which MatrixTest is instantiated
using CSRMatrixTypes = ::testing::Types<
#if ! defined( __CUDACC__ ) && ! defined( __HIP__ )
   TNL::Matrices::
      SparseMatrix< bool, TNL::Devices::Host, int, TNL::Matrices::GeneralMatrix, TNL::Algorithms::Segments::AdaptiveCSR, int >,
   TNL::Matrices::
      SparseMatrix< bool, TNL::Devices::Host, long, TNL::Matrices::GeneralMatrix, TNL::Algorithms::Segments::AdaptiveCSR, int >
#elif defined( __CUDACC__ )
   TNL::Matrices::
      SparseMatrix< bool, TNL::Devices::Cuda, int, TNL::Matrices::GeneralMatrix, TNL::Algorithms::Segments::AdaptiveCSR, int >,
   TNL::Matrices::
      SparseMatrix< bool, TNL::Devices::Cuda, long, TNL::Matrices::GeneralMatrix, TNL::Algorithms::Segments::AdaptiveCSR, int >
#elif defined( __HIP__ )
   TNL::Matrices::
      SparseMatrix< bool, TNL::Devices::Hip, int, TNL::Matrices::GeneralMatrix, TNL::Algorithms::Segments::AdaptiveCSR, int >,
   TNL::Matrices::
      SparseMatrix< bool, TNL::Devices::Hip, long, TNL::Matrices::GeneralMatrix, TNL::Algorithms::Segments::AdaptiveCSR, int >
#endif
   >;

TYPED_TEST_SUITE( BinaryMatrixTest_CSR, CSRMatrixTypes );

TYPED_TEST( BinaryMatrixTest_CSR, setDimensionsTest )
{
   using CSRMatrixType = TestFixture::CSRMatrixType;

   test_SetDimensions< CSRMatrixType >();
}

TYPED_TEST( BinaryMatrixTest_CSR, setRowCapacitiesTest )
{
   using CSRMatrixType = TestFixture::CSRMatrixType;

   test_SetRowCapacities< CSRMatrixType >();
}

TYPED_TEST( BinaryMatrixTest_CSR, setLikeTest )
{
   using CSRMatrixType = TestFixture::CSRMatrixType;

   test_SetLike< CSRMatrixType, CSRMatrixType >();
}

TYPED_TEST( BinaryMatrixTest_CSR, resetTest )
{
   using CSRMatrixType = TestFixture::CSRMatrixType;

   test_Reset< CSRMatrixType >();
}

TYPED_TEST( BinaryMatrixTest_CSR, getRowTest )
{
   using CSRMatrixType = TestFixture::CSRMatrixType;

   test_GetRow< CSRMatrixType >();
}

TYPED_TEST( BinaryMatrixTest_CSR, setElementTest )
{
   using CSRMatrixType = TestFixture::CSRMatrixType;

   test_SetElement< CSRMatrixType >();
}

TYPED_TEST( BinaryMatrixTest_CSR, vectorProductTest )
{
   using CSRMatrixType = TestFixture::CSRMatrixType;

   test_VectorProduct< CSRMatrixType >();
}

TYPED_TEST( BinaryMatrixTest_CSR, reduceRows )
{
   using CSRMatrixType = TestFixture::CSRMatrixType;

   test_reduceRows< CSRMatrixType >();
}

TYPED_TEST( BinaryMatrixTest_CSR, saveAndLoadTest )
{
   using CSRMatrixType = TestFixture::CSRMatrixType;

   test_SaveAndLoad< CSRMatrixType >( "test_BinarySparseMatrixTest_CSR" );
}

TYPED_TEST( BinaryMatrixTest_CSR, comparisonTest )
{
   using CSRMatrixType = TestFixture::CSRMatrixType;

   test_Comparison< CSRMatrixType >();
}

#include "../main.h"
