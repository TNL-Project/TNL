#pragma once

#include "SparseDenseMatrixOperationsTest.hpp"

#include <gtest/gtest.h>

// The root header of the test defines MatrixTypes before including this file.
// When the header is parsed on its own (e.g. by clang-tidy), fall back to a
// representative instantiation.
#if defined( __INCLUDE_LEVEL__ ) && __INCLUDE_LEVEL__ == 0
   #include <TNL/Algorithms/Segments/CSR.h>
   #include <TNL/Matrices/SparseMatrix.h>

using MatrixTypes = ::testing::Types<
   TNL::Matrices::
      SparseMatrix< double, TNL::Devices::Host, int, TNL::Matrices::GeneralMatrix, TNL::Algorithms::Segments::CSR > >;
#endif

// test fixture for typed tests
template< typename Matrix >
class SparseDenseMatrixOperationsTest : public ::testing::Test
{
protected:
   using MatrixType = Matrix;
   using RealType = typename Matrix::RealType;
   using DeviceType = typename Matrix::DeviceType;
   using IndexType = typename Matrix::IndexType;
   using SymmetricMatrixType =
      typename Matrix::template Self< RealType, DeviceType, IndexType, TNL::Matrices::SymmetricMatrix >;
};

TYPED_TEST_SUITE( SparseDenseMatrixOperationsTest, MatrixTypes );

TYPED_TEST( SparseDenseMatrixOperationsTest, copyDenseToDenseMatrix )
{
   using MatrixType = typename TestFixture::MatrixType;

   copyDenseToDenseMatrix_test< MatrixType >();
}

TYPED_TEST( SparseDenseMatrixOperationsTest, copySparseToDenseMatrix )
{
   using MatrixType = typename TestFixture::MatrixType;

   copySparseToDenseMatrix_test< MatrixType >();
}

TYPED_TEST( SparseDenseMatrixOperationsTest, copyDenseToSparseMatrix )
{
   using MatrixType = typename TestFixture::MatrixType;

   copyDenseToSparseMatrix_test< MatrixType >();
}
