#pragma once

#include "SparseMatrixOperationsTest.hpp"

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
class SparseMatrixOperationsTest : public ::testing::Test
{
protected:
   using MatrixType = Matrix;
   using RealType = Matrix::RealType;
   using DeviceType = Matrix::DeviceType;
   using IndexType = Matrix::IndexType;
   using SymmetricMatrixType = Matrix::template Self< RealType, DeviceType, IndexType, TNL::Matrices::SymmetricMatrix >;
};

TYPED_TEST_SUITE( SparseMatrixOperationsTest, MatrixTypes );

TYPED_TEST( SparseMatrixOperationsTest, copySparseToSparseMatrix )
{
   using MatrixType = TestFixture::MatrixType;
   using SymmetricMatrixType = TestFixture::SymmetricMatrixType;

   copySparseToSparseMatrix_test< MatrixType, SymmetricMatrixType >();
}

TYPED_TEST( SparseMatrixOperationsTest, copySparseToSparseMatrixWithDifferentDevice )
{
   using MatrixType = TestFixture::MatrixType;
   using SymmetricMatrixType = TestFixture::SymmetricMatrixType;
   using DeviceType = MatrixType::DeviceType;

   using HostMatrixType = MatrixType::template Self< typename MatrixType::RealType, TNL::Devices::Host >;
   using HostSymmetricMatrixType =
      SymmetricMatrixType::template Self< typename SymmetricMatrixType::RealType, TNL::Devices::Host >;

   if constexpr( ! std::is_same_v< DeviceType, TNL::Devices::Host >
                 && ! std::is_same_v< DeviceType, TNL::Devices::Sequential > )
   {
      copySparseToSparseMatrixWithDifferentDevice_test<
         HostMatrixType,
         MatrixType,
         HostSymmetricMatrixType,
         SymmetricMatrixType >();
      copySparseToSparseMatrixWithDifferentDevice_test<
         MatrixType,
         HostMatrixType,
         SymmetricMatrixType,
         HostSymmetricMatrixType >();
   }
}

TYPED_TEST( SparseMatrixOperationsTest, copySparseMatrixElementsAcrossDevicesInChunks )
{
   using MatrixType = TestFixture::MatrixType;
   using SymmetricMatrixType = TestFixture::SymmetricMatrixType;
   using RealType = MatrixType::RealType;
   using DeviceType = MatrixType::DeviceType;

   // In host builds, Sequential serves as the other device, so the copy across devices is tested as well
   using OtherDeviceType =
      std::conditional_t< std::is_same_v< DeviceType, TNL::Devices::Host >, TNL::Devices::Sequential, TNL::Devices::Host >;
   using OtherMatrixType = MatrixType::template Self< RealType, OtherDeviceType >;
   using OtherSymmetricMatrixType = SymmetricMatrixType::template Self< RealType, OtherDeviceType >;

   copySparseMatrixElementsAcrossDevicesInChunks_test< OtherMatrixType, MatrixType, OtherSymmetricMatrixType >();
   copySparseMatrixElementsAcrossDevicesInChunks_test< MatrixType, OtherMatrixType, SymmetricMatrixType >();
}

TYPED_TEST( SparseMatrixOperationsTest, assignmentOperator )
{
   using MatrixType = TestFixture::MatrixType;
   using SymmetricMatrixType = TestFixture::SymmetricMatrixType;

   if constexpr( ! std::is_same_v< typename MatrixType::RealType, long > ) {
      assignmentOperator_test< MatrixType, SymmetricMatrixType >();
   }
}

TYPED_TEST( SparseMatrixOperationsTest, assignmentOperatorWithDifferentDevice )
{
   using MatrixType = TestFixture::MatrixType;
   using SymmetricMatrixType = TestFixture::SymmetricMatrixType;
   using DeviceType = MatrixType::DeviceType;

   using HostMatrixType = MatrixType::template Self< typename MatrixType::RealType, TNL::Devices::Host >;
   using HostSymmetricMatrixType =
      SymmetricMatrixType::template Self< typename SymmetricMatrixType::RealType, TNL::Devices::Host >;

   if constexpr( ! std::is_same_v< DeviceType, TNL::Devices::Host >
                 && ! std::is_same_v< DeviceType, TNL::Devices::Sequential > )
   {
      if constexpr( ! std::is_same_v< typename MatrixType::RealType, long > ) {
         assignmentOperatorWithDifferentDevice_test<
            HostMatrixType,
            MatrixType,
            HostSymmetricMatrixType,
            SymmetricMatrixType >();
         assignmentOperatorWithDifferentDevice_test<
            MatrixType,
            HostMatrixType,
            SymmetricMatrixType,
            HostSymmetricMatrixType >();
      }
   }
}

TYPED_TEST( SparseMatrixOperationsTest, compressSparseMatrix )
{
   using MatrixType = TestFixture::MatrixType;

   compressSparseMatrix_test< MatrixType >();
}
