// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

namespace TNL::Matrices {

/**
 * \brief Copies sparse matrix to sparse matrix.
 *
 * If the source matrix is \ref TNL::Matrices::GeneralMatrix and the target matrix
 * is \ref TNL::Matrices::SymmetricMatrix, the values of the source matrix are
 * assumed to be symmetric. No check is performed, only the lower part of the
 * matrix and its diagonal are copied.
 *
 * \tparam TargetMatrix is the target symmetric sparse matrix type.
 * \tparam SourceMatrix is the source general sparse matrix type.
 * \param A is the target symmetric sparse matrix.
 * \param B is the source general sparse matrix.
 */
template< typename TargetMatrix, typename SourceMatrix >
void
copySparseToSparseMatrix( TargetMatrix& A, const SourceMatrix& B );

template< typename Matrix1, typename Matrix2 >
void
copySymmetricSparseToGeneralSparseMatrix( Matrix1& A, const Matrix2& B );

template< typename Matrix1, typename Matrix2 >
void
copySparseMatrix( Matrix1& A, const Matrix2& B );

// NOTE: if `has_symmetric_pattern`, the sparsity pattern of `A` is assumed
// to be symmetric and it is just copied to `B`. Otherwise, the sparsity
// pattern of `A^T + A` is copied to `B`.
template< typename Matrix, typename AdjacencyMatrix >
void
copyAdjacencyStructure( const Matrix& A, AdjacencyMatrix& B, bool has_symmetric_pattern = false, bool ignore_diagonal = true );

// Applies a permutation to the rows of a sparse matrix and its inverse
// permutation to the columns of the matrix, i.e. A_perm = P*A*P^{-1}, where
// P is the permutation matrix represented by the perm vector and P^{-1} is the
// inverse permutation represented by the iperm vector.
template< typename Matrix1, typename Matrix2, typename PermutationArray >
void
reorderSparseMatrix( const Matrix1& matrix1, Matrix2& matrix2, const PermutationArray& perm, const PermutationArray& iperm );

/**
 * \brief Avoids unnecessary zero elements.
 *
 * This method is especially useful for removing of explicitly coded zero elements but it
 * also removes unnecessary padding elements.
 *
 * The flag \ref SparseMatrixBase::isPaddingFree is not detected. If the matrix contains no zero
 * elements, it is not changed and the flag is kept. Otherwise, the matrix is rebuilt and the flag
 * is reset. It is the responsibility of the user to set it, e.g. by
 * \ref SparseMatrixBase::detectPaddingFree, so that the matrix-vector product skips the test of
 * the padding elements.
 *
 * \tparam Matrix is the matrix type.
 * \param A is the matrix to be compressed.
 */
template< typename Matrix >
void
compressSparseMatrix( Matrix& A );

// TODO: the method does not belong here, but there is no better place...
template< typename Array1, typename Array2, typename PermutationArray >
void
reorderArray( const Array1& src, Array2& dest, const PermutationArray& perm );

}  // namespace TNL::Matrices

#include "SparseOperations.hpp"
