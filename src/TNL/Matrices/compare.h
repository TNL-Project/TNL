// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

#include <TNL/Algorithms/reduce.h>
#include <TNL/Backend/Macros.h>

#include "MatrixBase.h"

namespace TNL::Matrices {

/**
 * \brief Result of the comparison of two matrices, see \ref compare.
 *
 * \tparam Index The type of the row and column indexes.
 */
template< typename Index >
struct MatrixComparison
{
   //! \brief `true` if the matrices are equal, `false` otherwise.
   bool equal = true;

   //! \brief Index of the first row in which the matrices differ, or \ref paddingIndex
   //! if the matrices are equal or have different dimensions.
   Index row = paddingIndex< Index >;

   //! \brief Column index of the first difference in the row, or \ref paddingIndex
   //! if the matrices are equal or have different dimensions.
   Index column = paddingIndex< Index >;
};

/**
 * \brief Compares two sparse matrices and finds the first element in which they differ.
 *
 * \tparam Matrix1 The type of the first sparse matrix or its view.
 * \tparam Matrix2 The type of the second sparse matrix or its view.
 *
 * The matrices can be stored in different formats,
 * but they must be allocated on the same device.
 * They are compared in the same way as by the comparison operator
 * of \ref TNL::Matrices::SparseMatrix "SparseMatrix":
 * the padding elements and the elements with an explicitly stored zero value
 * are skipped,
 * and the elements of each row are compared in the order
 * in which they are stored.
 * Rows which store the same elements in a different order are therefore
 * not equal, use \ref SparseMatrixBase::sortColumnIndexes to sort them first.
 *
 * If the matrices differ, the result contains the index of the first row
 * which is not equal and the column index of the first difference in this row.
 * If an element is stored in only one of the matrices,
 * it is the column index of this element
 * (provided that the elements of the row are sorted by the column indexes).
 *
 * \param matrix1 The first matrix.
 * \param matrix2 The second matrix.
 * \return The result of the comparison and the position of the first difference.
 *
 * \par Example
 * \code{.cpp}
 * const auto [ equal, row, column ] = TNL::Matrices::compare( matrix1, matrix2 );
 * if( ! equal )
 *    std::cout << "The matrices differ at " << row << ", " << column << std::endl;
 * \endcode
 */
template< typename Matrix1, typename Matrix2 >
[[nodiscard]] MatrixComparison< typename Matrix1::IndexType >
compare( const Matrix1& matrix1, const Matrix2& matrix2 );

}  // namespace TNL::Matrices

#include "compare.hpp"
