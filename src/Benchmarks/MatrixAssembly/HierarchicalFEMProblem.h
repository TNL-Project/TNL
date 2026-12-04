// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include <TNL/Backend/Macros.h>

#include "AssemblyProblem.h"

namespace TNL::Benchmarks::MatrixAssembly {

/**
 * \brief Galerkin matrix of the 1D reaction-diffusion problem in a hierarchical finite element basis.
 *
 * The matrix discretizes the problem `-u'' + u = f` in `(0, 1)` with `u(0) = u(1) = 0`,
 * i.e. `A_ij = ∫ φ_i' φ_j' + ∫ φ_i φ_j`.
 * The interval is divided into *C* coarse elements of the length `H = 1 / C`
 * and the basis consists of
 *
 * - the piecewise linear nodal functions of the *C - 1* interior nodes of the coarse mesh,
 * - the hierarchical (Faber-Schauder) functions on each element:
 *   on the level `l = 0, ..., L`, the element contains `2^l` hat functions
 *   whose supports have the length `h_l = H 2^-l` and cover the element.
 *
 * The matrix has `N = C 2^(L+1) - 1` rows.
 * It is symmetric and positive definite and its elements are given by explicit formulas:
 *
 * - the diagonal is `4 / h + h / 3` for the hierarchical functions
 *   and `2 / H + 2 H / 3` for the nodal functions,
 * - a hierarchical function and its strict descendant *j* (a finer function with
 *   the support inside its support) give `h_j / 2 * φ_i( c_j )`, where `c_j` is the center
 *   of the support of the finer function,
 * - a nodal function and a hierarchical function *j* on one of its two elements give
 *   `h_j / 2 * φ_i( c_j )` as well,
 * - neighboring nodal functions give `-1 / H + H / 6`.
 *
 * The derivatives of different hierarchical functions are orthogonal and the hierarchical
 * functions are orthogonal to the derivatives of the nodal functions, so the stiffness part
 * contributes only to the diagonal and to the coupling of the nodal functions.
 *
 * The functions are numbered like a binary heap with *C* roots: the 1-based index
 * of the hierarchical function on the level *l* of the element *e* is `( C + e ) 2^l + k`,
 * where `k = 0, ..., 2^l - 1`, and the nodal function of the node `m = 1, ..., C - 1`
 * has the index *m*.
 * The row of the matrix is the 1-based index minus one.
 * The parent of a hierarchical function on the level `l > 0` has the index `i / 2`
 * and its descendants on the level `l + d` have the indexes from `i 2^d` to `( i + 1 ) 2^d - 1`.
 * The nodal functions come first and the hierarchical functions follow level by level.
 *
 * The row of a hierarchical function on the level *l* has `2^(L-l+1) - 1 + l` elements
 * plus one or two elements for the adjacent nodal functions (if `C > 1`).
 * Hence the lengths of the rows grow exponentially towards the coarse levels,
 * the longest rows (of the nodal functions) have up to `2 (2^(L+1) - 1) + 3` elements.
 * The parameters *L* and *C* control the range of the row lengths and the size
 * of the matrix independently.
 *
 * Unlike the graph Laplacian (see \ref GraphProblem), each row is computed from its index
 * only, so the matrix can be assembled on the GPU without any input data.
 * The values are computed so that the host and the GPU give the same results.
 *
 * All methods marked with `__cuda_callable__` can be used in GPU kernels and the
 * object can be captured by value in lambda functions, so it serves as its own view
 * (see \ref AssemblyProblemBase).
 */
template< typename Real, typename Index >
struct HierarchicalFEMProblem : public AssemblyProblemBase< HierarchicalFEMProblem< Real, Index >, Real, Index >
{
   HierarchicalFEMProblem() = default;

   /**
    * \brief Constructs the problem.
    *
    * \param maxLevel is the finest level *L* of the hierarchical functions on each element.
    * \param elements is the number *C* of the elements of the coarse mesh.
    */
   HierarchicalFEMProblem( int maxLevel, Index elements )
   : maxLevel( maxLevel ),
     elements( elements )
   {
      if( maxLevel < 0 || maxLevel >= std::numeric_limits< Index >::digits - 1 )
         throw std::invalid_argument( "invalid maximal level of the hierarchical basis: " + std::to_string( maxLevel ) );
      if( elements < 1 )
         throw std::invalid_argument( "invalid number of the coarse elements: " + std::to_string( elements ) );

      // the number of rows and non-zero elements must fit into Index
      const long double functions = std::ldexp( 1.0L, maxLevel + 1 ) - 1;  // hierarchical functions per element
      const long double coarseNodes = static_cast< long double >( elements ) - 1;
      const long double rowsEstimate = elements * functions + coarseNodes;
      const long double nonzerosEstimate =
         elements * ( ( 2.0L * maxLevel - 1 ) * ( functions + 1 ) + 3 ) + 4 * coarseNodes * functions + 3 * coarseNodes;
      if( rowsEstimate >= std::numeric_limits< Index >::max() || nonzerosEstimate > std::numeric_limits< Index >::max() )
         throw std::invalid_argument( "the hierarchical FEM problem " + getSizeString() + " is too large for the index type" );

      const std::int64_t C = elements;
      const std::int64_t L = maxLevel;
      const std::int64_t F = ( static_cast< std::int64_t >( 2 ) << L ) - 1;
      rows = static_cast< Index >( C * ( F + 1 ) - 1 );
      // within the elements (see the derivation for one element), the coupling of the nodal and
      // the hierarchical functions and the coupling of the nodal functions
      nonzeros = static_cast< Index >(
         C * ( ( 2 * L - 1 ) * ( F + 1 ) + 3 ) + 4 * ( C - 1 ) * F + ( C - 1 ) + 2 * std::max< std::int64_t >( C - 2, 0 ) );
      if( C == 1 )
         maxRowLength = static_cast< Index >( F );
      else
         maxRowLength = static_cast< Index >(
            std::max( 2 * F + std::min< std::int64_t >( C - 1, 3 ), F + std::min< std::int64_t >( C - 1, 2 ) ) );

      log2Elements = floorLog2( elements );
      // the values shared by many rows are computed once on the host
      coarseStep = Real( 1 ) / static_cast< Real >( elements );
      coarseDiagonal = Real( 2 ) / coarseStep + Real( 2 ) * coarseStep / Real( 3 );
      coarseOffDiagonal = coarseStep / Real( 6 ) - Real( 1 ) / coarseStep;
   }

   [[nodiscard]] std::string
   getName() const
   {
      return "Hierarchical FEM";
   }

   [[nodiscard]] std::string
   getSizeString() const
   {
      return "L " + std::to_string( maxLevel ) + " C " + std::to_string( elements );
   }

   //! \brief The view used in kernels on `Device` is the problem itself.
   template< typename Device >
   [[nodiscard]] HierarchicalFEMProblem
   getView() const
   {
      return *this;
   }

   [[nodiscard]] __cuda_callable__
   Index
   getRows() const
   {
      return rows;
   }

   //! \brief Number of non-zero elements of the whole matrix.
   [[nodiscard]] __cuda_callable__
   Index
   getNonzeroElementsCount() const
   {
      return nonzeros;
   }

   //! \brief Maximal number of non-zero elements in one row of the matrix.
   [[nodiscard]] __cuda_callable__
   Index
   getMaxRowLength() const
   {
      return maxRowLength;
   }

   //! \brief Number of non-zero elements in the given row.
   [[nodiscard]] __cuda_callable__
   Index
   getRowLength( Index row ) const
   {
      const Index index = row + 1;
      if( index < elements ) {
         // nodal function: the two adjacent elements and the neighboring nodal functions
         return 2 * getFunctionsPerElement() + 1 + ( index >= 2 ) + ( index <= elements - 2 );
      }
      const int level = getLevel( index );
      const Index element = ( index >> level ) - elements;
      // adjacent nodal functions, ancestors, the diagonal and descendants
      return getAdjacentNodesCount( element ) + level + ( Index( 2 ) << ( maxLevel - level ) ) - 1;
   }

   /**
    * \brief Calls `f( localIdx, column, value )` for all non-zero elements of the row.
    *
    * The elements are visited in ascending order of the column indexes.
    */
   template< typename Function >
   __cuda_callable__
   void
   forRowElements( Index row, Function&& f ) const
   {
      const Index index = row + 1;
      Index localIdx = 0;
      if( index < elements ) {
         // nodal function of the node `index`
         const Index node = index;
         if( node >= 2 )
            f( localIdx++, node - 2, coarseOffDiagonal );
         f( localIdx++, node - 1, coarseDiagonal );
         if( node <= elements - 2 )
            f( localIdx++, node, coarseOffDiagonal );
         // hierarchical functions of the elements `node - 1` and `node`, level by level
         for( int level = 0; level <= maxLevel; level++ ) {
            const Index count = Index( 1 ) << level;
            const Index first = ( elements + node - 1 ) << level;
            for( Index k = 0; k < count; k++ )
               f( localIdx++, first + k - 1, getNodalValue( node, node - 1, level, k ) );
            for( Index k = 0; k < count; k++ )
               f( localIdx++, first + count + k - 1, getNodalValue( node, node, level, k ) );
         }
         return;
      }

      // hierarchical function on the level `level` of the element `element`
      const int level = getLevel( index );
      const Index element = ( index >> level ) - elements;
      const Index k = index - ( ( elements + element ) << level );
      if( element >= 1 )
         f( localIdx++, element - 1, getNodalValue( element, element, level, k ) );
      if( element <= elements - 2 )
         f( localIdx++, element, getNodalValue( element + 1, element, level, k ) );
      for( int s = level; s >= 1; s-- )
         f( localIdx++, ( index >> s ) - 1, getHierarchicalValue( level - s, k >> s, level, k ) );
      f( localIdx++, row, getHierarchicalDiagonal( level ) );
      for( int d = 1; d <= maxLevel - level; d++ ) {
         const Index count = Index( 1 ) << d;
         const Index first = index << d;
         for( Index i = 0; i < count; i++ )
            f( localIdx++, first + i - 1, getHierarchicalValue( level, k, level + d, ( k << d ) + i ) );
      }
   }

   /**
    * \brief Returns the element with the given local index in the row.
    *
    * The element is the same as the one passed by \ref forRowElements with the same local index,
    * but it is computed directly in constant time, so the elements of one row can be
    * computed by different threads.
    *
    * \return `false` if `localIdx` is not smaller than the length of the row.
    */
   [[nodiscard]] __cuda_callable__
   bool
   getRowElement( Index row, Index localIdx, Index& column, Real& value ) const
   {
      if( localIdx >= getRowLength( row ) )
         return false;
      const Index index = row + 1;
      if( index < elements ) {
         // nodal function of the node `index`
         const Index node = index;
         const Index coarseCount = 1 + ( node >= 2 ) + ( node <= elements - 2 );
         if( localIdx < coarseCount ) {
            column = node - 2 + localIdx + ( node < 2 );
            value = column == row ? coarseDiagonal : coarseOffDiagonal;
            return true;
         }
         // the level `level` has `2^level` functions of the element `node - 1` and `2^level`
         // functions of the element `node`, it starts at `2 ( 2^level - 1 )`
         const Index j = localIdx - coarseCount;
         const int level = floorLog2( j / 2 + 1 );
         const Index count = Index( 1 ) << level;
         const Index offset = j - 2 * ( count - 1 );
         column = ( ( elements + node - 1 ) << level ) + offset - 1;
         if( offset < count )
            value = getNodalValue( node, node - 1, level, offset );
         else
            value = getNodalValue( node, node, level, offset - count );
         return true;
      }

      // hierarchical function on the level `level` of the element `element`
      const int level = getLevel( index );
      const Index element = ( index >> level ) - elements;
      const Index k = index - ( ( elements + element ) << level );
      const Index adjacentNodes = getAdjacentNodesCount( element );
      if( localIdx < adjacentNodes ) {
         // nodal functions of the nodes `element` and `element + 1`
         const Index node = element + localIdx + ( element < 1 );
         column = node - 1;
         value = getNodalValue( node, element, level, k );
         return true;
      }
      const Index j = localIdx - adjacentNodes;
      if( j < level ) {
         // ancestors from the coarsest one
         const int s = level - j;
         column = ( index >> s ) - 1;
         value = getHierarchicalValue( level - s, k >> s, level, k );
         return true;
      }
      if( j == level ) {
         column = row;
         value = getHierarchicalDiagonal( level );
         return true;
      }
      // descendants, the level `level + d` starts at `2^d - 2`
      const Index descendant = j - level - 1;
      const int d = floorLog2( descendant + 2 );
      const Index i = descendant - ( ( Index( 1 ) << d ) - 2 );
      column = ( index << d ) + i - 1;
      value = getHierarchicalValue( level, k, level + d, ( k << d ) + i );
      return true;
   }

protected:
   //! \brief Returns the base-2 logarithm of `x > 0` rounded down.
   [[nodiscard]] __cuda_callable__
   static int
   floorLog2( Index x )
   {
#if defined( __CUDA_ARCH__ ) || defined( __HIP_DEVICE_COMPILE__ )
      if constexpr( sizeof( Index ) <= sizeof( unsigned int ) )
         return 31 - __clz( static_cast< unsigned int >( x ) );
      else
         return 63 - __clzll( static_cast< unsigned long long >( x ) );
#else
      int log = 0;
      while( x >>= 1 )
         log++;
      return log;
#endif
   }

   //! \brief Number of the hierarchical functions on one element.
   [[nodiscard]] __cuda_callable__
   Index
   getFunctionsPerElement() const
   {
      return ( Index( 2 ) << maxLevel ) - 1;
   }

   //! \brief Number of the interior nodes of the coarse mesh at the ends of the element.
   [[nodiscard]] __cuda_callable__
   Index
   getAdjacentNodesCount( Index element ) const
   {
      return ( element >= 1 ) + ( element <= elements - 2 );
   }

   //! \brief Returns the level of the hierarchical function with the given 1-based index.
   [[nodiscard]] __cuda_callable__
   int
   getLevel( Index index ) const
   {
      int level = floorLog2( index ) - log2Elements;
      if( ( elements << level ) > index )
         level--;
      return level;
   }

   //! \brief Returns the center of the support of a hierarchical function in units of `H 2^-(L+1)` from the element start.
   [[nodiscard]] __cuda_callable__
   Index
   getCenter( int level, Index k ) const
   {
      return ( 2 * k + 1 ) << ( maxLevel - level );
   }

   //! \brief Returns `h / 2` for the hierarchical functions on the given level.
   [[nodiscard]] __cuda_callable__
   Real
   getHalfStep( int level ) const
   {
      return coarseStep / static_cast< Real >( Index( 2 ) << level );
   }

   //! \brief Diagonal element `4 / h + h / 3` of a hierarchical function on the given level.
   [[nodiscard]] __cuda_callable__
   Real
   getHierarchicalDiagonal( int level ) const
   {
      const Real h = coarseStep / static_cast< Real >( Index( 1 ) << level );
      return Real( 4 ) / h + h / Real( 3 );
   }

   /**
    * \brief Element of a hierarchical function and its strict descendant on the same element.
    *
    * The value is `h_j / 2 * φ_i( c_j )`, where `φ_i( c_j ) = ( s_i - 2 |c_j - c_i| ) / s_i`
    * and `s_i` is the length of the support of the coarser function.
    * All the positions are integers in the units of `H 2^-(L+1)`, so the value is
    * computed with one multiplication and one division.
    */
   [[nodiscard]] __cuda_callable__
   Real
   getHierarchicalValue( int coarseLevel, Index coarseK, int fineLevel, Index fineK ) const
   {
      const Index coarseCenter = getCenter( coarseLevel, coarseK );
      const Index fineCenter = getCenter( fineLevel, fineK );
      const Index distance = fineCenter > coarseCenter ? fineCenter - coarseCenter : coarseCenter - fineCenter;
      const Index support = Index( 2 ) << ( maxLevel - coarseLevel );
      return getHalfStep( fineLevel ) * static_cast< Real >( support - 2 * distance ) / static_cast< Real >( support );
   }

   /**
    * \brief Element of the nodal function of the given node and a hierarchical function
    * on the element `element` (which is `node - 1` or `node`).
    *
    * The nodal function is linear on the element, so the value is `h_j / 2 * φ_node( c_j )`.
    */
   [[nodiscard]] __cuda_callable__
   Real
   getNodalValue( Index node, Index element, int level, Index k ) const
   {
      const Index units = Index( 2 ) << maxLevel;
      const Index center = getCenter( level, k );
      // the node is at the end of the element `node - 1` and at the start of the element `node`,
      // the nodal function grows linearly from zero at the other end of the element
      const Index fromOtherEnd = element < node ? center : units - center;
      return getHalfStep( level ) * static_cast< Real >( fromOtherEnd ) / static_cast< Real >( units );
   }

   int maxLevel = 0;
   Index elements = 1;
   int log2Elements = 0;
   Index rows = 1;
   Index nonzeros = 1;
   Index maxRowLength = 1;
   Real coarseStep = 1;
   Real coarseDiagonal = 0;
   Real coarseOffDiagonal = 0;
};

}  // namespace TNL::Benchmarks::MatrixAssembly
