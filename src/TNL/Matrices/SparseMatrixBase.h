// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/TypeTraits.h>
#include <TNL/Algorithms/SegmentsReductionKernels/DefaultKernel.h>
#include <TNL/Algorithms/SegmentsReductionKernels/isSegmentReductionKernel.h>
#include <TNL/Algorithms/Segments/LaunchConfiguration.h>
#include "MatrixBase.h"
#include "SparseMatrixRowView.h"

namespace TNL::Matrices {

/**
 * \brief Implementation of sparse matrix view.
 *
 * It serves as an accessor to \ref SparseMatrix for example when passing the
 * matrix to lambda functions. SparseMatrix view can be also created in CUDA
 * kernels.
 *
 * \tparam Real is a type of matrix elements. If \e Real equals \e bool the
 *         matrix is treated as binary and so the matrix elements values are
 *         not stored in the memory since we need to remember only coordinates
 *         of non-zero elements (which equal one).
 * \tparam Device is a device where the matrix is allocated.
 * \tparam Index is a type for indexing of the matrix elements.
 * \tparam MatrixType specifies a symmetry of matrix. See \ref MatrixType.
 *         Symmetric matrices store only lower part of the matrix and its
 *         diagonal. The upper part is reconstructed on the fly.  GeneralMatrix
 *         with no symmetry is used by default.
 * \tparam Segments is a structure representing the sparse matrix format.
 *         Depending on the pattern of the non-zero elements different matrix
 *         formats can perform differently especially on GPUs. By default
 *         \ref Algorithms::Segments::CSR format is used. See also
 *         \ref Algorithms::Segments::Ellpack,
 *         \ref Algorithms::Segments::SlicedEllpack,
 *         \ref Algorithms::Segments::ChunkedEllpack, and
 *         \ref Algorithms::Segments::BiEllpack.
 * \tparam ComputeReal is the same as \e Real mostly but for binary matrices it
 *         is set to \e Index type. This can be changed by the user, of course.
 */
template< typename Real, typename Device, typename Index, typename MatrixType_, typename SegmentsView, typename ComputeReal >
class SparseMatrixBase : public MatrixBase< Real, Device, Index, MatrixType_, SegmentsView::getOrganization() >
{
   static_assert(
      ! MatrixType_::isSymmetric() || ! std::is_same_v< Device, Devices::Cuda >
         || (std::is_same_v< std::decay_t< Real >, float > || std::is_same_v< std::decay_t< Real >, double > || std::is_same_v< std::decay_t< Real >, int > || std::is_same_v< std::decay_t< Real >, long long int > || std::is_same_v< std::decay_t< Real >, bool >),
      "Given Real type is not supported by atomic operations on GPU which are necessary for symmetric operations." );

   using Base = MatrixBase< Real, Device, Index, MatrixType_, SegmentsView::getOrganization() >;

public:
   /**
    * \brief Type of the container view for matrix element column indexes.
    */
   using ColumnIndexesViewType =
      Containers::VectorView< typename TNL::copy_const< Index >::template from< Real >::type, Device, Index >;

   /**
    * \brief Type of the kernel used for parallel reductions on segments.
    *
    * We are assuming that the default segments reduction kernel provides
    * a *static* reduceAllSegments method, and thus it does not have to be
    * instantiated and initialized. If the user wants to use a more
    * complicated kernel, such as CSRAdaptive, it must be instantiated and
    * initialized by the user and the object must be passed to the
    * vectorProduct or reduceRows method.
    */
   using DefaultSegmentsReductionKernel = typename Algorithms::SegmentsReductionKernels::DefaultKernel< SegmentsView >::type;

   /**
    * \brief The type of matrix elements.
    */
   using RealType = typename Base::RealType;

   using ComputeRealType = ComputeReal;

   /**
    * \brief The device where the matrix is allocated.
    */
   using DeviceType = Device;

   /**
    * \brief The type used for matrix elements indexing.
    */
   using IndexType = Index;

   /**
    * \brief The type of matrix - general or symmetric.
    */
   using MatrixType = MatrixType_;

   /**
    * \brief Type of segments view used by this matrix. It represents the sparse matrix format.
    */
   using SegmentsViewType = SegmentsView;

   //! \brief Type of constant view of the segments.
   using ConstSegmentsViewType = typename SegmentsViewType::ConstViewType;

   /**
    * \brief Type for accessing matrix rows.
    */
   using RowView =
      SparseMatrixRowView< typename SegmentsViewType::SegmentViewType, typename Base::ValuesViewType, ColumnIndexesViewType >;

   /**
    * \brief Type for accessing constant matrix rows.
    */
   using ConstRowView = typename RowView::ConstRowView;

   /**
    * \brief Constructor with no parameters.
    */
   __cuda_callable__
   SparseMatrixBase() = default;

   /**
    * \brief Constructor with all necessary data and views.
    *
    * \param rows is a number of matrix rows.
    * \param columns is a number of matrix columns.
    * \param values is a vector view with matrix elements values.
    * \param columnIndexes is a vector view with matrix elements column indexes.
    * \param segments is a segments view representing the sparse matrix format.
    */
   __cuda_callable__
   SparseMatrixBase(
      IndexType rows,
      IndexType columns,
      typename Base::ValuesViewType values,
      ColumnIndexesViewType columnIndexes,
      SegmentsViewType segments );

   /**
    * \brief Copy constructor.
    *
    * \param matrix is an input sparse matrix view.
    */
   __cuda_callable__
   SparseMatrixBase( const SparseMatrixBase& matrix ) = default;

   /**
    * \brief Move constructor.
    *
    * \param matrix is an input sparse matrix view.
    */
   __cuda_callable__
   SparseMatrixBase( SparseMatrixBase&& matrix ) noexcept = default;

   /**
    * \brief Copy-assignment operator.
    *
    * It is a deleted function, because sparse matrix assignment in general
    * requires reallocation.
    */
   SparseMatrixBase&
   operator=( const SparseMatrixBase& ) = delete;

   /**
    * \brief Move-assignment operator.
    */
   SparseMatrixBase&
   operator=( SparseMatrixBase&& ) = delete;

   /**
    * \brief Returns string with serialization type.
    *
    * \return \ref String with the serialization type.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_getSerializationType.cpp
    * \par Output
    * \include SparseMatrixExample_getSerializationType.out
    */
   [[nodiscard]] static std::string
   getSerializationType();

   /**
    * \brief Computes number of non-zeros in each row.
    *
    * \param rowLengths is a vector into which the number of non-zeros in each row
    * will be stored.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_getCompressedRowLengths.cpp
    * \par Output
    * \include SparseMatrixExample_getCompressedRowLengths.out
    */
   template< typename Vector >
   void
   getCompressedRowLengths( Vector& rowLengths ) const;

   /**
    * \brief Compute capacities of all rows.
    *
    * The row capacities are not stored explicitly and must be computed.
    *
    * \param rowCapacities is a vector where the row capacities will be stored.
    */
   template< typename Vector >
   void
   getRowCapacities( Vector& rowCapacities ) const;

   /**
    * \brief Returns capacity of given matrix row.
    *
    * \param row index of matrix row.
    * \return number of matrix elements allocated for the row.
    */
   [[nodiscard]] __cuda_callable__
   IndexType
   getRowCapacity( IndexType row ) const;

   /**
    * \brief Returns number of non-zero matrix elements.
    *
    * This method really counts the non-zero matrix elements and so
    * it returns zero for matrix having all allocated elements set to zero.
    *
    * \return number of non-zero matrix elements.
    */
   [[nodiscard]] IndexType
   getNonzeroElementsCount() const;

   /**
    * \brief Constant getter of simple structure for accessing given matrix row.
    *
    * \param rowIdx is matrix row index.
    *
    * \return RowView for accessing given matrix row.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixViewExample_getConstRow.cpp
    * \par Output
    * \include SparseMatrixViewExample_getConstRow.out
    *
    * See \ref SparseMatrixRowView.
    */
   [[nodiscard]] __cuda_callable__
   ConstRowView
   getRow( IndexType rowIdx ) const;

   /**
    * \brief Non-constant getter of simple structure for accessing given matrix row.
    *
    * \param rowIdx is matrix row index.
    *
    * \return RowView for accessing given matrix row.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixViewExample_getRow.cpp
    * \par Output
    * \include SparseMatrixViewExample_getRow.out
    *
    * See \ref SparseMatrixRowView.
    */
   [[nodiscard]] __cuda_callable__
   RowView
   getRow( IndexType rowIdx );

   /**
    * \brief Sets element at given \e row and \e column to given \e value.
    *
    * This method can be called from the host system (CPU) no matter
    * where the matrix is allocated. If the matrix is allocated on GPU this method
    * can be called even from device kernels. If the matrix is allocated in GPU device
    * this method is called from CPU, it transfers values of each matrix element separately and so the
    * performance is very low. For higher performance see. \ref SparseMatrix::getRow
    * or \ref SparseMatrix::forElements and \ref SparseMatrix::forAllElements.
    * The call may fail if the matrix row capacity is exhausted.
    *
    * \param row is row index of the element.
    * \param column is columns index of the element.
    * \param value is the value the element will be set to.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixViewExample_setElement.cpp
    * \par Output
    * \include SparseMatrixViewExample_setElement.out
    */
   __cuda_callable__
   void
   setElement( IndexType row, IndexType column, const RealType& value );

   /**
    * \brief Add element at given \e row and \e column to given \e value.
    *
    * This method can be called from the host system (CPU) no matter
    * where the matrix is allocated. If the matrix is allocated on GPU this method
    * can be called even from device kernels. If the matrix is allocated in GPU device
    * this method is called from CPU, it transfers values of each matrix element separately and so the
    * performance is very low. For higher performance see. \ref SparseMatrix::getRow
    * or \ref SparseMatrix::forElements and \ref SparseMatrix::forAllElements.
    * The call may fail if the matrix row capacity is exhausted.
    *
    * \param row is row index of the element.
    * \param column is columns index of the element.
    * \param value is the value the element will be set to.
    * \param thisElementMultiplicator is multiplicator the original matrix element
    *   value is multiplied by before addition of given \e value.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_addElement.cpp
    * \par Output
    * \include SparseMatrixExample_addElement.out
    */
   __cuda_callable__
   void
   addElement( IndexType row, IndexType column, const RealType& value, const RealType& thisElementMultiplicator = 1.0 );

   /**
    * \brief Returns value of matrix element at position given by its row and column index.
    *
    * This method can be called from the host system (CPU) no matter
    * where the matrix is allocated. If the matrix is allocated on GPU this method
    * can be called even from device kernels. If the matrix is allocated in GPU device
    * this method is called from CPU, it transfers values of each matrix element separately and so the
    * performance is very low. For higher performance see. \ref SparseMatrix::getRow
    * or \ref SparseMatrix::forElements and \ref SparseMatrix::forAllElements.
    *
    * \param row is a row index of the matrix element.
    * \param column i a column index of the matrix element.
    *
    * \return value of given matrix element.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_getElement.cpp
    * \par Output
    * \include SparseMatrixExample_getElement.out
    *
    */
   [[nodiscard]] __cuda_callable__
   RealType
   getElement( IndexType row, IndexType column ) const;

   /**
    * \brief Method for performing general reduction on matrix rows for constant instances.
    *
    * \tparam Fetch is a type of lambda function for data fetch declared as
    *
    * ```
    * auto fetch = [] __cuda_callable__ ( IndexType rowIdx, IndexType& columnIdx, RealType& elementValue ) -> FetchValue
    * { ... };
    * ```
    *
    * The return type of this lambda can be any non void.
    * \tparam Reduce is a function object for reduction (some of \ref ReductionFunctionObjects) or a lambda function defined as
    *
    * ```
    * auto reduce = [] __cuda_callable__ ( const FetchValue& v1, const FetchValue& v2 ) -> FetchValue { ... };
    * ```
    *
    * \tparam Keep is a type of lambda function for storing results of reduction in each row. It is declared as
    *
    * ```
    * auto keep = [=] __cuda_callable__ ( IndexType rowIdx, const RealType& value ) { ... };
    * ```
    *
    * \tparam FetchValue is type returned by the Fetch lambda function.
    *
    * \param begin defines beginning of the range `[begin, end)` of rows to be processed.
    * \param end defines ending of the range `[begin, end)` of rows to be processed.
    * \param fetch is an instance of lambda function for data fetch.
    * \param reduce is an instance of lambda function for reduction.
    * \param keep in an instance of lambda function for storing results.
    * \param identity is the [identity element](https://en.wikipedia.org/wiki/Identity_element)
    *                 for the reduction operation, i.e. element which does not
    *                 change the result of the reduction.
    * \param launchConfig is a configuration for the kernel launch allowing to control the threads mapping.
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_reduceRows.cpp
    * \par Output
    * \include SparseMatrixExample_reduceRows.out
    */
   template< typename Fetch, typename Reduce, typename Keep, typename FetchValue >
   void
   reduceRows(
      IndexType begin,
      IndexType end,
      Fetch&& fetch,
      const Reduce& reduce,
      Keep&& keep,
      const FetchValue& identity,
      const Algorithms::Segments::LaunchConfiguration& launchConfig = Algorithms::Segments::LaunchConfiguration{} ) const;

   template< typename Fetch, typename Reduce, typename Keep >
   void
   reduceRows(
      IndexType begin,
      IndexType end,
      Fetch&& fetch,
      const Reduce& reduce,
      Keep&& keep,
      const Algorithms::Segments::LaunchConfiguration& launchConfig = Algorithms::Segments::LaunchConfiguration{} ) const;

   template<
      typename Fetch,
      typename Reduce,
      typename Keep,
      typename FetchValue,
      typename SegmentsReductionKernel,
      typename T =
         std::enable_if_t< Algorithms::SegmentsReductionKernels::isSegmentReductionKernel< SegmentsReductionKernel >::value > >
   [[deprecated( "Use reduceRows without segments reduction kernel instead" )]] void
   reduceRows(
      IndexType begin,
      IndexType end,
      Fetch&& fetch,
      const Reduce& reduce,
      Keep&& keep,
      const FetchValue& identity,
      const SegmentsReductionKernel& kernel ) const;

   /**
    * \brief Method for performing general reduction on matrix rows for constant instances with function object
    * instead of lambda function for reduction.
    *
    * \tparam Fetch is a type of lambda function for data fetch declared as
    *
    * ```
    * auto fetch = [] __cuda_callable__ ( IndexType rowIdx, IndexType& columnIdx, RealType& elementValue ) -> FetchValue
    * { ... };
    * ```
    *
    * The return type of this lambda can be any non void.
    * \tparam Reduce is a function object for reduction (some of \ref ReductionFunctionObjects).
    * \tparam Keep is a type of lambda function for storing results of reduction in each row. It is declared as
    *
    * ```
    * auto keep = [=] __cuda_callable__ ( IndexType rowIdx, const RealType& value ) { ... };
    * ```
    *
    * \tparam FetchValue is type returned by the Fetch lambda function.
    *
    * \param begin defines beginning of the range `[begin, end)` of rows to be processed.
    * \param end defines ending of the range `[begin, end)` of rows to be processed.
    * \param fetch is an instance of lambda function for data fetch.
    * \param reduce is an instance of function object for reduction.
    * \param keep in an instance of lambda function for storing results.
    * \param kernel is an instance of the segments reduction kernel to be used
    *               for the operation.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_reduceRowsWithFunctional.cpp
    * \par Output
    * \include SparseMatrixExample_reduceRows.out
    */
   template<
      typename Fetch,
      typename Reduce,
      typename Keep,
      typename SegmentsReductionKernel,
      typename T =
         std::enable_if_t< Algorithms::SegmentsReductionKernels::isSegmentReductionKernel< SegmentsReductionKernel >::value > >
   [[deprecated( "Use reduceRows without segments reduction kernel instead" )]] void
   reduceRows(
      IndexType begin,
      IndexType end,
      Fetch&& fetch,
      const Reduce& reduce,
      Keep&& keep,
      const SegmentsReductionKernel& kernel ) const;

   /**
    * \brief Method for performing general reduction on all matrix rows for constant instances.
    *
    * \tparam Fetch is a type of lambda function for data fetch declared as
    *
    * ```
    * auto fetch = [] __cuda_callable__ ( IndexType rowIdx, IndexType& columnIdx, RealType& elementValue ) -> FetchValue
    * { ... };
    * ```
    *
    * The return type of this lambda can be any non void.
    * \tparam Reduce is a function object for reduction (some of \ref ReductionFunctionObjects) or a lambda function defined as
    *
    * ```
    * auto reduce = [] __cuda_callable__ ( const FetchValue& v1, const FetchValue& v2 ) -> FetchValue { ... };
    * ```
    *
    * \tparam Keep is a type of lambda function for storing results of reduction in each row. It is declared as
    *
    * ```
    * auto keep = [=] __cuda_callable__ ( IndexType rowIdx, const RealType& value ) { ... };
    * ```
    *
    * \tparam FetchValue is type returned by the Fetch lambda function.
    *
    * \param fetch is an instance of lambda function for data fetch.
    * \param reduce is an instance of lambda function for reduction.
    * \param keep in an instance of lambda function for storing results.
    * \param identity is the [identity element](https://en.wikipedia.org/wiki/Identity_element)
    *                 for the reduction operation, i.e. element which does not
    *                 change the result of the reduction.
    * \param launchConfig is a configuration for the kernel launch allowing to control the threads mapping.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_reduceAllRows.cpp
    * \par Output
    * \include SparseMatrixExample_reduceAllRows.out
    */
   template< typename Fetch, typename Reduce, typename Keep, typename FetchValue >
   void
   reduceAllRows(
      Fetch&& fetch,
      const Reduce& reduce,
      Keep&& keep,
      const FetchValue& identity,
      const Algorithms::Segments::LaunchConfiguration& launchConfig = Algorithms::Segments::LaunchConfiguration{} ) const;

   template< typename Fetch, typename Reduce, typename Keep >
   void
   reduceAllRows(
      Fetch&& fetch,
      const Reduce& reduce,
      Keep&& keep,
      const Algorithms::Segments::LaunchConfiguration& launchConfig = Algorithms::Segments::LaunchConfiguration{} ) const;

   template<
      typename Fetch,
      typename Reduce,
      typename Keep,
      typename FetchValue,
      typename SegmentsReductionKernel,
      typename T =
         std::enable_if_t< Algorithms::SegmentsReductionKernels::isSegmentReductionKernel< SegmentsReductionKernel >::value > >
   [[deprecated( "Use reduceAllRows without segments reduction kernel instead" )]] void
   reduceAllRows(
      Fetch&& fetch,
      const Reduce& reduce,
      Keep&& keep,
      const FetchValue& identity,
      const SegmentsReductionKernel& kernel ) const;

   /**
    * \brief Method for iteration over all matrix elements for (constant instances).
    *
    * \tparam Function is type of lambda function that will operate on matrix elements. It should have form like
    *
    * ```
    * auto function = [] __cuda_callable__
    *                 ( IndexType rowIdx, IndexType localIdx, const IndexType& columnIdx, const RealType& value )
    * { ... };
    * ```
    *
    *  The \e localIdx parameter is a rank of the non-zero element in given row.
    *
    * \param begin defines beginning of the range `[begin, end)` of rows to be processed.
    * \param end defines ending of the range `[begin, end)` of rows to be processed.
    * \param function is an instance of the lambda function to be called for each matrix element.
    */
   template< typename Function >
   void
   forElements( IndexType begin, IndexType end, Function&& function ) const;

   /**
    * \brief Method for iteration over all matrix elements (for non-constant instances).
    *
    * \tparam Function is type of lambda function that will operate on matrix elements. It should have form like
    *
    * ```
    * auto function = [] __cuda_callable__ ( IndexType rowIdx, IndexType localIdx, IndexType& columnIdx, RealType& value )
    * { ... };
    * ```
    *
    *  The \e localIdx parameter is a rank of the non-zero element in given row.
    *
    * \param begin defines beginning of the range `[begin, end)` of rows to be processed.
    * \param end defines ending of the range `[begin, end)` of rows to be processed.
    * \param function is an instance of the lambda function to be called for each matrix element.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_forElements.cpp
    * \par Output
    * \include SparseMatrixExample_forElements.out
    */
   template< typename Function >
   void
   forElements( IndexType begin, IndexType end, Function&& function );

   /**
    * \brief This method calls \e forElements for all matrix matrix elements (for constant instances).
    *
    * See \ref SparseMatrix::forElements.
    *
    * \tparam Function is a type of lambda function that will operate on matrix elements.
    * \param function  is an instance of the lambda function to be called in each row.
    */
   template< typename Function >
   void
   forAllElements( Function&& function ) const;

   /**
    * \brief This method calls \e forElements for all matrix rows. This is variant for non-constant instances.
    *
    * See \ref SparseMatrix::forElements.
    *
    * \tparam Function is a type of lambda function that will operate on matrix elements.
    * \param function  is an instance of the lambda function to be called in each row.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_forAllElements.cpp
    * \par Output
    * \include SparseMatrixExample_forAllElements.out
    */
   template< typename Function >
   void
   forAllElements( Function&& function );

   /**
    * \brief Method for iteration over all matrix elements in the rows enlisted in the array `rowIndexes`. This is variant for
    * constant instances.
    *
    * \tparam Array is a type of the array (or vector) with row indexes.
    * \tparam Function is type of lambda function that will operate on matrix elements. It should have form like
    *
    * ```
    * auto function = [] __cuda_callable__ ( IndexType rowIdx, IndexType localIdx, IndexType& columnIdx, RealType& value )
    * { ... };
    * ```
    *
    *  The \e localIdx parameter is a rank of the non-zero element in given row.
    *
    * \param rowIndexes is an array with row indexes.
    * \param begin defines beginning of the range `[begin, end)` of row indexes in the array `rowIndexes` to be processed.
    * \param end defines ending of the range `[begin, end)` of row indexes in the array `rowIndexes` to be processed.
    * \param function is an instance of the lambda function to be called for each element.
    * \param launchConfig is a configuration for the kernel launch allowing to control the threads mapping.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_forElementsWithRowIndexes-2.cpp
    * \par Output
    * \include SparseMatrixExample_forElementsWithRowIndexes-2.out
    */
   template< typename Array, typename Function >
   void
   forElements(
      const Array& rowIndexes,
      IndexType begin,
      IndexType end,
      Function&& function,
      Algorithms::Segments::LaunchConfiguration launchConfig = Algorithms::Segments::LaunchConfiguration() ) const;

   /**
    * \brief Method for iteration over all matrix elements in the rows enlisted in the array `rowIndexes`. This is variant for
    * non-constant instances.
    *
    * \tparam Array is a type of the array (or vector) with row indexes.
    * \tparam Function is type of lambda function that will operate on matrix elements. It should have form like
    *
    * ```
    * auto function = [] __cuda_callable__ ( IndexType rowIdx, IndexType localIdx, IndexType& columnIdx, RealType& value )
    * { ... };
    * ```
    *
    *  The \e localIdx parameter is a rank of the non-zero element in given row.
    *
    * \param rowIndexes is an array with row indexes.
    * \param begin defines beginning of the range `[begin, end)` of row indexes in the array `rowIndexes` to be processed.
    * \param end defines ending of the range `[begin, end)` of row indexes in the array `rowIndexes` to be processed.
    * \param function is an instance of the lambda function to be called for each element.
    * \param launchConfig is a configuration for the kernel launch allowing to control the threads mapping.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_forElementsWithRowIndexes-2.cpp
    * \par Output
    * \include SparseMatrixExample_forElementsWithRowIndexes-2.out
    */
   template< typename Array, typename Function >
   void
   forElements(
      const Array& rowIndexes,
      IndexType begin,
      IndexType end,
      Function&& function,
      Algorithms::Segments::LaunchConfiguration launchConfig = Algorithms::Segments::LaunchConfiguration() );

   /**
    * \brief Method for iteration over all matrix elements in the rows enlisted in the array `rowIndexes`. This is variant
    * for constant instances.
    *
    * \tparam Array is a type of the array (or vector) with row indexes.
    * \tparam Function is type of lambda function that will operate on matrix elements. It should have form like
    *
    * ```
    * auto function = [] __cuda_callable__ ( IndexType rowIdx, IndexType localIdx, IndexType& columnIdx, RealType& value )
    * { ... };
    * ```
    *
    *  The \e localIdx parameter is a rank of the non-zero element in given row.
    *
    * \param rowIndexes is an array with row indexes.
    * \param function is an instance of the lambda function to be called for each element.
    * \param launchConfig is a configuration for the kernel launch allowing to control the threads mapping.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_forElementsWithRowIndexes-1.cpp
    * \par Output
    * \include SparseMatrixExample_forElementsWithRowIndexes-1.out
    */
   template< typename Array, typename Function >
   void
   forElements(
      const Array& rowIndexes,
      Function&& function,
      Algorithms::Segments::LaunchConfiguration launchConfig = Algorithms::Segments::LaunchConfiguration() ) const;

   /**
    * \brief Method for iteration over all matrix elements in the rows enlisted in the array `rowIndexes`. This is variant for
    * non-constant instances.
    *
    * \tparam Array is a type of the array (or vector) with row indexes.
    * \tparam Function is type of lambda function that will operate on matrix elements. It should have form like
    *
    * ```
    * auto function = [] __cuda_callable__ ( IndexType rowIdx, IndexType localIdx, IndexType& columnIdx, RealType& value )
    * { ... };
    * ```
    *
    *  The \e localIdx parameter is a rank of the non-zero element in given row.
    *
    * \param rowIndexes is an array with row indexes.
    * \param function is an instance of the lambda function to be called for each element.
    * \param launchConfig is a configuration for the kernel launch allowing to control the threads mapping.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_forElementsWithRowIndexes-1.cpp
    * \par Output
    * \include SparseMatrixExample_forElementsWithRowIndexes-1.out
    */
   template< typename Array, typename Function >
   void
   forElements(
      const Array& rowIndexes,
      Function&& function,
      Algorithms::Segments::LaunchConfiguration launchConfig = Algorithms::Segments::LaunchConfiguration() );

   /**
    * \brief Method for iterating over all matrix elements that meet a condition based on the row index (for constant
    * instances).
    *
    * \tparam Condition is a type of lambda function that will be used to check if the element meets the condition. It should
    * have form like
    *
    * ```
    * auto condition = [] __cuda_callable__ ( IndexType rowIdx ) -> bool { ... };
    * ```
    * \tparam Function is type of lambda function that will operate on matrix elements. It should have form like
    *
    * ```
    * auto function = [] __cuda_callable__ ( IndexType rowIdx, IndexType localIdx, IndexType& columnIdx, RealType& value )
    * { ... };
    * ```
    *
    *  The \e localIdx parameter is a rank of the non-zero element in given row.
    *
    * \param begin defines beginning of the range `[begin, end)` of rows to be processed.
    * \param end defines ending of the range `[begin, end)` of rows to be processed.
    * \param condition is an instance of the lambda function representing the condition based on the row index.
    * \param function is an instance of the lambda function to be called for each matrix element.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_forElementsIf.cpp
    * \par Output
    * \include SparseMatrixExample_forElementsIf.out
    */
   template< typename Condition, typename Function >
   void
   forElementsIf( IndexType begin, IndexType end, Condition&& condition, Function&& function ) const;

   /**
    * \brief Method for iterating over all matrix elements that meet a condition based on the row index (for constant
    * instances).
    *
    * \tparam Condition is a type of lambda function that will be used to check if the element meets the condition. It should
    * have form like
    *
    * ```
    * auto condition = [] __cuda_callable__ ( IndexType rowIdx ) -> bool { ... };
    * ```
    * \tparam Function is type of lambda function that will operate on matrix elements. It should have form like
    *
    * ```
    * auto function = [] __cuda_callable__ ( IndexType rowIdx, IndexType localIdx, IndexType& columnIdx, RealType& value )
    * { ... };
    * ```
    *
    *  The \e localIdx parameter is a rank of the non-zero element in given row.
    *
    * \param begin defines beginning of the range `[begin, end)` of rows to be processed.
    * \param end defines ending of the range `[begin, end)` of rows to be processed.
    * \param condition is an instance of the lambda function representing the condition based on the row index.
    * \param function is an instance of the lambda function to be called for each matrix element.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_forElementsIf.cpp
    * \par Output
    * \include SparseMatrixExample_forElementsIf.out
    */
   template< typename Condition, typename Function >
   void
   forElementsIf( IndexType begin, IndexType end, Condition&& condition, Function&& function );

   /**
    * \brief This method calls \e forElementsIf for all matrix rows (for constant instances).
    *
    * See \ref SparseMatrix::forElementsIf.
    *
    * \tparam Condition is a type of lambda function representing the condition based on the row index.
    * \tparam Function is a type of lambda function that will operate on matrix elements.
    *
    * \param condition is an instance of the lambda function representing the condition based on the row index.
    * \param function is an instance of the lambda function to be called in each row.
    */
   template< typename Condition, typename Function >
   void
   forAllElementsIf( Condition&& condition, Function&& function ) const;

   /**
    * \brief This method calls \e forElementsIf for all matrix rows (for non-constant instances).
    *
    * See \ref SparseMatrix::forElementsIf.
    *
    * \tparam Condition is a type of lambda function representing the condition based on the row index.
    * \tparam Function is a type of lambda function that will operate on matrix elements.
    *
    * \param condition is an instance of the lambda function representing the condition based on the row index.
    * \param function is an instance of the lambda function to be called in each row.
    */
   template< typename Condition, typename Function >
   void
   forAllElementsIf( Condition&& condition, Function&& function );

   /**
    * \brief Method for parallel iteration over matrix rows from interval `[begin, end)`.
    *
    * In each row, given lambda function is performed. Each row is processed by at most one thread unlike the method
    * \ref SparseMatrixBase::forElements where more than one thread can be mapped to each row.

    *
    * \tparam Function is type of the lambda function.
    *
    * \param begin defines beginning of the range `[begin, end)` of rows to be processed.
    * \param end defines ending of the range `[begin, end)` of rows to be processed.
    * \param function is an instance of the lambda function to be called for each row.
    *
    * ```
    * auto function = [] __cuda_callable__ ( RowView& row ) { ... };
    * ```
    *
    * \e RowView represents matrix row - see \ref TNL::Matrices::SparseMatrixBase::RowView.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_forRows.cpp
    * \par Output
    * \include SparseMatrixExample_forRows.out
    */
   template< typename Function >
   void
   forRows( IndexType begin, IndexType end, Function&& function );

   /**
    * \brief Method for parallel iteration over matrix rows from interval `[begin, end)` for constant instances.
    *
    * In each row, given lambda function is performed. Each row is processed by at most one thread unlike the method
    * \ref SparseMatrixBase::forElements where more than one thread can be mapped to each row.
    *
    * \tparam Function is type of the lambda function.
    *
    * \param begin defines beginning of the range `[begin, end)` of rows to be processed.
    * \param end defines ending of the range `[begin, end)` of rows to be processed.
    * \param function is an instance of the lambda function to be called for each row.
    *
    * ```
    * auto function = [] __cuda_callable__ ( const ConstRowView& row ) { ... };
    * ```
    *
    * \e ConstRowView represents matrix row - see \ref TNL::Matrices::SparseMatrixBase::ConstRowView.
    */
   template< typename Function >
   void
   forRows( IndexType begin, IndexType end, Function&& function ) const;

   /**
    * \brief Method for parallel iteration over all matrix rows.
    *
    * In each row, given lambda function is performed. Each row is processed by at most one thread unlike the method
    * \ref SparseMatrixBase::forAllElements where more than one thread can be mapped to each row.
    *
    * \tparam Function is type of the lambda function.
    *
    * \param function is an instance of the lambda function to be called for each row.
    *
    * ```
    * auto function = [] __cuda_callable__ ( RowView& row ) { ... };
    * ```
    *
    * \e RowView represents matrix row - see \ref TNL::Matrices::SparseMatrixBase::RowView.
    *
    * \par Example
    * \include Matrices/SparseMatrix/SparseMatrixExample_forRows.cpp
    * \par Output
    * \include SparseMatrixExample_forRows.out
    */
   template< typename Function >
   void
   forAllRows( Function&& function );

   /**
    * \brief Method for parallel iteration over all matrix rows for constant instances.
    *
    * In each row, given lambda function is performed. Each row is processed by at most one thread unlike the method
    * \ref SparseMatrixBase::forAllElements where more than one thread can be mapped to each row.
    *
    * \tparam Function is type of the lambda function.
    *
    * \param function is an instance of the lambda function to be called for each row.
    *
    * ```
    * auto function = [] __cuda_callable__ ( const ConstRowView& row ) { ... };
    * ```
    *
    * \e ConstRowView represents matrix row - see \ref TNL::Matrices::SparseMatrixBase::ConstRowView.
    */
   template< typename Function >
   void
   forAllRows( Function&& function ) const;

   /**
    * \brief Method for sequential iteration over all matrix rows for constant instances.
    *
    * \tparam Function is type of lambda function that will operate on matrix elements. It should have form like
    *
    * ```
    * auto function = [] __cuda_callable__ ( const ConstRowView& row ) { ... };
    * ```
    *
    * \e ConstRowView represents matrix row - see \ref TNL::Matrices::SparseMatrixBase::ConstRowView.
    *
    * \param begin defines beginning of the range `[begin, end)` of rows to be processed.
    * \param end defines ending of the range `[begin, end)` of rows to be processed.
    * \param function is an instance of the lambda function to be called in each row.
    */
   template< typename Function >
   void
   sequentialForRows( IndexType begin, IndexType end, Function&& function ) const;

   /**
    * \brief Method for sequential iteration over all matrix rows for non-constant instances.
    *
    * \tparam Function is type of lambda function that will operate on matrix elements. It should have form like
    *
    * ```
    * auto function = [] __cuda_callable__ ( RowView& row ) { ... };
    * ```
    *
    * \e RowView represents matrix row - see \ref TNL::Matrices::SparseMatrixBase::RowView.
    *
    * \param begin defines beginning of the range `[begin, end)` of rows to be processed.
    * \param end defines ending of the range `[begin, end)` of rows to be processed.
    * \param function is an instance of the lambda function to be called in each row.
    */
   template< typename Function >
   void
   sequentialForRows( IndexType begin, IndexType end, Function&& function );

   /**
    * \brief This method calls \e sequentialForRows for all matrix rows (for constant instances).
    *
    * See \ref SparseMatrixBase::sequentialForRows.
    *
    * \tparam Function is a type of lambda function that will operate on matrix elements.
    * \param function  is an instance of the lambda function to be called in each row.
    */
   template< typename Function >
   void
   sequentialForAllRows( Function&& function ) const;

   /**
    * \brief This method calls \e sequentialForRows for all matrix rows.
    *
    * See \ref SparseMatrixBase::sequentialForAllRows.
    *
    * \tparam Function is a type of lambda function that will operate on matrix elements.
    * \param function  is an instance of the lambda function to be called in each row.
    */
   template< typename Function >
   void
   sequentialForAllRows( Function&& function );

   /**
    * \brief Computes product of matrix and vector.
    *
    * More precisely, it computes:
    *
    * ```
    * outVector = matrixMultiplicator * ( * this ) * inVector + outVectorMultiplicator * outVector
    * ```
    *
    * \tparam InVector is type of input vector. It can be
    *         \ref TNL::Containers::Vector, \ref TNL::Containers::VectorView,
    *         \ref TNL::Containers::Array, \ref TNL::Containers::ArrayView,
    *         or similar container.
    * \tparam OutVector is type of output vector. It can be
    *         \ref TNL::Containers::Vector, \ref TNL::Containers::VectorView,
    *         \ref TNL::Containers::Array, \ref TNL::Containers::ArrayView,
    *         or similar container.
    *
    * \param inVector is input vector.
    * \param outVector is output vector.
    * \param matrixMultiplicator is a factor by which the matrix is multiplied. It is one by default.
    * \param outVectorMultiplicator is a factor by which the outVector is multiplied before added
    *    to the result of matrix-vector product. It is zero by default.
    * \param begin is the beginning of the rows range for which the vector product
    *    is computed. It is zero by default.
    * \param end is the end of the rows range for which the vector product
    *    is computed. It is number if the matrix rows by default.
    * \param launchConfig is an instance of the launch configurations allowing to control the threads mapping.
    *
    * The padding elements are skipped by testing the column indexes, unless the matrix is known to contain no padding
    * elements, see \ref isPaddingFree.
    */
   template< typename InVector, typename OutVector >
   void
   vectorProduct(
      const InVector& inVector,
      OutVector& outVector,
      ComputeRealType matrixMultiplicator = 1.0,
      ComputeRealType outVectorMultiplicator = 0.0,
      IndexType begin = 0,
      IndexType end = 0,
      const Algorithms::Segments::LaunchConfiguration& launchConfig = Algorithms::Segments::LaunchConfiguration{} ) const;

   template< typename InVector, typename OutVector >
   void
   vectorProduct(
      const InVector& inVector,
      OutVector& outVector,
      const Algorithms::Segments::LaunchConfiguration& launchConfig ) const;

   template<
      typename InVector,
      typename OutVector,
      typename SegmentsReductionKernel,
      typename T =
         std::enable_if_t< Algorithms::SegmentsReductionKernels::isSegmentsReductionKernel_v< SegmentsReductionKernel > > >
   [[deprecated( "Use vectorProduct without segments reduction kernel instead" )]] void
   vectorProduct(
      const InVector& inVector,
      OutVector& outVector,
      ComputeRealType matrixMultiplicator,
      ComputeRealType outVectorMultiplicator,
      IndexType begin,
      IndexType end,
      const SegmentsReductionKernel& kernel ) const;

   template<
      typename InVector,
      typename OutVector,
      typename SegmentsReductionKernel,
      typename...,
      typename T =
         std::enable_if_t< Algorithms::SegmentsReductionKernels::isSegmentsReductionKernel_v< SegmentsReductionKernel > >,
      std::enable_if_t< ! std::is_convertible_v< SegmentsReductionKernel, ComputeRealType >, bool > = true >
   [[deprecated( "Use vectorProduct without segments reduction kernel instead" )]] void
   vectorProduct( const InVector& inVector, OutVector& outVector, const SegmentsReductionKernel& kernel ) const;

   /**
    * \brief Computes product of transposed matrix and vector.
    *
    * \tparam InVector is type of input vector. It can be
    *    \ref TNL::Containers::Vector, \ref TNL::Containers::VectorView,
    *    \ref TNL::Containers::Array, \ref TNL::Containers::ArrayView,
    *   or similar container.
    * \tparam OutVector is type of output vector. It can be
    *    \ref TNL::Containers::Vector, \ref TNL::Containers::VectorView,
    *    \ref TNL::Containers::Array, \ref TNL::Containers::ArrayView,
    *  or similar container.
    *
    * \param inVector is input vector.
    * \param outVector  is output vector.
    * \param matrixMultiplicator is a factor by which the matrix is multiplied. It is one by default.
    * \param outVectorMultiplicator is a factor by which the outVector is multiplied before added
    * \param begin is the beginning of the rows range for which the vector product
    *    is computed. It is zero by default.
    * \param end is the end of the rows range for which the vector product
    *    is computed. It is number if the matrix rows by default.
    */
   template< typename InVector, typename OutVector >
   void
   transposedVectorProduct(
      const InVector& inVector,
      OutVector& outVector,
      ComputeReal matrixMultiplicator = 1.0,
      ComputeReal outVectorMultiplicator = 0.0,
      Index begin = 0,
      Index end = 0 ) const;

   /**
    * \brief Comparison operator with another arbitrary matrix type.
    *
    * The matrices must have the same dimensions.
    * Only elements which are really present in the matrices are compared,
    * i.e. the padding elements and the elements with an explicitly stored zero value
    * are skipped, so the matrices are equal even if they differ
    * in the explicitly stored zero elements only.
    * Within each row, the elements are compared in the order in which they are stored,
    * see \ref SparseMatrixRowView::operator== "the row comparison".
    *
    * \param matrix is the right-hand side matrix.
    * \return `true` if the RHS matrix is equal, `false` otherwise.
    */
   template< typename Matrix >
   [[nodiscard]] bool
   operator==( const Matrix& matrix ) const;

   /**
    * \brief Comparison operator with another arbitrary matrix type.
    *
    * The result is the negation of \ref operator==.
    *
    * \param matrix is the right-hand side matrix.
    * \return `false` if the RHS matrix is equal, `true` otherwise.
    */
   template< typename Matrix >
   [[nodiscard]] bool
   operator!=( const Matrix& matrix ) const;

   /**
    * \brief Sort matrix elements in each row by column indexes in ascending order.
    */
   void
   sortColumnIndexes();

   /**
    * \brief Finds element in the matrix and returns its position in the arrays with \e values and \e columnIndexes.
    *
    * If the element is not found, the method returns the padding index.
    * \param row is the row index of the element.
    * \param column is the column index of the element.
    * \return the position of the element in the arrays with \e values and \e columnIndexes or the padding index if the element
    * is not found.
    */
   [[nodiscard]] __cuda_callable__
   IndexType
   findElement( IndexType row, IndexType column ) const;

   /**
    * \brief Method for printing the matrix to output stream.
    *
    * \param str is the output stream.
    */
   void
   print( std::ostream& str ) const;

   /**
    * \brief Returns a modifiable view of the segments of the matrix.
    *
    * \e Segments are a structure for addressing the matrix elements columns and values.
    * In fact, \e Segments represent the sparse matrix format.
    *
    * \return View of the segments.
    */
   [[nodiscard]] __cuda_callable__
   SegmentsViewType
   getSegmentsView();

   /**
    * \brief Returns a non-modifiable view of the segments of the matrix.
    *
    * \e Segments are a structure for addressing the matrix elements columns and values.
    * In fact, \e Segments represent the sparse matrix format.
    *
    * \return Constant view of the segments.
    */
   [[nodiscard]] __cuda_callable__
   ConstSegmentsViewType
   getSegmentsView() const;

   /**
    * \brief Getter of column indexes for constant instances.
    *
    * \return Constant reference to a vector with matrix elements column indexes.
    */
   [[nodiscard]] __cuda_callable__
   const ColumnIndexesViewType&
   getColumnIndexes() const;

   /**
    * \brief Getter of column indexes for nonconstant instances.
    *
    * \return Reference to a vector with matrix elements column indexes.
    */
   [[nodiscard]] __cuda_callable__
   ColumnIndexesViewType&
   getColumnIndexes();

   /**
    * \brief Tells whether the matrix is known to contain no padding elements.
    *
    * If it is true, no column index of the matrix is equal to \ref paddingIndex and \ref vectorProduct does not test
    * the column indexes for the padding index, which makes it faster. The flag is false by default, it is reset by the
    * operations of \ref SparseMatrix which may create padding elements (e.g. \ref SparseMatrix::setDimensions or
    * \ref SparseMatrix::setRowCapacities), it is copied by the copy-assignment, and it is passed to the views of the
    * matrix. It is never detected automatically, since the detection requires a pass over the column indexes: it is the
    * responsibility of the user to set it by \ref setPaddingFree or \ref detectPaddingFree.
    *
    * \return \e true if the matrix is known to contain no padding elements, \e false if it may contain them.
    */
   [[nodiscard]] __cuda_callable__
   bool
   isPaddingFree() const;

   /**
    * \brief Sets whether the matrix is known to contain no padding elements.
    *
    * See \ref isPaddingFree for the meaning of the flag.
    *
    * The caller is responsible for the correctness of the flag. If it is set to \e true for a matrix which contains
    * padding elements, \ref vectorProduct reads the input vector out of bounds. Changes of the column indexes made through
    * \ref getColumnIndexes, row views, views of the matrix, or \ref forElements are not tracked, so the flag must be reset
    * or detected again (\ref detectPaddingFree) after them.
    *
    * \param paddingFree is \e true if the matrix contains no padding elements.
    */
   __cuda_callable__
   void
   setPaddingFree( bool paddingFree );

   /**
    * \brief Checks whether the matrix contains padding elements and sets the padding-free flag accordingly.
    *
    * See \ref isPaddingFree for the meaning of the flag. The detection requires one pass over the column indexes of the
    * matrix.
    *
    * \return The new value of the flag, i.e. \e true if the matrix contains no padding elements.
    */
   bool
   detectPaddingFree();

protected:
   // the serialization is common for matrices and views, which provide different getters of the segments
   template<
      typename Real_,
      typename Device_,
      typename Index_,
      typename MatrixType__,
      typename SegmentsView_,
      typename ComputeReal_ >
   friend File&
   operator<<(
      File& file,
      const SparseMatrixBase< Real_, Device_, Index_, MatrixType__, SegmentsView_, ComputeReal_ >& matrix );

   ColumnIndexesViewType columnIndexes;

   SegmentsViewType segments;

   /**
    * \brief \e true if the matrix is known to contain no padding elements.
    *
    * See \ref isPaddingFree.
    */
   bool paddingFree = false;

   /**
    * \brief Re-initializes the internal attributes of the base class.
    *
    * Note that this function is \e protected to ensure that the user cannot
    * modify the base class of a matrix. For the same reason, in future code
    * development we also need to make sure that all non-const functions in
    * the base class return by value and not by reference.
    *
    * The flag \ref isPaddingFree is set to \e paddingFree, i.e. it is reset unless the caller knows that the matrix
    * contains no padding elements.
    */
   __cuda_callable__
   void
   bind(
      IndexType rows,
      IndexType columns,
      typename Base::ValuesViewType values,
      ColumnIndexesViewType columnIndexes,
      SegmentsViewType segments,
      bool paddingFree = false );
};

/**
 * \brief Overloaded insertion operator for printing a matrix to output stream.
 *
 * \tparam Real is a type of the matrix elements.
 * \tparam Device is a device where the matrix is allocated.
 * \tparam Index is a type used for the indexing of the matrix elements.
 *
 * \param str is a output stream.
 * \param matrix is the matrix to be printed.
 *
 * \return a reference to the output stream \ref std::ostream.
 */
template< typename Real, typename Device, typename Index, typename MatrixType, typename SegmentsView, typename ComputeReal >
std::ostream&
operator<<( std::ostream& str, const SparseMatrixBase< Real, Device, Index, MatrixType, SegmentsView, ComputeReal >& matrix )
{
   matrix.print( str );
   return str;
}

/**
 * \brief Serialization of sparse matrices into binary files.
 */
template< typename Real, typename Device, typename Index, typename MatrixType, typename SegmentsView, typename ComputeReal >
File&
operator<<( File& file, const SparseMatrixBase< Real, Device, Index, MatrixType, SegmentsView, ComputeReal >& matrix );

template< typename Real, typename Device, typename Index, typename MatrixType, typename SegmentsView, typename ComputeReal >
File&
operator<<( File&& file, const SparseMatrixBase< Real, Device, Index, MatrixType, SegmentsView, ComputeReal >& matrix );

// Note: Deserialization is different for SparseMatrix and SparseMatrixView,
// see the respective files for implementation.

}  // namespace TNL::Matrices

#include "SparseMatrixBase.hpp"
