#include <algorithm>
#include <cstdint>
#include <limits>

#include <TNL/Backend/LaunchHelpers.h>
#include <TNL/Containers/Array.h>
#include <TNL/Containers/StaticArray.h>
#include <TNL/Algorithms/parallelFor.h>

#include <gtest/gtest.h>

using namespace TNL;

// nvcc does not allow __cuda_callable__ lambdas inside private regions
void
test_1D_cuda()
{
   using Array = Containers::Array< int, Devices::Cuda >;
   using ArrayHost = Containers::Array< int, Devices::Host >;

   Array a;

   for( int size : { 1, 100, 10000, 1000000, 100000000 } ) {
      ArrayHost expected;
      expected.setSize( size );
      for( int i = 0; i < size; i++ )
         expected[ i ] = i;

      a.setSize( size );
      a.setValue( 0 );
      auto view = a.getView();
      auto kernel = [ = ] __cuda_callable__( int i ) mutable
      {
         view[ i ] = i;
      };
      Algorithms::parallelFor< Devices::Cuda >( 0, size, kernel );

      ArrayHost ah;
      ah = a;
      if( ah != expected ) {
         for( int i = 0; i < size; i++ )
            ASSERT_EQ( ah[ i ], expected[ i ] ) << "First index at which the result is wrong is i = " << i;
      }
   }
}

TEST( ParallelForTest, 1D_cuda )
{
   test_1D_cuda();
}

// nvcc does not allow __cuda_callable__ lambdas inside private regions
void
test_2D_cuda()
{
   using Array = Containers::Array< int, Devices::Cuda >;
   using ArrayHost = Containers::Array< int, Devices::Host >;
   using MultiIndex = Containers::StaticArray< 2, int >;

   Array a;

   for( int size : { 1, 100, 10000, 1000000, 100000000 } ) {
      ArrayHost expected;
      expected.setSize( size );
      for( int i = 0; i < size; i++ )
         expected[ i ] = i;

      a.setSize( size );
      a.setValue( 0 );
      auto view = a.getView();
      auto kernel1 = [ = ] __cuda_callable__( const MultiIndex& i ) mutable
      {
         view[ i.x() ] = i.x();
      };
      Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0 }, MultiIndex{ size, 1 }, kernel1 );

      ArrayHost ah;
      ah = a;
      if( ah != expected ) {
         for( int i = 0; i < size; i++ )
            ASSERT_EQ( ah[ i ], expected[ i ] ) << "First index at which the result is wrong is i = " << i;
      }

      a.setValue( 0 );
      auto kernel2 = [ = ] __cuda_callable__( const MultiIndex& i ) mutable
      {
         view[ i.y() ] = i.y();
      };
      Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0 }, MultiIndex{ 1, size }, kernel2 );

      ah = a;
      if( ah != expected ) {
         for( int i = 0; i < size; i++ )
            ASSERT_EQ( ah[ i ], expected[ i ] ) << "First index at which the result is wrong is i = " << i;
      }
   }
}

TEST( ParallelForTest, 2D_cuda )
{
   test_2D_cuda();
}

// nvcc does not allow __cuda_callable__ lambdas inside private regions
void
test_3D_cuda()
{
   using Array = Containers::Array< int, Devices::Cuda >;
   using ArrayHost = Containers::Array< int, Devices::Host >;
   using MultiIndex = Containers::StaticArray< 3, int >;

   Array a;

   for( int size : { 1, 100, 10000, 1000000, 100000000 } ) {
      ArrayHost expected;
      expected.setSize( size );
      for( int i = 0; i < size; i++ )
         expected[ i ] = i;

      a.setSize( size );
      a.setValue( 0 );
      auto view = a.getView();
      auto kernel1 = [ = ] __cuda_callable__( const MultiIndex& i ) mutable
      {
         view[ i.x() ] = i.x();
      };
      Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ size, 1, 1 }, kernel1 );

      ArrayHost ah;
      ah = a;
      if( ah != expected ) {
         for( int i = 0; i < size; i++ )
            ASSERT_EQ( ah[ i ], expected[ i ] ) << "First index at which the result is wrong is i = " << i;
      }

      a.setValue( 0 );
      auto kernel2 = [ = ] __cuda_callable__( const MultiIndex& i ) mutable
      {
         view[ i.y() ] = i.y();
      };
      Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, size, 1 }, kernel2 );

      ah = a;
      if( ah != expected ) {
         for( int i = 0; i < size; i++ )
            ASSERT_EQ( ah[ i ], expected[ i ] ) << "First index at which the result is wrong is i = " << i;
      }

      a.setValue( 0 );
      auto kernel3 = [ = ] __cuda_callable__( const MultiIndex& i ) mutable
      {
         view[ i.z() ] = i.z();
      };
      Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, 1, size }, kernel3 );

      ah = a;
      if( ah != expected ) {
         for( int i = 0; i < size; i++ )
            ASSERT_EQ( ah[ i ], expected[ i ] ) << "First index at which the result is wrong is i = " << i;
      }
   }
}

TEST( ParallelForTest, 3D_cuda )
{
   test_3D_cuda();
}

// nvcc does not allow __cuda_callable__ lambdas inside private regions
void
test_1D_above_32bit_range_cuda()
{
   // Regression test for a 32-bit overflow in the parallel-for kernel: in a
   // grid with more than 2^32 threads, the products of the block and thread
   // indices evaluated in 32 bits wrapped around, so the iterations above
   // 2^32 were never processed. Only the last `tail` iterations write into a
   // small array, so the test does not need large allocations.
   constexpr std::size_t size = ( 1UL << 32 ) + 1024;
   constexpr std::size_t tail = 1024;
   constexpr std::size_t offset = size - tail;  // == 2^32

   using Array = Containers::Array< int, Devices::Cuda, std::size_t >;
   using ArrayHost = Containers::Array< int, Devices::Host, std::size_t >;

   Array a( tail );
   a.setValue( 0 );
   auto view = a.getView();
   auto kernel = [ = ] __device__( std::size_t i ) mutable
   {
      if( i >= offset )
         atomicAdd( &view[ i - offset ], 1 );
   };
   Algorithms::parallelFor< Devices::Cuda >( 0, size, kernel );

   ArrayHost ah;
   ah = a;
   for( std::size_t j = 0; j < tail; j++ )
      ASSERT_EQ( ah[ j ], 1 ) << "The iteration i = 2^32 + " << j << " was not processed exactly once";
}

TEST( ParallelForTest, 1D_above_32bit_range_cuda )
{
   test_1D_above_32bit_range_cuda();
}

// nvcc does not allow __cuda_callable__ lambdas inside private regions
void
test_2D_above_32bit_range_cuda()
{
   // Analogous to the 1D test, but the x-dimension of the 2D range exceeds
   // 2^32 threads, where the products of the block and grid dimensions
   // evaluated in 32 bits wrapped around. The size is a multiple of 2^31 above
   // 2^32, so the whole range still fits into a single grid. Only the last
   // `tail` iterations in the x-dimension write into a small array, so the
   // test does not need large allocations.
   constexpr std::size_t size = ( 1UL << 32 ) + ( 1UL << 31 );
   constexpr std::size_t tail = 1024;
   constexpr std::size_t offset = size - tail;

   using Array = Containers::Array< int, Devices::Cuda, std::size_t >;
   using ArrayHost = Containers::Array< int, Devices::Host, std::size_t >;
   using MultiIndex = Containers::StaticArray< 2, std::size_t >;

   Array a( tail );
   a.setValue( 0 );
   auto view = a.getView();
   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      if( i.x() >= offset )
         atomicAdd( &view[ i.x() - offset ], 1 );
   };
   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0 }, MultiIndex{ size, 1 }, kernel );

   ArrayHost ah;
   ah = a;
   for( std::size_t j = 0; j < tail; j++ )
      ASSERT_EQ( ah[ j ], 1 ) << "The 2D iteration with i.x() = " << offset + j << " was not processed exactly once";
}

TEST( ParallelForTest, 2D_above_32bit_range_cuda )
{
   test_2D_above_32bit_range_cuda();
}

// nvcc does not allow __cuda_callable__ lambdas inside private regions
void
test_3D_above_32bit_range_cuda()
{
   // Analogous to the 2D test, but for a 3D range
   // (the x-dimension exceeds 2^32 threads, the others are trivial).
   constexpr std::size_t size = ( 1UL << 32 ) + ( 1UL << 31 );
   constexpr std::size_t tail = 1024;
   constexpr std::size_t offset = size - tail;

   using Array = Containers::Array< int, Devices::Cuda, std::size_t >;
   using ArrayHost = Containers::Array< int, Devices::Host, std::size_t >;
   using MultiIndex = Containers::StaticArray< 3, std::size_t >;

   Array a( tail );
   a.setValue( 0 );
   auto view = a.getView();
   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      if( i.x() >= offset )
         atomicAdd( &view[ i.x() - offset ], 1 );
   };
   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ size, 1, 1 }, kernel );

   ArrayHost ah;
   ah = a;
   for( std::size_t j = 0; j < tail; j++ )
      ASSERT_EQ( ah[ j ], 1 ) << "The 3D iteration with i.x() = " << offset + j << " was not processed exactly once";
}

TEST( ParallelForTest, 3D_above_32bit_range_cuda )
{
   test_3D_above_32bit_range_cuda();
}

void
test_1D_empty_range_cuda()
{
   using Array = Containers::Array< int, Devices::Cuda >;
   using ArrayHost = Containers::Array< int, Devices::Host >;

   Array a( 1 );
   a.setValue( 0 );
   auto view = a.getView();
   auto kernel = [ = ] __cuda_callable__( int i ) mutable
   {
      view[ 0 ] = 1;
   };

   ArrayHost ah;

   Algorithms::parallelFor< Devices::Cuda >( 0, 0, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( 5, 3, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );
}

TEST( ParallelForTest, 1D_empty_range_cuda )
{
   test_1D_empty_range_cuda();
}

void
test_2D_empty_range_cuda()
{
   using MultiIndex = Containers::StaticArray< 2, int >;
   using Array = Containers::Array< int, Devices::Cuda >;
   using ArrayHost = Containers::Array< int, Devices::Host >;

   Array a( 1 );
   a.setValue( 0 );
   auto view = a.getView();
   auto kernel = [ = ] __cuda_callable__( const MultiIndex& i ) mutable
   {
      view[ 0 ] = 1;
   };

   ArrayHost ah;

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0 }, MultiIndex{ 0, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0 }, MultiIndex{ 1, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 5, 0 }, MultiIndex{ 3, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 5 }, MultiIndex{ 1, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0 }, MultiIndex{ 0, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 5, 5 }, MultiIndex{ 3, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 5 }, MultiIndex{ 0, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 5, 0 }, MultiIndex{ 3, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );
}

TEST( ParallelForTest, 2D_empty_range_cuda )
{
   test_2D_empty_range_cuda();
}

void
test_3D_empty_range_cuda()
{
   using MultiIndex = Containers::StaticArray< 3, int >;
   using Array = Containers::Array< int, Devices::Cuda >;
   using ArrayHost = Containers::Array< int, Devices::Host >;

   Array a( 1 );
   a.setValue( 0 );
   auto view = a.getView();
   auto kernel = [ = ] __cuda_callable__( const MultiIndex& i ) mutable
   {
      view[ 0 ] = 1;
   };

   ArrayHost ah;

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 0, 1, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, 0, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, 1, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 5 }, MultiIndex{ 1, 1, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 5, 0 }, MultiIndex{ 1, 3, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 5, 0, 0 }, MultiIndex{ 3, 1, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 0, 0, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 0, 1, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, 0, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 5, 5 }, MultiIndex{ 10, 3, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 5, 0, 5 }, MultiIndex{ 3, 10, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 5, 5, 0 }, MultiIndex{ 3, 3, 10 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 0, 0, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 5, 5, 5 }, MultiIndex{ 3, 3, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 5 }, MultiIndex{ 10, 0, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 5, 0 }, MultiIndex{ 10, 3, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 5, 0, 0 }, MultiIndex{ 3, 10, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 5, 0, 0 }, MultiIndex{ 3, 0, 10 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 5, 0 }, MultiIndex{ 0, 3, 10 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 5 }, MultiIndex{ 0, 10, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );
}

TEST( ParallelForTest, 3D_empty_range_cuda )
{
   test_3D_empty_range_cuda();
}

// nvcc does not allow __cuda_callable__ lambdas inside private regions
void
test_1D_signed_index_max_cuda()
{
   // Regression test for a signed index overflow in the parallel-for kernel:
   // when the range ends at the maximal value of a signed Index type, the
   // padding threads (with the offset greater than the range size) compute
   // absolute indices above Index::max(). The conversion is implementation-
   // defined and typically yields negative values which satisfy the `i < end`
   // loop test, so the user function is called with out-of-range indices.
   // Hence, the test checks that the user function is called exactly once for
   // each index in [begin, end).
   //
   // The 1D grid-stride path cannot be forced cheaply (ParallelFor1D ignores
   // MaxGridXSizeOverride), so this test covers only the non-stride kernel.
   using Index = std::int32_t;
   using Calls = Containers::Array< std::int32_t, Devices::Cuda >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   constexpr Index begin = std::numeric_limits< Index >::max() - 1000;
   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr int size = end - begin;

   // unsigned, so that a runaway kernel cannot overflow it into a negative value
   Containers::Array< unsigned int, Devices::Cuda > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 4096 );
   calls.setValue( 0 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( Index i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1U );
      if( pos < 4096 )
         callsView[ pos ] = i;
   };
   Algorithms::parallelFor< Devices::Cuda >( begin, end, kernel );

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), static_cast< unsigned int >( size ) );
   std::sort( callsHost.getData(), callsHost.getData() + size );
   for( int k = 0; k < size; k++ )
      ASSERT_EQ( callsHost[ k ], begin + k ) << "The index " << begin + k << " was not processed exactly once";
}

TEST( ParallelForTest, 1D_signed_index_max_cuda )
{
   test_1D_signed_index_max_cuda();
}

// nvcc does not allow __cuda_callable__ lambdas inside private regions
template< bool forceGridStride >
void
test_2D_signed_index_max_cuda()
{
   // Regression test for a signed index overflow in the 2D parallel-for
   // kernel, analogous to test_1D_signed_index_max_cuda. The launch
   // configuration heuristic chooses blockSize (256,1) and gridSize.x = 4 for
   // the 1000-element range, so the non-grid-stride kernel runs with 1024
   // threads and its 24 padding threads overflow the index type. When
   // forceGridStride is set, MaxGridXSizeOverride( 1 ) forces gridSize.x = 1
   // and gridCount.x = 4, so the grid-stride kernel runs instead.
   using Index = std::int32_t;
   using MultiIndex = Containers::StaticArray< 2, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Cuda >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   constexpr Index begin = std::numeric_limits< Index >::max() - 1000;
   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr int size = end - begin;

   // unsigned, so that a runaway kernel cannot overflow it into a negative value
   Containers::Array< unsigned int, Devices::Cuda > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 4096 );
   calls.setValue( 0 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1U );
      if( pos < 4096 )
         callsView[ pos ] = i.x();
   };

   if constexpr( forceGridStride ) {
      Backend::detail::MaxGridXSizeOverride maxGridSizeOverride( 1 );
      Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ begin, 0 }, MultiIndex{ end, 1 }, kernel );
   }
   else {
      Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ begin, 0 }, MultiIndex{ end, 1 }, kernel );
   }

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), static_cast< unsigned int >( size ) );
   std::sort( callsHost.getData(), callsHost.getData() + size );
   for( int k = 0; k < size; k++ )
      ASSERT_EQ( callsHost[ k ], begin + k ) << "The index " << begin + k << " was not processed exactly once";
}

TEST( ParallelForTest, 2D_signed_index_max_cuda )
{
   test_2D_signed_index_max_cuda< false >();
}

TEST( ParallelForTest, 2D_signed_index_max_gridstride_cuda )
{
   test_2D_signed_index_max_cuda< true >();
}

// nvcc does not allow __cuda_callable__ lambdas inside private regions
template< bool forceGridStride >
void
test_3D_signed_index_max_cuda()
{
   // Regression test for a signed index overflow in the 3D parallel-for
   // kernel, analogous to test_1D_signed_index_max_cuda. The launch
   // configuration heuristic chooses blockSize (256,1,1) and gridSize.x = 4
   // for the 1000-element range, so the non-grid-stride kernel runs with
   // 1024 threads and its 24 padding threads overflow the index type. When
   // forceGridStride is set, MaxGridXSizeOverride( 1 ) forces gridSize.x = 1
   // and gridCount.x = 4, so the grid-stride kernel runs instead.
   using Index = std::int32_t;
   using MultiIndex = Containers::StaticArray< 3, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Cuda >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   constexpr Index begin = std::numeric_limits< Index >::max() - 1000;
   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr int size = end - begin;

   // unsigned, so that a runaway kernel cannot overflow it into a negative value
   Containers::Array< unsigned int, Devices::Cuda > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 4096 );
   calls.setValue( 0 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1U );
      if( pos < 4096 )
         callsView[ pos ] = i.x();
   };

   if constexpr( forceGridStride ) {
      Backend::detail::MaxGridXSizeOverride maxGridSizeOverride( 1 );
      Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ begin, 0, 0 }, MultiIndex{ end, 1, 1 }, kernel );
   }
   else {
      Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ begin, 0, 0 }, MultiIndex{ end, 1, 1 }, kernel );
   }

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), static_cast< unsigned int >( size ) );
   std::sort( callsHost.getData(), callsHost.getData() + size );
   for( int k = 0; k < size; k++ )
      ASSERT_EQ( callsHost[ k ], begin + k ) << "The index " << begin + k << " was not processed exactly once";
}

TEST( ParallelForTest, 3D_signed_index_max_cuda )
{
   test_3D_signed_index_max_cuda< false >();
}

TEST( ParallelForTest, 3D_signed_index_max_gridstride_cuda )
{
   test_3D_signed_index_max_cuda< true >();
}

// Regression test for the wraparound of the grid-stride increment: with a
// 32-bit unsigned index type, offset + stride can wrap around at the end of
// the range. Only the last 1024 indices are recorded, so no large allocation
// is needed; each of them must be visited exactly once.
void
test_1D_uint32_index_wrap_cuda()
{
   using Index = std::uint32_t;
   using Counts = Containers::Array< int, Devices::Cuda >;
   using CountsHost = Containers::Array< int, Devices::Host >;

   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr Index tail = 1024;
   constexpr Index tailBegin = end - tail;

   Counts counts( tail );
   counts.setValue( 0 );
   auto view = counts.getView();
   auto kernel = [ = ] __device__( Index i ) mutable
   {
      if( i >= tailBegin )
         atomicAdd( &view[ i - tailBegin ], 1 );
   };
   Algorithms::parallelFor< Devices::Cuda >( Index{ 0 }, end, kernel );

   CountsHost countsHost;
   countsHost = counts;
   for( Index k = 0; k < tail; k++ )
      ASSERT_EQ( countsHost[ k ], 1 ) << "The index " << tailBegin + k << " was not processed exactly once";
}

TEST( ParallelForTest, 1D_uint32_index_wrap_cuda )
{
   test_1D_uint32_index_wrap_cuda();
}

// Regression test for the wraparound of the grid-stride increment: with a
// 32-bit unsigned index type, offset + stride would wrap to zero and the loop
// would never terminate. Only the last 1024 indices are recorded, so no large
// allocation is needed; each of them must be visited exactly once.
void
test_2D_uint32_index_wrap_cuda()
{
   using Index = std::uint32_t;
   using MultiIndex = Containers::StaticArray< 2, Index >;
   using Counts = Containers::Array< int, Devices::Cuda >;
   using CountsHost = Containers::Array< int, Devices::Host >;

   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr Index tail = 1024;
   constexpr Index tailBegin = end - tail;

   Counts counts( tail );
   counts.setValue( 0 );
   auto view = counts.getView();
   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      if( i.x() >= tailBegin )
         atomicAdd( &view[ i.x() - tailBegin ], 1 );
   };

   {
      Backend::detail::MaxGridXSizeOverride maxGridSizeOverride( 1 );
      Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0 }, MultiIndex{ end, 1 }, kernel );
   }

   CountsHost countsHost;
   countsHost = counts;
   for( Index k = 0; k < tail; k++ )
      ASSERT_EQ( countsHost[ k ], 1 ) << "The 2D iteration with i.x() = " << tailBegin + k << " was not processed exactly once";
}

TEST( ParallelForTest, 2D_uint32_index_wrap_cuda )
{
   test_2D_uint32_index_wrap_cuda();
}

// Regression test for the initial offset wrap in the 1D kernel: the launch
// dimensions are 32-bit, so the block-grid product has to be computed in a
// widened type. With a non-power-of-two block size, the last block reaches
// past the index range and its offsets wrap around.
void
test_1D_unsigned_index_max_custom_block_cuda()
{
   using Index = std::uint16_t;
   using Counts = Containers::Array< int, Devices::Cuda >;
   using CountsHost = Containers::Array< int, Devices::Host >;

   constexpr Index begin = 0;
   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr int size = end - begin;
   constexpr int checked = 256;

   // unsigned, so that a runaway kernel cannot overflow it into a negative value
   Containers::Array< unsigned int, Devices::Cuda > counter( 1 );
   counter.setValue( 0 );
   Counts counts( checked );
   counts.setValue( 0 );
   auto counterView = counter.getView();
   auto countsView = counts.getView();

   auto kernel = [ = ] __device__( Index i ) mutable
   {
      atomicAdd( &counterView[ 0 ], 1U );
      if( i < checked )
         atomicAdd( &countsView[ i ], 1 );
   };

   Devices::Cuda::LaunchConfiguration launch_config;
   launch_config.blockSize.x = 250;
   Algorithms::parallelFor< Devices::Cuda >( begin, end, launch_config, kernel );

   CountsHost countsHost;
   countsHost = counts;
   ASSERT_EQ( counter.getElement( 0 ), static_cast< unsigned int >( size ) );
   for( int k = 0; k < checked; k++ )
      ASSERT_EQ( countsHost[ k ], 1 ) << "The index " << k << " was not processed exactly once";
}

TEST( ParallelForTest, 1D_unsigned_index_max_custom_block_cuda )
{
   test_1D_unsigned_index_max_custom_block_cuda();
}

// Regression test for the index-range cap with 8-bit index types: 255 / 256
// would truncate to zero, so the block-grid product has to be widened before
// the cap is applied.
void
test_2D_small_index_custom_block_cuda()
{
   using Index = std::uint8_t;
   using MultiIndex = Containers::StaticArray< 2, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Cuda >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   Containers::Array< unsigned int, Devices::Cuda > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 64 );
   calls.setValue( -1 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1U );
      if( pos < 64 )
         callsView[ pos ] = i.x() + 2 * i.y();
   };

   Devices::Cuda::LaunchConfiguration launch_config;
   launch_config.blockSize.x = 256;
   launch_config.blockSize.y = 1;
   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0 }, MultiIndex{ 2, 1 }, launch_config, kernel );

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), 2U );
   std::sort( callsHost.getData(), callsHost.getData() + 2 );
   ASSERT_EQ( callsHost[ 0 ], 0 );
   ASSERT_EQ( callsHost[ 1 ], 1 );
}

TEST( ParallelForTest, 2D_small_index_custom_block_cuda )
{
   test_2D_small_index_custom_block_cuda();
}

void
test_3D_small_index_custom_block_cuda()
{
   using Index = std::uint8_t;
   using MultiIndex = Containers::StaticArray< 3, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Cuda >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   Containers::Array< unsigned int, Devices::Cuda > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 64 );
   calls.setValue( -1 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1U );
      if( pos < 64 )
         callsView[ pos ] = i.x() + 2 * i.y() + 4 * i.z();
   };

   Devices::Cuda::LaunchConfiguration launch_config;
   launch_config.blockSize.x = 256;
   launch_config.blockSize.y = 1;
   launch_config.blockSize.z = 1;
   Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, 1, 1 }, launch_config, kernel );

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), 1U );
   ASSERT_EQ( callsHost[ 0 ], 0 );
}

TEST( ParallelForTest, 3D_small_index_custom_block_cuda )
{
   test_3D_small_index_custom_block_cuda();
}

// Regression test for a zero grid-stride step with 8-bit index types: the
// 256-thread y-block gives strideY = 256, which has to fit in the widened type,
// otherwise the grid-stride loop would never advance.
void
test_2D_small_index_gridstride_cuda()
{
   using Index = std::uint8_t;
   using MultiIndex = Containers::StaticArray< 2, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Cuda >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   Containers::Array< unsigned int, Devices::Cuda > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 64 );
   calls.setValue( -1 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1U );
      if( pos < 64 )
         callsView[ pos ] = i.x();
   };

   Devices::Cuda::LaunchConfiguration launch_config;
   launch_config.blockSize.x = 1;
   launch_config.blockSize.y = 256;
   {
      Backend::detail::MaxGridXSizeOverride maxGridSizeOverride( 1 );
      Algorithms::parallelFor< Devices::Cuda >( MultiIndex{ 0, 0 }, MultiIndex{ 2, 1 }, launch_config, kernel );
   }

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), 2U );
   std::sort( callsHost.getData(), callsHost.getData() + 2 );
   ASSERT_EQ( callsHost[ 0 ], 0 );
   ASSERT_EQ( callsHost[ 1 ], 1 );
}

TEST( ParallelForTest, 2D_small_index_gridstride_cuda )
{
   test_2D_small_index_gridstride_cuda();
}

#include "../main.h"
