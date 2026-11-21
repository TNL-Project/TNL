#include <algorithm>
#include <cstdint>
#include <limits>

#include <TNL/Backend/LaunchHelpers.h>
#include <TNL/Containers/Array.h>
#include <TNL/Containers/StaticArray.h>
#include <TNL/Algorithms/parallelFor.h>

#include <gtest/gtest.h>

using namespace TNL;

TEST( ParallelForTest, 1D_hip )
{
   using Array = Containers::Array< int, Devices::Hip >;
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
      Algorithms::parallelFor< Devices::Hip >( 0, size, kernel );

      ArrayHost ah;
      ah = a;
      if( ah != expected ) {
         for( int i = 0; i < size; i++ )
            ASSERT_EQ( ah[ i ], expected[ i ] ) << "First index at which the result is wrong is i = " << i;
      }
   }
}

TEST( ParallelForTest, 2D_hip )
{
   using Array = Containers::Array< int, Devices::Hip >;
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
      Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0 }, MultiIndex{ size, 1 }, kernel1 );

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
      Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0 }, MultiIndex{ 1, size }, kernel2 );

      ah = a;
      if( ah != expected ) {
         for( int i = 0; i < size; i++ )
            ASSERT_EQ( ah[ i ], expected[ i ] ) << "First index at which the result is wrong is i = " << i;
      }
   }
}

TEST( ParallelForTest, 3D_hip )
{
   using Array = Containers::Array< int, Devices::Hip >;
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
      Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ size, 1, 1 }, kernel1 );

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
      Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, size, 1 }, kernel2 );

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
      Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, 1, size }, kernel3 );

      ah = a;
      if( ah != expected ) {
         for( int i = 0; i < size; i++ )
            ASSERT_EQ( ah[ i ], expected[ i ] ) << "First index at which the result is wrong is i = " << i;
      }
   }
}

TEST( ParallelForTest, 1D_empty_range_hip )
{
   using Array = Containers::Array< int, Devices::Hip >;
   using ArrayHost = Containers::Array< int, Devices::Host >;

   Array a( 1 );
   a.setValue( 0 );
   auto view = a.getView();
   auto kernel = [ = ] __cuda_callable__( int i ) mutable
   {
      view[ 0 ] = 1;
   };

   ArrayHost ah;

   Algorithms::parallelFor< Devices::Hip >( 0, 0, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( 5, 3, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );
}

TEST( ParallelForTest, 2D_empty_range_hip )
{
   using MultiIndex = Containers::StaticArray< 2, int >;
   using Array = Containers::Array< int, Devices::Hip >;
   using ArrayHost = Containers::Array< int, Devices::Host >;

   Array a( 1 );
   a.setValue( 0 );
   auto view = a.getView();
   auto kernel = [ = ] __cuda_callable__( const MultiIndex& i ) mutable
   {
      view[ 0 ] = 1;
   };

   ArrayHost ah;

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0 }, MultiIndex{ 0, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0 }, MultiIndex{ 1, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 5, 0 }, MultiIndex{ 3, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 5 }, MultiIndex{ 1, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0 }, MultiIndex{ 0, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 5, 5 }, MultiIndex{ 3, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 5 }, MultiIndex{ 0, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 5, 0 }, MultiIndex{ 3, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );
}

TEST( ParallelForTest, 3D_empty_range_hip )
{
   using MultiIndex = Containers::StaticArray< 3, int >;
   using Array = Containers::Array< int, Devices::Hip >;
   using ArrayHost = Containers::Array< int, Devices::Host >;

   Array a( 1 );
   a.setValue( 0 );
   auto view = a.getView();
   auto kernel = [ = ] __cuda_callable__( const MultiIndex& i ) mutable
   {
      view[ 0 ] = 1;
   };

   ArrayHost ah;

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 0, 1, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, 0, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, 1, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 5 }, MultiIndex{ 1, 1, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 5, 0 }, MultiIndex{ 1, 3, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 5, 0, 0 }, MultiIndex{ 3, 1, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 0, 0, 1 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 0, 1, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, 0, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 5, 5 }, MultiIndex{ 10, 3, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 5, 0, 5 }, MultiIndex{ 3, 10, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 5, 5, 0 }, MultiIndex{ 3, 3, 10 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 0, 0, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 5, 5, 5 }, MultiIndex{ 3, 3, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 5 }, MultiIndex{ 10, 0, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 5, 0 }, MultiIndex{ 10, 3, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 5, 0, 0 }, MultiIndex{ 3, 10, 0 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 5, 0, 0 }, MultiIndex{ 3, 0, 10 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 5, 0 }, MultiIndex{ 0, 3, 10 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );

   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 5 }, MultiIndex{ 0, 10, 3 }, kernel );
   ah = a;
   EXPECT_EQ( ah.getElement( 0 ), 0 );
}

// see the CUDA variant of this test for the documentation
TEST( ParallelForTest, 1D_above_32bit_range_hip )
{
   constexpr std::size_t size = ( 1UL << 32 ) + 1024;
   constexpr std::size_t tail = 1024;
   constexpr std::size_t offset = size - tail;  // == 2^32

   using Array = Containers::Array< int, Devices::Hip, std::size_t >;
   using ArrayHost = Containers::Array< int, Devices::Host, std::size_t >;

   Array a( tail );
   a.setValue( 0 );
   auto view = a.getView();
   auto kernel = [ = ] __device__( std::size_t i ) mutable
   {
      if( i >= offset )
         atomicAdd( &view[ i - offset ], 1 );
   };
   Algorithms::parallelFor< Devices::Hip >( 0, size, kernel );

   ArrayHost ah;
   ah = a;
   for( std::size_t j = 0; j < tail; j++ )
      ASSERT_EQ( ah[ j ], 1 ) << "The iteration i = 2^32 + " << j << " was not processed exactly once";
}

// see the CUDA variant of this test for the documentation
TEST( ParallelForTest, 2D_above_32bit_range_hip )
{
   constexpr std::size_t size = ( 1UL << 32 ) + ( 1UL << 31 );
   constexpr std::size_t tail = 1024;
   constexpr std::size_t offset = size - tail;

   using Array = Containers::Array< int, Devices::Hip, std::size_t >;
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
   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0 }, MultiIndex{ size, 1 }, kernel );

   ArrayHost ah;
   ah = a;
   for( std::size_t j = 0; j < tail; j++ )
      ASSERT_EQ( ah[ j ], 1 ) << "The 2D iteration with i.x() = " << offset + j << " was not processed exactly once";
}

// see the CUDA variant of this test for the documentation
TEST( ParallelForTest, 3D_above_32bit_range_hip )
{
   constexpr std::size_t size = ( 1UL << 32 ) + ( 1UL << 31 );
   constexpr std::size_t tail = 1024;
   constexpr std::size_t offset = size - tail;

   using Array = Containers::Array< int, Devices::Hip, std::size_t >;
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
   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ size, 1, 1 }, kernel );

   ArrayHost ah;
   ah = a;
   for( std::size_t j = 0; j < tail; j++ )
      ASSERT_EQ( ah[ j ], 1 ) << "The 3D iteration with i.x() = " << offset + j << " was not processed exactly once";
}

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
TEST( ParallelForTest, 1D_signed_index_max_hip )
{
   using Index = std::int32_t;
   using Calls = Containers::Array< std::int32_t, Devices::Hip >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   constexpr Index begin = std::numeric_limits< Index >::max() - 1000;
   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr int size = end - begin;

   // unsigned, so that a runaway kernel cannot overflow it into a negative value
   Containers::Array< unsigned int, Devices::Hip > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 4096 );
   calls.setValue( 0 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( Index i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1u );
      if( pos < 4096 )
         callsView[ pos ] = i;
   };
   Algorithms::parallelFor< Devices::Hip >( begin, end, kernel );

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), static_cast< unsigned int >( size ) );
   std::sort( callsHost.getData(), callsHost.getData() + size );
   for( int k = 0; k < size; k++ )
      ASSERT_EQ( callsHost[ k ], begin + k ) << "The index " << begin + k << " was not processed exactly once";
}

// see the CUDA variant of this test for the documentation
TEST( ParallelForTest, 2D_signed_index_max_hip )
{
   using Index = std::int32_t;
   using MultiIndex = Containers::StaticArray< 2, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Hip >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   constexpr Index begin = std::numeric_limits< Index >::max() - 1000;
   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr int size = end - begin;

   // unsigned, so that a runaway kernel cannot overflow it into a negative value
   Containers::Array< unsigned int, Devices::Hip > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 4096 );
   calls.setValue( 0 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1u );
      if( pos < 4096 )
         callsView[ pos ] = i.x();
   };
   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ begin, 0 }, MultiIndex{ end, 1 }, kernel );

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), static_cast< unsigned int >( size ) );
   std::sort( callsHost.getData(), callsHost.getData() + size );
   for( int k = 0; k < size; k++ )
      ASSERT_EQ( callsHost[ k ], begin + k ) << "The index " << begin + k << " was not processed exactly once";
}

// see the CUDA variant of this test for the documentation
TEST( ParallelForTest, 2D_signed_index_max_gridstride_hip )
{
   using Index = std::int32_t;
   using MultiIndex = Containers::StaticArray< 2, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Hip >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   constexpr Index begin = std::numeric_limits< Index >::max() - 1000;
   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr int size = end - begin;

   // unsigned, so that a runaway kernel cannot overflow it into a negative value
   Containers::Array< unsigned int, Devices::Hip > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 4096 );
   calls.setValue( 0 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1u );
      if( pos < 4096 )
         callsView[ pos ] = i.x();
   };

   {
      Backend::detail::MaxGridXSizeOverride maxGridSizeOverride( 1 );
      Algorithms::parallelFor< Devices::Hip >( MultiIndex{ begin, 0 }, MultiIndex{ end, 1 }, kernel );
   }

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), static_cast< unsigned int >( size ) );
   std::sort( callsHost.getData(), callsHost.getData() + size );
   for( int k = 0; k < size; k++ )
      ASSERT_EQ( callsHost[ k ], begin + k ) << "The index " << begin + k << " was not processed exactly once";
}

// see the CUDA variant of this test for the documentation
TEST( ParallelForTest, 3D_signed_index_max_hip )
{
   using Index = std::int32_t;
   using MultiIndex = Containers::StaticArray< 3, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Hip >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   constexpr Index begin = std::numeric_limits< Index >::max() - 1000;
   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr int size = end - begin;

   // unsigned, so that a runaway kernel cannot overflow it into a negative value
   Containers::Array< unsigned int, Devices::Hip > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 4096 );
   calls.setValue( 0 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1u );
      if( pos < 4096 )
         callsView[ pos ] = i.x();
   };
   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ begin, 0, 0 }, MultiIndex{ end, 1, 1 }, kernel );

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), static_cast< unsigned int >( size ) );
   std::sort( callsHost.getData(), callsHost.getData() + size );
   for( int k = 0; k < size; k++ )
      ASSERT_EQ( callsHost[ k ], begin + k ) << "The index " << begin + k << " was not processed exactly once";
}

// see the CUDA variant of this test for the documentation
TEST( ParallelForTest, 3D_signed_index_max_gridstride_hip )
{
   using Index = std::int32_t;
   using MultiIndex = Containers::StaticArray< 3, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Hip >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   constexpr Index begin = std::numeric_limits< Index >::max() - 1000;
   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr int size = end - begin;

   // unsigned, so that a runaway kernel cannot overflow it into a negative value
   Containers::Array< unsigned int, Devices::Hip > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 4096 );
   calls.setValue( 0 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1u );
      if( pos < 4096 )
         callsView[ pos ] = i.x();
   };

   {
      Backend::detail::MaxGridXSizeOverride maxGridSizeOverride( 1 );
      Algorithms::parallelFor< Devices::Hip >( MultiIndex{ begin, 0, 0 }, MultiIndex{ end, 1, 1 }, kernel );
   }

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), static_cast< unsigned int >( size ) );
   std::sort( callsHost.getData(), callsHost.getData() + size );
   for( int k = 0; k < size; k++ )
      ASSERT_EQ( callsHost[ k ], begin + k ) << "The index " << begin + k << " was not processed exactly once";
}

// see the CUDA variant of this test for the documentation
TEST( ParallelForTest, 2D_uint32_index_wrap_hip )
{
   using Index = std::uint32_t;
   using MultiIndex = Containers::StaticArray< 2, Index >;
   using Counts = Containers::Array< int, Devices::Hip >;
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
      Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0 }, MultiIndex{ end, 1 }, kernel );
   }

   CountsHost countsHost;
   countsHost = counts;
   for( Index k = 0; k < tail; k++ )
      ASSERT_EQ( countsHost[ k ], 1 ) << "The 2D iteration with i.x() = " << tailBegin + k << " was not processed exactly once";
}

// Regression test for the initial offset wrap in the 1D kernel, see the CUDA
// variant of this test for the documentation.
TEST( ParallelForTest, 1D_unsigned_index_max_custom_block_hip )
{
   using Index = std::uint16_t;
   using Counts = Containers::Array< int, Devices::Hip >;
   using CountsHost = Containers::Array< int, Devices::Host >;

   constexpr Index begin = 0;
   constexpr Index end = std::numeric_limits< Index >::max();
   constexpr int size = end - begin;
   constexpr int checked = 256;

   // unsigned, so that a runaway kernel cannot overflow it into a negative value
   Containers::Array< unsigned int, Devices::Hip > counter( 1 );
   counter.setValue( 0 );
   Counts counts( checked );
   counts.setValue( 0 );
   auto counterView = counter.getView();
   auto countsView = counts.getView();

   auto kernel = [ = ] __device__( Index i ) mutable
   {
      atomicAdd( &counterView[ 0 ], 1u );
      if( i < checked )
         atomicAdd( &countsView[ i ], 1 );
   };

   Devices::Hip::LaunchConfiguration launch_config;
   launch_config.blockSize.x = 250;
   Algorithms::parallelFor< Devices::Hip >( begin, end, launch_config, kernel );

   CountsHost countsHost;
   countsHost = counts;
   ASSERT_EQ( counter.getElement( 0 ), static_cast< unsigned int >( size ) );
   for( int k = 0; k < checked; k++ )
      ASSERT_EQ( countsHost[ k ], 1 ) << "The index " << k << " was not processed exactly once";
}

// see the CUDA variant of this test for the documentation
TEST( ParallelForTest, 2D_small_index_custom_block_hip )
{
   using Index = std::uint8_t;
   using MultiIndex = Containers::StaticArray< 2, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Hip >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   Containers::Array< unsigned int, Devices::Hip > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 64 );
   calls.setValue( -1 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1u );
      if( pos < 64 )
         callsView[ pos ] = i.x() + 2 * i.y();
   };

   Devices::Hip::LaunchConfiguration launch_config;
   launch_config.blockSize.x = 256;
   launch_config.blockSize.y = 1;
   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0 }, MultiIndex{ 2, 1 }, launch_config, kernel );

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), 2u );
   std::sort( callsHost.getData(), callsHost.getData() + 2 );
   ASSERT_EQ( callsHost[ 0 ], 0 );
   ASSERT_EQ( callsHost[ 1 ], 1 );
}

// see the CUDA variant of this test for the documentation
TEST( ParallelForTest, 3D_small_index_custom_block_hip )
{
   using Index = std::uint8_t;
   using MultiIndex = Containers::StaticArray< 3, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Hip >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   Containers::Array< unsigned int, Devices::Hip > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 64 );
   calls.setValue( -1 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1u );
      if( pos < 64 )
         callsView[ pos ] = i.x() + 2 * i.y() + 4 * i.z();
   };

   Devices::Hip::LaunchConfiguration launch_config;
   launch_config.blockSize.x = 256;
   launch_config.blockSize.y = 1;
   launch_config.blockSize.z = 1;
   Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0, 0 }, MultiIndex{ 1, 1, 1 }, launch_config, kernel );

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), 1u );
   ASSERT_EQ( callsHost[ 0 ], 0 );
}

// see the CUDA variant of this test for the documentation
TEST( ParallelForTest, 2D_small_index_gridstride_hip )
{
   using Index = std::uint8_t;
   using MultiIndex = Containers::StaticArray< 2, Index >;
   using Calls = Containers::Array< std::int32_t, Devices::Hip >;
   using CallsHost = Containers::Array< std::int32_t, Devices::Host >;

   Containers::Array< unsigned int, Devices::Hip > counter( 1 );
   counter.setValue( 0 );
   Calls calls( 64 );
   calls.setValue( -1 );
   auto counterView = counter.getView();
   auto callsView = calls.getView();

   auto kernel = [ = ] __device__( const MultiIndex& i ) mutable
   {
      const unsigned int pos = atomicAdd( &counterView[ 0 ], 1u );
      if( pos < 64 )
         callsView[ pos ] = i.x();
   };

   Devices::Hip::LaunchConfiguration launch_config;
   launch_config.blockSize.x = 1;
   launch_config.blockSize.y = 256;
   {
      Backend::detail::MaxGridXSizeOverride maxGridSizeOverride( 1 );
      Algorithms::parallelFor< Devices::Hip >( MultiIndex{ 0, 0 }, MultiIndex{ 2, 1 }, launch_config, kernel );
   }

   CallsHost callsHost;
   callsHost = calls;
   ASSERT_EQ( counter.getElement( 0 ), 2u );
   std::sort( callsHost.getData(), callsHost.getData() + 2 );
   ASSERT_EQ( callsHost[ 0 ], 0 );
   ASSERT_EQ( callsHost[ 1 ], 1 );
}

#include "../main.h"
