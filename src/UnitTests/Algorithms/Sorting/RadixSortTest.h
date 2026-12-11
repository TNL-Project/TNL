#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "../../DeviceMemory.h"
#include "../../Environment.h"

#include <TNL/Containers/Array.h>
#include <TNL/Algorithms/sort.h>
#include <TNL/Algorithms/Sorting/RadixSort.h>
#include <TNL/Backend.h>

#include "RadixSortTestUtils.h"

#if defined( __CUDACC__ ) || defined( __HIP__ )

using namespace TNL;
using namespace TNL::Algorithms;

// Typed tests over supported value types

using ValueTypes = ::testing::
   Types< std::int8_t, std::uint8_t, std::int16_t, std::uint16_t, int, unsigned int, std::int64_t, std::uint64_t, float, double >;

template< typename Value >
class RadixSortTest : public ::testing::Test
{};

TYPED_TEST_SUITE( RadixSortTest, ValueTypes );

// Edge case tests

TYPED_TEST( RadixSortTest, emptyArray )
{
   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr;
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_EQ( view.getSize(), 0 );
}

TYPED_TEST( RadixSortTest, singleElement )
{
   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr{ 42 };
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

TYPED_TEST( RadixSortTest, twoElements_sorted )
{
   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr{ 1, 2 };
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

TYPED_TEST( RadixSortTest, twoElements_unsorted )
{
   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr{ 2, 1 };
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

TYPED_TEST( RadixSortTest, twoElements_equal )
{
   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr{ 5, 5 };
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

TYPED_TEST( RadixSortTest, alreadySorted )
{
   const int size = 1024;
   std::vector< TypeParam > vec( size );
   std::iota( vec.begin(), vec.end(), static_cast< TypeParam >( 0 ) );

   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

TYPED_TEST( RadixSortTest, reverseSorted )
{
   const int size = 1024;
   std::vector< TypeParam > vec( size );
   std::iota( vec.rbegin(), vec.rend(), static_cast< TypeParam >( 0 ) );

   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

TYPED_TEST( RadixSortTest, allIdentical )
{
   const int size = 1024;
   std::vector< TypeParam > vec( size, static_cast< TypeParam >( 42 ) );

   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

// Random data tests

TYPED_TEST( RadixSortTest, random_smallArrays )
{
   std::mt19937 rng( 2006 );
   for( int i = 0; i < 100; i++ ) {
      const int size = rng() % ( 1 << 10 ) + 1;
      std::vector< TypeParam > vec = makeRandomVector< TypeParam >( size, rng() );

      TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
      auto view = arr.getView();
      Sorting::RadixSort::sort( view );
      EXPECT_TRUE( Algorithms::isAscending( view ) ) << "failed for size " << size;
   }
}

TYPED_TEST( RadixSortTest, random_bigArrays )
{
   std::mt19937 rng( 304 );
   for( int i = 0; i < 20; i++ ) {
      const int size = ( rng() % ( 1 << 18 ) ) + 1;
      std::vector< TypeParam > vec = makeRandomVector< TypeParam >( size, rng() );

      TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
      auto view = arr.getView();
      Sorting::RadixSort::sort( view );
      EXPECT_TRUE( Algorithms::isAscending( view ) ) << "failed for size " << size;
   }
}

// No lost element tests (exact comparison against std::sort)

TYPED_TEST( RadixSortTest, noLostElement_midSizedArray )
{
   const int size = 1 << 15;
   std::vector< TypeParam > vec = makeRandomVector< TypeParam >( size, 91503 );

   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );

   std::sort( vec.begin(), vec.end() );
   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > sortedArr( vec );
   EXPECT_TRUE( view == sortedArr.getView() );
}

TYPED_TEST( RadixSortTest, noLostElement_bigSizedArray )
{
   const int size = 1 << 22;
   std::vector< TypeParam > vec = makeRandomVector< TypeParam >( size, 15611 );

   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );

   std::sort( vec.begin(), vec.end() );
   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > sortedArr( vec );
   EXPECT_TRUE( view == sortedArr.getView() );
}

// The 4-byte values use the chunked 1024 x 12 wave64 configuration above
// 2^23 elements and the 8-byte values the chunked 1024 x 8 configuration
// above 2^18 elements; the chosen sizes end with partial tiles that cross
// the 4096- and 2048-element chunk boundaries.

TYPED_TEST( RadixSortTest, bigTileArrays )
{
   if constexpr( sizeof( TypeParam ) != 4 && sizeof( TypeParam ) != 8 ) {
      GTEST_SKIP() << "the large-tile kernels handle only 4- and 8-byte values";
   }
   else {
      const int size = ( 1 << 23 ) + 4097;
      std::vector< TypeParam > vec = makeRandomVector< TypeParam >( size, 50711 );

      TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
      auto view = arr.getView();
      Sorting::RadixSort::sort( view );

      std::sort( vec.begin(), vec.end() );
      TNL::Containers::Array< TypeParam, TNL::Devices::GPU > sortedArr( vec );
      EXPECT_TRUE( view == sortedArr.getView() ) << "failed for size " << size;
   }
}

TEST( RadixSortLargeTileTest, chunkBoundaries4Byte )
{
   for( const int size : { ( 1 << 23 ) + 1, ( 1 << 23 ) + 4097, ( 1 << 23 ) + 8192 } ) {
      std::vector< int > vec = makeRandomVector< int >( size, 90210 );
      TNL::Containers::Array< int, TNL::Devices::GPU > arr( vec );
      auto view = arr.getView();
      Sorting::RadixSort::sort( view );
      std::sort( vec.begin(), vec.end() );
      TNL::Containers::Array< int, TNL::Devices::GPU > sortedArr( vec );
      EXPECT_TRUE( view == sortedArr.getView() ) << "ascending failed for size " << size;
   }

   const int size = ( 1 << 23 ) + 4097;
   std::vector< int > vec = makeRandomVector< int >( size, 90211 );
   TNL::Containers::Array< int, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view, std::greater{} );
   std::sort( vec.begin(), vec.end(), std::greater<>{} );
   TNL::Containers::Array< int, TNL::Devices::GPU > sortedArr( vec );
   EXPECT_TRUE( view == sortedArr.getView() ) << "descending failed for size " << size;
}

TEST( RadixSortLargeTileTest, chunkBoundaries8Byte )
{
   for( const std::size_t size :
        {
           ( static_cast< std::size_t >( 1 ) << 18 ) + 1,
           ( static_cast< std::size_t >( 1 ) << 18 ) + 2047,
           ( static_cast< std::size_t >( 1 ) << 18 ) + 2048,
           ( static_cast< std::size_t >( 1 ) << 18 ) + 2049,
        } )
   {
      std::vector< std::uint64_t > vec = makeRandomVector< std::uint64_t >( size, 90212 );
      TNL::Containers::Array< std::uint64_t, TNL::Devices::GPU > arr( vec );
      auto view = arr.getView();
      Sorting::RadixSort::sort( view );
      std::sort( vec.begin(), vec.end() );
      TNL::Containers::Array< std::uint64_t, TNL::Devices::GPU > sortedArr( vec );
      EXPECT_TRUE( view == sortedArr.getView() ) << "failed for size " << size;
   }
}

TEST( RadixSortLargeTileTest, twoPhaseRankingSub4Byte )
{
   const std::size_t size = ( static_cast< std::size_t >( 1 ) << 25 ) + 1;
   std::vector< std::uint8_t > vec = makeRandomVector< std::uint8_t >( size, 90213 );
   TNL::Containers::Array< std::uint8_t, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   std::sort( vec.begin(), vec.end() );
   TNL::Containers::Array< std::uint8_t, TNL::Devices::GPU > sortedArr( vec );
   EXPECT_TRUE( view == sortedArr.getView() ) << "failed for size " << size;
}

// Duplicate-heavy tests (many equal digits per pass)

TYPED_TEST( RadixSortTest, duplicates_smallAlphabet )
{
   for( std::uint32_t seed = 0; seed < 5; seed++ ) {
      const int size = 1 << 16;
      std::vector< TypeParam > vec( size );
      std::mt19937 rng( seed );
      for( auto& value : vec )
         value = static_cast< TypeParam >( static_cast< int >( rng() % 4 ) );

      TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
      auto view = arr.getView();
      Sorting::RadixSort::sort( view );

      std::sort( vec.begin(), vec.end() );
      TNL::Containers::Array< TypeParam, TNL::Devices::GPU > sortedArr( vec );
      EXPECT_TRUE( view == sortedArr.getView() ) << "failed for seed " << seed;
   }
}

TYPED_TEST( RadixSortTest, duplicates_zeroEntropy )
{
   const int size = 1 << 16;
   std::vector< TypeParam > vec( size, static_cast< TypeParam >( 7 ) );

   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

// Negative values tests

TYPED_TEST( RadixSortTest, negativeValues )
{
   const int size = 1 << 15;
   std::vector< TypeParam > vec( size );
   for( int i = 0; i < size; i++ )
      vec[ i ] = static_cast< TypeParam >( -( i % 1000 ) );

   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

// Descending order tests

TYPED_TEST( RadixSortTest, descendingOrder )
{
   const int size = 1 << 14;
   std::vector< TypeParam > vec = makeRandomVector< TypeParam >( size, 42 );

   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view, std::greater{} );
   EXPECT_TRUE( Algorithms::isDescending( view ) );
}

// Workspace tests (reuse of the temporary buffers across sorts)

TYPED_TEST( RadixSortTest, workspace_growingSizes )
{
   using Workspace = Sorting::RadixSort::Workspace< TypeParam, TNL::Devices::GPU, int >;
   Workspace workspace;
   std::mt19937 rng( 7001 );
   // the sizes grow, so the buffers of the workspace are reallocated on
   // each sort; the last sort is too large to allocate per call, so an
   // exhausted buffer pool would corrupt the result
   for( const int size : { 2, 17, 1024, ( 1 << 16 ) + 3 } ) {
      std::vector< TypeParam > vec = makeRandomVector< TypeParam >( size, rng() );

      TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
      auto view = arr.getView();
      Sorting::RadixSort::sort( view, workspace );
      EXPECT_TRUE( Algorithms::isAscending( view ) ) << "failed for size " << size;
   }
}

TYPED_TEST( RadixSortTest, workspace_neverShrinks )
{
   using Workspace = Sorting::RadixSort::Workspace< TypeParam, TNL::Devices::GPU, int >;
   constexpr int passes = static_cast< int >( sizeof( TypeParam ) );
   Workspace workspace;

   // grow the buffers by a large sort
   const int bigSize = 1 << 16;
   std::vector< TypeParam > vec = makeRandomVector< TypeParam >( bigSize, 517 );
   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
   Sorting::RadixSort::sort( arr, workspace );
   const int grownAuxSize = workspace.aux.getSize();
   EXPECT_GE( grownAuxSize, bigSize );
   EXPECT_EQ( workspace.digitBase.getSize(), passes * 256 );
   EXPECT_EQ( workspace.passFlags.getSize(), 2 * passes + 1 + ( TNL_RADIX_SORT_FUSED_HISTOGRAMS ? 1 : 0 ) );

   // a smaller sort keeps the grown buffers
   vec = makeRandomVector< TypeParam >( 100, 518 );
   arr = vec;
   Sorting::RadixSort::sort( arr, workspace );
   EXPECT_TRUE( Algorithms::isAscending( arr ) );
   EXPECT_EQ( workspace.aux.getSize(), grownAuxSize );
}

TYPED_TEST( RadixSortTest, workspace_zeroEntropyAndEqualElements )
{
   using Workspace = Sorting::RadixSort::Workspace< TypeParam, TNL::Devices::GPU, int >;
   Workspace workspace;
   const int size = 1 << 16;

   // zero-entropy input: the histogram of every pass owns a single non-zero
   // bucket, so all passes are skipped and no sweep runs
   std::vector< TypeParam > vec( size, static_cast< TypeParam >( 7 ) );
   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view, workspace );
   EXPECT_TRUE( Algorithms::isAscending( view ) );

   // a few distinct values on a small alphabet: most passes execute after
   // the skipped ones, reusing the buffers of the skipped sort
   std::mt19937 rng( 910 );
   for( auto& value : vec )
      value = static_cast< TypeParam >( static_cast< int >( rng() % 4 ) );
   arr = vec;
   Sorting::RadixSort::sort( view, workspace );
   std::sort( vec.begin(), vec.end() );
   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > sortedArr( vec );
   EXPECT_TRUE( view == sortedArr.getView() );

   // a random sort must not observe any state of the two orders above
   vec = makeRandomVector< TypeParam >( size, 911 );
   arr = vec;
   Sorting::RadixSort::sort( view, workspace );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

TYPED_TEST( RadixSortTest, workspace_descendingOrder )
{
   using Workspace = Sorting::RadixSort::Workspace< TypeParam, TNL::Devices::GPU, int >;
   Workspace workspace;

   // ascending and descending sorts alternate on one workspace
   const int size = 1 << 14;
   std::vector< TypeParam > vec = makeRandomVector< TypeParam >( size, 4242 );

   TNL::Containers::Array< TypeParam, TNL::Devices::GPU > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view, workspace );
   EXPECT_TRUE( Algorithms::isAscending( view ) );

   Sorting::RadixSort::sort( view, workspace, std::greater{} );
   EXPECT_TRUE( Algorithms::isDescending( view ) );
}

// Graph replay tests (workspace reuse with a steady launch sequence)

TYPED_TEST( RadixSortTest, workspace_alternatingViews )
{
   using Workspace = Sorting::RadixSort::Workspace< TypeParam, TNL::Devices::GPU, int >;
   Workspace workspace;
   const int size = 1 << 16;
   std::vector< TypeParam > vecA = makeRandomVector< TypeParam >( size, 8101 );
   std::vector< TypeParam > vecB = makeRandomVector< TypeParam >( size, 8102 );
   std::vector< TypeParam > expectedA( vecA );
   std::vector< TypeParam > expectedB( vecB );
   std::sort( expectedA.begin(), expectedA.end() );
   std::sort( expectedB.begin(), expectedB.end() );

   TNL::Containers::Array< TypeParam, TNL::Devices::GPU, int > arrA;
   TNL::Containers::Array< TypeParam, TNL::Devices::GPU, int > arrB;
   // alternating sorts of two arrays with one workspace: the graph path
   // patches the user-array pointer of the cached kernel nodes on every
   // call, and each round checks the exact sorted values
   for( int round = 0; round < 4; round++ ) {
      arrA = vecA;
      auto viewA = arrA.getView();
      Sorting::RadixSort::sort( viewA, workspace );
      TNL::Containers::Array< TypeParam, TNL::Devices::GPU, int > expectedArrA( expectedA );
      EXPECT_TRUE( arrA.getView() == expectedArrA.getView() ) << "arrA failed in round " << round;

      arrB = vecB;
      auto viewB = arrB.getView();
      Sorting::RadixSort::sort( viewB, workspace );
      TNL::Containers::Array< TypeParam, TNL::Devices::GPU, int > expectedArrB( expectedB );
      EXPECT_TRUE( arrB.getView() == expectedArrB.getView() ) << "arrB failed in round " << round;
   }
}

TYPED_TEST( RadixSortTest, workspace_mixedSizes )
{
   using Workspace = Sorting::RadixSort::Workspace< TypeParam, TNL::Devices::GPU, int >;
   Workspace workspace;
   std::mt19937 rng( 8201 );
   // mixed sizes above the single-tile threshold in both fill regimes
   // (radixSortAggregatedFillLimit = 2^22), shrinking and growing again:
   // every size change invalidates the cached launch graph
   for( const int size : { 100000, 2049, ( 1 << 22 ) + 3, 4096, 5000000, 65536 } ) {
      std::vector< TypeParam > vec = makeRandomVector< TypeParam >( size, rng() );
      std::vector< TypeParam > expected( vec );
      TNL::Containers::Array< TypeParam, TNL::Devices::GPU, int > arr( vec );
      auto view = arr.getView();
      Sorting::RadixSort::sort( view, workspace );
      std::sort( expected.begin(), expected.end() );
      TNL::Containers::Array< TypeParam, TNL::Devices::GPU, int > expectedArr( expected );
      EXPECT_TRUE( arr.getView() == expectedArr.getView() ) << "failed for size " << size;
   }
}

// Single-tile threshold tests (both sides of the single-tile dispatch)

/**
 * \brief Checks the sort of a `size`-element random vector of the given
 * value type with both the plain and the workspace overload, ascending and
 * descending.
 */
template< typename Value >
void
checkSortAroundSingleTileThreshold( int size )
{
   using Workspace = Sorting::RadixSort::Workspace< Value, TNL::Devices::GPU, int >;
   std::vector< Value > vec = makeRandomVector< Value >( size, 4210 + size );
   std::vector< Value > expected( vec );
   TNL::Containers::Array< Value, TNL::Devices::GPU, int > arr( vec );
   auto view = arr.getView();
   TNL::Containers::Array< Value, TNL::Devices::GPU, int > expectedArr;

   // plain overloads
   Sorting::RadixSort::sort( view );
   std::sort( expected.begin(), expected.end() );
   expectedArr = expected;
   EXPECT_TRUE( view == expectedArr.getView() ) << "ascending (plain) failed for size " << size;

   arr = vec;
   Sorting::RadixSort::sort( view, std::greater{} );
   std::sort( expected.begin(), expected.end(), std::greater<>{} );
   expectedArr = expected;
   EXPECT_TRUE( view == expectedArr.getView() ) << "descending (plain) failed for size " << size;

   // workspace overloads (the workspace must stay empty on the single-tile
   // path and grow only above the threshold; on wave64 the block-merge path
   // covers these sizes instead of the single-tile fast path)
   Workspace workspace;
   arr = vec;
   Sorting::RadixSort::sort( view, workspace );
   std::sort( expected.begin(), expected.end() );
   expectedArr = expected;
   EXPECT_TRUE( view == expectedArr.getView() ) << "ascending (workspace) failed for size " << size;
   bool singleTilePath = size <= 2048;
   #if TNL_RADIX_SORT_BLOCK_MERGE_SMALL
   singleTilePath = singleTilePath && Backend::getWarpSize( Backend::getDevice() ) != 64;
   #endif
   EXPECT_EQ( workspace.aux.getSize(), singleTilePath ? 0 : size );

   arr = vec;
   Sorting::RadixSort::sort( view, workspace, std::greater{} );
   std::sort( expected.begin(), expected.end(), std::greater<>{} );
   expectedArr = expected;
   EXPECT_TRUE( view == expectedArr.getView() ) << "descending (workspace) failed for size " << size;
}

TEST( RadixSortSingleTileTest, thresholdBoundary )
{
   // the single-tile fast path handles at most one tile (2048 elements), so
   // test one element below, at, and one element above the threshold
   for( const int size : { 2047, 2048, 2049 } ) {
      checkSortAroundSingleTileThreshold< int >( size );
      checkSortAroundSingleTileThreshold< float >( size );
   }
}

// Integration with free sorting functions

TEST( RadixSortFreeFunctionTest, ascendingAndDescending )
{
   const int size = 1 << 10;
   std::vector< int > vec = makeRandomVector< int >( size, 123 );

   TNL::Containers::Array< int, TNL::Devices::GPU > arr( vec );
   Algorithms::ascendingSort( arr, Sorting::RadixSort{} );
   EXPECT_TRUE( Algorithms::isAscending( arr ) );

   Algorithms::descendingSort( arr, Sorting::RadixSort{} );
   EXPECT_TRUE( Algorithms::isDescending( arr ) );
}

// The single-pass variant assigns tiles to blocks via a work counter, so
// that each block may claim multiple tiles. The size is chosen just above
// the number of blocks launched by the sort (32 per multiprocessor), which
// pins the tile-reuse path of the binning kernel.
TEST( RadixSortFreeFunctionTest, multipleTilesPerBlock )
{
   const int multiprocessors = Backend::getDeviceMultiprocessors( Backend::getDevice() );
   const int size = ( 32 * multiprocessors + 3 ) * 2048;
   std::vector< int > vec = makeRandomVector< int >( size, 456 );

   TNL::Containers::Array< int, TNL::Devices::GPU > arr( vec );
   Algorithms::ascendingSort( arr, Sorting::RadixSort{} );
   EXPECT_TRUE( Algorithms::isAscending( arr ) ) << "failed for size " << size;
}

// 64-bit index tests

TEST( RadixSortLargeIndexTest, index_int64 )
{
   using Index = std::int64_t;
   const Index size = 10000;
   std::vector< int > vec( size );
   std::iota( vec.begin(), vec.end(), 0 );
   std::shuffle( vec.begin(), vec.end(), std::mt19937( 42 ) );

   TNL::Containers::Array< int, TNL::Devices::GPU, Index > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

TEST( RadixSortLargeIndexTest, index_size_t )
{
   using Index = std::size_t;
   const Index size = 10000;
   std::vector< int > vec( size );
   std::iota( vec.begin(), vec.end(), 0 );
   std::shuffle( vec.begin(), vec.end(), std::mt19937( 42 ) );

   TNL::Containers::Array< int, TNL::Devices::GPU, Index > arr( vec );
   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) );
}

   // This test is very slow - run it only when assertions are disabled
   #ifdef NDEBUG
TEST( RadixSortLargeIndexTest, index_size2To32 )
{
      #if defined( __HIP__ )
   if( std::getenv( "GITLAB_CI" ) != nullptr && Backend::getDeviceMultiprocessors( Backend::getDevice() ) <= 2 )
      GTEST_SKIP() << "Skipping on HIP CI with <= 2 CUs (takes ~10 min on 2-CU iGPU)";
      #endif

   const std::size_t size = 1UL << 32;
   if( TNL::UnitTests::isRunningInCi() && ! TNL::UnitTests::hasEnoughDeviceMemory( size * sizeof( std::uint8_t ), 1 ) )
      GTEST_SKIP() << "requires about " << 2 * size * sizeof( std::uint8_t ) / ( 1UL << 30 ) << " GiB of free device memory";
   TNL::Containers::Array< std::uint8_t, TNL::Devices::GPU, std::size_t > arr( size );
   arr.setValue( 0 );
   arr.setElement( 0, 1 );
   arr.setElement( 1, 2 );
   arr.setElement( size - 1, 3 );

   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   EXPECT_TRUE( Algorithms::isAscending( view ) ) << "failed for size 2^32 = " << size;
}

TEST( RadixSortLargeIndexTest, index_int32CloseToMax )
{
   // exercises the overflow-prone index arithmetic with a signed index type
   // and an array size close to the maximum of int
   const int size = std::numeric_limits< int >::max() - 100;
   TNL::Containers::Array< std::uint8_t, TNL::Devices::GPU, int > arr( size );
   arr.setValue( 0 );
   arr.setElement( 0, 1 );
   arr.setElement( 1, 2 );
   arr.setElement( size - 1, 3 );

   auto view = arr.getView();
   Sorting::RadixSort::sort( view );
   // isAscending runs the generic GPU reduction, which is also index-overflow
   // sensitive, over the whole (nearly INT_MAX-sized) array
   EXPECT_TRUE( Algorithms::isAscending( view ) ) << "failed for size " << size;
}
   #endif

#endif

#include "../../main.h"
