// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <TNL/Algorithms/sort.h>
#include <TNL/Containers/Array.h>

#include "../../DeviceMemory.h"
#include "../../Environment.h"

#if defined( __CUDACC__ ) || defined( __HIPCC__ )

   // MancaQuicksort is a reference algorithm of the sorting benchmark,
   // so it is not part of the TNL include paths and must be included by a relative path.
   #include "../../../Benchmarks/Sorting/ReferenceAlgorithms/MancaQuicksort.h"

TEST( MancaQuicksortTest, sortsRandomDoubles )
{
   std::vector< double > vec( 1 << 20 );
   std::mt19937 rng( 2021 );
   std::uniform_real_distribution< double > dist( -524288.0, 524288.0 );
   for( auto& value : vec )
      value = dist( rng );

   TNL::Containers::Array< double, TNL::Devices::GPU, std::size_t > arr( vec );
   MancaQuicksort::sort( arr );
   EXPECT_TRUE( TNL::Algorithms::isAscending( arr ) );
}

TEST( MancaQuicksortTest, bucketGrowthRejectsMidpointIsolatedDistribution )
{
   // 1,025 copies of 1.0 plus 40 outliers at successive midpoints below it:
   // every partitioning iteration peels exactly one outlier off the active
   // bucket while its right child keeps 1,025 equal elements, which is more
   // than the shared-memory limit, and stays non-equal. The bucket tree
   // therefore keeps doubling nbucket for about 40 iterations although the
   // input has only 1,065 elements. The sort must reject such inputs by an
   // explicit std::runtime_error from the bucket growth guard: without it,
   // the bucket capacity would double toward 2^31 entries (tens of GiB of
   // bookkeeping arrays) until 2 * nbucket wraps around zero, the growth is
   // skipped and bucketAssign writes past the bucket arrays.
   constexpr int copies = 1025;
   constexpr int outliers = 40;
   std::vector< double > vec( copies + outliers, 1.0 );
   // the initial pivot is data[ size / 2 ], so it must be the smallest outlier
   vec[ vec.size() / 2 ] = 0.5;
   for( int j = 2; j <= outliers; j++ )
      vec[ j - 2 ] = 1.0 - std::ldexp( 1.0, -j );

   // the guard fires only after the bucket arrays have grown close to the
   // bookkeeping limit, so the test needs about 1.5x the limit of device
   // memory (the last capacity plus its predecessor during the resize);
   // it is skipped in CI on devices which cannot provide it
   if( TNL::UnitTests::isRunningInCi()
       && ! TNL::UnitTests::hasEnoughDeviceMemory( mancaQsortBucketBookkeepingLimit + mancaQsortBucketBookkeepingLimit / 2 ) )
      GTEST_SKIP() << "requires about 1.5 GiB of free device memory";

   TNL::Containers::Array< double, TNL::Devices::GPU, std::size_t > arr( vec );
   try {
      MancaQuicksort::sort( arr );
      FAIL() << "MancaQuicksort accepted a midpoint-isolated distribution";
   }
   catch( const std::runtime_error& e ) {
      // the growth guard must reject the input with one of its explicit
      // errors, not with an unrelated failure such as an out-of-memory error
      // or an invalid-configuration error from a kernel launched over the
      // grid limits (the byte-cap error fires on CUDA, the grid-size error
      // fires earlier on HIP where the AMD GPUs also limit the total number
      // of threads per grid)
      const std::string message = e.what();
      EXPECT_TRUE( message.find( "bucket bookkeeping limit" ) != std::string::npos || message.find( "maximum grid size" ) != std::string::npos ) << "unexpected error message: " << message;
   }
}

#endif
