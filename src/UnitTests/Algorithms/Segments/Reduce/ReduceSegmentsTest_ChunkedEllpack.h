#include <TNL/Algorithms/Segments/ChunkedEllpack.h>

#include <gtest/gtest.h>

// types for which MatrixTest is instantiated
using ChunkedEllpackSegmentsTypes = ::testing::Types<
#if ! defined( __CUDACC__ ) && ! defined( __HIP__ )
   TNL::Algorithms::Segments::RowMajorChunkedEllpack< TNL::Devices::Host, int >,
   TNL::Algorithms::Segments::RowMajorChunkedEllpack< TNL::Devices::Host, long >,
   TNL::Algorithms::Segments::ColumnMajorChunkedEllpack< TNL::Devices::Host, int >,
   TNL::Algorithms::Segments::ColumnMajorChunkedEllpack< TNL::Devices::Host, long >
#elif defined( __CUDACC__ )
   TNL::Algorithms::Segments::RowMajorChunkedEllpack< TNL::Devices::Cuda, int >,
   TNL::Algorithms::Segments::RowMajorChunkedEllpack< TNL::Devices::Cuda, long >,
   TNL::Algorithms::Segments::ColumnMajorChunkedEllpack< TNL::Devices::Cuda, int >,
   TNL::Algorithms::Segments::ColumnMajorChunkedEllpack< TNL::Devices::Cuda, long >
#elif defined( __HIP__ )
   TNL::Algorithms::Segments::RowMajorChunkedEllpack< TNL::Devices::Hip, int >,
   TNL::Algorithms::Segments::RowMajorChunkedEllpack< TNL::Devices::Hip, long >,
   TNL::Algorithms::Segments::ColumnMajorChunkedEllpack< TNL::Devices::Hip, int >,
   TNL::Algorithms::Segments::ColumnMajorChunkedEllpack< TNL::Devices::Hip, long >
#endif
   >;

// ChunkedEllpack segments with 32 chunks in a slice, which are reduced by one warp per slice on GPU
template< typename Device, typename Index, TNL::Algorithms::Segments::ElementsOrganization Organization >
struct ChunkedEllpack32
: public TNL::Algorithms::Segments::
     ChunkedEllpack< Device, Index, typename TNL::Allocators::Default< Device >::template Allocator< Index >, Organization >
{
   ChunkedEllpack32()
   {
      this->setChunksInSlice( 32 );
   }

   template< typename SizesContainer >
   ChunkedEllpack32( const SizesContainer& segmentsSizes )
   {
      this->setChunksInSlice( 32 );
      this->setSegmentsSizes( segmentsSizes );
   }
};

using ChunkedEllpack32SegmentsTypes = ::testing::Types<
#if ! defined( __CUDACC__ ) && ! defined( __HIP__ )
   ChunkedEllpack32< TNL::Devices::Host, int, TNL::Algorithms::Segments::RowMajorOrder >,
   ChunkedEllpack32< TNL::Devices::Host, long, TNL::Algorithms::Segments::ColumnMajorOrder >
#elif defined( __CUDACC__ )
   ChunkedEllpack32< TNL::Devices::Cuda, int, TNL::Algorithms::Segments::RowMajorOrder >,
   ChunkedEllpack32< TNL::Devices::Cuda, long, TNL::Algorithms::Segments::ColumnMajorOrder >
#elif defined( __HIP__ )
   ChunkedEllpack32< TNL::Devices::Hip, int, TNL::Algorithms::Segments::RowMajorOrder >,
   ChunkedEllpack32< TNL::Devices::Hip, long, TNL::Algorithms::Segments::ColumnMajorOrder >
#endif
   >;

#include "ReduceSegmentsTestSuite.hpp"

INSTANTIATE_TYPED_TEST_SUITE_P( ChunkedEllpackSegments, ReduceSegmentsTest, ChunkedEllpackSegmentsTypes );
INSTANTIATE_TYPED_TEST_SUITE_P( ChunkedEllpack32Segments, ReduceSegmentsTest, ChunkedEllpack32SegmentsTypes );

TEST( ChunkedEllpackParametersTest, InvalidParameters )
{
   TNL::Algorithms::Segments::ChunkedEllpack< TNL::Devices::Host, int > segments;
   EXPECT_THROW( segments.setChunksInSlice( 16 ), std::invalid_argument );
   EXPECT_THROW( segments.setChunksInSlice( 48 ), std::invalid_argument );
   EXPECT_THROW( segments.setDesiredChunkSize( 0 ), std::invalid_argument );
   EXPECT_NO_THROW( segments.setChunksInSlice( 64 ) );
   EXPECT_NO_THROW( segments.setDesiredChunkSize( 32 ) );
   segments.setSegmentsSizes( TNL::Containers::Vector< int, TNL::Devices::Host, int >{ 1, 2, 3 } );
   EXPECT_EQ( segments.getChunksInSlice(), 64 );
   EXPECT_EQ( segments.getDesiredChunkSize(), 32 );
}

#include "../../../main.h"
