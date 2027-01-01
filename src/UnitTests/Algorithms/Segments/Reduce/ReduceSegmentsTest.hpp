#pragma once

#include <string>
#include <utility>

#include <TNL/Containers/Vector.h>
#include <TNL/Containers/VectorView.h>
#include <TNL/Algorithms/AtomicOperations.h>
#include <TNL/Algorithms/Segments/traverse.h>
#include <TNL/Algorithms/Segments/reduce.h>
#include <TNL/Algorithms/Segments/ReductionLaunchConfigurations.h>
#include <TNL/Algorithms/Segments/TraversingLaunchConfigurations.h>
#include <TNL/Math.h>

#include <gtest/gtest.h>

template< typename Segments >
void
test_reduceSegments_MaximumInSegments()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;

   const IndexType segmentsCount = 270;
   const IndexType segmentSize = 70;

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentsSizes( segmentsCount );
   segmentsSizes = segmentSize;

   Segments segments( segmentsSizes );

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > v( segments.getStorageSize() );

      auto view = v.getView();
      auto init = [ = ] __cuda_callable__(
                     const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable -> bool
      {
         TNL_ASSERT_LT( globalIdx, view.getSize(), "" );
         view[ globalIdx ] = segmentIdx * 5 + localIdx + 1;
         return true;
      };
      TNL::Algorithms::Segments::forAllElements( segments, init );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > result( segmentsCount );
      HostVectorType hostResult;

      const auto v_view = v.getConstView();
      auto result_view = result.getView();
      auto fetch = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> IndexType
      {
         // some segments may use padding zeros and their size may be greater than the original segment size
         if( localIdx < segmentSize )
            return v_view[ globalIdx ];
         return 0;
      };
      auto reduce = [] __cuda_callable__( IndexType& a, const IndexType b ) -> IndexType
      {
         return TNL::max( a, b );
      };
      auto keep = [ = ] __cuda_callable__( const IndexType i, const IndexType a ) mutable
      {
         result_view[ i ] = a;
      };
      TNL::Algorithms::Segments::reduceAllSegments(
         segments, fetch, reduce, keep, std::numeric_limits< IndexType >::min(), launch_config );

      hostResult = result;
      for( IndexType i = 0; i < segmentsCount; i++ )
         EXPECT_EQ( hostResult[ i ], 5 * i + segmentSize ) << "segmentIdx = " << i;

      result_view = 0;
      TNL::Algorithms::Segments::reduceAllSegments(
         segments.getView(), fetch, reduce, keep, std::numeric_limits< IndexType >::min(), launch_config );
      hostResult = result;
      for( IndexType i = 0; i < segmentsCount; i++ )
         EXPECT_EQ( hostResult[ i ], 5 * i + segmentSize ) << "segmentIdx = " << i;

      TNL::Algorithms::Segments::reduceSegments(
         segments, 29, 193, fetch, reduce, keep, std::numeric_limits< IndexType >::min(), launch_config );

      hostResult = result;
      for( IndexType i = 29; i < 193; i++ )
         EXPECT_EQ( hostResult[ i ], 5 * i + segmentSize ) << "segmentIdx = " << i;
   }
}

// Segments longer than the block size (256 threads), longer than the warp size and
// shorter than the warp size are reduced differently by some launch configurations,
// e.g. the Tiered mapping of CSR, where the warps of a block also process different
// numbers of segments. The element with the local index j has the value j + 1, so the
// maximum of a segment is its size and the argument of the maximum is the size - 1.
template< typename Segments >
void
test_reduceSegments_LongSegments()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using VectorType = TNL::Containers::Vector< IndexType, DeviceType, IndexType >;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;

   const IndexType segmentsCount = 300;
   const HostVectorType sizesPattern{ 600, 7, 100, 0, 300, 33, 257, 32 };
   HostVectorType hostSegmentsSizes( segmentsCount );
   for( IndexType segmentIdx = 0; segmentIdx < segmentsCount; segmentIdx++ )
      hostSegmentsSizes[ segmentIdx ] = sizesPattern[ segmentIdx % sizesPattern.getSize() ];
   const VectorType segmentsSizes( hostSegmentsSizes );

   Segments segments( segmentsSizes );

   VectorType segmentIndexes( segmentsCount );
   segmentIndexes.forAllElements(
      [] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = idx;
      } );

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      // padding elements, if any, keep the value -1
      VectorType v( segments.getStorageSize(), -1 );
      auto view = v.getView();
      const auto sizesView = segmentsSizes.getConstView();
      TNL::Algorithms::Segments::forAllElements(
         segments,
         [ = ] __cuda_callable__( const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable
         {
            if( localIdx < sizesView[ segmentIdx ] )
               view[ globalIdx ] = localIdx + 1;
         } );

      const auto v_view = v.getConstView();
      // The value is fetched only if the local index passed to the fetch matches the global
      // index, so a wrong local index makes the maximum smaller than the segment size.
      auto fetch = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> IndexType
      {
         return v_view[ globalIdx ] == localIdx + 1 ? v_view[ globalIdx ] : 0;
      };

      VectorType result( segmentsCount, -1 );
      VectorType args( segmentsCount, -1 );
      VectorType positions( segmentsCount, -1 );
      auto result_view = result.getView();
      auto args_view = args.getView();
      auto positions_view = positions.getView();

      auto check = [ & ]( bool withArgument, bool withPositions )
      {
         const HostVectorType hostResult( result );
         const HostVectorType hostArgs( args );
         const HostVectorType hostPositions( positions );
         for( IndexType segmentIdx = 0; segmentIdx < segmentsCount; segmentIdx++ ) {
            const IndexType size = hostSegmentsSizes[ segmentIdx ];
            if( size == 0 )
               continue;
            EXPECT_EQ( hostResult[ segmentIdx ], size ) << "segmentIdx = " << segmentIdx;
            if( withArgument ) {
               EXPECT_EQ( hostArgs[ segmentIdx ], size - 1 ) << "segmentIdx = " << segmentIdx;
            }
            if( withPositions ) {
               EXPECT_EQ( hostPositions[ segmentIdx ], segmentIdx ) << "segmentIdx = " << segmentIdx;
            }
         }
         result = -1;
         args = -1;
         positions = -1;
      };

      TNL::Algorithms::Segments::reduceAllSegments(
         segments,
         fetch,
         TNL::Max{},
         [ = ] __cuda_callable__( IndexType segmentIdx, IndexType res ) mutable
         {
            result_view[ segmentIdx ] = res;
         },
         launch_config );
      check( false, false );

      TNL::Algorithms::Segments::reduceAllSegmentsWithArgument(
         segments,
         fetch,
         TNL::MaxWithArg{},
         [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType res, bool emptySegment ) mutable
         {
            result_view[ segmentIdx ] = res;
            if( ! emptySegment )
               args_view[ segmentIdx ] = localIdx;
         },
         launch_config );
      check( true, false );

      TNL::Algorithms::Segments::reduceSegments(
         segments,
         segmentIndexes,
         fetch,
         TNL::Max{},
         [ = ] __cuda_callable__( IndexType indexOfSegmentIdx, IndexType segmentIdx, IndexType res ) mutable
         {
            result_view[ segmentIdx ] = res;
            positions_view[ segmentIdx ] = indexOfSegmentIdx;
         },
         launch_config );
      check( false, true );

      TNL::Algorithms::Segments::reduceSegmentsWithArgument(
         segments,
         segmentIndexes,
         fetch,
         TNL::MaxWithArg{},
         [ = ] __cuda_callable__(
            IndexType indexOfSegmentIdx, IndexType segmentIdx, IndexType localIdx, IndexType res, bool emptySegment ) mutable
         {
            result_view[ segmentIdx ] = res;
            if( ! emptySegment )
               args_view[ segmentIdx ] = localIdx;
            positions_view[ segmentIdx ] = indexOfSegmentIdx;
         },
         launch_config );
      check( true, true );
   }
}

// The storer must be called exactly once for each non-empty segment, because it may
// accumulate the result, e.g. by an atomic addition in the product of a symmetric matrix
// with a vector. The segments with more than 1024 elements are split among several warps
// by some kernels, e.g. the LONG blocks of AdaptiveCSR.
template< typename Segments >
void
test_reduceSegments_StoreOncePerSegment()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using VectorType = TNL::Containers::Vector< IndexType, DeviceType, IndexType >;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;
   using CountsType = TNL::Containers::Vector< int, DeviceType, IndexType >;
   using HostCountsType = TNL::Containers::Vector< int, TNL::Devices::Host, IndexType >;

   const IndexType segmentsCount = 64;
   const HostVectorType sizesPattern{ 3000, 5, 1100, 0, 40, 2049, 1, 1500 };
   HostVectorType hostSegmentsSizes( segmentsCount );
   for( IndexType segmentIdx = 0; segmentIdx < segmentsCount; segmentIdx++ )
      hostSegmentsSizes[ segmentIdx ] = sizesPattern[ segmentIdx % sizesPattern.getSize() ];
   const VectorType segmentsSizes( hostSegmentsSizes );

   Segments segments( segmentsSizes );

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      // padding elements, if any, keep the value 0
      VectorType v( segments.getStorageSize(), 0 );
      auto view = v.getView();
      const auto sizesView = segmentsSizes.getConstView();
      TNL::Algorithms::Segments::forAllElements(
         segments,
         [ = ] __cuda_callable__( const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable
         {
            if( localIdx < sizesView[ segmentIdx ] )
               view[ globalIdx ] = 1;
         } );
      const auto v_view = v.getConstView();

      VectorType result( segmentsCount, -1 );
      CountsType calls( segmentsCount, 0 );
      auto result_view = result.getView();
      auto calls_view = calls.getView();

      auto check = [ & ]( bool sum )
      {
         const HostVectorType hostResult( result );
         const HostCountsType hostCalls( calls );
         for( IndexType segmentIdx = 0; segmentIdx < segmentsCount; segmentIdx++ ) {
            const IndexType size = hostSegmentsSizes[ segmentIdx ];
            if( size == 0 ) {
               EXPECT_LE( hostCalls[ segmentIdx ], 1 ) << "segmentIdx = " << segmentIdx;
               continue;
            }
            EXPECT_EQ( hostCalls[ segmentIdx ], 1 ) << "segmentIdx = " << segmentIdx;
            EXPECT_EQ( hostResult[ segmentIdx ], sum ? size : 1 ) << "segmentIdx = " << segmentIdx;
         }
         result = -1;
         calls = 0;
      };

      auto store = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType res ) mutable
      {
         result_view[ segmentIdx ] = res;
         TNL::Algorithms::AtomicOperations< DeviceType >::add( calls_view[ segmentIdx ], 1 );
      };

      TNL::Algorithms::Segments::reduceAllSegments(
         segments,
         [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> IndexType
         {
            return v_view[ globalIdx ];
         },
         TNL::Plus(),
         store,
         launch_config );
      check( true );

      TNL::Algorithms::Segments::reduceAllSegments(
         segments,
         [ = ] __cuda_callable__( IndexType globalIdx ) -> IndexType
         {
            return v_view[ globalIdx ];
         },
         TNL::Plus(),
         store,
         launch_config );
      check( true );

      TNL::Algorithms::Segments::reduceAllSegmentsWithArgument(
         segments,
         [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> IndexType
         {
            return v_view[ globalIdx ];
         },
         TNL::MaxWithArg{},
         [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType res, bool emptySegment ) mutable
         {
            result_view[ segmentIdx ] = res;
            TNL::Algorithms::AtomicOperations< DeviceType >::add( calls_view[ segmentIdx ], 1 );
         },
         launch_config );
      check( false );
   }
}

// Segments with tens of thousands of elements next to short and empty segments. Some
// formats split such segments among several blocks, e.g. the heavy slices of
// ChunkedEllpack and the heavy strips of BiEllpack, and combine the partial results
// in another kernel. The element with the local index j has the value j + 1, so the
// maximum of a segment is its size, and the sum of ones over a segment is its size.
template< typename Segments >
void
test_reduceSegments_VeryLongSegments()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using VectorType = TNL::Containers::Vector< IndexType, DeviceType, IndexType >;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;
   using CountsType = TNL::Containers::Vector< int, DeviceType, IndexType >;
   using HostCountsType = TNL::Containers::Vector< int, TNL::Devices::Host, IndexType >;

   // Only a few segments are very long, so that the formats splitting the reduction of the
   // groups of segments much longer than the typical ones (e.g. SlicedEllpack, BiEllpack) really do it.
   const IndexType segmentsCount = 640;
   const HostVectorType sizesPattern{ 40000, 3, 0, 70000, 1, 500, 33000, 2, 9000, 17 };
   HostVectorType hostSegmentsSizes( segmentsCount );
   for( IndexType segmentIdx = 0; segmentIdx < segmentsCount; segmentIdx++ ) {
      const IndexType patternIdx = segmentIdx % 256;
      hostSegmentsSizes[ segmentIdx ] = patternIdx < sizesPattern.getSize() ? sizesPattern[ patternIdx ] : segmentIdx % 7;
   }
   const VectorType segmentsSizes( hostSegmentsSizes );

   Segments segments( segmentsSizes );

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      // padding elements, if any, keep the value 0
      VectorType v( segments.getStorageSize(), 0 );
      auto view = v.getView();
      const auto sizesView = segmentsSizes.getConstView();
      TNL::Algorithms::Segments::forAllElements(
         segments,
         [ = ] __cuda_callable__( const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable
         {
            if( localIdx < sizesView[ segmentIdx ] )
               view[ globalIdx ] = localIdx + 1;
         } );
      const auto v_view = v.getConstView();

      VectorType result( segmentsCount, -1 );
      CountsType calls( segmentsCount, 0 );
      auto result_view = result.getView();
      auto calls_view = calls.getView();

      auto check = [ & ]( IndexType begin, IndexType end )
      {
         const HostVectorType hostResult( result );
         const HostCountsType hostCalls( calls );
         for( IndexType segmentIdx = 0; segmentIdx < segmentsCount; segmentIdx++ ) {
            const IndexType size = hostSegmentsSizes[ segmentIdx ];
            if( segmentIdx < begin || segmentIdx >= end ) {
               EXPECT_EQ( hostCalls[ segmentIdx ], 0 ) << "segmentIdx = " << segmentIdx;
               EXPECT_EQ( hostResult[ segmentIdx ], -1 ) << "segmentIdx = " << segmentIdx;
               continue;
            }
            if( size == 0 ) {
               EXPECT_LE( hostCalls[ segmentIdx ], 1 ) << "segmentIdx = " << segmentIdx;
               continue;
            }
            EXPECT_EQ( hostCalls[ segmentIdx ], 1 ) << "segmentIdx = " << segmentIdx;
            EXPECT_EQ( hostResult[ segmentIdx ], size ) << "segmentIdx = " << segmentIdx;
         }
         result = -1;
         calls = 0;
      };

      auto store = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType res ) mutable
      {
         result_view[ segmentIdx ] = res;
         TNL::Algorithms::AtomicOperations< DeviceType >::add( calls_view[ segmentIdx ], 1 );
      };
      // The value is fetched only if the local index passed to the fetch matches the global
      // index, so a wrong local index makes the maximum smaller than the segment size.
      auto fetchMax = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> IndexType
      {
         return v_view[ globalIdx ] == localIdx + 1 ? v_view[ globalIdx ] : 0;
      };
      auto fetchOne = [ = ] __cuda_callable__( IndexType globalIdx ) -> IndexType
      {
         return v_view[ globalIdx ] > 0 ? 1 : 0;
      };

      TNL::Algorithms::Segments::reduceAllSegments( segments, fetchMax, TNL::Max{}, store, launch_config );
      check( 0, segmentsCount );

      TNL::Algorithms::Segments::reduceAllSegments( segments.getConstView(), fetchOne, TNL::Plus{}, store, launch_config );
      check( 0, segmentsCount );

      for( const auto& [ begin, end ] : { std::pair< IndexType, IndexType >{ 3, 4 },
                                          std::pair< IndexType, IndexType >{ 4, 27 },
                                          std::pair< IndexType, IndexType >{ 2, 69 },
                                          std::pair< IndexType, IndexType >{ 33, 36 },
                                          std::pair< IndexType, IndexType >{ 250, 270 },
                                          std::pair< IndexType, IndexType >{ 515, 640 } } )
      {
         SCOPED_TRACE( "begin = " + std::to_string( begin ) + ", end = " + std::to_string( end ) );
         TNL::Algorithms::Segments::reduceSegments( segments, begin, end, fetchMax, TNL::Max{}, store, launch_config );
         check( begin, end );
         TNL::Algorithms::Segments::reduceSegments( segments, begin, end, fetchOne, TNL::Plus{}, store, launch_config );
         check( begin, end );
      }

      // a copy of the segments must reduce the same way
      const Segments segmentsCopy( segments );
      TNL::Algorithms::Segments::reduceAllSegments( segmentsCopy, fetchMax, TNL::Max{}, store, launch_config );
      check( 0, segmentsCount );
   }
}

template< typename Segments >
void
test_reduceSegments_MaximumInTriangularSegments()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;

   const IndexType segmentsCount = 270;

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentsSizes( segmentsCount );
   segmentsSizes.forAllElements(
      [] __cuda_callable__( IndexType i, IndexType& value )
      {
         value = i + 1;
      } );

   Segments segments( segmentsSizes );

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > v( segments.getStorageSize() );

      auto view = v.getView();
      auto init = [ = ] __cuda_callable__(
                     const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable -> bool
      {
         TNL_ASSERT_LT( globalIdx, view.getSize(), "" );
         view[ globalIdx ] = localIdx + 1;
         return true;
      };
      TNL::Algorithms::Segments::forAllElements( segments, init );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > result( segmentsCount );
      HostVectorType hostResult;

      const auto v_view = v.getConstView();
      auto result_view = result.getView();
      auto fetch = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> IndexType
      {
         // some segments may use padding zeros and their size may be greater than the original segment size
         if( localIdx <= segmentIdx )
            return v_view[ globalIdx ];
         return 0;
      };
      auto reduce = [] __cuda_callable__( IndexType& a, const IndexType b ) -> IndexType
      {
         return TNL::max( a, b );
      };
      auto keep = [ = ] __cuda_callable__( const IndexType i, const IndexType a ) mutable
      {
         result_view[ i ] = a;
      };
      TNL::Algorithms::Segments::reduceAllSegments(
         segments, fetch, reduce, keep, std::numeric_limits< IndexType >::min(), launch_config );

      hostResult = result;
      for( IndexType i = 0; i < segmentsCount; i++ )
         EXPECT_EQ( hostResult[ i ], i + 1 ) << "segmentIdx = " << i;

      result_view = 0;
      TNL::Algorithms::Segments::reduceAllSegments(
         segments.getView(), fetch, reduce, keep, std::numeric_limits< IndexType >::min(), launch_config );
      hostResult = result;
      for( IndexType i = 0; i < segmentsCount; i++ )
         EXPECT_EQ( hostResult[ i ], i + 1 ) << "segmentIdx = " << i;

      TNL::Algorithms::Segments::reduceSegments(
         segments, 29, 193, fetch, reduce, keep, std::numeric_limits< IndexType >::min(), launch_config );

      hostResult = result;
      for( IndexType i = 29; i < 193; i++ )
         EXPECT_EQ( hostResult[ i ], i + 1 ) << "segmentIdx = " << i;
   }
}

template< typename Segments >
void
test_reduceSegments_MaximumInSegments_short_fetch()
{
   // This test calls the fetch function only with the globalIdx parameter.
   // It can be used only for segments without padding zeros.
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;

   const IndexType segmentsCount = 270;
   const IndexType segmentSize = 70;

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentsSizes( segmentsCount );
   segmentsSizes = segmentSize;

   Segments segments( segmentsSizes );

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > v( segments.getStorageSize() );
      v = -1;

      auto view = v.getView();
      auto init = [ = ] __cuda_callable__(
                     const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable -> bool
      {
         if( localIdx < segmentSize )
            view[ globalIdx ] = segmentIdx * 5 + localIdx + 1;
         return true;
      };
      TNL::Algorithms::Segments::forAllElements( segments, init );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > result( segmentsCount );
      HostVectorType hostResult;

      const auto v_view = v.getConstView();
      auto result_view = result.getView();
      auto fetch = [ = ] __cuda_callable__( IndexType globalIdx ) -> IndexType
      {
         if( v_view[ globalIdx ] >= 0 )
            return v_view[ globalIdx ];
         return 0;
      };
      auto reduce = [] __cuda_callable__( IndexType& a, const IndexType b ) -> IndexType
      {
         return TNL::max( a, b );
      };
      auto keep = [ = ] __cuda_callable__( const IndexType i, const IndexType a ) mutable
      {
         result_view[ i ] = a;
      };
      TNL::Algorithms::Segments::reduceAllSegments(
         segments, fetch, reduce, keep, std::numeric_limits< IndexType >::min(), launch_config );

      hostResult = result;
      for( IndexType i = 0; i < segmentsCount; i++ )
         EXPECT_EQ( hostResult[ i ], 5 * i + segmentSize ) << "segmentIdx = " << i;

      result_view = 0;
      TNL::Algorithms::Segments::reduceAllSegments(
         segments.getView(), fetch, reduce, keep, std::numeric_limits< IndexType >::min(), launch_config );
      hostResult = result;
      for( IndexType i = 0; i < segmentsCount; i++ )
         EXPECT_EQ( hostResult[ i ], 5 * i + segmentSize ) << "segmentIdx = " << i;
   }
}

template< typename Segments >
void
test_reduceSegmentsWithArgument_MaximumInSegments()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;

   const IndexType segmentsCount = 270;
   const IndexType maxSegmentSize = 70;

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentsSizes( segmentsCount );
   segmentsSizes.forAllElements(
      [ = ] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = idx % maxSegmentSize + 1;
      } );

   Segments segments( segmentsSizes );

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > v( segments.getStorageSize() );
      v = -1;

      auto view = v.getView();
      auto init = [ = ] __cuda_callable__(
                     const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable -> bool
      {
         TNL_ASSERT_LT( globalIdx, view.getSize(), "" );
         // some segments may use padding zeros and their size may be greater than the original segment size
         if( localIdx <= segmentIdx % maxSegmentSize )
            view[ globalIdx ] = localIdx + 1;
         return true;
      };
      TNL::Algorithms::Segments::forAllElements( segments, init );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > result( segmentsCount );
      TNL::Containers::Vector< IndexType, DeviceType, IndexType > args( segmentsCount );
      HostVectorType hostResult;
      HostVectorType hostArgs;

      const auto v_view = v.getConstView();
      auto result_view = result.getView();
      auto args_view = args.getView();
      auto fetch = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> IndexType
      {
         if( v_view[ globalIdx ] >= 0 )
            return v_view[ globalIdx ];
         return 0;
      };
      auto keep = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType res, bool emptySegment ) mutable
      {
         result_view[ segmentIdx ] = res;
         if( ! emptySegment )
            args_view[ segmentIdx ] = localIdx;
      };
      TNL::Algorithms::Segments::reduceAllSegmentsWithArgument( segments, fetch, TNL::MaxWithArg{}, keep, launch_config );

      hostResult = result;
      hostArgs = args;
      for( IndexType i = 0; i < segmentsCount; i++ ) {
         EXPECT_EQ( hostResult[ i ], i % maxSegmentSize + 1 ) << "segmentIdx = " << i;
         EXPECT_EQ( hostArgs[ i ], i % maxSegmentSize ) << "segmentIdx = " << i;
      }

      // Test with segments view and short fetch
      result_view = 0;
      args_view = 0;
      auto short_fetch = [ = ] __cuda_callable__( IndexType globalIdx ) -> IndexType
      {
         if( v_view[ globalIdx ] >= 0 )
            return v_view[ globalIdx ];
         return 0;
      };

      TNL::Algorithms::Segments::reduceAllSegmentsWithArgument(
         segments.getView(), short_fetch, TNL::MaxWithArg{}, keep, launch_config );

      hostResult = result;
      hostArgs = args;
      for( IndexType i = 0; i < segmentsCount; i++ ) {
         EXPECT_EQ( hostResult[ i ], i % maxSegmentSize + 1 ) << "segmentIdx = " << i;
         EXPECT_EQ( hostArgs[ i ], i % maxSegmentSize ) << "segmentIdx = " << i;
      }
   }
}

template< typename Segments >
void
test_reduceSegmentsWithSegmentIndexes_MaximumInSegments()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;

   const IndexType segmentsCount = 270;
   const IndexType maxSegmentSize = 70;

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentsSizes( segmentsCount );
   segmentsSizes.forAllElements(
      [ = ] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = idx % maxSegmentSize + 1;
      } );

   Segments segments( segmentsSizes );

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentIndexes( ( segmentsCount + 1 ) / 2 );
   segmentIndexes.forAllElements(
      [ = ] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = 2 * idx;
      } );

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > v( segments.getStorageSize() );
      v = -1;

      auto view = v.getView();
      auto init = [ = ] __cuda_callable__(
                     const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable -> bool
      {
         TNL_ASSERT_LT( globalIdx, view.getSize(), "" );
         // some segments may use padding zeros and their size may be greater than the original segment size
         if( localIdx <= segmentIdx % maxSegmentSize )
            view[ globalIdx ] = localIdx + 1;
         return true;
      };
      TNL::Algorithms::Segments::forAllElements( segments, init );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > result( segmentsCount, -1 );
      // Position of the segment in the array segmentIndexes passed to keep
      TNL::Containers::Vector< IndexType, DeviceType, IndexType > positions( segmentsCount, -1 );
      HostVectorType hostResult;
      HostVectorType hostPositions;

      const auto v_view = v.getConstView();
      auto result_view = result.getView();
      auto positions_view = positions.getView();
      auto fetch = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> IndexType
      {
         if( v_view[ globalIdx ] >= 0 )
            return v_view[ globalIdx ];
         return 0;
      };
      auto keep =
         [ = ] __cuda_callable__( const IndexType indexOfSegmentIdx, const IndexType segmentIdx, const IndexType res ) mutable
      {
         result_view[ segmentIdx ] = res;
         positions_view[ segmentIdx ] = indexOfSegmentIdx;
      };
      TNL::Algorithms::Segments::reduceSegments( segments, segmentIndexes, fetch, TNL::Max{}, keep, launch_config );

      hostResult = result;
      hostPositions = positions;
      for( IndexType i = 0; i < segmentsCount; i++ ) {
         if( i % 2 == 0 ) {
            EXPECT_EQ( hostResult[ i ], i % maxSegmentSize + 1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostPositions[ i ], i / 2 ) << "segmentIdx = " << i;
         }
         else {
            EXPECT_EQ( hostResult[ i ], -1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostPositions[ i ], -1 ) << "segmentIdx = " << i;
         }
      }

      // Test with segments view and short fetch
      result_view = -1;
      positions_view = -1;
      auto short_fetch = [ = ] __cuda_callable__( IndexType globalIdx ) -> IndexType
      {
         if( v_view[ globalIdx ] >= 0 )
            return v_view[ globalIdx ];
         return 0;
      };

      TNL::Algorithms::Segments::reduceSegments(
         segments.getView(), segmentIndexes, short_fetch, TNL::Max{}, keep, launch_config );

      hostResult = result;
      hostPositions = positions;
      for( IndexType i = 0; i < segmentsCount; i++ ) {
         if( i % 2 == 0 ) {
            EXPECT_EQ( hostResult[ i ], i % maxSegmentSize + 1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostPositions[ i ], i / 2 ) << "segmentIdx = " << i;
         }
         else {
            EXPECT_EQ( hostResult[ i ], -1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostPositions[ i ], -1 ) << "segmentIdx = " << i;
         }
      }
   }
}

template< typename Segments >
void
test_reduceSegmentsWithSegmentIndexesAndArgument_MaximumInSegments()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;

   const IndexType segmentsCount = 270;
   const IndexType maxSegmentSize = 70;

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentsSizes( segmentsCount );
   segmentsSizes.forAllElements(
      [ = ] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = idx % maxSegmentSize + 1;
      } );

   Segments segments( segmentsSizes );

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentIndexes( ( segmentsCount + 1 ) / 2 );
   segmentIndexes.forAllElements(
      [ = ] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = 2 * idx;
      } );

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > v( segments.getStorageSize() );
      v = -1;

      auto view = v.getView();
      auto init = [ = ] __cuda_callable__(
                     const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable -> bool
      {
         TNL_ASSERT_LT( globalIdx, view.getSize(), "" );
         // some segments may use padding zeros and their size may be greater than the original segment size
         if( localIdx <= segmentIdx % maxSegmentSize )
            view[ globalIdx ] = localIdx + 1;
         return true;
      };
      TNL::Algorithms::Segments::forAllElements( segments, init );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > result( segmentsCount, -1 );
      TNL::Containers::Vector< IndexType, DeviceType, IndexType > args( segmentsCount, -1 );
      // Position of the segment in the array segmentIndexes passed to keep
      TNL::Containers::Vector< IndexType, DeviceType, IndexType > positions( segmentsCount, -1 );
      HostVectorType hostResult;
      HostVectorType hostArgs;
      HostVectorType hostPositions;

      const auto v_view = v.getConstView();
      auto result_view = result.getView();
      auto args_view = args.getView();
      auto positions_view = positions.getView();
      auto fetch = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> IndexType
      {
         if( v_view[ globalIdx ] >= 0 )
            return v_view[ globalIdx ];
         return 0;
      };
      auto keep =
         [ = ] __cuda_callable__(
            IndexType indexOfSegmentIdx, IndexType segmentIdx, IndexType localIdx, IndexType res, bool emptySegment ) mutable
      {
         if( ! emptySegment )
            args_view[ segmentIdx ] = localIdx;
         result_view[ segmentIdx ] = res;
         positions_view[ segmentIdx ] = indexOfSegmentIdx;
      };
      TNL::Algorithms::Segments::reduceSegmentsWithArgument(
         segments, segmentIndexes, fetch, TNL::MaxWithArg{}, keep, launch_config );

      hostResult = result;
      hostArgs = args;
      hostPositions = positions;
      for( IndexType i = 0; i < segmentsCount; i++ ) {
         if( i % 2 == 0 ) {
            EXPECT_EQ( hostResult[ i ], i % maxSegmentSize + 1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostArgs[ i ], i % maxSegmentSize ) << "segmentIdx = " << i;
            EXPECT_EQ( hostPositions[ i ], i / 2 ) << "segmentIdx = " << i;
         }
         else {
            EXPECT_EQ( hostResult[ i ], -1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostArgs[ i ], -1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostPositions[ i ], -1 ) << "segmentIdx = " << i;
         }
      }

      // Test with segments view and short fetch
      result_view = -1;
      args_view = -1;
      positions_view = -1;
      auto short_fetch = [ = ] __cuda_callable__( IndexType globalIdx ) -> IndexType
      {
         if( v_view[ globalIdx ] >= 0 )
            return v_view[ globalIdx ];
         return 0;
      };

      TNL::Algorithms::Segments::reduceSegmentsWithArgument(
         segments.getView(), segmentIndexes, short_fetch, TNL::MaxWithArg{}, keep, launch_config );

      hostResult = result;
      hostArgs = args;
      hostPositions = positions;
      for( IndexType i = 0; i < segmentsCount; i++ ) {
         if( i % 2 == 0 ) {
            EXPECT_EQ( hostResult[ i ], i % maxSegmentSize + 1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostArgs[ i ], i % maxSegmentSize ) << "segmentIdx = " << i;
            EXPECT_EQ( hostPositions[ i ], i / 2 ) << "segmentIdx = " << i;
         }
         else {
            EXPECT_EQ( hostResult[ i ], -1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostArgs[ i ], -1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostPositions[ i ], -1 ) << "segmentIdx = " << i;
         }
      }
   }
}

// The identity is passed as `int`, while `fetch` returns `double`.
// The partial results must have the type returned by `fetch`, not the type of the identity.
template< typename Segments >
void
test_reduceSegmentsWithSegmentIndexes_IdentityOfOtherType()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;
   using HostResultVectorType = TNL::Containers::Vector< double, TNL::Devices::Host, IndexType >;

   const IndexType segmentsCount = 270;
   const IndexType maxSegmentSize = 70;

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentsSizes( segmentsCount );
   segmentsSizes.forAllElements(
      [ = ] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = idx % maxSegmentSize + 1;
      } );

   Segments segments( segmentsSizes );

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentIndexes( ( segmentsCount + 1 ) / 2 );
   segmentIndexes.forAllElements(
      [ = ] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = 2 * idx;
      } );

   // some segments may use padding elements, which must not contribute to the result
   auto fetch = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> double
   {
      if( localIdx <= segmentIdx % maxSegmentSize )
         return localIdx + 0.5;
      return 0.0;
   };

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      TNL::Containers::Vector< double, DeviceType, IndexType > result( segmentsCount, -1 );
      TNL::Containers::Vector< IndexType, DeviceType, IndexType > args( segmentsCount, -1 );
      HostResultVectorType hostResult;
      HostVectorType hostArgs;
      auto result_view = result.getView();
      auto args_view = args.getView();

      auto keep = [ = ] __cuda_callable__( IndexType indexOfSegmentIdx, IndexType segmentIdx, double res ) mutable
      {
         result_view[ segmentIdx ] = res;
      };
      TNL::Algorithms::Segments::reduceSegments( segments, segmentIndexes, fetch, TNL::Plus(), keep, 0, launch_config );

      hostResult = result;
      for( IndexType i = 0; i < segmentsCount; i += 2 ) {
         const IndexType size = i % maxSegmentSize + 1;
         EXPECT_EQ( hostResult[ i ], size * size / 2.0 ) << "segmentIdx = " << i;
      }

      result_view = -1;
      auto keepWithArgument =
         [ = ] __cuda_callable__(
            IndexType indexOfSegmentIdx, IndexType segmentIdx, IndexType localIdx, double res, bool emptySegment ) mutable
      {
         result_view[ segmentIdx ] = res;
         args_view[ segmentIdx ] = localIdx;
      };
      TNL::Algorithms::Segments::reduceSegmentsWithArgument(
         segments, segmentIndexes, fetch, TNL::MaxWithArg{}, keepWithArgument, 0, launch_config );

      hostResult = result;
      hostArgs = args;
      for( IndexType i = 0; i < segmentsCount; i += 2 ) {
         const IndexType size = i % maxSegmentSize + 1;
         EXPECT_EQ( hostResult[ i ], size - 0.5 ) << "segmentIdx = " << i;
         EXPECT_EQ( hostArgs[ i ], size - 1 ) << "segmentIdx = " << i;
      }
   }
}

template< typename Segments >
void
test_reduceSegmentsIf_MaximumInSegments()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;

   const IndexType segmentsCount = 270;
   const IndexType maxSegmentSize = 70;

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentsSizes( segmentsCount );
   segmentsSizes.forAllElements(
      [ = ] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = idx % maxSegmentSize + 1;
      } );

   Segments segments( segmentsSizes );

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > v( segments.getStorageSize() );
      v = -1;

      auto view = v.getView();
      auto init = [ = ] __cuda_callable__(
                     const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable -> bool
      {
         TNL_ASSERT_LT( globalIdx, view.getSize(), "" );
         // some segments may use padding zeros and their size may be greater than the original segment size
         if( localIdx <= segmentIdx % maxSegmentSize )
            view[ globalIdx ] = localIdx + 1;
         return true;
      };
      TNL::Algorithms::Segments::forAllElements( segments, init );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > result( segmentsCount, -1 );
      HostVectorType hostResult;

      const auto v_view = v.getConstView();
      auto result_view = result.getView();
      auto condition = [ = ] __cuda_callable__( IndexType segmentIdx ) -> bool
      {
         return segmentIdx % 2 == 0;
      };
      auto fetch = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> IndexType
      {
         if( v_view[ globalIdx ] >= 0 )
            return v_view[ globalIdx ];
         return 0;
      };
      auto keep =
         [ = ] __cuda_callable__( const IndexType indexOfSegmentIdx, const IndexType segmentIdx, const IndexType res ) mutable
      {
         result_view[ segmentIdx ] = res;
      };
      TNL::Algorithms::Segments::reduceSegmentsIf(
         segments, 0, segmentsCount, condition, fetch, TNL::Max{}, keep, launch_config );

      hostResult = result;
      for( IndexType i = 0; i < segmentsCount; i++ ) {
         if( i % 2 == 0 )
            EXPECT_EQ( hostResult[ i ], i % maxSegmentSize + 1 ) << "segmentIdx = " << i;
         else
            EXPECT_EQ( hostResult[ i ], -1 ) << "segmentIdx = " << i;
      }

      // Test with segments view and short fetch
      result_view = -1;
      auto short_fetch = [ = ] __cuda_callable__( IndexType globalIdx ) -> IndexType
      {
         if( v_view[ globalIdx ] >= 0 )
            return v_view[ globalIdx ];
         return 0;
      };

      TNL::Algorithms::Segments::reduceAllSegmentsIf(
         segments.getView(), condition, short_fetch, TNL::Max{}, keep, launch_config );

      hostResult = result;
      for( IndexType i = 0; i < segmentsCount; i++ ) {
         if( i % 2 == 0 )
            EXPECT_EQ( hostResult[ i ], i % maxSegmentSize + 1 ) << "segmentIdx = " << i;
         else
            EXPECT_EQ( hostResult[ i ], -1 ) << "segmentIdx = " << i;
      }
   }
}

template< typename Segments >
void
test_reduceSegmentsWithArgumentIf_MaximumInSegments()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using HostVectorType = TNL::Containers::Vector< IndexType, TNL::Devices::Host, IndexType >;

   const IndexType segmentsCount = 270;
   const IndexType maxSegmentSize = 70;

   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentsSizes( segmentsCount );
   segmentsSizes.forAllElements(
      [ = ] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = idx % maxSegmentSize + 1;
      } );

   Segments segments( segmentsSizes );

   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > v( segments.getStorageSize() );
      v = -1;

      auto view = v.getView();
      auto init = [ = ] __cuda_callable__(
                     const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable -> bool
      {
         TNL_ASSERT_LT( globalIdx, view.getSize(), "" );
         // some segments may use padding zeros and their size may be greater than the original segment size
         if( localIdx <= segmentIdx % maxSegmentSize )
            view[ globalIdx ] = localIdx + 1;
         return true;
      };
      TNL::Algorithms::Segments::forAllElements( segments, init );

      TNL::Containers::Vector< IndexType, DeviceType, IndexType > result( segmentsCount, -1 );
      TNL::Containers::Vector< IndexType, DeviceType, IndexType > args( segmentsCount, -1 );
      HostVectorType hostResult;
      HostVectorType hostArgs;

      const auto v_view = v.getConstView();
      auto result_view = result.getView();
      auto args_view = args.getView();
      auto condition = [ = ] __cuda_callable__( IndexType segmentIdx ) -> bool
      {
         return segmentIdx % 2 == 0;
      };
      auto fetch = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> IndexType
      {
         if( v_view[ globalIdx ] >= 0 )
            return v_view[ globalIdx ];
         return 0;
      };
      auto keep =
         [ = ] __cuda_callable__(
            IndexType indexOfSegmentIdx, IndexType segmentIdx, IndexType localIdx, IndexType res, bool emptySegment ) mutable
      {
         result_view[ segmentIdx ] = res;
         if( ! emptySegment )
            args_view[ segmentIdx ] = localIdx;
      };
      TNL::Algorithms::Segments::reduceAllSegmentsWithArgumentIf(
         segments, condition, fetch, TNL::MaxWithArg{}, keep, launch_config );

      hostResult = result;
      hostArgs = args;
      for( IndexType i = 0; i < segmentsCount; i++ ) {
         if( i % 2 == 0 ) {
            EXPECT_EQ( hostResult[ i ], i % maxSegmentSize + 1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostArgs[ i ], i % maxSegmentSize ) << "segmentIdx = " << i;
         }
         else {
            EXPECT_EQ( hostResult[ i ], -1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostArgs[ i ], -1 ) << "segmentIdx = " << i;
         }
      }

      // Test with segments view and short fetch
      result_view = -1;
      args_view = -1;
      auto short_fetch = [ = ] __cuda_callable__( IndexType globalIdx ) -> IndexType
      {
         if( v_view[ globalIdx ] >= 0 )
            return v_view[ globalIdx ];
         return 0;
      };

      TNL::Algorithms::Segments::reduceSegmentsWithArgumentIf(
         segments.getView(), 0, segmentsCount, condition, short_fetch, TNL::MaxWithArg{}, keep, launch_config );

      hostResult = result;
      hostArgs = args;
      for( IndexType i = 0; i < segmentsCount; i++ ) {
         if( i % 2 == 0 ) {
            EXPECT_EQ( hostResult[ i ], i % maxSegmentSize + 1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostArgs[ i ], i % maxSegmentSize ) << "segmentIdx = " << i;
         }
         else {
            EXPECT_EQ( hostResult[ i ], -1 ) << "segmentIdx = " << i;
            EXPECT_EQ( hostArgs[ i ], -1 ) << "segmentIdx = " << i;
         }
      }
   }
}

template< typename Segments >
void
test_reduce_SumOfMaximums()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using ValueType = double;

   const IndexType segmentsCount = 270;
   const IndexType maxSegmentSize = 50;

   // Initialize segments with equal sizes
   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentsSizes( segmentsCount );
   segmentsSizes.forAllElements(
      [ = ] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = idx % maxSegmentSize + 1;
      } );

   Segments segments( segmentsSizes );

   // Initialize data
   TNL::Containers::Vector< ValueType, DeviceType, IndexType > v( segments.getStorageSize(), -1 );
   auto view = v.getView();
   auto segmentsSizesView = segmentsSizes.getView();
   auto init =
      [ = ] __cuda_callable__( const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable -> bool
   {
      TNL_ASSERT_LT( globalIdx, view.getSize(), "" );
      if( localIdx < segmentsSizesView[ segmentIdx ] )
         view[ globalIdx ] = segmentIdx + localIdx + 1;
      return true;
   };
   TNL::Algorithms::Segments::forAllElements( segments, init );

   // Test complete reduction: find sum of maximum values in each segment
   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      // Define segment fetch and reduction (find maximum in each segment)
      auto segmentFetch = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> ValueType
      {
         return view[ globalIdx ] != -1 ? view[ globalIdx ]
                                        : std::numeric_limits< ValueType >::lowest();  // Ignore padding zeros
      };

      // Define result fetch and reduction (sum the maximums)
      auto finalFetch = [ = ] __cuda_callable__( const ValueType& value ) -> ValueType
      {
         return value;
      };

      // Perform complete reduction
      const ValueType result = reduceAll( segments, segmentFetch, TNL::Max{}, finalFetch, TNL::Plus(), launch_config );

      TNL::Containers::Vector< ValueType, DeviceType, IndexType > resultVector( segmentsCount );
      resultVector.forAllElements(
         [ = ] __cuda_callable__( IndexType segmentIdx, ValueType& value )
         {
            value = segmentIdx + segmentIdx % maxSegmentSize + 1;  // Each segment's maximum is (segmentIdx + segmentSize)
         } );
      auto expectedResult = TNL::sum( resultVector );

      EXPECT_NEAR( result, expectedResult, 1e-10 );

      const ValueType result2 = reduce( segments, 10, 100, segmentFetch, TNL::Max{}, finalFetch, TNL::Plus(), launch_config );
      auto expectedResult2 = TNL::sum( resultVector.getView( 10, 100 ) );
      EXPECT_NEAR( result2, expectedResult2, 1e-10 );
   }
}

template< typename Segments >
void
test_reduce_ProductOfSums()
{
   using DeviceType = typename Segments::DeviceType;
   using IndexType = typename Segments::IndexType;
   using ValueType = double;

   const IndexType segmentsCount = 10;  // Using smaller numbers to avoid overflow
   const IndexType maxSegmentSize = 5;

   // Initialize segments with equal sizes
   TNL::Containers::Vector< IndexType, DeviceType, IndexType > segmentsSizes( segmentsCount );
   segmentsSizes.forAllElements(
      [ = ] __cuda_callable__( IndexType idx, IndexType& value )
      {
         value = idx % maxSegmentSize + 1;
      } );
   Segments segments( segmentsSizes );

   // Initialize data
   TNL::Containers::Vector< ValueType, DeviceType, IndexType > v( segments.getStorageSize(), -1 );
   auto view = v.getView();
   auto segmentsSizesView = segmentsSizes.getView();
   auto init =
      [ = ] __cuda_callable__( const IndexType segmentIdx, const IndexType localIdx, const IndexType globalIdx ) mutable -> bool
   {
      TNL_ASSERT_LT( globalIdx, view.getSize(), "" );
      if( localIdx < segmentsSizesView[ segmentIdx ] )
         view[ globalIdx ] = segmentIdx + 1.0;  // All elements in a segment have same value
      return true;
   };
   TNL::Algorithms::Segments::forAllElements( segments, init );

   // Test complete reduction: find product of sums in each segment
   for( const auto& [ launch_config, tag ] : reductionLaunchConfigurations( segments ) ) {
      SCOPED_TRACE( tag );

      // Define segment fetch and reduction (sum elements in each segment)
      auto segmentFetch = [ = ] __cuda_callable__( IndexType segmentIdx, IndexType localIdx, IndexType globalIdx ) -> ValueType
      {
         return view[ globalIdx ] != -1 ? view[ globalIdx ] : 0;
      };

      // Define result fetch and reduction (multiply the sums)
      auto finalFetch = [ = ] __cuda_callable__( const ValueType& value ) -> ValueType
      {
         return value;
      };

      // Perform complete reduction
      const ValueType result = reduceAll( segments, segmentFetch, TNL::Plus(), finalFetch, TNL::Multiplies(), launch_config );

      TNL::Containers::Vector< ValueType, DeviceType, IndexType > resultVector( segmentsCount );
      resultVector.forAllElements(
         [ = ] __cuda_callable__( IndexType segmentIdx, ValueType& value )
         {
            value = ( segmentIdx + 1 )
                  * ( segmentIdx % maxSegmentSize + 1 );  // Each segment's sum is (segmentIdx + 1) * segmentSize
         } );

      // Each segment's sum is (segmentIdx + 1) * segmentSize
      // The product of these sums should be: product((i + 1) * segmentSize) for i in [0, segmentsCount)
      ValueType expectedResult = TNL::product( resultVector );
      EXPECT_NEAR( result, expectedResult, 1e-10 );

      const ValueType result2 =
         reduce( segments, 2, 8, segmentFetch, TNL::Plus(), finalFetch, TNL::Multiplies(), launch_config );
      ValueType expectedResult2 = TNL::product( resultVector.getView( 2, 8 ) );
      EXPECT_NEAR( result2, expectedResult2, 1e-10 );
   }
}
