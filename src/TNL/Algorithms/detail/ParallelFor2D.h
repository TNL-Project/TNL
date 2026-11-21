// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <limits>
#include <type_traits>

#include <TNL/Backend.h>
#include <TNL/Devices/Sequential.h>
#include <TNL/Devices/Host.h>
#include <TNL/Devices/Cuda.h>
#include <TNL/Math.h>

namespace TNL::Algorithms::detail {

template< typename Device = Devices::Sequential >
struct ParallelFor2D
{
   template< typename MultiIndex, typename Function, typename... FunctionArgs >
   static void
   exec(
      MultiIndex begin,
      MultiIndex end,
      typename Device::LaunchConfiguration launch_config,
      Function f,
      FunctionArgs... args )
   {
      static_assert( MultiIndex::getSize() == 2, "ParallelFor2D requires a multi-index of size 2" );

      MultiIndex i;
      for( i.y() = begin.y(); i.y() < end.y(); i.y()++ )
         for( i.x() = begin.x(); i.x() < end.x(); i.x()++ )
            f( i, args... );
   }
};

template<>
struct ParallelFor2D< Devices::Host >
{
   template< typename MultiIndex, typename Function, typename... FunctionArgs >
   static void
   exec( MultiIndex begin, MultiIndex end, Devices::Host::LaunchConfiguration launch_config, Function f, FunctionArgs... args )
   {
      static_assert( MultiIndex::getSize() == 2, "ParallelFor2D requires a multi-index of size 2" );

#ifdef HAVE_OPENMP
      // Benchmarks show that this is significantly faster compared
      // to '#pragma omp parallel for if( Devices::Host::isOMPEnabled() )'
      if( Devices::Host::isOMPEnabled() && begin.x() < end.x() && begin.y() < end.y() ) {
         using Index = typename MultiIndex::ValueType;
         #pragma omp parallel for
         for( Index y = begin.y(); y < end.y(); y++ ) {
            MultiIndex i{ begin.x(), y };
            for( ; i.x() < end.x(); i.x()++ )
               f( i, args... );
         }
      }
      else {
         Devices::Sequential::LaunchConfiguration sequential_config;
         ParallelFor2D< Devices::Sequential >::exec( begin, end, sequential_config, f, args... );
      }
#else
      Devices::Sequential::LaunchConfiguration sequential_config;
      ParallelFor2D< Devices::Sequential >::exec( begin, end, sequential_config, f, args... );
#endif
   }
};

template< bool gridStride = true, typename MultiIndex, typename Function, typename... FunctionArgs >
__global__
void
ParallelFor2DKernel( MultiIndex begin, MultiIndex end, Function f, FunctionArgs... args )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   using Index = typename MultiIndex::ValueType;
   using Offset = std::common_type_t< std::make_unsigned_t< Index >, unsigned int >;

   // Use unsigned offset arithmetic to avoid signed overflow and
   // implementation-defined conversions of large block and grid dimensions.
   // The extent is exact modulo 2^N because end > begin. For offset < size,
   // base + offset represents a value in [begin, end), so casting it back to
   // Index yields that value on the supported two's-complement targets.
   const Offset baseX = static_cast< Offset >( begin.x() );
   const Offset baseY = static_cast< Offset >( begin.y() );
   const Offset sizeX = static_cast< Offset >( end.x() ) - baseX;
   const Offset sizeY = static_cast< Offset >( end.y() ) - baseY;
   const Offset startX = static_cast< Offset >( blockIdx.x ) * blockDim.x + threadIdx.x;
   const Offset startY = static_cast< Offset >( blockIdx.y ) * blockDim.y + threadIdx.y;
   const Offset strideX = static_cast< Offset >( blockDim.x ) * gridDim.x;
   const Offset strideY = static_cast< Offset >( blockDim.y ) * gridDim.y;

   MultiIndex i;
   Offset offsetY = startY;
   while( offsetY < sizeY ) {
      i.y() = static_cast< Index >( baseY + offsetY );
      Offset offsetX = startX;
      while( offsetX < sizeX ) {
         i.x() = static_cast< Index >( baseX + offsetX );
         f( i, args... );
         if constexpr( gridStride ) {
            // break instead of adding the stride, which could wrap around in Offset
            if( strideX >= sizeX - offsetX )
               break;
            offsetX += strideX;
         }
         else {
            break;
         }
      }
      if constexpr( gridStride ) {
         if( strideY >= sizeY - offsetY )
            break;
         offsetY += strideY;
      }
      else {
         break;
      }
   }
#endif
}

template<>
struct ParallelFor2D< Devices::Cuda >
{
   // NOTE: launch_config must be passed by value so that the modifications of
   // blockSize and gridSize do not propagate to the caller
   template< typename MultiIndex, typename Function, typename... FunctionArgs >
   static void
   exec( MultiIndex begin, MultiIndex end, Devices::Cuda::LaunchConfiguration launch_config, Function f, FunctionArgs... args )
   {
      static_assert( MultiIndex::getSize() == 2, "ParallelFor2D requires a multi-index of size 2" );

      if( end.x() <= begin.x() || end.y() <= begin.y() )
         return;

      const auto sizeX = end.x() - begin.x();
      const auto sizeY = end.y() - begin.y();

      // check default-initialized blockSize, otherwise use the user-specified value
      if( launch_config.blockSize.x == 1 && launch_config.blockSize.y == 1 ) {
         if( sizeX / sizeY >= sizeY ) {
            launch_config.blockSize.x = TNL::min( 256, sizeX );
            launch_config.blockSize.y = 1;
         }
         else if( sizeY / sizeX >= sizeX ) {
            launch_config.blockSize.x = 1;
            launch_config.blockSize.y = TNL::min( 256, sizeY );
         }
         else {
            launch_config.blockSize.x = TNL::min( 32, sizeX );
            launch_config.blockSize.y = TNL::min( 8, sizeY );
         }
      }
      launch_config.blockSize.x = TNL::min( launch_config.blockSize.x, Backend::getMaxThreadsPerBlock() );
      launch_config.blockSize.y =
         TNL::min( launch_config.blockSize.y, Backend::getMaxThreadsPerBlock() / launch_config.blockSize.x );
      launch_config.blockSize.z = 1;

      launch_config.gridSize.y =
         TNL::min( Backend::getMaxGridYSize(), Backend::getNumberOfBlocks( sizeY, launch_config.blockSize.y ) );
      launch_config.gridSize.z = 1;

      // grid.x is also bounded by the threads-per-grid limit (AMD GPUs impose it and HIP does not check it)
      const auto threadsPerXSlice =
         static_cast< std::size_t >( launch_config.blockSize.x ) * launch_config.blockSize.y * launch_config.gridSize.y;
      launch_config.gridSize.x = TNL::min(
         Backend::getMaxGridXSize( threadsPerXSlice ), Backend::getNumberOfBlocks( sizeX, launch_config.blockSize.x ) );

      // The grid-stride step is computed in the unsigned index type, so the
      // block-grid product must fit in that type: otherwise the start offsets
      // and the stride wrap around and the loop may not terminate.
      using Offset = std::common_type_t< std::make_unsigned_t< typename MultiIndex::ValueType >, unsigned int >;
      const auto maxGridXStride =
         static_cast< std::size_t >( std::numeric_limits< Offset >::max() ) / launch_config.blockSize.x;
      launch_config.gridSize.x =
         static_cast< unsigned int >( TNL::min( static_cast< std::size_t >( launch_config.gridSize.x ), maxGridXStride ) );

      const auto totalThreads = static_cast< std::size_t >( launch_config.blockSize.x ) * launch_config.blockSize.y
                              * static_cast< std::size_t >( launch_config.gridSize.x ) * launch_config.gridSize.y;
      const bool needsGridStride = totalThreads > Backend::getMaxThreadsPerGrid();

      // Use MultiIndex rather than dim3 to avoid potential unsigned int overflow.
      // The grid count is computed from the block counts: the product of the
      // block size and the grid size would be evaluated in 32 bits and could
      // wrap around (or be zero) for grids with more than 2^32 threads.
      MultiIndex gridCount;
      const auto blocksX = Backend::getNumberOfBlocks( sizeX, launch_config.blockSize.x );
      gridCount.x() = Backend::getNumberOfGrids( blocksX, launch_config.gridSize.x );
      const auto blocksY = Backend::getNumberOfBlocks( sizeY, launch_config.blockSize.y );
      gridCount.y() = Backend::getNumberOfGrids( blocksY, launch_config.gridSize.y );

      if( ! needsGridStride && gridCount.x() == 1 && gridCount.y() == 1 ) {
         constexpr auto kernel = ParallelFor2DKernel< false, MultiIndex, Function, FunctionArgs... >;
         Backend::launchKernel( kernel, launch_config, begin, end, f, args... );
      }
      else {
         constexpr auto kernel = ParallelFor2DKernel< true, MultiIndex, Function, FunctionArgs... >;
         Backend::launchKernel( kernel, launch_config, begin, end, f, args... );
      }
   }
};

}  // namespace TNL::Algorithms::detail
