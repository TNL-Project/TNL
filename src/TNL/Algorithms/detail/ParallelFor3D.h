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
struct ParallelFor3D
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
      static_assert( MultiIndex::getSize() == 3, "ParallelFor3D requires a multi-index of size 3" );

      MultiIndex i;
      for( i.z() = begin.z(); i.z() < end.z(); i.z()++ )
         for( i.y() = begin.y(); i.y() < end.y(); i.y()++ )
            for( i.x() = begin.x(); i.x() < end.x(); i.x()++ )
               f( i, args... );
   }
};

template<>
struct ParallelFor3D< Devices::Host >
{
   template< typename MultiIndex, typename Function, typename... FunctionArgs >
   static void
   exec( MultiIndex begin, MultiIndex end, Devices::Host::LaunchConfiguration launch_config, Function f, FunctionArgs... args )
   {
      static_assert( MultiIndex::getSize() == 3, "ParallelFor3D requires a multi-index of size 3" );

#ifdef HAVE_OPENMP
      // Benchmarks show that this is significantly faster compared
      // to '#pragma omp parallel for if( Devices::Host::isOMPEnabled() )'
      if( Devices::Host::isOMPEnabled() && begin.x() < end.x() && begin.y() < end.y() && begin.z() < end.z() ) {
         using Index = typename MultiIndex::ValueType;
         #pragma omp parallel for collapse( 2 )
         for( Index z = begin.z(); z < end.z(); z++ )
            for( Index y = begin.y(); y < end.y(); y++ ) {
               MultiIndex i{ begin.x(), y, z };
               for( ; i.x() < end.x(); i.x()++ )
                  f( i, args... );
            }
      }
      else {
         Devices::Sequential::LaunchConfiguration sequential_config;
         ParallelFor3D< Devices::Sequential >::exec( begin, end, sequential_config, f, args... );
      }
#else
      Devices::Sequential::LaunchConfiguration sequential_config;
      ParallelFor3D< Devices::Sequential >::exec( begin, end, sequential_config, f, args... );
#endif
   }
};

template< bool gridStride = true, typename MultiIndex, typename Function, typename... FunctionArgs >
__global__
void
ParallelFor3DKernel( MultiIndex begin, MultiIndex end, Function f, FunctionArgs... args )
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
   const Offset baseZ = static_cast< Offset >( begin.z() );
   const Offset sizeX = static_cast< Offset >( end.x() ) - baseX;
   const Offset sizeY = static_cast< Offset >( end.y() ) - baseY;
   const Offset sizeZ = static_cast< Offset >( end.z() ) - baseZ;
   const Offset startX = static_cast< Offset >( blockIdx.x ) * blockDim.x + threadIdx.x;
   const Offset startY = static_cast< Offset >( blockIdx.y ) * blockDim.y + threadIdx.y;
   const Offset startZ = static_cast< Offset >( blockIdx.z ) * blockDim.z + threadIdx.z;
   const Offset strideX = static_cast< Offset >( blockDim.x ) * gridDim.x;
   const Offset strideY = static_cast< Offset >( blockDim.y ) * gridDim.y;
   const Offset strideZ = static_cast< Offset >( blockDim.z ) * gridDim.z;

   MultiIndex i;
   Offset offsetZ = startZ;
   while( offsetZ < sizeZ ) {
      i.z() = static_cast< Index >( baseZ + offsetZ );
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
      if constexpr( gridStride ) {
         if( strideZ >= sizeZ - offsetZ )
            break;
         offsetZ += strideZ;
      }
      else {
         break;
      }
   }
#endif
}

template<>
struct ParallelFor3D< Devices::Cuda >
{
   // NOTE: launch_config must be passed by value so that the modifications of
   // blockSize and gridSize do not propagate to the caller
   template< typename MultiIndex, typename Function, typename... FunctionArgs >
   static void
   exec( MultiIndex begin, MultiIndex end, Devices::Cuda::LaunchConfiguration launch_config, Function f, FunctionArgs... args )
   {
      static_assert( MultiIndex::getSize() == 3, "ParallelFor3D requires a multi-index of size 3" );

      if( end.x() <= begin.x() || end.y() <= begin.y() || end.z() <= begin.z() )
         return;

      const auto sizeX = end.x() - begin.x();
      const auto sizeY = end.y() - begin.y();
      const auto sizeZ = end.z() - begin.z();

      // check default-initialized blockSize, otherwise use the user-specified value
      if( launch_config.blockSize.x == 1 && launch_config.blockSize.y == 1 && launch_config.blockSize.z == 1 ) {
         if( sizeX / sizeY / sizeY / sizeZ / sizeZ >= 1 ) {
            launch_config.blockSize.x = TNL::min( 256, sizeX );
            launch_config.blockSize.y = 1;
            launch_config.blockSize.z = 1;
         }
         else if( sizeY / sizeX / sizeX / sizeZ / sizeZ >= 1 ) {
            launch_config.blockSize.x = 1;
            launch_config.blockSize.y = TNL::min( 256, sizeY );
            launch_config.blockSize.z = 1;
         }
         else if( sizeZ / sizeX / sizeX / sizeY / sizeY >= 1 ) {
            launch_config.blockSize.x = TNL::min( 2, sizeX );
            launch_config.blockSize.y = TNL::min( 2, sizeY );
            // CUDA allows max 64 for launch_config.blockSize.z
            launch_config.blockSize.z = TNL::min( 64, sizeZ );
         }
         else if( sizeX / sizeZ >= sizeZ && sizeY / sizeZ >= sizeZ ) {
            launch_config.blockSize.x = TNL::min( 32, sizeX );
            launch_config.blockSize.y = TNL::min( 8, sizeY );
            launch_config.blockSize.z = 1;
         }
         else if( sizeX / sizeY >= sizeY && sizeZ / sizeY >= sizeY ) {
            launch_config.blockSize.x = TNL::min( 32, sizeX );
            launch_config.blockSize.y = 1;
            launch_config.blockSize.z = TNL::min( 8, sizeZ );
         }
         else if( sizeY / sizeX >= sizeX && sizeZ / sizeX >= sizeX ) {
            launch_config.blockSize.x = 1;
            launch_config.blockSize.y = TNL::min( 32, sizeY );
            launch_config.blockSize.z = TNL::min( 8, sizeZ );
         }
         else {
            launch_config.blockSize.x = TNL::min( 16, sizeX );
            launch_config.blockSize.y = TNL::min( 4, sizeY );
            launch_config.blockSize.z = TNL::min( 4, sizeZ );
         }
      }

      launch_config.blockSize.x = TNL::min( launch_config.blockSize.x, Backend::getMaxThreadsPerBlock() );
      launch_config.blockSize.y =
         TNL::min( launch_config.blockSize.y, Backend::getMaxThreadsPerBlock() / launch_config.blockSize.x );
      const int remainingThreads = Backend::getMaxThreadsPerBlock() / ( launch_config.blockSize.x * launch_config.blockSize.y );
      launch_config.blockSize.z =
         TNL::min( TNL::min( launch_config.blockSize.z, Backend::getMaxBlockZSize() ), remainingThreads );

      launch_config.gridSize.y =
         TNL::min( Backend::getMaxGridYSize(), Backend::getNumberOfBlocks( sizeY, launch_config.blockSize.y ) );
      launch_config.gridSize.z =
         TNL::min( Backend::getMaxGridZSize(), Backend::getNumberOfBlocks( sizeZ, launch_config.blockSize.z ) );

      // grid.x is also bounded by the threads-per-grid limit, which AMD GPUs impose and HIP does not check,
      // so the y-z slice has to fit that limit first: no grid.x can make the launch legal otherwise
      const auto threadsPerBlock =
         static_cast< std::size_t >( launch_config.blockSize.x ) * launch_config.blockSize.y * launch_config.blockSize.z;
      const auto threadsPerYSlice = threadsPerBlock * launch_config.gridSize.y;
      launch_config.gridSize.z =
         TNL::min( static_cast< std::size_t >( launch_config.gridSize.z ), Backend::getMaxThreadsPerGrid() / threadsPerYSlice );
      const auto threadsPerXSlice = threadsPerYSlice * launch_config.gridSize.z;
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
                              * launch_config.blockSize.z * static_cast< std::size_t >( launch_config.gridSize.x )
                              * launch_config.gridSize.y * launch_config.gridSize.z;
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
      const auto blocksZ = Backend::getNumberOfBlocks( sizeZ, launch_config.blockSize.z );
      gridCount.z() = Backend::getNumberOfGrids( blocksZ, launch_config.gridSize.z );

      if( ! needsGridStride && gridCount.x() == 1 && gridCount.y() == 1 && gridCount.z() == 1 ) {
         constexpr auto kernel = ParallelFor3DKernel< false, MultiIndex, Function, FunctionArgs... >;
         Backend::launchKernel( kernel, launch_config, begin, end, f, args... );
      }
      else {
         constexpr auto kernel = ParallelFor3DKernel< true, MultiIndex, Function, FunctionArgs... >;
         Backend::launchKernel( kernel, launch_config, begin, end, f, args... );
      }
   }
};

}  // namespace TNL::Algorithms::detail
