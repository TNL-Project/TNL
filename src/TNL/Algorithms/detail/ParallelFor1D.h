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
struct ParallelFor1D
{
   template< typename Index, typename Function, typename... FunctionArgs >
   static void
   exec( Index begin, Index end, typename Device::LaunchConfiguration launch_config, Function f, FunctionArgs... args )
   {
      for( Index i = begin; i < end; i++ )
         f( i, args... );
   }
};

template<>
struct ParallelFor1D< Devices::Host >
{
   template< typename Index, typename Function, typename... FunctionArgs >
   static void
   exec( Index begin, Index end, Devices::Host::LaunchConfiguration launch_config, Function f, FunctionArgs... args )
   {
#ifdef HAVE_OPENMP
      // Benchmarks show that this is significantly faster compared
      // to '#pragma omp parallel for if( Devices::Host::isOMPEnabled() && end - begin > 512 )'
      if( Devices::Host::isOMPEnabled() && end - begin > 512 ) {
         #pragma omp parallel for
         for( Index i = begin; i < end; i++ )
            f( i, args... );
      }
      else {
         Devices::Sequential::LaunchConfiguration sequential_config;
         ParallelFor1D< Devices::Sequential >::exec( begin, end, sequential_config, f, args... );
      }
#else
      Devices::Sequential::LaunchConfiguration sequential_config;
      ParallelFor1D< Devices::Sequential >::exec( begin, end, sequential_config, f, args... );
#endif
   }
};

template< bool gridStride = true, typename Index, typename Function, typename... FunctionArgs >
__global__
void
ParallelFor1DKernel( Index begin, Index end, Function f, FunctionArgs... args )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   // preserve the dependency before touching any predecessor state, then let
   // the dependent grid launch while this grid performs its independent work
   Backend::gridDependencySynchronize();
   Backend::triggerProgrammaticLaunchCompletion();

   using Offset = std::common_type_t< std::make_unsigned_t< Index >, unsigned int >;

   // Use unsigned offset arithmetic to avoid signed overflow and
   // implementation-defined conversions of large block and grid dimensions.
   // The extent is exact modulo 2^N because end > begin. For offset < size,
   // base + offset represents a value in [begin, end), so casting it back to
   // Index yields that value on the supported two's-complement targets.
   // The type is widened to at least 32 bits because the launch dimensions are
   // 32-bit, so their products would wrap for smaller index types.
   const Offset base = static_cast< Offset >( begin );
   const Offset size = static_cast< Offset >( end ) - base;
   const Offset start = static_cast< Offset >( blockIdx.x ) * blockDim.x + threadIdx.x;
   const Offset stride = static_cast< Offset >( blockDim.x ) * gridDim.x;

   Offset offset = start;
   while( offset < size ) {
      f( static_cast< Index >( base + offset ), args... );
      if constexpr( gridStride ) {
         // break instead of adding the stride, which could wrap around in Offset
         if( stride >= size - offset )
            break;
         offset += stride;
      }
      else {
         break;
      }
   }
#endif
}

template<>
struct ParallelFor1D< Devices::Cuda >
{
   // NOTE: launch_config must be passed by value so that the modifications of
   // blockSize and gridSize do not propagate to the caller
   template< typename Index, typename Function, typename... FunctionArgs >
   static void
   exec( Index begin, Index end, Devices::Cuda::LaunchConfiguration launch_config, Function f, FunctionArgs... args )
   {
      if( end <= begin )
         return;

      // check default-initialized blockSize, otherwise use the user-specified value
      if( launch_config.blockSize.x == 1 ) {
         launch_config.blockSize.x = 256;
      }
      launch_config.blockSize.x = TNL::min( launch_config.blockSize.x, Backend::getMaxThreadsPerBlock() );
      launch_config.blockSize.y = 1;
      launch_config.blockSize.z = 1;

      // The grid stride is computed in the unsigned index type, so the
      // block-grid product must fit in that type as well.
      using Offset = std::common_type_t< std::make_unsigned_t< Index >, unsigned int >;
      const auto maxGridXStride =
         static_cast< std::size_t >( std::numeric_limits< Offset >::max() ) / launch_config.blockSize.x;
      launch_config.gridSize.x =
         TNL::min( Backend::getMaxGridXSize(), Backend::getNumberOfBlocks( end - begin, launch_config.blockSize.x ) );
      launch_config.gridSize.x =
         static_cast< unsigned int >( TNL::min( static_cast< std::size_t >( launch_config.gridSize.x ), maxGridXStride ) );
      launch_config.gridSize.y = 1;
      launch_config.gridSize.z = 1;

      const auto totalThreads =
         static_cast< std::size_t >( launch_config.blockSize.x ) * static_cast< std::size_t >( launch_config.gridSize.x );
      const bool needsGridStride = totalThreads > Backend::getMaxThreadsPerGrid();

      if( ! needsGridStride && totalThreads >= static_cast< std::size_t >( end - begin ) ) {
         constexpr auto kernel = ParallelFor1DKernel< false, Index, Function, FunctionArgs... >;
         Backend::launchKernelWithAttributes( kernel, launch_config, begin, end, f, args... );
      }
      else {
         // decrease the grid size and align to the number of multiprocessors
         const int desGridSize = 32 * Backend::getDeviceMultiprocessors( Backend::getDevice() );
         launch_config.gridSize.x =
            TNL::min( desGridSize, Backend::getNumberOfBlocks( end - begin, launch_config.blockSize.x ) );
         launch_config.gridSize.x =
            static_cast< unsigned int >( TNL::min( static_cast< std::size_t >( launch_config.gridSize.x ), maxGridXStride ) );
         constexpr auto kernel = ParallelFor1DKernel< true, Index, Function, FunctionArgs... >;
         Backend::launchKernelWithAttributes( kernel, launch_config, begin, end, f, args... );
      }
   }
};

}  // namespace TNL::Algorithms::detail
