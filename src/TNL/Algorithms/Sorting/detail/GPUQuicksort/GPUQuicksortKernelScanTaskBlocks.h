// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Containers/Array.h>
#include <TNL/Devices/GPU.h>
#include <TNL/DiscreteMath.h>
#include <TNL/Algorithms/detail/GPUScan/GPUBlockScan.h>

#include "QuicksortTask.h"

namespace TNL::Algorithms::Sorting::detail {

/**
 * \brief Computes the block demand of the first-phase tasks and its inclusive scan.
 *
 * One CUDA block computes, for every task of the round, the number of
 * partitioning blocks it needs (`ceil(size/elementsPerBlock)`) and scans the
 * counts in place into `blocksPerTask`, so `blocksPerTask[ i ]` holds the
 * total demand of the tasks 0..i afterwards. This replaces a `parallelFor`
 * followed by `inplaceInclusiveScan`, whose default launch configurations
 * synchronize the host after every kernel: here the kernels of the round
 * stay asynchronous on the stream and the host waits only once, for the task
 * counters at the end of the round.
 *
 * \param tasks active first-phase tasks of the round
 * \param blocksPerTask output of the inclusive scan, same size as `tasks`
 * \param elementsPerBlock tile size of one partitioning block
 *
 * \tparam blockSize number of threads in the block, must match the launch
 *                   configuration
 */
template< typename Index, int blockSize >
__global__
void
GPUQuicksortKernelScanTaskBlocks(
   Containers::ArrayView< QuicksortTask< Index >, Devices::GPU > tasks,
   Containers::ArrayView< int, Devices::GPU > blocksPerTask,
   int elementsPerBlock )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   using BlockScan = Algorithms::detail::GPUBlockScan< Algorithms::detail::ScanType::Inclusive, blockSize, TNL::Plus, int >;
   __shared__ typename BlockScan::Storage storage;
   __shared__ int chunkTotal;

   const int taskCount = tasks.getSize();
   int offset = 0;
   for( int base = 0; base < taskCount; base += blockSize ) {
      const int i = base + static_cast< int >( threadIdx.x );
      int blocks = 0;
      if( i < taskCount )
         blocks = static_cast< int >( roundUpDivision( tasks[ i ].getSize(), static_cast< Index >( elementsPerBlock ) ) );
      const int inclusive = BlockScan::scan( TNL::Plus(), 0, blocks, static_cast< int >( threadIdx.x ), storage );
      if( static_cast< int >( threadIdx.x ) == blockSize - 1 )
         chunkTotal = inclusive;
      __syncthreads();
      if( i < taskCount )
         blocksPerTask[ i ] = offset + inclusive;
      offset += chunkTotal;
      __syncthreads();
   }
#endif
}

}  // namespace TNL::Algorithms::Sorting::detail
