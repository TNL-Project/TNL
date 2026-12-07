// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Backend.h>
#include <TNL/DiscreteMath.h>
#include <TNL/Functional.h>
#include <TNL/Algorithms/parallelFor.h>
#include <TNL/Algorithms/scan.h>
#include "GPUQuicksort/GPUQuicksortKernelCompleteTasks.h"
#include "GPUQuicksort/GPUQuicksortKernelInitSort.h"
#include "GPUQuicksort/GPUQuicksortKernelPartitionTasks.h"
#include "GPUQuicksort/GPUQuicksortKernelPrepareTasks.h"
#include "GPUQuicksort/GPUQuicksortKernelScanTaskBlocks.h"
#include "GPUQuicksort/GPUQuicksortKernelSortTaskLists.h"
#include "GPUQuicksort/GPUQuicksortKernelSortTasks.h"
#include "GPUQuicksort.h"

namespace TNL::Algorithms::Sorting::detail {

// Number of elements sampled to estimate the median of a partitioned range.
constexpr int maxPivotSamples = 64;

// Block size of the one-block kernel that scans the block demand of the tasks.
constexpr int quicksortScanTaskBlocksBlockSize = 512;

template< typename Value, typename Index >
template< typename Array, typename Compare >
void
GPUQuicksort< Value, Index >::sort( Array& arr, const Compare& cmp )
{
   if( arr.getSize() <= 1 ) {
      return;  // nothing to sort
   }
#if defined( __CUDACC__ ) || defined( __HIP__ )
   // for every block there is a bit of shared memory reserved, the actual value can slightly differ

   int sharedReserve = sizeof( int ) * ( 16 + 3 * 32 );
   int maxSharable = Backend::getSharedMemoryPerBlock( Backend::getDevice() ) - sharedReserve;

   int blockDim = 512;  // best case

   /*
    * the goal is to use shared memory as often as possible
    * each thread in a block will process n elements, n==multiplier
    * + 1 reserved for pivot (statically allocating Value type throws weird error, hence it needs to be dynamic)
    *
    * blockDim*multiplier*sizeof(Value) + 1*sizeof(Value) <= maxSharable
    */
   int elementsPerBlock =
      ( maxSharable - sizeof( Value ) ) / sizeof( Value );  // try to use up all of shared memory to store elements
   constexpr int maxBlocks = ( 1 << 20 );
   // the multiplier is capped by quicksortMaxElementsPerThread so that the
   // first-phase partitioning can hold the tile fragment of one thread in
   // registers (see partitionTaskBlock)
   constexpr int maxMultiplier = quicksortMaxElementsPerThread;
   int multiplier = min( elementsPerBlock / blockDim, maxMultiplier );

   if( multiplier <= 0 )  // a block cant store 512 elements, sorting some really big data
   {
      blockDim = 256;  // try to fit 256 elements
      multiplier = min( elementsPerBlock / blockDim, maxMultiplier );

      if( multiplier <= 0 ) {
         // worst case scenario, shared memory cant be utilized at all because of the sheer size of Value
         // sort has to be done with the use of global memory alone

         this->init( arr, maxBlocks, 512, 0, 0 );
         this->performSort( cmp );
         return;
      }
   }

   TNL_ASSERT_LE( (int) ( blockDim * multiplier * sizeof( Value ) ), maxSharable, "" );

   this->init( arr, maxBlocks, blockDim, multiplier * blockDim, maxSharable );
   this->performSort( cmp );
#endif
}

template< typename Value, typename Index >
template< typename Array >
void
GPUQuicksort< Value, Index >::sort( Array& arr )
{
   this->sort( arr, std::less<>{} );
}

template< typename Value, typename Index >
void
GPUQuicksort< Value, Index >::init(
   Containers::ArrayView< Value, Devices::GPU, Index > arr,
   int gridDim,
   int blockDim,
   int desiredElementsPerBlock,
   int maxSharable )
{
   this->maxBlocks = gridDim;
   this->threadsPerBlock = blockDim;
   this->desiredElementsPerBlock = desiredElementsPerBlock;
   this->maxSharable = maxSharable;
   this->arr.bind( arr );
   this->auxMem.setSize( arr.getSize() );
   this->aux.bind( auxMem.getView() );
   this->desiredSecondPhaseElementsPerBlock = desiredElementsPerBlock;
   this->maxTasks = static_cast< int >( min( arr.getSize(), static_cast< Index >( maxTasksLimit ) ) );
   this->taskStorage.setSize( 3 * maxTasks );
   this->tasks.bind( taskStorage.getView( 0, maxTasks ) );
   this->newTasks.bind( taskStorage.getView( maxTasks, 2 * maxTasks ) );
   this->secondPhaseTasks.bind( taskStorage.getView( 2 * maxTasks, 3 * maxTasks ) );
   this->taskCounters.setSize( 3 );
   /*
    * Capacity of the block-to-task map. Every first-phase task holds more than
    * elementsPerBlock elements (smaller children go to the second phase), so
    * there are fewer than size/elementsPerBlock of them and each contributes
    * at most size/elementsPerBlock + 1 blocks. Hence the total block demand of
    * any round stays below 2*ceil(size/elementsPerBlock) + 8, which keeps the
    * premature-second-phase fallback below exactly as selective as with the
    * historical fixed capacity of 2^20 entries, without allocating 4 MB for
    * every sort.
    */
   int blockToTaskCapacity = maxBlocks;
   if( desiredElementsPerBlock > 0 ) {
      const auto maxTiles =
         static_cast< std::size_t >( roundUpDivision( arr.getSize(), static_cast< Index >( desiredElementsPerBlock ) ) );
      blockToTaskCapacity = static_cast< int >( min( static_cast< std::size_t >( maxBlocks ), 2 * maxTiles + 8 ) );
   }
   this->blockToTask.setSize( blockToTaskCapacity );
   this->reductionTaskInitMem.setSize( maxTasks );

   /*
    * The initial task and the zeroed task counters are written by one
    * asynchronous kernel: a synchronous host-to-device transfer of the task
    * plus a value-initialization kernel for the counters would synchronize
    * the host twice before the first round even starts.
    */
   Backend::LaunchConfiguration initConfig;
   initConfig.gridSize.x = 1;
   initConfig.blockSize.x = 1;
   Backend::launchKernelAsync(
      GPUQuicksortKernelInitSort< Index >,
      initConfig,
      tasks,
      secondPhaseTasks,
      taskCounters,
      arr.getSize(),
      desiredSecondPhaseElementsPerBlock );

   if( arr.getSize() > static_cast< Index >( desiredSecondPhaseElementsPerBlock ) )
      host_firstPhaseTasksAmount = 1;
   else
      host_secondPhaseTasksAmount = 1;
}

template< typename Value, typename Index >
template< typename Compare >
void
GPUQuicksort< Value, Index >::performSort( const Compare& compare )
{
   firstPhase( compare );

   int totalSecondPhase = host_firstPhaseTasksAmount + host_secondPhaseTasksAmount;
   if( totalSecondPhase > 0 )
      secondPhase( compare );
}

template< typename Value, typename Index >
template< typename Compare >
void
GPUQuicksort< Value, Index >::firstPhase( const Compare& compare )
{
   while( host_firstPhaseTasksAmount > 0 ) {
      if( host_firstPhaseTasksAmount >= maxTasks )
         break;

      if( host_secondPhaseTasksAmount
          >= maxTasks )  // second phase occupies enough tasks to warrant premature second phase sort
      {
         int tmp = host_firstPhaseTasksAmount;
         host_firstPhaseTasksAmount = 0;
         secondPhase( compare );
         taskCounters.setElement( 1, 0 );
         host_secondPhaseTasksAmount = 0;
         host_firstPhaseTasksAmount = tmp;
      }

      // just in case newly created tasks wouldn't fit
      // bite the bullet and sort with single blocks
      if( host_firstPhaseTasksAmount * 2 >= maxTasks + ( maxTasks - host_secondPhaseTasksAmount ) ) {
         if( host_secondPhaseTasksAmount
             >= 0.75 * maxTasks )  // second phase occupies enough tasks to warrant premature second phase sort
         {
            int tmp = host_firstPhaseTasksAmount;
            host_firstPhaseTasksAmount = 0;
            secondPhase( compare );
            taskCounters.setElement( 1, 0 );
            host_secondPhaseTasksAmount = 0;
            host_firstPhaseTasksAmount = tmp;
         }
         else {
            break;
         }
      }

      int elementsPerBlock = getElementsPerBlock();
      /*
       * Grid size for the partition kernel = the block demand of this round's
       * tasks. For the initial task it is computed directly (the host knows
       * the input size); for every later round the completion kernel
       * accumulated ceil(size/elementsPerBlock) for each new task into the
       * third task counter, which was read together with the task counters
       * at the end of the previous round - no dedicated device-to-host
       * transfer and no synchronization is needed for it.
       */
      if( iteration == 0 )
         host_blocksNeeded = elementsPerBlock > 0
                              ? static_cast< int >( roundUpDivision( arr.getSize(), static_cast< Index >( elementsPerBlock ) ) )
                              : 1;

      // not enough or too many blocks needed, switch to second phase
      if( host_blocksNeeded <= 1 || host_blocksNeeded > blockToTask.getSize() )
         break;

      /*
       * initializes tasks so that each block knows which task to work on and which part of array to split
       * also sets pivot needed for partitioning, this is why compare is needed
       */
      initTasks( elementsPerBlock, compare );

      // do the partitioning

      auto& task = iteration % 2 == 0 ? tasks : newTasks;

      Backend::LaunchConfiguration launch_config;
      launch_config.blockSize.x = threadsPerBlock;
      launch_config.gridSize.x = host_blocksNeeded;
      launch_config.dynamicSharedMemorySize = elementsPerBlock * sizeof( Value ) + sizeof( Value );  // elements + 1 for pivot

      /*
       * check if partition procedure can use shared memory for coalesced write after reordering
       *
       * move elements smaller than pivot to the left and bigger to the right
       * note: pivot isnt inserted in the middle yet
       *
       * The partitioning, the pivot fill and the task creation are launched
       * asynchronously and serialized by the stream: the host does not need any
       * of their results until the new task counters are read in processNewTasks,
       * so synchronizing after each of them would only leave the GPU idle.
       */
      if( launch_config.dynamicSharedMemorySize <= maxSharable ) {
         constexpr auto kernel = GPUQuicksortKernelPartitionTasks< Value, Index, Compare, true >;
         Backend::launchKernelAsync( kernel, launch_config, arr, aux, compare, elementsPerBlock, task, blockToTask );
      }
      else {
         launch_config.dynamicSharedMemorySize = sizeof( Value );
         constexpr auto kernel = GPUQuicksortKernelPartitionTasks< Value, Index, Compare, false >;
         Backend::launchKernelAsync( kernel, launch_config, arr, aux, compare, elementsPerBlock, task, blockToTask );
      }

      /*
       * fill in the gap between smaller and bigger with elements == pivot
       * after writing also create new tasks, each task generates at max 2 tasks
       *
       * tasks smaller than desiredSecondPhaseElementsPerBlock go into second phase
       * bigger need more blocks to partition and are written into newTask
       * with iteration %2, rotate between the 2 tasks array to save from copying
       */
      auto& newTask = iteration % 2 == 0 ? newTasks : tasks;
      launch_config.gridSize.x = host_firstPhaseTasksAmount;
      launch_config.dynamicSharedMemorySize = sizeof( Value );
      constexpr auto kernel = GPUQuicksortKernelCompleteTasks< Value, Index >;
      Backend::launchKernelAsync(
         kernel,
         launch_config,
         arr,
         aux,
         static_cast< Index >( desiredSecondPhaseElementsPerBlock ),
         task,
         newTask,
         taskCounters.getData(),
         secondPhaseTasks,
         taskCounters.getData() + 1,
         taskCounters.getData() + 2 );

      // reads the task counters, which also waits for the kernels launched above
      processNewTasks();
      iteration++;
   }
}

template< typename Value, typename Index >
template< typename Compare >
void
GPUQuicksort< Value, Index >::secondPhase( const Compare& compare )
{
   Backend::LaunchConfiguration launch_config;
   launch_config.blockSize.x = threadsPerBlock;
   launch_config.gridSize.x = host_firstPhaseTasksAmount + host_secondPhaseTasksAmount;
   constexpr int stackSize = 32;
   auto& leftoverTasks = iteration % 2 == 0 ? tasks : newTasks;

   int elementsInShared = desiredElementsPerBlock;
   launch_config.dynamicSharedMemorySize =
      elementsInShared * sizeof( Value ) + sizeof( Value );  // reserve space for storing elements + 1 pivot
   if( launch_config.dynamicSharedMemorySize > maxSharable ) {
      launch_config.dynamicSharedMemorySize = sizeof( Value );
      elementsInShared = 0;
   }

   if( host_firstPhaseTasksAmount > 0 && host_secondPhaseTasksAmount > 0 ) {
      auto tasks = leftoverTasks.getView( 0, host_firstPhaseTasksAmount );
      auto tasks2 = secondPhaseTasks.getView( 0, host_secondPhaseTasksAmount );

      constexpr auto kernel = GPUQuicksortKernelSortTaskLists< Value, Index, Compare, stackSize >;
      Backend::launchKernelSync(
         kernel, launch_config, arr, aux, compare, tasks, tasks2, elementsInShared, desiredSecondPhaseElementsPerBlock );
   }
   else if( host_firstPhaseTasksAmount > 0 ) {
      auto tasks = leftoverTasks.getView( 0, host_firstPhaseTasksAmount );
      constexpr auto kernel = GPUQuicksortKernelSortTasks< Value, Index, Compare, stackSize >;
      Backend::launchKernelSync(
         kernel, launch_config, arr, aux, compare, tasks, elementsInShared, desiredSecondPhaseElementsPerBlock );
   }
   else {
      auto tasks2 = secondPhaseTasks.getView( 0, host_secondPhaseTasksAmount );
      constexpr auto kernel = GPUQuicksortKernelSortTasks< Value, Index, Compare, stackSize >;
      Backend::launchKernelSync(
         kernel, launch_config, arr, aux, compare, tasks2, elementsInShared, desiredSecondPhaseElementsPerBlock );
   }
}

template< typename Value, typename Index >
int
GPUQuicksort< Value, Index >::getElementsPerBlock() const
{
   return desiredElementsPerBlock;
}

template< typename Value, typename Index >
template< typename Compare >
void
GPUQuicksort< Value, Index >::initTasks( int elementsPerBlock, const Compare& compare )
{
   auto& src = iteration % 2 == 0 ? arr : aux;
   auto& activeTasks = iteration % 2 == 0 ? tasks : newTasks;
   const int nTasks = host_firstPhaseTasksAmount;

   /*
    * Compute how many partitioning blocks each task needs and scan the counts
    * in place, so `reductionTaskInitMem[i]` is the total demand of the tasks
    * 0..i. With few tasks, one asynchronous kernel does both and the host does
    * not synchronize at all. With many tasks (only at large input sizes), a
    * single block would serialize the task-list loads, so the grid-wide
    * parallelFor plus inplaceInclusiveScan stay faster and their host
    * synchronization is amortized by the round's work.
    */
   if( nTasks <= quicksortScanTaskBlocksBlockSize ) {
      Backend::LaunchConfiguration scanConfig;
      scanConfig.gridSize.x = 1;
      scanConfig.blockSize.x = quicksortScanTaskBlocksBlockSize;
      Backend::launchKernelAsync(
         GPUQuicksortKernelScanTaskBlocks< Index, quicksortScanTaskBlocksBlockSize >,
         scanConfig,
         activeTasks.getView( 0, nTasks ),
         reductionTaskInitMem.getView( 0, nTasks ),
         elementsPerBlock );
   }
   else {
      const auto& taskView = activeTasks.getConstView( 0, nTasks );
      auto blocksNeeded = reductionTaskInitMem.getView( 0, nTasks );
      parallelFor< Devices::GPU >(
         0,
         nTasks,
         [ = ] __cuda_callable__( int i ) mutable
         {
            const QuicksortTask< Index >& task = taskView[ i ];
            Index size = task.getSize();
            blocksNeeded[ i ] = TNL::roundUpDivision( size, static_cast< Index >( elementsPerBlock ) );
         } );
      inplaceInclusiveScan( reductionTaskInitMem, 0, nTasks );
   }

   /*
    * The demand of this round is known exactly (see firstPhase), so the
    * prepare kernel receives the block map view of exactly that size.
    */
   Backend::LaunchConfiguration launch_config;
   launch_config.blockSize.x = threadsPerBlock;
   launch_config.gridSize.x = nTasks;
   const int nSamples = TNL::min( threadsPerBlock, maxPivotSamples );
   const std::size_t sampleBufferSize = static_cast< std::size_t >( nSamples ) * sizeof( Value );
   const bool canBufferSamples = sampleBufferSize <= maxSharable;
   launch_config.dynamicSharedMemorySize = canBufferSamples ? static_cast< int >( sampleBufferSize ) : 0;
   // asynchronous on purpose: the partitioning kernel that reads the tasks is
   // launched right after it on the same stream, so there is nothing to wait for
   Backend::launchKernelAsync(
      GPUQuicksortKernelPrepareTasks< Value, Index, Compare >,
      launch_config,
      activeTasks.getView( 0, nTasks ),             // task to read from
      blockToTask.getView( 0, host_blocksNeeded ),  // maps block to a certain task
      reductionTaskInitMem.getView( 0, nTasks ),    // has how many each task need blocks precalculated
      src,
      compare,  // used to pick pivot
      nSamples,
      canBufferSamples,
      taskCounters.getData(),
      taskCounters.getData() + 2 );
}

template< typename Value, typename Index >
void
GPUQuicksort< Value, Index >::processNewTasks()
{
   // all counters are read with one synchronous transfer, which also waits
   // for all kernels launched in this round
   int counters[ 3 ];
   Backend::memcpy( counters, taskCounters.getData(), 3 * sizeof( int ), Backend::MemcpyDeviceToHost );
   host_firstPhaseTasksAmount = min( counters[ 0 ], maxTasks );
   host_secondPhaseTasksAmount = min( counters[ 1 ], maxTasks );
   host_blocksNeeded = counters[ 2 ];
}

}  // namespace TNL::Algorithms::Sorting::detail
