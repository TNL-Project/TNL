// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

#include <TNL/Backend.h>
#include <TNL/Containers/Array.h>
#include <TNL/Exceptions/NotImplementedError.h>
#include <TNL/Algorithms/detail/GPUScan/GPUBlockScan.h>
#include <TNL/Algorithms/fill.h>

namespace TNL::Algorithms::Sorting::detail {

//! \brief Number of bits of the key processed in one radix sort pass.
constexpr int radixSortBits = 8;

//! \brief Number of digit buckets, i.e. `2^radixSortBits`.
constexpr int radixSortBuckets = 1 << radixSortBits;

//! \brief Number of threads per block in the histogram, per-digit and
//! single-tile kernels of the radix sort.
//!
//! The per-digit kernels (\ref radixSortProcessHistogramsKernel and
//! \ref radixSortAdvanceBaseKernel) rely on each thread handling exactly one
//! digit, which requires the block size to be equal to the number of digit
//! buckets. The histogram and single-tile kernels use the same block size
//! for simplicity.
constexpr int radixSortBlockSize = 256;

//! \brief Number of elements processed by one thread in one tile of the
//! histogram and single-tile kernels.
//!
//! Processing multiple elements per thread amortizes the shared-memory
//! zeroing, the per-digit scan and the synchronization over more elements
//! and provides more independent loads to hide the memory latency.
constexpr int radixSortItemsPerThread = 8;

//! \brief Number of elements processed by one tile of the single-tile
//! kernel.
constexpr int radixSortTileSize = radixSortBlockSize * radixSortItemsPerThread;

/**
 * \brief Number of warps of a block of \p blockThreads threads on the target
 * device.
 *
 * The per-warp shared-memory tables of the block sort and the sweep are sized
 * by this value. It must follow the wavefront width of the target: gfx8/gfx9
 * (wave64) have half as many warps as wave32 devices at the same block size,
 * and sizing their tables for 32 threads would waste half of the shared
 * memory and, in the sweep, drop the occupancy of the large tiles to a single
 * block per multiprocessor. The function is meant for device code, where
 * \ref Backend::getWarpSize() is exact for the compiled architecture.
 */
constexpr int
radixSortWarpsPerBlock( int blockThreads )
{
   return blockThreads / Backend::getWarpSize();
}

//! \brief Number of threads per block of \ref radixSortOnesweepKernel.
//!
//! Unlike the per-digit kernels, the sweep kernel does not require the block
//! size to be equal to the number of digit buckets: its per-digit phases
//! (lookback, digit starts) are guarded to the first \ref radixSortBuckets
//! threads and the per-\e word phases to the first `radixSortBuckets / 2`
//! threads. Larger blocks spread the barrier, lookback and zeroing costs
//! over more elements and improve the number of resident warps.
constexpr int radixSortOnesweepBlockSize = 384;

//! \brief Number of elements processed by one thread in one tile of
//! \ref radixSortOnesweepKernel.
//!
//! For values of at most 4 bytes the items fill the staging tile to about
//! 24 KiB of shared memory, which keeps three blocks resident on a streaming
//! multiprocessor. On HIP the 8-byte values use 8 items per thread: their
//! 24 KiB staging tiles keep three blocks resident as well, while the 16-item
//! tiles halve the block parallelism and measured slower on wave32 GPUs
//! (gfx1100). CUDA keeps 16 items for both widths.
template< typename Value >
constexpr int radixSortOnesweepItemsPerThread =
#if defined( __HIP__ )
   ( sizeof( Value ) <= 4 ) ? 16 : 8;
#else
   16;
#endif

//! \brief Number of elements processed by one tile of
//! \ref radixSortOnesweepKernel (6,144 elements, or 3,072 for the 8-item
//! tiles of 8-byte values on HIP).
template< typename Value >
constexpr int radixSortOnesweepTileSize = radixSortOnesweepBlockSize * radixSortOnesweepItemsPerThread< Value >;

//! \brief Number of threads per block in the medium-tile configuration of
//! \ref radixSortOnesweepKernel.
constexpr int radixSortOnesweepMediumBlockSize = 512;

//! \brief Number of elements processed by one thread in the medium-tile
//! configuration of \ref radixSortOnesweepKernel.
constexpr int radixSortOnesweepMediumItemsPerThread = 8;

//! \brief Number of elements in one medium tile of \ref radixSortOnesweepKernel.
constexpr int radixSortOnesweepMediumTileSize = radixSortOnesweepMediumBlockSize * radixSortOnesweepMediumItemsPerThread;

/**
 * \brief Big-tile configuration of \ref radixSortOnesweepKernel on wave64
 * devices (gfx8/gfx9).
 *
 * The wave32 big configuration uses 384 threads with 16 items per thread.
 * Its 24 KiB staging tile for 4-byte values keeps three blocks resident on
 * a wave32 multiprocessor, but leaves room for only one block in the 64 KiB
 * shared memory of a gfx90a compute unit. The 8-byte values are staged in
 * chunks, so their larger tiles do not have this shared-memory footprint.
 * The wave64 configuration uses 1024 threads with 12 items for 4-byte values
 * and 8 items for 8-byte values (two resident blocks with 32 waves when the
 * registers allow it) and keeps the 384 x 8 configuration for the remaining
 * types.
 *
 * The wave64 kernels are dispatched only on wave64 devices, but every build
 * instantiates the same template. The host selects the tile size from the
 * runtime warp size, so the wave32 dispatch (CUDA and gfx10+) never chooses
 * these kernels: the CUDA instantiations use 512 threads to stay within the
 * static shared-memory limits, while the HIP instantiations use 1024 threads
 * on every target (the chunked staging keeps them within the limits even
 * where they are never dispatched).
 */
template< typename Value >
constexpr int
radixSortOnesweepWave64BigBlockSize()
{
   if constexpr( sizeof( Value ) == 4 || sizeof( Value ) == 8 )
      return ( Backend::getMaxWarpSize() == 64 ) ? 1024 : 512;
   else
      return 384;
}

template< typename Value >
constexpr int
radixSortOnesweepWave64BigItemsPerThread()
{
   if constexpr( sizeof( Value ) == 4 )
      return 12;
   else if constexpr( sizeof( Value ) == 8 )
      return 8;
   else
      return 16;
}

template< typename Value >
constexpr int radixSortOnesweepWave64BigTileSize =
   radixSortOnesweepWave64BigBlockSize< Value >() * radixSortOnesweepWave64BigItemsPerThread< Value >();

/**
 * \brief Array size threshold below which the wave64 sweep uses medium tiles.
 *
 * The 4,096-element medium tiles (512 threads, 8 items) keep two blocks
 * resident on gfx90a and win over the big configuration up to about 8M
 * 4-byte elements; 8-byte values switch at the wave32 threshold.
 */
template< typename Value >
constexpr int radixSortOnesweepWave64MediumTileLimit = ( sizeof( Value ) == 4 ) ? ( 1 << 23 ) : ( 1 << 18 );
/**
 * \brief Array size threshold below which the sweep uses the small tile
 * configuration of the histogram and single-tile kernels
 * (\ref radixSortTileSize).
 *
 * The 2,048-element tiles maximize block parallelism at small sizes. Above
 * this threshold, the 4,096-element medium tiles reduce the per-tile ranking
 * and look-back costs without an occupancy regression. The measured crossover
 * is at about 100,000 elements for values of at most four bytes, but between
 * 150,000 and 175,000 elements for eight-byte values.
 */
template< typename Value >
constexpr int radixSortOnesweepSmallTileLimit = ( sizeof( Value ) <= 4 ) ? 100000 : 160000;

/**
 * \brief Array size threshold below which the sweep uses medium tiles.
 *
 * Above this threshold, the deeper ranking phases of the big configuration
 * are amortized over enough elements to outweigh its lower block parallelism.
 * On HIP the 8-byte values switch at the same threshold as the 4-byte ones:
 * with the 8-item big tiles of the HIP path the big configuration wins from
 * 2^18 elements up, while the 4,096-element medium tiles win in between. CUDA
 * keeps the 8-byte medium configuration up to 2^23 elements, where its 16-item
 * big tiles are efficient only once the grid is large enough to amortize the
 * lower occupancy.
 */
template< typename Value >
constexpr int radixSortOnesweepMediumTileLimit =
#if defined( __HIP__ )
   1 << 18;
#else
   ( sizeof( Value ) == 8 ) ? ( 1 << 23 ) : ( 1 << 18 );
#endif

//! \brief Number of elements processed by one tile of
//! \ref radixSortOnesweepKernel for the given array size and wavefront width.
template< typename Value, typename Index >
constexpr Index
radixSortOnesweepTileSizeFor( const Index n, const int waveSize )
{
   if( n <= static_cast< Index >( radixSortOnesweepSmallTileLimit< Value > ) )
      return static_cast< Index >( radixSortTileSize );
   if( waveSize == 64 ) {
      if( n <= static_cast< Index >( radixSortOnesweepWave64MediumTileLimit< Value > ) )
         return static_cast< Index >( radixSortOnesweepMediumTileSize );
      return static_cast< Index >( radixSortOnesweepWave64BigTileSize< Value > );
   }
   if( n <= static_cast< Index >( radixSortOnesweepMediumTileLimit< Value > ) )
      return static_cast< Index >( radixSortOnesweepMediumTileSize );
   return static_cast< Index >( radixSortOnesweepTileSize< Value > );
}

//! \brief Array size threshold below which the tile status regions of all
//! passes are zeroed by a single upfront fill.
//!
//! The aggregated fill replaces one fill launch per pass, but it pays off
//! only while the sweeps' streaming traffic between the fill and the last
//! pass stays small enough for the zeroed regions to stay cache-hot (at
//! about 2^22 elements on the current GPUs); larger sorts share the first
//! region and zero it right before each sweep (see \ref radixSort).
constexpr int radixSortAggregatedFillLimit = 1 << 22;

//! \brief Tells whether the radix sort driver zeroes the metadata buffers
//! (the digit base offsets and the pass flags) together with the needed
//! prefix of the tile status counters by a single fused fill kernel.
//!
//! The fused fill replaces the separate fill of the digit base offsets and
//! the (aggregated or first-region) fill of the tile status counters, which
//! removes one kernel launch - one node of the captured graph - from every
//! sort. The switch exists for A/B measurements of the fusion.
#if ! defined( TNL_RADIX_SORT_FUSED_SMALL_BUFFER_FILL )
   #define TNL_RADIX_SORT_FUSED_SMALL_BUFFER_FILL 1
#endif

//! \brief Tells whether the total histogram kernel also processes the
//! histograms (the exclusive scans, the skip flags and the buffer
//! parities) in its last finishing block, replacing the separate
//! \ref radixSortProcessHistogramsKernel launch.
//!
//! The blocks of the total histogram synchronize through a ticket counter
//! (an extra slot of the pass flags zeroed by the driver's fill): the last
//! block to finish the global accumulation sees the final histograms and
//! performs the processing, which removes one kernel launch - one node of
//! the captured graph - from every sort. The switch exists for A/B
//! measurements of the fusion.
#if ! defined( TNL_RADIX_SORT_FUSED_HISTOGRAMS )
   #define TNL_RADIX_SORT_FUSED_HISTOGRAMS 1
#endif

//! \brief Array size threshold below which the sorts replay their captured
//! kernel launch sequence through a cached CUDA/HIP graph.
//!
//! Replaying the launch sequence removes the host-side launch overhead,
//! which is exposed only while the kernels are so short that the device
//! drains the launch queue faster than the host fills it. Once the kernels
//! are long enough, the host issues the whole sequence before the device
//! runs out of queued work, so the direct launches hide their own overhead
//! while the replayed graph still pays the device-side node scheduling
//! between the kernels (measured at about 2% at one million elements). The
//! limit is set below the regression - the largest measured winning size
//! was 100k elements.
constexpr int radixSortGraphLimit = 1 << 19;

/**
 * \brief Default maximum input-plus-auxiliary working set for the deferred
 * lookback, used for devices without a measured entry in
 * \ref radixSortDeferredLookbackLimit.
 *
 * The value was measured on GPUs whose last-level cache holds 64 MiB (RTX
 * 5080, Radeon RX 7900 GRE with its Infinity Cache). It is a tuning
 * candidate, not a hardware capacity.
 */
constexpr std::size_t radixSortDeferredLookbackDefaultLimit = 64 * 1024 * 1024;

#if defined( __CUDACC__ )

/**
 * \brief Returns the maximum input-plus-auxiliary working set for which the
 * radix sort defers the decoupled lookback past the staging on the given
 * CUDA device.
 *
 * Deferring the lookback past staging hides the predecessor-prefix latency
 * behind the staging traffic while the working set stays cache-resident.
 * Above the limit, the early-lookback path publishes the tile prefixes
 * before staging to avoid exposing the prefix dependency in the DRAM-bound
 * regime. The limit is a measured tuning quantity per GPU architecture
 * family (the fallback for unlisted families is
 * \ref radixSortDeferredLookbackDefaultLimit):
 *
 * - compute capability 7.5 (Turing, measured on RTX 2070 SUPER): the
 *   deferred placement is never slower and up to 5% faster than the early
 *   one for working sets of 2-384 MiB across the value types, with the
 *   advantage growing with the size, so the deferred placement is never
 *   abandoned;
 * - compute capability 8.6 (GA10x, measured on RTX 3060): the early
 *   placement wins robustly for 4-byte values from 8 MiB working sets (about
 *   2% for floats), while 8-byte values prefer the deferred placement
 *   throughout, so the limit is set to the 4-byte crossing of 8 MiB;
 * - compute capability 12.0 (Blackwell, measured on RTX 5080 and RTX
 *   5060 Ti): the boundary is the L2 size on the 64 MiB-L2 RTX 5080;
 *   the 32 MiB-L2 RTX 5060 Ti uses 36 MiB because deferred lookback
 *   still wins for floats there, while doubles prefer the early
 *   placement at 40 MiB and integers are tied around the transition;
 * - other devices keep the default limit.
 *
 * The result is cached per device, so the host predicate of
 * \ref radixSortLaunchSequence stays O(1) and free of driver calls after
 * the first sort on the device. The one-time property query is valid also
 * inside CUDA graph capture: it allocates nothing and enqueues no work on
 * the stream, like the multiprocessor-count query of the launch sequence.
 */
inline std::size_t
radixSortDeferredLookbackLimit( int device )
{
   static std::mutex mutex;
   static std::map< int, std::size_t > limits;
   std::scoped_lock< std::mutex > lock( mutex );
   if( auto it = limits.find( device ); it != limits.end() )
      return it->second;
   cudaDeviceProp properties{};
   TNL_BACKEND_SAFE_CALL( cudaGetDeviceProperties( &properties, device ) );
   std::size_t limit = radixSortDeferredLookbackDefaultLimit;
   if( properties.major == 7 && properties.minor == 5 ) {
      // Turing: deferred measured at least as fast as the early placement
      // for working sets of up to 384 MiB (96x the 4 MiB L2 of the RTX 2070)
      limit = SIZE_MAX;
   }
   else if( properties.major == 8 && properties.minor == 6 ) {
      // GA10x: early wins robustly for 4-byte values from 8 MiB (about 2%
      // for floats on the RTX 3060 with a 2.25 MiB L2); 8-byte values keep
      // the deferred placement throughout
      limit = 8 * 1024 * 1024;
   }
   else if( properties.major == 12 ) {
      // Blackwell: the measured 32 MiB-L2 RTX 5060 Ti has a mixed transition
      // between 32 and 40 MiB; 36 MiB is the best common limit. The measured
      // 64 MiB-L2 RTX 5080 switches element-exactly at its L2 size.
      if( properties.l2CacheSize == 32 * 1024 * 1024 )
         limit = 36 * 1024 * 1024;
      else
         limit = properties.l2CacheSize != 0 ? properties.l2CacheSize : radixSortDeferredLookbackDefaultLimit;
   }
   limits.emplace( device, limit );
   return limit;
}

#else

inline std::size_t
radixSortDeferredLookbackLimit( int device )
{
   // the HIP path keeps the placement measured on the Radeon RX 7900 GRE
   // (the 64 MiB boundary of its 64 MiB Infinity Cache): the CUDA
   // measurements above do not transfer to the AMD cache hierarchy with a
   // separate L3
   (void) device;
   return SIZE_MAX;
}

#endif

//! \brief Maximum array size for programmatic dependent launches.
//!
//! Small sorts can hide launch latency and drain their short grids together;
//! larger sorts already hide host launch submission behind device execution.
//! The limit matches CUB's radix-sort policy and avoids deeply nesting
//! dependent grids for very large inputs.
constexpr int radixSortPdlLimit = 1 << 24;

/**
 * \brief Compile-time switch of the block-sort + merge path for small
 * arrays (see \ref radixSortBlockSortKernel).
 *
 * When enabled, arrays of at most the host-side limit of the path are sorted
 * by a single block-sort kernel (each block sorts its slice of the input
 * fully in shared memory, reusing the body of \ref radixSortSingleTileKernel)
 * followed by `ceil(log2(numBlocks))` merge kernels which merge the adjacent
 * sorted blocks by a one-sided rank search per item. This is the algorithm family
 * rocPRIM and hipcub use at small sizes (their device radix sort runs a
 * block sort over 1024-key blocks followed by log-merges there), while the
 * onesweep driver pays its histogram, lookback and per-pass machinery best
 * at larger sizes. The block-sort + merge sequence uses no fills, no global
 * histograms, no lookback and no copy-back kernel, and its buffer
 * assignment is host-known, so it stays graph-capturable like the sweep
 * sequence. The switch is on by default: the campaigns measured it as a
 * win on both backends below the per-backend size limit (see \ref
 * radixSortBlockMergeSmallLimit); pass
 * `-DTNL_RADIX_SORT_BLOCK_MERGE_SMALL=0` to disable it for A/B
 * measurements.
 */
#if ! defined( TNL_RADIX_SORT_BLOCK_MERGE_SMALL )
   #define TNL_RADIX_SORT_BLOCK_MERGE_SMALL 1
#endif

/**
 * \brief Number of elements per thread of the block-sort kernel of the
 * block-sort + merge path.
 *
 * The capacity of one block-sort kernel block is
 * `radixSortBlockSize * radixSortBlockMergeSmallItemsPerThread< Value >`
 * elements (2,048 with 8 items, 1,024 with 4 items matching the rocPRIM
 * block-sort geometry, 512 with 2 items). The constant is macro-overridable
 * so that the block capacities can be A/B-measured without editing the
 * source. One-byte values always keep 8 items per thread: the 256 x 4
 * instantiation of the shared \ref radixSortBlockSortBody with one-byte
 * values fails to assemble on Blackwell (sm_120 and later) when the whole
 * program is compiled in one pass (`ptxas` reports a register-allocation
 * failure with `--extended-lambda` and without `-rdc=true`, CUDA 13.5),
 * so their one-block case is exactly the single-tile path and the merge
 * path sorts 2,048-element blocks. The constant must stay at most \ref
 * radixSortItemsPerThread so that the single-tile path keeps covering the
 * one-block case of the full capacity (see \ref radixSortImpl).
 */
#if ! defined( TNL_RADIX_SORT_SMALL_ITEMS_PER_THREAD )
   #define TNL_RADIX_SORT_SMALL_ITEMS_PER_THREAD 4
#endif

//! \brief Capacity of one block of the block-sort kernel, in elements.
template< typename Value >
constexpr int radixSortBlockMergeSmallItemsPerThread =
   ( sizeof( Value ) == 1 ) ? radixSortItemsPerThread : TNL_RADIX_SORT_SMALL_ITEMS_PER_THREAD;

static_assert(
   TNL_RADIX_SORT_SMALL_ITEMS_PER_THREAD <= radixSortItemsPerThread,
   "TNL_RADIX_SORT_SMALL_ITEMS_PER_THREAD must stay at most radixSortItemsPerThread" );

/**
 * \brief Number of merged items per thread of the merge kernel of the
 * block-sort + merge path.
 *
 * The merge tile of one block is
 * `radixSortBlockSize * radixSortBlockMergeSmallMergeItemsPerThread`
 * items; it must divide the block-sort capacity of every value width
 * (see \ref radixSortBlockSortKernel), so the merge kernel's tiles never
 * cross a merge-unit boundary. The constant is macro-overridable for A/B
 * measurements (1 matches the rocPRIM merge geometry of one key per
 * thread).
 */
#if ! defined( TNL_RADIX_SORT_SMALL_MERGE_ITEMS_PER_THREAD )
   #define TNL_RADIX_SORT_SMALL_MERGE_ITEMS_PER_THREAD 1
#endif

constexpr int radixSortBlockMergeSmallMergeItemsPerThread = TNL_RADIX_SORT_SMALL_MERGE_ITEMS_PER_THREAD;

static_assert( TNL_RADIX_SORT_SMALL_ITEMS_PER_THREAD > 0, "the block-sort capacity must be positive" );
static_assert( radixSortBlockMergeSmallMergeItemsPerThread > 0, "the merge tile must be positive" );
static_assert(
   TNL_RADIX_SORT_SMALL_ITEMS_PER_THREAD % radixSortBlockMergeSmallMergeItemsPerThread == 0,
   "the merge tile must divide the block-sort capacity" );
static_assert(
   radixSortItemsPerThread % radixSortBlockMergeSmallMergeItemsPerThread == 0,
   "the merge tile must divide the one-byte block-sort capacity" );

/**
 * \brief Maximum array size sorted by the block-sort + merge path.
 *
 * The path pays one block-sort kernel plus `ceil(log2(numBlocks))` merge
 * kernels with no fills and no histograms, which wins against the onesweep
 * driver's fixed per-sort cost while the number of merge passes stays
 * small; at larger sizes the onesweep's single pass per radix digit wins
 * (rocPRIM switches away from the block-sort + merge family at about the
 * same size). The limit is a measured crossover quantity per backend
 * (interleaved A/B campaigns against the 2026-11-27 configuration, the
 * in-invocation rocPRIM/CUB controls, medians over 5 reps, see
 * `benchmark-results/block-merge-small-sort-2026-11-28/report.md`):
 *
 * - HIP gfx1100: the path wins up to 10,000 elements (int 0.750, float
 *   0.972, double 0.767 ratios to the 7-node sweep sequence) and is
 *   mixed at 32,768 (int 0.992, float 1.208, double 0.885), so the limit
 *   keeps the 5-dispatch structure of the last fully-winning size
 *   (16,384 elements sort in 16 blocks with 4 merges, like 10,000 in 10
 *   blocks with 4 merges);
 * - CUDA sm_120: the path wins up to 4,096 elements (0.855 / 0.862 /
 *   0.775) and regresses from 10,000 up (1.181 / 1.180 / 1.054; the
 *   onesweep baseline is PDL-overlapped there while the merge passes
 *   cannot overlap), so the limit is the last winning size.
 *
 * The constant follows the same per-backend pattern as
 * \ref radixSortDeferredLookbackLimit: the host dispatch code is compiled
 * by nvcc with `__CUDACC__` defined and by hipcc without it.
 */
#if defined( __CUDACC__ )
constexpr int radixSortBlockMergeSmallLimit = 4096;
#else
constexpr int radixSortBlockMergeSmallLimit = 16384;
#endif

#if ! defined( __CUDACC__ )
//! \brief Maximum array size sorted by the block-sort + merge path on wave64
//! devices (measured on gfx90a, where the path stays ahead of the sweep up
//! to 131,072 elements).
constexpr int radixSortBlockMergeSmallWave64Limit = 131072;

/**
 * \brief Maximum array size sorted by the block-sort + merge path for 8-byte
 * values on wave32 HIP devices.
 *
 * The sweep's 2,048-element small tiles spread a 32k-64k 8-byte sort over
 * only 16-32 blocks, a fraction of the CUs of gfx1100, and the lookback-bound
 * sweeps do not get faster with narrower tiles. The block-sort + merge path
 * keeps 32-64 blocks busy there and measured faster for doubles (0.885 at
 * 32,768 elements), while the 4-byte paths keep the lower limit (the merge
 * path regresses for floats at 32,768).
 */
constexpr int radixSortBlockMergeSmallWave32Byte8Limit = 131072;
#endif

//! \brief Returns the block-sort + merge size limit for the given wavefront
//! width, keeping the wave32 limits of \ref radixSortBlockMergeSmallLimit.
constexpr int
radixSortBlockMergeSmallLimitFor( const int waveSize )
{
#if defined( __CUDACC__ )
   (void) waveSize;
   return radixSortBlockMergeSmallLimit;
#else
   return waveSize == 64 ? radixSortBlockMergeSmallWave64Limit : radixSortBlockMergeSmallLimit;
#endif
}

//! \brief Tells whether the wave64 block-sort + merge path is used for the
//! given value type and array size. Only the 4- and 8-byte paths are tuned
//! for wave64; the other value types keep their wave32-style dispatch.
template< typename Value, typename Index >
constexpr bool
radixSortUseWave64BlockMerge( const Index n, const int waveSize )
{
   return waveSize == 64 && ( sizeof( Value ) == 4 || sizeof( Value ) == 8 )
       && n <= static_cast< Index >( radixSortBlockMergeSmallLimitFor( waveSize ) );
}

//! \brief Returns the number of merge passes of the block-sort + merge path
//! with the given number of sorted blocks.
template< typename Index >
constexpr int
radixSortBlockMergePasses( const Index blocks )
{
   int passes = 0;
   for( Index covered = 1; covered < blocks; covered *= 2 )
      ++passes;
   return passes;
}

//! \brief Returns the block-sort + merge size limit of the wave32 path for
//! the given value type.
template< typename Value >
constexpr int
radixSortBlockMergeSmallWave32Limit()
{
#if defined( __CUDACC__ )
   return radixSortBlockMergeSmallLimit;
#else
   if constexpr( sizeof( Value ) == 8 )
      return radixSortBlockMergeSmallWave32Byte8Limit;
   else
      return radixSortBlockMergeSmallLimit;
#endif
}

// the per-digit kernels are launched with one thread per bucket (see the
// comment on radixSortBlockSize)
static_assert( radixSortBlockSize == radixSortBuckets, "radixSortBlockSize must be equal to radixSortBuckets" );

//! \brief Trait telling if the type is a specialization of `std::less`.
template< typename T >
struct is_std_less : std::false_type
{};

template< typename T >
struct is_std_less< std::less< T > > : std::true_type
{};

//! \brief Shortcut for \ref is_std_less<T>::value.
template< typename T >
inline constexpr bool is_std_less_v = is_std_less< T >::value;

//! \brief Trait telling if the type is a specialization of `std::greater`.
template< typename T >
struct is_std_greater : std::false_type
{};

template< typename T >
struct is_std_greater< std::greater< T > > : std::true_type
{};

//! \brief Shortcut for \ref is_std_greater<T>::value.
template< typename T >
inline constexpr bool is_std_greater_v = is_std_greater< T >::value;

/**
 * \brief Type of the radix sort key for the given value type.
 *
 * The key is an unsigned integer wide enough to hold all bytes of the value.
 */
template< typename Value >
using RadixSortKey = std::conditional_t< ( sizeof( Value ) > 4 ), std::uint64_t, std::uint32_t >;

/**
 * \brief Maps a value to an order-preserving unsigned sort key.
 *
 * The mapping has the property that for any values `a < b` the keys satisfy
 * `key( a ) < key( b )`:
 *
 * - unsigned values are used as they are,
 * - signed values have the sign bit flipped,
 *   which maps negative values below non-negative values,
 * - floating-point values are bit-cast to an unsigned key and the bits of
 *   negative values are inverted while non-negative values get the sign bit
 *   set, which orders negative values (including infinities) below positive
 *   values in the correct order.
 *
 * The function is `__cuda_callable__` so that it can be used in device code.
 */
template< typename Value >
__cuda_callable__
RadixSortKey< Value >
valueToRadixSortKey( const Value& value )
{
   using Key = RadixSortKey< Value >;
   Key key = 0;
   const auto* bytes = reinterpret_cast< const unsigned char* >( &value );
   unsigned shift = 0;
   for( const unsigned char* byte = bytes; byte < bytes + sizeof( Value ); ++byte ) {
      key |= static_cast< Key >( *byte ) << shift;
      shift += 8;
   }
   if constexpr( std::is_floating_point_v< Value > ) {
      constexpr Key signBit = Key( 1 ) << ( 8 * sizeof( Value ) - 1 );
      if( key & signBit )
         key = ~key;
      else
         key |= signBit;
   }
   else if constexpr( std::is_signed_v< Value > ) {
      key ^= Key( 1 ) << ( 8 * sizeof( Value ) - 1 );
   }
   return key;
}

/**
 * \brief Returns the radix sort key of the value, inverted for the
 * descending order.
 */
template< typename Value, bool descending >
__cuda_callable__
RadixSortKey< Value >
radixSortKey( const Value& value )
{
   auto key = valueToRadixSortKey( value );
   if constexpr( descending )
      key = ~key;
   return key;
}

/**
 * \brief Maps a radix sort key back to the value it was computed from,
 * i.e. the inverse of \ref radixSortKey.
 *
 * The order-preserving key mapping of \ref valueToRadixSortKey is a
 * bijection on the bit patterns of the value, so the round trip through
 * the key is exact - in particular the payload bits of floating-point
 * NaNs and the bit patterns of both zeros are recovered unchanged. The
 * function is `__cuda_callable__` so that it can be used in device code.
 *
 * \param key is the radix sort key to map back, as produced by
 *            \ref radixSortKey with the same \p descending.
 * \tparam descending tells whether the key was inverted for the
 *                    descending order.
 */
template< typename Value, bool descending >
__cuda_callable__
Value
radixSortKeyValue( RadixSortKey< Value > key )
{
   using Key = RadixSortKey< Value >;
   if constexpr( descending )
      key = ~key;
   Key bits = key;
   if constexpr( std::is_floating_point_v< Value > ) {
      constexpr Key signBit = Key( 1 ) << ( 8 * sizeof( Value ) - 1 );
      bits = ( key & signBit ) ? ( key ^ signBit ) : ~key;
   }
   else if constexpr( std::is_signed_v< Value > ) {
      bits = key ^ ( Key( 1 ) << ( 8 * sizeof( Value ) - 1 ) );
   }
   // the byte-wise store mirrors the byte-wise assembly of
   // valueToRadixSortKey: like it, it relies on the little-endian byte order
   // of the GPUs (the value's bytes are the low bytes of the key)
   Value value;
   auto* bytes = reinterpret_cast< unsigned char* >( &value );
   for( int byte = 0; byte < static_cast< int >( sizeof( Value ) ); byte++ )
      bytes[ byte ] = static_cast< unsigned char >( ( bits >> ( 8 * byte ) ) & 0xFF );
   return value;
}

/**
 * \brief Extracts the digit of the sort key for the given pass.
 *
 * When `descending` is true, the key is inverted so that the ascending
 * radix sort of the inverted keys produces descending order.
 *
 * \param value is the value to extract the digit from.
 * \param pass is the index of the radix sort pass, from 0 (least significant
 *            digit) to `sizeof( Value ) - 1`.
 */
template< typename Value, bool descending >
__cuda_callable__
unsigned
radixSortDigit( const Value& value, int pass )
{
   const auto key = radixSortKey< Value, descending >( value );
   return static_cast< unsigned >( key >> ( radixSortBits * pass ) ) & ( radixSortBuckets - 1 );
}

#if defined( __CUDACC__ ) || defined( __HIP__ )

//! \brief Type of the warp synchronization mask, following
//! \ref Backend::getWarpFullMask (32-bit on CUDA, 64-bit on HIP).
using RadixSortWarpMask = decltype( Backend::getWarpFullMask() );

/**
 * \brief Counts the set bits in a warp synchronization mask.
 */
[[nodiscard]] __device__
__forceinline__ int
radixSortPopcount( RadixSortWarpMask mask )
{
   if constexpr( sizeof( RadixSortWarpMask ) == 4 )
      return __popc( mask );
   else
      return __popcll( mask );
}

/**
 * \brief Returns the number of set bits below the calling lane in a warp mask.
 *
 * On HIP the count is computed by the `mbcnt` instructions, which directly
 * count the bits below the lane; on CUDA it falls back to a masked popcount.
 */
[[nodiscard]] __device__
__forceinline__ int
radixSortLaneRank( RadixSortWarpMask mask, int lane )
{
   #if defined( __HIP__ )
   int count = __builtin_amdgcn_mbcnt_lo( static_cast< unsigned int >( mask ), 0 );
   if constexpr( sizeof( RadixSortWarpMask ) == 8 )
      count = __builtin_amdgcn_mbcnt_hi( static_cast< unsigned int >( mask >> 32 ), count );
   return count;
   #else
   const RadixSortWarpMask laneMaskLt = ( static_cast< RadixSortWarpMask >( 1 ) << lane ) - 1;
   return radixSortPopcount( mask & laneMaskLt );
   #endif
}

/**
 * \brief Returns the mask of the lanes holding the same label as the calling
 * lane, i.e. the equivalent of `__match_any_sync` invoked with the full warp
 * mask.
 *
 * On CUDA, the match is computed by a sequence of `radixSortBits` warp
 * ballots, one per bit of the label, instead of the native match intrinsic:
 * the native `match.any.sync` instruction has a long dependent latency which
 * stalls the instruction issue of the re-ranking loop of
 * \ref radixSortOnesweepKernel (it was measured as the dominant bottleneck
 * of the sweep kernel), while the ballot sequence interleaves with the
 * surrounding instructions much better. This is the same trade-off made by
 * CUB's warp matcher (`cub/util_ptx.cuh`). On HIP the ballot sequence is used
 * as well: on RDNA3 the native intrinsic is emulated in software with a
 * dependent readfirstlane loop. The masked overload of
 * \ref radixSortWarpMatchAny uses the same sequence for partial warps.
 *
 * All lanes of the warp must participate in the call - the binning kernel
 * pads the partial tiles so that its warp collectives always run on full
 * warps (see \ref radixSortOnesweepKernel).
 *
 * \param label is the label whose equal-lane peers are searched for; only
 *              the low `radixSortBits` bits are significant.
 */
[[nodiscard]] __device__
__forceinline__ RadixSortWarpMask
radixSortWarpMatchAny( unsigned int label )
{
   #if defined( __CUDACC__ )
   RadixSortWarpMask match = 0;
   #pragma unroll
   for( int bit = 0; bit < radixSortBits; bit++ ) {
      unsigned int mask;
      const unsigned int currentBit = 1U << bit;
      asm(
         "{\n"
         "   .reg .pred p;\n"
         "   and.b32 %0, %1, %2;\n"
         "   setp.ne.u32 p, %0, 0;\n"
         "   vote.ballot.sync.b32 %0, p, 0xffffffff;\n"
         "   @!p not.b32 %0, %0;\n"
         "}\n"
         : "=r"( mask )
         : "r"( label ), "r"( currentBit ) );
      if( bit == 0 )
         match = mask;
      else
         match &= mask;
   }
   return match;
   #elif defined( __HIP__ )
   const auto fullMask = Backend::getWarpFullMask();
   auto match = fullMask;
   #pragma unroll
   for( int bit = 0; bit < radixSortBits; bit++ ) {
      const bool p = ( label & ( 1U << bit ) ) != 0;
      const auto peers = __ballot_sync( fullMask, p );
      match &= p ? peers : ~peers;
   }
   return match & fullMask;
   #endif
}

/**
 * \brief Masked variant of \ref radixSortWarpMatchAny for warps that may be
 * partial.
 *
 * The lanes named by \p activeMask may be any subset of the warp: the lanes
 * outside the mask do not participate in the collectives and may even skip
 * the call. Like the full-warp helper, the match is computed by a sequence of
 * `radixSortBits` warp ballots; the member mask is passed as a register
 * operand instead of the immediate used for full warps.
 *
 * \param activeMask is the mask of the lanes participating in the match.
 * \param label is the label whose equal-lane peers are searched for; only
 *              the low `radixSortBits` bits are significant.
 */
[[nodiscard]] __device__
__forceinline__ RadixSortWarpMask
radixSortWarpMatchAny( RadixSortWarpMask activeMask, unsigned int label )
{
   #if defined( __CUDACC__ )
   RadixSortWarpMask match = activeMask;
   #pragma unroll
   for( int bit = 0; bit < radixSortBits; bit++ ) {
      unsigned int peers;
      const unsigned int currentBit = 1U << bit;
      asm(
         "{\n"
         "   .reg .pred p;\n"
         "   and.b32 %0, %1, %2;\n"
         "   setp.ne.u32 p, %0, 0;\n"
         "   vote.ballot.sync.b32 %0, p, %3;\n"
         "   @!p not.b32 %0, %0;\n"
         "}\n"
         : "=r"( peers )
         : "r"( label ), "r"( currentBit ), "r"( static_cast< unsigned int >( activeMask ) ) );
      match &= peers;
   }
   #else
   RadixSortWarpMask match = activeMask;
   #pragma unroll
   for( int bit = 0; bit < radixSortBits; bit++ ) {
      const bool p = ( label & ( 1U << bit ) ) != 0;
      const auto peers = __ballot_sync( activeMask, static_cast< int >( p ) );
      match &= p ? peers : ~peers;
   }
   #endif
   return match & activeMask;
}

/**
 * \brief Returns the index of the lowest set bit of a warp synchronization
 * mask (-1 when the mask is empty).
 */
[[nodiscard]] __device__
__forceinline__ int
radixSortWarpFirstLane( RadixSortWarpMask mask )
{
   if constexpr( sizeof( RadixSortWarpMask ) == 4 )
      return __ffs( static_cast< int >( mask ) ) - 1;
   else
      return __ffsll( static_cast< long long >( mask ) ) - 1;
}

/**
 * \brief Atomically adds `count` to the 16-bit counter of the given digit
 * packed with another digit's counter in a 32-bit shared word, and returns
 * the previous value of the digit's counter.
 *
 * The counters of each (warp, digit) pair are packed two per 32-bit
 * word, which halves the shared-memory footprint of the rank counters of
 * \ref radixSortOnesweepKernel and is what allows three thread blocks to
 * stay resident on a streaming multiprocessor. Neither half of a word can
 * overflow 16 bits (a digit's count and running offset stay below the tile
 * size of the sweep), so a shifted 32-bit atomic addition never carries
 * into the other half. On devices without a 16-bit shared-memory atomic add
 * (that is, on all of them) this is also the only portable formulation.
 *
 * \param packedCounters points to the shared word holding the digit's
 *                       counter in its `16 * (digit & 1)`-shifted half.
 * \param digit is the digit whose counter is incremented.
 * \param count is the increment (at most the warp size).
 */
[[nodiscard]] __device__
__forceinline__ unsigned int
radixSortPackedCounterAdd( unsigned int* packedCounters, unsigned int digit, unsigned int count )
{
   const unsigned int shift = 16U * ( digit & 1U );
   return ( atomicAdd( packedCounters, count << shift ) >> shift ) & 0xFFFFU;
}

#endif

/**
 * \brief Returns the value used to fill the rounded-up rounds of partial
 * tiles in \ref radixSortOnesweepKernel.
 *
 * The staged positions of the padded lanes are forced to the last bucket
 * during the ranking, so the padding value is never written to the sorted
 * array; any value with an in-range digit would work, and a NaN is used for
 * floating-point types because its raw bytes mark it clearly as never
 * touched when it does leak into observability during debugging.
 */
template< typename Value, bool descending >
__cuda_callable__
Value
radixSortPaddingValue()
{
   if constexpr( std::is_floating_point_v< Value > ) {
      // ascending: key of all ones comes from bits 0x7FF...F (a positive
      // NaN); descending: a key of zero comes from bits of all ones (a
      // negative NaN, inverted to zero by the key mapping)
#if defined( __CUDA_ARCH__ ) || defined( __HIP__ )
      if constexpr( sizeof( Value ) == 4 )
         return __uint_as_float( descending ? 0xFFFFFFFFU : 0x7FFFFFFFU );
      else
         return __longlong_as_double(
            descending ? static_cast< long long >( 0xFFFFFFFFFFFFFFFFULL )
                       : static_cast< long long >( 0x7FFFFFFFFFFFFFFFULL ) );
#else
      using Key = RadixSortKey< Value >;
      constexpr Key signBit = Key( 1 ) << ( 8 * sizeof( Value ) - 1 );
      const Key bits = descending ? ~Key( 0 ) : ( ~Key( 0 ) & ~signBit );
      unsigned char raw[ sizeof( Value ) ];
      for( int byte = 0; byte < static_cast< int >( sizeof( Value ) ); byte++ )
         raw[ byte ] = static_cast< unsigned char >( ( bits >> ( 8 * byte ) ) & 0xFF );
      Value value;
      std::memcpy( &value, raw, sizeof( Value ) );
      return value;
#endif
   }
   else {
      using Key = RadixSortKey< Value >;
      constexpr Key signBit = Key( 1 ) << ( 8 * sizeof( Value ) - 1 );
      const Key bits = ( std::is_signed_v< Value > ? signBit : Key( 0 ) ) ^ ( descending ? Key( 0 ) : ~Key( 0 ) );
      Value value;
      auto* out = reinterpret_cast< unsigned char* >( &value );
      for( int byte = 0; byte < static_cast< int >( sizeof( Value ) ); byte++ )
         out[ byte ] = static_cast< unsigned char >( ( bits >> ( 8 * byte ) ) & 0xFF );
      return value;
   }
}

#if defined( __CUDACC__ ) || defined( __HIP__ )

/**
 * \brief Shared-memory union of the tile-local digit starts and the staging
 * tile of \ref radixSortOnesweepKernel.
 *
 * The digit starts are consumed before the staging writes, so the staging
 * tile can share their storage, keeping the block's shared memory low
 * enough for multiple resident blocks per streaming multiprocessor.
 */
template< typename Value, int blockThreads, int itemsPerThread >
union RadixSortOnesweepStage
{
   //! \brief Tile-local starts of the digit runs (`digitStarts[d]` is the
   //! number of tile items with a digit smaller than `d`).
   unsigned short digitStarts[ radixSortBuckets + 1 ];

   //! \brief Staging tile of the scattered items, grouped by digit.
   Value tile[ blockThreads * itemsPerThread ];
};

/**
 * \brief Staging tile of \ref radixSortOnesweepKernel when the tile is
 * scattered in chunks.
 *
 * The large 4-byte tiles of the wave64 sweep are staged in chunks of
 * \p elements so that the shared-memory footprint leaves room for more
 * resident blocks per multiprocessor.
 */
template< typename Value, int elements >
union RadixSortOnesweepStageChunk
{
   //! \brief Tile-local starts of the digit runs.
   unsigned short digitStarts[ radixSortBuckets + 1 ];

   //! \brief Staging chunk of the scattered items, grouped by digit.
   Value tile[ elements ];
};

#endif

#if defined( __CUDACC__ ) || defined( __HIP__ )

/**
 * \brief Atomically adds the value to the counter of any index type.
 *
 * CUDA provides 64-bit atomic addition only for `unsigned long long`, so
 * wider index types need a bit reinterpretation (the counters are always
 * non-negative).
 */
template< typename Index >
__device__
__forceinline__ void
radixSortAtomicAdd( Index* address, Index value )
{
   if constexpr( sizeof( Index ) == 8 )
      atomicAdd( reinterpret_cast< unsigned long long* >( address ), static_cast< unsigned long long >( value ) );
   else
      atomicAdd( address, value );
}

#endif

//! \brief Pass-flag value marking a skip flag not yet published by the
//! current launch of \ref radixSortProcessHistogramsKernel.
constexpr int radixSortPassPending = -1;

/**
 * \brief Kernel computing the global histograms of digit counts for all passes.
 *
 * The digit counts of each pass are independent of the order of the elements,
 * so the histograms of all passes can be computed from the input in a single
 * pass. The single-pass binning kernel (see \ref radixSortOnesweepKernel) then
 * needs only the exclusive sums of these histograms as the global base
 * offsets of the digit runs. Each block processes a cyclic sequence of tiles
 * of the input, with the items of each tile loaded into registers and
 * atomically accumulated into shared per-pass histograms, which are then
 * atomically accumulated into the global histograms.
 *
 * With \ref TNL_RADIX_SORT_FUSED_HISTOGRAMS enabled, the last block to
 * finish the global accumulation also replaces \ref
 * radixSortProcessHistogramsKernel: it exclusively scans the final
 * histograms in place, publishes the skip flags and computes the buffer
 * parities, synchronizing with the other blocks through a ticket counter.
 *
 * \param input is the view of the array to be sorted.
 * \param counts is the view of the global histograms to be filled, with the
 *               entry for the pass `p` and digit `d` stored at
 *               `counts[ p * radixSortBuckets + d ]`. It must be zeroed.
 * \param flags is the view of the pass flags; its skip slots are initialized
 *              to \ref radixSortPassPending for the processing kernel
 *              (without the fused histograms), and its extra slot
 *              `flags[ 2 * passes + 1 ]` is the zeroed ticket counter of the
 *              fused last-block hand-off.
 */
template< typename Value, typename Index, bool descending >
__global__
void
radixSortTotalHistogramKernel(
   const Containers::ArrayView< Value, Devices::GPU, Index > input,
   Containers::ArrayView< Index, Devices::GPU, Index > counts,
   Containers::ArrayView< int, Devices::GPU, Index > flags )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   Backend::triggerProgrammaticLaunchCompletion();
   constexpr int passes = static_cast< int >( sizeof( Value ) );
   // the fused last-block processing runs only for value types with at
   // most 4 passes: the sequential scan phase of the last block costs one
   // block scan per pass, which exceeds the removed kernel launch already
   // at 8 passes (measured on gfx1100 and sm_120 - see the campaign
   // report), while it is a clear win for at most 4 passes
   constexpr bool fusedHistograms = TNL_RADIX_SORT_FUSED_HISTOGRAMS != 0 && sizeof( Value ) <= 4;
   constexpr bool fusedFill = TNL_RADIX_SORT_FUSED_SMALL_BUFFER_FILL != 0;
   if constexpr( ! fusedHistograms && ! fusedFill ) {
      // the pending values distinguish this launch's skip flags from flags left
      // by a previous sort; the processing kernel starts after this whole grid
      if( blockIdx.x == 0 && static_cast< int >( threadIdx.x ) < passes )
         flags[ threadIdx.x ] = radixSortPassPending;
   }

   constexpr int itemsPerThread = radixSortItemsPerThread;
   constexpr int histogramTileSize = radixSortBlockSize * itemsPerThread;
   __shared__ unsigned int s_counts[ passes ][ radixSortBuckets ];

   for( int i = static_cast< int >( threadIdx.x ); i < passes * radixSortBuckets; i += static_cast< int >( blockDim.x ) )
      s_counts[ i / radixSortBuckets ][ i % radixSortBuckets ] = 0;
   __syncthreads();

   const Index n = input.getSize();
   // computed without rounding up to avoid overflow of the index type when
   // the array size is close to its maximum
   const Index numTiles = n / static_cast< Index >( histogramTileSize ) + static_cast< Index >( n % histogramTileSize != 0 );
   for( Index tile = static_cast< Index >( blockIdx.x ); tile < numTiles; tile += static_cast< Index >( gridDim.x ) ) {
      const Index tileBegin = tile * static_cast< Index >( histogramTileSize );
      const Index tileEnd = tileBegin + TNL::min( n - tileBegin, static_cast< Index >( histogramTileSize ) );
      const int tileSize = static_cast< int >( tileEnd - tileBegin );

      // load the items of the tile into registers (to overlap the latency);
      // the loads are addressed with 32-bit tile-relative indices from the
      // base pointer of the tile, which avoids the 64-bit address chain
      Value values[ itemsPerThread ]{};
      bool valid[ itemsPerThread ]{};
      const Value* const tileInput = input.getData() + tileBegin;
      #pragma unroll
      for( int j = 0; j < itemsPerThread; j++ ) {
         const int i = j * radixSortBlockSize + static_cast< int >( threadIdx.x );
         if( ( valid[ j ] = i < tileSize ) )
            values[ j ] = tileInput[ i ];
      }
      if( tileSize == histogramTileSize ) {
         // All lanes of the warp hold an item. When they all map to the same
         // digit of a pass (sorted data, the high bytes of any input), one
         // atomic of the whole warp replaces one atomic per lane: the
         // per-lane atomics would serialize on the single shared counter
         // and dominate the histogram of sorted-like inputs. The first item
         // probes the warp so that random inputs pay one uniformity check
         // per pass instead of one per item.
         const auto fullMask = Backend::getWarpFullMask();
         const int lane = static_cast< int >( threadIdx.x ) % Backend::getWarpSize();
         #pragma unroll
         for( int p = 0; p < passes; p++ ) {
            const unsigned int firstDig = radixSortDigit< Value, descending >( values[ 0 ], p );
            const unsigned int leaderDig = __shfl_sync( fullMask, firstDig, 0 );
            if( __all_sync( fullMask, firstDig == leaderDig ) ) {
               bool uniform = true;
               #pragma unroll
               for( int j = 1; j < itemsPerThread; j++ ) {
                  const unsigned int dig = radixSortDigit< Value, descending >( values[ j ], p );
                  if( ! __all_sync( fullMask, dig == leaderDig ) ) {
                     uniform = false;
                     break;
                  }
               }
               if( uniform ) {
                  if( lane == 0 )
                     atomicAdd(
                        &s_counts[ p ][ leaderDig ], static_cast< unsigned int >( Backend::getWarpSize() * itemsPerThread ) );
                  continue;
               }
               // The first item was uniform but the others are not: keep the
               // per-item fast path for the remaining items.
               #pragma unroll
               for( int j = 0; j < itemsPerThread; j++ ) {  // NOLINT(modernize-loop-convert)
                  const unsigned int dig = radixSortDigit< Value, descending >( values[ j ], p );
                  const unsigned int itemLeaderDig = __shfl_sync( fullMask, dig, 0 );
                  if( __all_sync( fullMask, dig == itemLeaderDig ) ) {
                     if( lane == 0 )
                        atomicAdd( &s_counts[ p ][ itemLeaderDig ], static_cast< unsigned int >( Backend::getWarpSize() ) );
                  }
                  else {
                     atomicAdd( &s_counts[ p ][ dig ], 1U );
                  }
               }
            }
            else {
               #pragma unroll
               for( int j = 0; j < itemsPerThread; j++ )  // NOLINT(modernize-loop-convert)
                  atomicAdd( &s_counts[ p ][ radixSortDigit< Value, descending >( values[ j ], p ) ], 1U );
            }
         }
      }
      else {
         #pragma unroll
         for( int j = 0; j < itemsPerThread; j++ ) {
            if( valid[ j ] ) {
               #pragma unroll
               for( int p = 0; p < passes; p++ )
                  atomicAdd( &s_counts[ p ][ radixSortDigit< Value, descending >( values[ j ], p ) ], 1U );
            }
         }
      }
   }
   __syncthreads();

   // The input and shared histograms are independent of the zero fill, but
   // the global accumulation consumes its zeroed counters.
   Backend::gridDependencySynchronize();
   if constexpr( ! fusedHistograms && fusedFill ) {
      // the pending values distinguish this launch's skip flags from flags left
      // by a previous sort; the write follows the grid dependency
      // synchronization, so it cannot overlap the fused zero fill of the pass
      // flags (see radixSortLaunchSequence), and the processing kernel starts
      // after this whole grid
      if( blockIdx.x == 0 && static_cast< int >( threadIdx.x ) < passes )
         flags[ threadIdx.x ] = radixSortPassPending;
   }
   for( int i = static_cast< int >( threadIdx.x ); i < passes * radixSortBuckets; i += static_cast< int >( blockDim.x ) )
      radixSortAtomicAdd( &counts[ i ], static_cast< Index >( s_counts[ i / radixSortBuckets ][ i % radixSortBuckets ] ) );

   #if TNL_RADIX_SORT_FUSED_HISTOGRAMS
   if constexpr( fusedHistograms ) {
      // The last block to finish the global accumulation replaces the separate
      // histogram processing kernel (see radixSortProcessHistogramsKernel): it
      // sees the final histograms, so it scans them, detects the skippable
      // passes and computes the buffer parities itself. The blocks synchronize
      // through a ticket counter at `flags[ 2 * passes + 1 ]`, zeroed by the
      // driver's fill before the launch.
      using BlockScan =
         Algorithms::detail::GPUBlockScan< Algorithms::detail::ScanType::Exclusive, radixSortBuckets, std::plus<>, Index >;
      __shared__ bool s_isLastBlock;
      __shared__ typename BlockScan::Storage s_scanStorage;
      // release the global accumulation of this block before the ticket: each
      // thread fences its own atomics, the barriers order them before the
      // ticket of thread 0, so the ticket value proves that the counts read
      // below are final (the atomics retire at the L2 point of coherence)
      __syncthreads();
      __threadfence();
      __syncthreads();
      if( static_cast< int >( threadIdx.x ) == 0 )
         s_isLastBlock = atomicAdd( &flags[ 2 * passes + 1 ], 1 ) == static_cast< int >( gridDim.x ) - 1;
      __syncthreads();
      if( s_isLastBlock ) {
         const int digit = static_cast< int >( threadIdx.x );
         int parity = 0;
         for( int pass = 0; pass < passes; pass++ ) {
            // volatile loads bypass L1 and read the L2-final counters, like the
            // lookback of the sweep kernel
            const volatile Index* const slot = &counts[ static_cast< Index >( pass ) * radixSortBuckets + digit ];
            const Index count = *slot;
            // a single non-zero bucket means the pass maps all elements to the
            // same digit, so its sweep can be skipped
            const bool skip = __syncthreads_count( count != 0 ) == 1;
            if( digit == 0 ) {
               flags[ pass ] = static_cast< int >( skip );
               flags[ passes + pass ] = parity;
               parity ^= 1 - static_cast< int >( skip );
            }
            const Index base = BlockScan::scan( std::plus<>{}, Index( 0 ), count, digit, s_scanStorage );
            counts[ static_cast< Index >( pass ) * radixSortBuckets + digit ] = base;
         }
         if( digit == 0 )
            flags[ 2 * passes ] = parity;
      }
   }
   #endif
#endif
}

/**
 * \brief Kernel scanning the digit histograms and deriving the skippable
 * passes and the sweep buffers from them.
 *
 * The global base offsets of the digit runs are the exclusive scans of the
 * per-pass histograms. The launch uses one block of \ref radixSortBuckets
 * threads per pass, so the block-wide exclusive scans of all (at most 8)
 * passes run concurrently and are written back in place.
 *
 * A pass whose histogram consists of a single non-zero bucket maps all
 * elements to the same digit, so the stable partition of its sweep is the
 * identity permutation and the sweep can be skipped. The flags are computed
 * on the device so that the driver does not have to synchronize the host to
 * learn them: the host launches the sweeps of all passes and each sweep
 * adjusts itself (see \ref radixSortOnesweepKernel). Each block counts the
 * non-zero buckets of its pass with a block-wide reduction and publishes the
 * skip flag before starting its scan. The last block then computes the
 * running parity of the executed passes before each pass and the parity of
 * the total number of executed passes, which is a short sequential prefix.
 *
 * \param counts is the view of the digit histograms filled by
 *               \ref radixSortTotalHistogramKernel, with the entry for the
 *               pass `p` and digit `d` stored at
 *               `counts[ p * radixSortBuckets + d ]`; the raw counts are
 *               replaced by their exclusive scans in place.
 * \param flags is the view of `2 * passes + 1` integers to be written:
 *              `flags[ p ]` tells whether the pass `p` is skipped,
 *              `flags[ passes + p ]` is the parity of the number of passes
 *              executed before the pass `p`, and `flags[ 2 * passes ]` is
 *              the parity of the total number of executed passes. The skip
 *              slots must initially hold \ref radixSortPassPending.
 */
template< typename Value, typename Index >
__global__
void
radixSortProcessHistogramsKernel(
   Containers::ArrayView< Index, Devices::GPU, Index > counts,
   Containers::ArrayView< int, Devices::GPU, Index > flags )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   Backend::gridDependencySynchronize();
   Backend::triggerProgrammaticLaunchCompletion();
   constexpr int passes = static_cast< int >( sizeof( Value ) );
   // the launch uses blockDim.x == radixSortBuckets and one block per pass,
   // so each block holds one counter of its pass per thread
   using BlockScan =
      Algorithms::detail::GPUBlockScan< Algorithms::detail::ScanType::Exclusive, radixSortBuckets, std::plus<>, Index >;
   __shared__ typename BlockScan::Storage s_scanStorage;

   const int pass = static_cast< int >( blockIdx.x );
   const int digit = static_cast< int >( threadIdx.x );
   const Index count = counts[ static_cast< Index >( pass ) * radixSortBuckets + digit ];

   // count the non-zero buckets of the pass: a single non-zero bucket means
   // the pass maps all elements to the same digit and its sweep can be skipped
   const int nonZeroBuckets = __syncthreads_count( count != 0 );

   // publish the predicate on the raw counters before replacing them by the
   // scan, so the parity consumer never has to read another pass's counters
   if( threadIdx.x == 0 )
      atomicExch( &flags[ pass ], static_cast< int >( nonZeroBuckets == 1 ) );

   const Index base = BlockScan::scan( std::plus<>{}, Index( 0 ), count, static_cast< int >( threadIdx.x ), s_scanStorage );
   counts[ static_cast< Index >( pass ) * radixSortBuckets + digit ] = base;

   // gather the predicates concurrently after the scan, when the other blocks
   // have already had the scan interval to publish them; there are at most 8
   // flags, so one warp ballot collects them without another block barrier
   if( pass == passes - 1 && threadIdx.x < warpSize ) {
      int skip = 0;
      if( static_cast< int >( threadIdx.x ) < passes ) {
         const volatile int* const skipFlag = &flags[ threadIdx.x ];
         do {
            skip = *skipFlag;
         } while( skip == radixSortPassPending );
      }
      const RadixSortWarpMask skipMask = __ballot_sync( Backend::getWarpFullMask(), skip );

      // the parity prefix is sequential over the (at most 8) passes, so it is
      // computed by a single lane
      if( threadIdx.x == 0 ) {
         int parity = 0;
         #pragma unroll
         for( int p = 0; p < passes; p++ ) {
            flags[ passes + p ] = parity;
            parity ^= 1 - static_cast< int >( ( skipMask >> p ) & 1 );
         }
         flags[ 2 * passes ] = parity;
      }
   }
#endif
}

/**
 * \brief Status flags of the tile counters used by
 * \ref radixSortOnesweepKernel.
 *
 * A tile counter is zero until the block processing the tile publishes the
 * tile's digit count (the aggregate), and it is republished with the
 * inclusive prefix through the tile to shorten the lookback of the
 * subsequent blocks. The two most significant bits hold the status, the
 * lower 30 bits hold the value.
 */
constexpr unsigned int radixSortTileAggregate = 1U << 30;
constexpr unsigned int radixSortTilePrefix = 1U << 31;
constexpr unsigned int radixSortTileValueMask = ( 1U << 30 ) - 1;

// The launch bounds keep the occupancy of the binning kernel from silently
// dropping when a change grows the register count: the medium configuration
// (512 threads, 2 blocks per multiprocessor = 1,024 of 1,536 threads) allows
// at most 64 registers per thread. The big configuration of values of at most
// 4 bytes (384 threads, 3 blocks = 1,152 threads) allows at most 56; the
// 8-byte big configuration uses 16 items per thread and two blocks (768
// threads), which allows 85 registers and avoids the spills of the 3-block
// request. The shared-memory usage stays below the respective block budgets;
// HIP is not guarded because the attribute was not verified there. The 384 x
// 16 configuration needs 80 registers and the 8-byte kernels need about 90,
// which do not fit the blocks requested below; Hopper's register allocator
// rejects such kernels instead of spilling, so those configurations request
// fewer blocks there (two for 16 items, one for 8 items).
#if defined( __CUDACC__ )
   #if defined( __CUDA_ARCH__ ) && __CUDA_ARCH__ >= 900
      #define RADIX_SORT_LAUNCH_BOUNDS( blockThreads, itemCount )                        \
         __launch_bounds__(                                                              \
            blockThreads,                                                                \
            blockThreads == radixSortOnesweepMediumBlockSize ? ( itemCount > 8 ? 2 : 1 ) \
            : blockThreads == radixSortOnesweepBlockSize     ? ( itemCount > 8 ? 2 : 1 ) \
                                                             : ( sizeof( Value ) <= 4 ? 4 : 2 ) )
   #else
      #define RADIX_SORT_LAUNCH_BOUNDS( blockThreads, itemCount )                                                \
         __launch_bounds__(                                                                                      \
            blockThreads,                                                                                        \
            blockThreads == radixSortOnesweepMediumBlockSize ? 2                                                 \
            : blockThreads == radixSortOnesweepBlockSize     ? ( sizeof( Value ) == 8 && itemCount > 8 ? 2 : 3 ) \
                                                             : ( sizeof( Value ) <= 4 ? 4 : 2 ) )
   #endif
#else
   #define RADIX_SORT_LAUNCH_BOUNDS( blockThreads, itemCount )
#endif

/**
 * \brief Kernel performing one digit-binning pass of the single-pass variant.
 *
 * The tiles are assigned to the blocks via a work counter: an atomic
 * increment assigns the tile indices in increasing order, regardless of the
 * block scheduling. Each warp handles a contiguous span of the tile, split
 * into `radixSortOnesweepItemsPerThread< Value >` rounds of `warpSize`
 * elements, so that the loads of each round are coalesced and the
 * warp-major order of the rank offsets matches the order of the elements
 * in the tile. The tail of a partial tile is filled with
 * \ref radixSortPaddingValue: the ranking forces the padded rounds to the
 * last bucket, so all warp collectives run unmasked on full warps and no
 * per-round active-mask computation or per-item guards are needed; the
 * padded items land at the tail of the last digit's run of the staged
 * tile, past all real items, and are never written out.
 *
 * The intra-tile ranks are computed in two phases, following CUB's
 * `BlockRadixRankMatchEarlyCounts`:
 *
 * 1. Each item is atomically accumulated into its warp's shared per-digit
 *    histogram (one `atomicAdd` per item into the packed per-(warp, digit)
 *    counters, see \ref radixSortPackedCounterAdd), giving the tile's digit
 *    counts early for the lookback publishing below. The counters are then
 *    scanned in place across the warps of each digit and the block-wide
 *    digit counts are turned into the tile-local starts of the digit runs
 *    by a raking scan.
 * 2. Each item is re-ranked with a warp match, computed by
 *    \ref radixSortWarpMatchAny (O(1) in the tile size instead of a linear
 *    scan over the digits): the lowest lane
 *    of each group of equal digits atomically adds the group size to the
 *    running per-(warp, digit) counter and the returned offset is
 *    broadcast within the group, giving each item its staged position. The
 *    rank is consumed immediately by the staging write, so neither ranks
 *    nor digits are kept in registers per item (the digits are recomputed
 *    from the values whenever they are needed).
 *
 * After the ranks are consumed, the staged tile holds the items grouped by
 * digit and is written out with coalesced global stores. The per-digit
 * base offsets are not loaded from a global histogram, but computed on the
 * fly with a decoupled lookback: after the scan phase, each thread
 * (handling one digit) publishes the tile's aggregate count of its digit
 * and then walks the counters of the preceding tiles, accumulating their
 * aggregates, until it finds a counter holding the inclusive prefix, which
 * together with the accumulated aggregates gives the exclusive offset of
 * the tile.
 * The first tile has no predecessors, so its strip-relative offset is zero.
 * Publishing the aggregate before waiting on any predecessor guarantees
 * that the lookback of all blocks always makes progress, without requiring
 * all blocks of the grid to be co-resident - it relies only on the standard
 * forward-progress assumption of resident thread blocks (the same assumption
 * as in CUB's single-pass radix sort). After the lookback,
 * the block republishes its inclusive prefix, which shortens the lookback
 * of the subsequent blocks.
 *
 * The kernel processes one strip of at most `2^28` elements of the input,
 * which bounds the lookback values to 30 bits. The base offsets of the
 * digit runs, accumulated over the preceding strips, are passed in
 * \p digitBase and added to the strip-relative offsets computed by the
 * lookback. The block processing the last tile of the strip publishes the
 * strip's inclusive prefix in its tile counter, from which the driver
 * advances \p digitBase for the next strip.
 *
 * The sweeps of the executed passes alternate between the input array
 * \p arrA and the auxiliary array \p arrB. The host does not know which
 * passes are skipped (see \ref radixSortProcessHistogramsKernel), so it
 * launches the sweeps of all passes and each sweep selects its source and
 * target buffer itself: a skipped pass exits immediately, an executed pass
 * `p` reads the strip of \p arrB when the parity of the passes executed
 * before it is odd (of \p arrA otherwise) and writes the scattered elements
 * to the other buffer.
 *
 * \param arrA is the view of the whole array being sorted; it is one of the
 *             two ping-pong buffers.
 * \param arrB is the view of the whole auxiliary array; it is the other
 *             ping-pong buffer.
 * \param digitBase is the view of the base offsets of the digit runs, with
 *                  the entry for the pass `p` and digit `d` stored at
 *                  `digitBase[ p * radixSortBuckets + d ]`.
 * \param tileStatus is the view of the tile status counters, with one counter
 *                   per (tile, digit) plus one work counter at the end. It
 *                   must be zeroed.
 * \param flags are the pass flags computed by \ref radixSortProcessHistogramsKernel:
 *              `flags[ pass ]` tells whether this pass is skipped and
 *              `flags[ passes + pass ]` tells whether this pass reads the
 *              strip of \p arrB (otherwise the strip of \p arrA) and writes
 *              to the other buffer.
 * \param stripBegin is the index of the first element of the strip in the
 *                   buffers.
 * \param stripEnd is the index one past the last element of the strip.
 * \param numTiles is the number of tiles of the strip.
 * \param pass is the index of the radix sort pass.
 * \tparam deferLookback tells whether the lookback runs after staging
 *                       instead of before re-ranking and staging.
 * \tparam blockThreads is the block size of the tile configuration (the
 *                      big configuration of \ref radixSortOnesweepBlockSize
 *                      threads by default).
 * \tparam itemsPerThread is the number of items per thread of the tile
 *                        configuration.
 * \tparam singlePassRankingMode requests the one-pass ranking on wave64
 *                                devices with deferred lookback.
 * \tparam forceOneTile requests a compile-time exit after one claimed tile;
 *                      the caller must launch at least one block per tile.
 */
template<
   typename Value,
   typename Index,
   bool descending,
   bool deferLookback,
   int blockThreads = radixSortOnesweepBlockSize,
   int itemsPerThread = radixSortOnesweepItemsPerThread< Value >,
   bool singlePassRankingMode = true,
   bool forceOneTile = false >
__global__
void
RADIX_SORT_LAUNCH_BOUNDS( blockThreads, itemsPerThread ) radixSortOnesweepKernel(
   Containers::ArrayView< Value, Devices::GPU, Index > arrA,
   Containers::ArrayView< Value, Devices::GPU, Index > arrB,
   const Containers::ArrayView< Index, Devices::GPU, Index > digitBase,
   Containers::ArrayView< unsigned int, Devices::GPU, Index > tileStatus,
   const Containers::ArrayView< const int, Devices::GPU, Index > flags,
   Index stripBegin,
   Index stripEnd,
   Index numTiles,
   int pass )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   Backend::gridDependencySynchronize();
   constexpr int passes = static_cast< int >( sizeof( Value ) );

   // a skipped pass maps all elements to the same digit, so its sweep is the
   // identity permutation and is skipped; the tile status counters stay
   // zeroed, so the following advance of the base offsets is a no-op
   if( flags[ pass ] )
      return;

   // the host launches the sweeps of all passes without knowing which of
   // them are skipped: the sweep selects its source and target buffer from
   // the parity of the passes executed before it
   const bool srcIsB = flags[ passes + pass ] != 0;
   const auto input = ( srcIsB ? arrB : arrA ).getView( stripBegin, stripEnd );
   auto output = srcIsB ? arrA : arrB;

   constexpr int tileElements = blockThreads * itemsPerThread;
   // The wave64 deferred-lookback path ranks the items in one match pass
   // and keeps one 16-bit counter per (warp, digit); the other paths use
   // the packed 32-bit counters of the two-phase ranking. The union keeps
   // the shared-memory footprint of both layouts identical.
   constexpr bool singlePassRanking = singlePassRankingMode && deferLookback && Backend::getWarpSize() == 64;
   constexpr int counterWords = radixSortBuckets / 2;
   // With 8-byte values the one-pass counters use a digit-major layout padded
   // to an odd warp stride, which spreads the lanes of a warp across all
   // shared-memory banks even when they access different digits. The 4-byte
   // path keeps the warp-major layout, which measured better for its smaller
   // counters.
   constexpr bool padRankCounters = sizeof( Value ) == 8;
   constexpr int counterWarps = radixSortWarpsPerBlock( blockThreads ) | ( padRankCounters ? 1 : 0 );
   constexpr int counterBlock = radixSortWarpsPerBlock( blockThreads ) * counterWords;
   constexpr int rankCounterBlock =
      singlePassRanking ? counterWarps * radixSortBuckets : radixSortWarpsPerBlock( blockThreads ) * radixSortBuckets;
   union RadixSortRankCounters
   {
      unsigned short byDigit[ rankCounterBlock ];
      unsigned int packed[ counterBlock ];
   };
   const auto rankCounterIndex = [ & ]( const int warp, const unsigned int dig )
   {
      if constexpr( padRankCounters )
         return dig * counterWarps + warp;
      else
         return warp * radixSortBuckets + dig;
   };

   // The large 4- and 8-byte tiles are staged in chunks so that two blocks
   // stay resident on a multiprocessor, and so that the builds which
   // instantiate but never dispatch this kernel (CUDA and gfx10+, which are
   // wave32) stay within their static shared-memory limits: without
   // chunking, the whole tile takes 48 KiB for 4-byte values and 64 KiB for
   // 8-byte values, which exceeds the limits once the counters are added.
   // The 8-byte chunks are half the size so that their counters, which are
   // padded to a digit-major layout, still leave room for two blocks. The
   // wave64 configuration processes one tile per block, which avoids the
   // work-counter loop and its register pressure.
   constexpr int stageChunk = ( sizeof( Value ) == 8 ) ? 2048 : 4096;
   constexpr bool chunkedStage =
      ( sizeof( Value ) == 4 || sizeof( Value ) == 8 ) && blockThreads * itemsPerThread > 2 * stageChunk;
   constexpr bool oneTilePerBlock = forceOneTile
                                 || ( deferLookback && ( sizeof( Value ) == 4 || sizeof( Value ) == 8 )
                                      && Backend::getWarpSize() == 64 && blockThreads * itemsPerThread > 4096 );
   using Stage = std::conditional_t<
      chunkedStage,
      RadixSortOnesweepStageChunk< Value, stageChunk >,
      RadixSortOnesweepStage< Value, blockThreads, itemsPerThread > >;

   __shared__ Index s_base[ radixSortBuckets ];
   __shared__ RadixSortRankCounters s_rankCounters;
   __shared__ Stage s_stage;
   __shared__ int s_singleDigit;
   __shared__ Index s_claimedTile;

   const int digit = static_cast< int >( threadIdx.x );

   const Index n = input.getSize();
   unsigned int* const workCounter = &tileStatus[ numTiles * radixSortBuckets ];

   const int warpId = static_cast< int >( threadIdx.x ) / warpSize;
   const int lane = static_cast< int >( threadIdx.x ) % warpSize;
   const int warps = static_cast< int >( blockDim.x ) / warpSize;
   const RadixSortWarpMask fullMask = Backend::getWarpFullMask();
   const RadixSortWarpMask laneMaskLt =
      ( static_cast< RadixSortWarpMask >( 1 ) << lane ) - static_cast< RadixSortWarpMask >( 1 );

   // the rounded-up rounds of a partial tile are filled with the padding
   // value (its digit is the last bucket in every pass), so the warp
   // collectives below always run unmasked on full warps
   const Value padValue = radixSortPaddingValue< Value, descending >();

   // The work counter assigns the tile indices in increasing order, so the
   // block processing a tile can rely on all its predecessors being claimed
   // even when it owns a single tile. The ordered dispatch of blockIdx is not
   // guaranteed by the programming model, hence the tiles are always claimed
   // from the counter, including in the one-tile-per-block configuration.
   while( true ) {
      if( threadIdx.x == 0 )
         s_claimedTile = static_cast< Index >( atomicAdd( workCounter, 1U ) );
      __syncthreads();
      const Index tile = s_claimedTile;
      if( tile >= numTiles )
         break;
      const Index tileBegin = tile * static_cast< Index >( tileElements );
      const Index tileEnd = tileBegin + TNL::min( n - tileBegin, static_cast< Index >( tileElements ) );
      const int tileSize = static_cast< int >( tileEnd - tileBegin );
      const int padCount = tileElements - tileSize;

      // the loads and stores of the tile are addressed with 32-bit
      // tile-relative indices from the base pointer of the tile
      const Value* const tileInput = input.getData() + tileBegin;

      // load the items into registers in the warp-major layout (each warp
      // handles a contiguous span of the tile, split into consecutive
      // rounds of warpSize elements, so that the loads of each round are
      // coalesced); all loads of the tile are issued before any shared
      // memory access: the compiler does not move a global load across a
      // shared atomic, so loads interleaved with the histogram atomics
      // below would wait for the full memory latency one after another,
      // and issuing them before the zeroing barrier also overlaps their
      // latency with the zeroing; the rounded-up rounds of a partial tile
      // are filled with the padding value
      Value values[ itemsPerThread ];
      const int warpBase = warpId * ( warpSize * itemsPerThread );
      if( tileSize == tileElements ) {
         #pragma unroll
         for( int j = 0; j < itemsPerThread; j++ )
            values[ j ] = tileInput[ warpBase + j * static_cast< int >( warpSize ) + lane ];
      }
      else {
         #pragma unroll
         for( int j = 0; j < itemsPerThread; j++ ) {
            const int idxInTile = warpBase + j * static_cast< int >( warpSize ) + lane;
            values[ j ] = idxInTile < tileSize ? tileInput[ idxInTile ] : padValue;
         }
      }

      // zero the per-(warp, digit) counters of this tile and the anchor of
      // the digit starts
      if constexpr( singlePassRanking ) {
         for( int i = digit; i < counterWarps * radixSortBuckets; i += static_cast< int >( blockDim.x ) )
            s_rankCounters.byDigit[ i ] = 0;
      }
      else {
         for( int i = digit; i < warps * counterWords; i += static_cast< int >( blockDim.x ) )
            s_rankCounters.packed[ i ] = 0;
      }
      if( digit == 0 )
         s_stage.digitStarts[ 0 ] = 0;
      __syncthreads();

      unsigned short ranks[ itemsPerThread ];
      if constexpr( singlePassRanking ) {
         // rank the items of each warp by a warp match: the elected lane of
         // each group of equal digits updates the warp's running counter
         // with the group size, and the previous counter value plus the rank
         // within the group is the item's position in the warp's digit run.
         // The same counter pass gives the per-(warp, digit) counts, so no
         // separate histogram phase is needed.
         const auto rankItem = [ & ]( const int j, const unsigned int dig )
         {
            const RadixSortWarpMask match = radixSortWarpMatchAny( dig );
            // The large 4-byte wave64 tiles use the mbcnt-based lane rank;
            // the other configurations keep the portable popcount.
            const int rank = [ & ]
            {
               if constexpr( oneTilePerBlock )
                  return radixSortLaneRank( match, lane );
               else
                  return radixSortPopcount( match & laneMaskLt );
            }();
            unsigned short* const counter = &s_rankCounters.byDigit[ rankCounterIndex( warpId, dig ) ];
            const unsigned int prefix = *counter;
            __syncwarp( fullMask );
            if( rank == 0 )
               *counter = static_cast< unsigned short >( prefix + radixSortPopcount( match ) );
            __syncwarp( fullMask );
            ranks[ j ] = static_cast< unsigned short >( prefix + rank );
         };
         if( tileSize == tileElements ) {
            #pragma unroll
            for( int j = 0; j < itemsPerThread; j++ )
               rankItem( j, radixSortDigit< Value, descending >( values[ j ], pass ) );
         }
         else {
            #pragma unroll
            for( int j = 0; j < itemsPerThread; j++ ) {
               const int idxInTile = warpBase + j * static_cast< int >( warpSize ) + lane;
               // the rounded-up rounds go to the last bucket regardless of
               // the padding value (which lands in the staged tile but is
               // never written out)
               rankItem(
                  j,
                  idxInTile < tileSize ? radixSortDigit< Value, descending >( values[ j ], pass )
                                       : static_cast< unsigned int >( radixSortBuckets - 1 ) );
            }
         }
         __syncthreads();

         // exclusive scan of the per-warp counters of each digit (in place,
         // one thread per digit); the per-warp offsets stay in place for the
         // staging below and the totals become the tile's digit counts
         if( digit < radixSortBuckets ) {
            unsigned int exclusive = 0;
            for( int w = 0; w < warps; w++ ) {
               const int idx = rankCounterIndex( w, digit );
               const unsigned int count = s_rankCounters.byDigit[ idx ];
               s_rankCounters.byDigit[ idx ] = static_cast< unsigned short >( exclusive );
               exclusive += count;
            }
            s_stage.digitStarts[ digit + 1 ] = static_cast< unsigned short >( exclusive );
            // the last digit's count includes the padding items; publish only
            // the real counts so that the exchanged strip counters hold no
            // padding
            const unsigned int realCount = exclusive - ( digit == radixSortBuckets - 1 ? padCount : 0 );
            // publish the tile's aggregate counts before waiting on any
            // predecessor, which guarantees that the lookback of all blocks
            // always makes progress
            atomicExch( &tileStatus[ tile * radixSortBuckets + digit ], radixSortTileAggregate | realCount );
         }
      }
      else {
         // accumulate each item into its warp's shared per-digit histogram;
         // the first phase of the ranking ends here, giving the tile's digit
         // counts early for the lookback publishing below
         if( tileSize == tileElements ) {
            #pragma unroll
            for( int j = 0; j < itemsPerThread; j++ ) {
               const unsigned int dig = radixSortDigit< Value, descending >( values[ j ], pass );
               (void) radixSortPackedCounterAdd( &s_rankCounters.packed[ warpId * counterWords + ( dig >> 1 ) ], dig, 1 );
            }
         }
         else {
            #pragma unroll
            for( int j = 0; j < itemsPerThread; j++ ) {
               const int idxInTile = warpBase + j * static_cast< int >( warpSize ) + lane;
               // the rounded-up rounds go to the last bucket regardless of
               // the padding value (which lands in the staged tile but is
               // never written out)
               const unsigned int dig =
                  idxInTile < tileSize ? radixSortDigit< Value, descending >( values[ j ], pass ) : radixSortBuckets - 1;
               (void) radixSortPackedCounterAdd( &s_rankCounters.packed[ warpId * counterWords + ( dig >> 1 ) ], dig, 1 );
            }
         }
         __syncthreads();

         // exclusive scan of the packed per-warp counters of each digit pair
         // (in place, one thread per counter word); the per-warp offsets stay
         // in place for the staging below and the totals become the tile's
         // digit counts
         if( digit < counterWords ) {
            unsigned int exclusive = 0;
            for( int w = 0; w < warps; w++ ) {
               const int idx = w * counterWords + digit;
               const unsigned int count = s_rankCounters.packed[ idx ];
               s_rankCounters.packed[ idx ] = exclusive;
               exclusive += count;
            }
            const int countLow = static_cast< int >( exclusive & 0xFFFFU );
            const int countHigh = static_cast< int >( exclusive >> 16 );
            s_stage.digitStarts[ 2 * digit + 1 ] = static_cast< unsigned short >( countLow );
            s_stage.digitStarts[ 2 * digit + 2 ] = static_cast< unsigned short >( countHigh );
            // the last digit's count includes the padding items; publish only
            // the real counts so that the exchanged strip counters hold no
            // padding
            const int realLow = countLow;
            const int realHigh = countHigh - ( 2 * digit + 1 == radixSortBuckets - 1 ? padCount : 0 );
            // publish the tile's aggregate counts before waiting on any
            // predecessor, which guarantees that the lookback of all blocks
            // always makes progress
            atomicExch(
               &tileStatus[ tile * radixSortBuckets + 2 * digit ],
               radixSortTileAggregate | static_cast< unsigned int >( realLow ) );
            atomicExch(
               &tileStatus[ tile * radixSortBuckets + 2 * digit + 1 ],
               radixSortTileAggregate | static_cast< unsigned int >( realHigh ) );
         }
      }
      __syncthreads();

      // turn the digit counts into the tile-local starts of the digit runs
      // by a raking scan: each thread of the first warp reads a segment of
      // counts, the segment totals are scanned across the warp, and each
      // thread writes the scanned starts of its segment; this has about the
      // same instruction count as a serial scan by one thread, but the
      // latency of only a few dozen cycles
      if( warpId == 0 ) {
         constexpr int digitsPerThread = radixSortBuckets / Backend::getWarpSize();
         int counts[ digitsPerThread ];
         int sum = 0;
         #pragma unroll
         for( int k = 0; k < digitsPerThread; k++ ) {
            counts[ k ] = s_stage.digitStarts[ lane * digitsPerThread + k + 1 ];
            sum += counts[ k ];
         }
         int inclusive = sum;
         #pragma unroll
         for( int off = 1; off < warpSize; off <<= 1 ) {
            const int v = __shfl_up_sync( fullMask, inclusive, off );
            if( lane >= off )
               inclusive += v;
         }
         int running = inclusive - sum;
         #pragma unroll
         for( int k = 0; k < digitsPerThread; k++ ) {
            running += counts[ k ];
            s_stage.digitStarts[ lane * digitsPerThread + k + 1 ] = static_cast< unsigned short >( running );
         }

         // if all items of the tile fall into the same digit bin, the bin
         // is recorded so that the tile can be written out without
         // staging; at most one bin can own all items (the counts include
         // the padding, so only the last bin can reach the padded tile
         // size of a partial tile), so the write below has a single writer
         int single = -1;
         #pragma unroll
         for( int k = 0; k < digitsPerThread; k++ )
            if( counts[ k ] == tileElements )
               single = lane * digitsPerThread + k;
         const RadixSortWarpMask ballot = __ballot_sync( fullMask, single >= 0 );
         if( single >= 0 )
            s_singleDigit = single;
         else if( lane == 0 && ballot == 0 )
            s_singleDigit = -1;
      }
      __syncthreads();

      // the deferred lookback needs the tile-local start and end of the
      // thread's digit run in registers because the staging tile clobbers
      // the digit starts (see the union); the early lookback reads them
      // directly from the digit starts on entry below
      int runStart = 0;
      int runEnd = 0;
      if constexpr( deferLookback ) {
         if( digit < radixSortBuckets ) {
            runStart = s_stage.digitStarts[ digit ];
            runEnd = s_stage.digitStarts[ digit + 1 ];
         }
      }

      // fold the tile-local starts of the digit runs into the per-(warp,
      // digit) counters, turning them into positions in the staged tile; the
      // starts are consumed here and by the lookback, so the staging tile
      // written afterwards may clobber them (see the union)
      if( s_singleDigit < 0 ) {
         if constexpr( singlePassRanking ) {
            if( digit < radixSortBuckets ) {
               const unsigned int start = s_stage.digitStarts[ digit ];
               for( int w = 0; w < warps; w++ )
                  s_rankCounters.byDigit[ rankCounterIndex( w, digit ) ] += static_cast< unsigned short >( start );
            }
         }
         else {
            if( digit < counterWords ) {
               const unsigned int packedStart = static_cast< unsigned int >( s_stage.digitStarts[ 2 * digit ] )
                                              | static_cast< unsigned int >( s_stage.digitStarts[ 2 * digit + 1 ] ) << 16;
               for( int w = 0; w < warps; w++ )
                  s_rankCounters.packed[ w * counterWords + digit ] += packedStart;
            }
         }
      }
      if constexpr( deferLookback )
         __syncthreads();

      // decoupled lookback: accumulate the aggregates of the preceding
      // tiles until an inclusive prefix is found; the first tile has no
      // predecessors, so its strip-relative offset is zero
      const auto lookback = [ & ]()
      {
         if( digit >= radixSortBuckets )
            return;
         const int currentRunStart = deferLookback ? runStart : s_stage.digitStarts[ digit ];
         const int currentRunEnd = deferLookback ? runEnd : s_stage.digitStarts[ digit + 1 ];
         Index stripExclusive = 0;
         if( tile != 0 ) {
            unsigned int accumulated = 0;
            bool foundPrefix = false;
            for( Index predecessor = tile; predecessor-- > 0; ) {
               unsigned int word;
               // spin until the predecessor publishes its aggregate or
               // prefix; the status and the value share one word, so no
               // acquire-release ordering is needed - the volatile load
               // bypasses L1 and the atomic exchange is performed in L2,
               // which makes the word visible in bounded time
               while( ( word = *reinterpret_cast< const volatile unsigned int* >(
                           &tileStatus[ predecessor * radixSortBuckets + digit ] ) )
                      < radixSortTileAggregate )
               {
               }
               if( word & radixSortTilePrefix )
                  foundPrefix = true;
               accumulated += word & radixSortTileValueMask;
               if( foundPrefix )
                  break;
            }
            // no prefix was found: the aggregates of all predecessors were
            // accumulated, which is the strip-relative exclusive offset
            stripExclusive = static_cast< Index >( accumulated );
         }
         // shift the base of the digit's run by the tile-local start of
         // the run, so that the staged writeout stores with a single
         // shared operand (the start of the single-digit run is zero, so
         // the direct writeout path below is unaffected by the shift)
         s_base[ digit ] = digitBase[ static_cast< Index >( pass ) * radixSortBuckets + digit ] + stripExclusive
                         - static_cast< Index >( currentRunStart );
         // republish with the strip-relative inclusive prefix through this
         // tile, which shortens the lookback of the subsequent blocks; the
         // real count is recovered from the raked starts (the last digit's
         // count includes the padding, which does not belong to the strip)
         const int realCount = currentRunEnd - currentRunStart - ( digit == radixSortBuckets - 1 ? padCount : 0 );
         // the block of the last tile of the strip publishes the strip's
         // total count of its digit in this counter, from which the driver
         // advances the base offsets of the digit runs for the next strip
         atomicExch(
            &tileStatus[ tile * radixSortBuckets + digit ],
            radixSortTilePrefix | static_cast< unsigned int >( stripExclusive + realCount ) );
      };

      if constexpr( ! deferLookback ) {
         lookback();
         __syncthreads();
      }

      if( s_singleDigit >= 0 ) {
         if constexpr( deferLookback ) {
            lookback();
            __syncthreads();
         }
         // all items of the tile fall into the same digit bin: write them
         // out directly from registers, skipping the staged tile; the
         // intra-tile rank of an item is its index in the tile, so the
         // stores are stable and consecutive
         #pragma unroll
         for( int j = 0; j < itemsPerThread; j++ ) {
            const int idxInTile = warpBase + j * static_cast< int >( warpSize ) + lane;
            if( idxInTile < tileSize )
               output[ s_base[ s_singleDigit ] + idxInTile ] = values[ j ];
         }
      }
      else {
         if constexpr( chunkedStage ) {
            // The staging tile holds only a chunk of the tile, so the chunks
            // are scattered and written out one after another. The lookback
            // must precede the staging because every chunk's writeout needs
            // the digit bases.
            if constexpr( deferLookback )
               lookback();
            __syncthreads();

            if constexpr( singlePassRanking ) {
               // Fold the per-warp counters into the rank registers once, so
               // that the chunk loop below does not recompute the digits and
               // the counter lookups for every chunk.
               #pragma unroll
               for( int j = 0; j < itemsPerThread; j++ ) {
                  const int idxInTile = warpBase + j * static_cast< int >( warpSize ) + lane;
                  const unsigned int dig = ( tileSize == tileElements || idxInTile < tileSize )
                                            ? radixSortDigit< Value, descending >( values[ j ], pass )
                                            : static_cast< unsigned int >( radixSortBuckets - 1 );
                  ranks[ j ] = static_cast< unsigned short >(
                     static_cast< int >( s_rankCounters.byDigit[ rankCounterIndex( warpId, dig ) ] )
                     + static_cast< int >( ranks[ j ] ) );
               }
               for( int chunkBase = 0; chunkBase < tileSize; chunkBase += stageChunk ) {
                  #pragma unroll
                  for( int j = 0; j < itemsPerThread; j++ ) {
                     const int staged = static_cast< int >( ranks[ j ] );
                     if( staged >= chunkBase && staged < chunkBase + stageChunk )
                        s_stage.tile[ staged - chunkBase ] = values[ j ];
                  }
                  __syncthreads();
                  for( int i = digit; i < stageChunk; i += static_cast< int >( blockDim.x ) ) {
                     const int pos = chunkBase + i;
                     if( pos < tileSize ) {
                        const Value value = s_stage.tile[ i ];
                        output[ s_base[ static_cast< int >( radixSortDigit< Value, descending >( value, pass ) ) ] + pos ] =
                           value;
                     }
                  }
                  __syncthreads();
               }
            }
            else {
               // Re-rank the items once and keep their staged positions in
               // registers; each chunk then scatters the items whose position
               // falls into it. The per-item positions cost a few registers,
               // which the one-tile-per-block kernel can afford.
               int positions[ itemsPerThread ];
               if( tileSize == tileElements ) {
                  #pragma unroll
                  for( int j = 0; j < itemsPerThread; j++ ) {
                     const unsigned int dig = radixSortDigit< Value, descending >( values[ j ], pass );
                     const RadixSortWarpMask match = radixSortWarpMatchAny( dig );
                     const int rank = radixSortPopcount( match & laneMaskLt );
                     int staged = 0;
                     if( rank == 0 )
                        staged = static_cast< int >( radixSortPackedCounterAdd(
                           &s_rankCounters.packed[ warpId * counterWords + ( dig >> 1 ) ], dig, radixSortPopcount( match ) ) );
                     staged = __shfl_sync( fullMask, staged, radixSortWarpFirstLane( match ) );
                     positions[ j ] = staged + rank;
                  }
               }
               else {
                  #pragma unroll
                  for( int j = 0; j < itemsPerThread; j++ ) {
                     const int idxInTile = warpBase + j * static_cast< int >( warpSize ) + lane;
                     const unsigned int dig = idxInTile < tileSize ? radixSortDigit< Value, descending >( values[ j ], pass )
                                                                   : static_cast< unsigned int >( radixSortBuckets - 1 );
                     const RadixSortWarpMask match = radixSortWarpMatchAny( dig );
                     const int rank = radixSortPopcount( match & laneMaskLt );
                     int staged = 0;
                     if( rank == 0 )
                        staged = static_cast< int >( radixSortPackedCounterAdd(
                           &s_rankCounters.packed[ warpId * counterWords + ( dig >> 1 ) ], dig, radixSortPopcount( match ) ) );
                     staged = __shfl_sync( fullMask, staged, radixSortWarpFirstLane( match ) );
                     positions[ j ] = staged + rank;
                  }
               }
               for( int chunkBase = 0; chunkBase < tileSize; chunkBase += stageChunk ) {
                  #pragma unroll
                  for( int j = 0; j < itemsPerThread; j++ )
                     if( positions[ j ] >= chunkBase && positions[ j ] < chunkBase + stageChunk )
                        s_stage.tile[ positions[ j ] - chunkBase ] = values[ j ];
                  __syncthreads();
                  for( int i = digit; i < stageChunk; i += static_cast< int >( blockDim.x ) ) {
                     const int pos = chunkBase + i;
                     if( pos < tileSize ) {
                        const Value value = s_stage.tile[ i ];
                        output[ s_base[ static_cast< int >( radixSortDigit< Value, descending >( value, pass ) ) ] + pos ] =
                           value;
                     }
                  }
                  __syncthreads();
               }
            }
         }
         else {
            if constexpr( singlePassRanking ) {
               // the ranking pass kept the item ranks in registers and the
               // per-warp counters already include the tile-local digit starts,
               // so staging is a plain shared-memory scatter
               #pragma unroll
               for( int j = 0; j < itemsPerThread; j++ ) {
                  const int idxInTile = warpBase + j * static_cast< int >( warpSize ) + lane;
                  const unsigned int dig = ( tileSize == tileElements || idxInTile < tileSize )
                                            ? radixSortDigit< Value, descending >( values[ j ], pass )
                                            : static_cast< unsigned int >( radixSortBuckets - 1 );
                  const int staged = static_cast< int >( s_rankCounters.byDigit[ rankCounterIndex( warpId, dig ) ] )
                                   + static_cast< int >( ranks[ j ] );
                  s_stage.tile[ staged ] = values[ j ];
               }
            }
            else {
               // re-rank the items and stage them into the shared tile in a
               // single pass: the lowest lane of each group of equal digits (the
               // lane with no lower-lane peer) atomically adds the group size to
               // the running per-(warp, digit) counter and the returned offset,
               // broadcast within the group, gives each item its staged position
               // directly - the rank is consumed by the staging write, so no
               // per-item rank or digit arrays are kept in registers (the
               // warp-crossing between the rounds is ordered by the shared
               // counter: rounds of a warp are issued in order and the running
               // counters of each warp are private to it); the rounded-up rounds
               // of a partial tile are forced to the last bucket regardless of
               // the padding value
               if( tileSize == tileElements ) {
                  #pragma unroll
                  for( int j = 0; j < itemsPerThread; j++ ) {
                     const unsigned int dig = radixSortDigit< Value, descending >( values[ j ], pass );
                     const RadixSortWarpMask match = radixSortWarpMatchAny( dig );
                     const int rank = radixSortPopcount( match & laneMaskLt );
                     int staged = 0;
                     if( rank == 0 )
                        staged = static_cast< int >( radixSortPackedCounterAdd(
                           &s_rankCounters.packed[ warpId * counterWords + ( dig >> 1 ) ], dig, radixSortPopcount( match ) ) );
                     staged = __shfl_sync( fullMask, staged, radixSortWarpFirstLane( match ) );
                     s_stage.tile[ staged + rank ] = values[ j ];
                  }
               }
               else {
                  #pragma unroll
                  for( int j = 0; j < itemsPerThread; j++ ) {
                     const int idxInTile = warpBase + j * static_cast< int >( warpSize ) + lane;
                     const unsigned int dig = idxInTile < tileSize ? radixSortDigit< Value, descending >( values[ j ], pass )
                                                                   : static_cast< unsigned int >( radixSortBuckets - 1 );
                     const RadixSortWarpMask match = radixSortWarpMatchAny( dig );
                     const int rank = radixSortPopcount( match & laneMaskLt );
                     int staged = 0;
                     if( rank == 0 )
                        staged = static_cast< int >( radixSortPackedCounterAdd(
                           &s_rankCounters.packed[ warpId * counterWords + ( dig >> 1 ) ], dig, radixSortPopcount( match ) ) );
                     staged = __shfl_sync( fullMask, staged, radixSortWarpFirstLane( match ) );
                     s_stage.tile[ staged + rank ] = values[ j ];
                  }
               }
            }
            if constexpr( deferLookback )
               lookback();
            __syncthreads();

            // write the tile out with coalesced stores: consecutive positions
            // of the staged tile belong to the same digit run (or to adjacent
            // runs), so the global stores are consecutive as well; the digit
            // owning each position is recomputed from the staged value
            // instead of searching the digit starts - it is a pure function
            // of the value and the pass; the padding stays past the written
            // positions of the last digit's run and is never written out
            for( int i = digit; i < tileSize; i += static_cast< int >( blockDim.x ) ) {
               const Value value = s_stage.tile[ i ];
               output[ s_base[ static_cast< int >( radixSortDigit< Value, descending >( value, pass ) ) ] + i ] = value;
            }
         }
      }
      // the one-tile variants exit before the trailing barrier: no next tile
      // needs the shared-memory writes of this tile to be visible
      if constexpr( forceOneTile )
         break;
      __syncthreads();
      if constexpr( oneTilePerBlock )
         break;
   }
   Backend::triggerProgrammaticLaunchCompletion();
#endif
}

#undef RADIX_SORT_LAUNCH_BOUNDS

/**
 * \brief Kernel advancing the base offsets of the digit runs after a strip.
 *
 * The last tile of the preceding strip has published its inclusive prefix
 * in its tile counter (see \ref radixSortOnesweepKernel), which is the
 * strip's total count of each digit. The totals are added to the base
 * offsets of the given pass, so that the following strip scatters its
 * elements after the elements of the preceding strips.
 *
 * For a skipped pass the tile counters are still zero, so the advance adds
 * zeros to the (never used) base offsets of the pass and the kernel is a
 * no-op.
 *
 * \param digitBase is the view of the base offsets of the digit runs, with
 *                  the entry for the pass `p` and digit `d` stored at
 *                  `digitBase[ p * radixSortBuckets + d ]`.
 * \param tileStatus is the view of the tile status counters of the preceding
 *                   strip (see \ref radixSortOnesweepKernel).
 * \param numTiles is the number of tiles of the preceding strip.
 * \param pass is the index of the radix sort pass.
 */
template< typename Index >
__global__
void
radixSortAdvanceBaseKernel(
   Containers::ArrayView< Index, Devices::GPU, Index > digitBase,
   const Containers::ArrayView< unsigned int, Devices::GPU, Index > tileStatus,
   Index numTiles,
   int pass )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   Backend::gridDependencySynchronize();
   const Index digit = static_cast< Index >( threadIdx.x );
   const unsigned int word = tileStatus[ ( numTiles - 1 ) * radixSortBuckets + digit ];
   digitBase[ static_cast< Index >( pass ) * radixSortBuckets + digit ] += word & radixSortTileValueMask;
   Backend::triggerProgrammaticLaunchCompletion();
#endif
}

/**
 * \brief Kernel copying the sorted data back from the auxiliary array.
 *
 * The sweeps of the executed passes alternate between the array being
 * sorted and the auxiliary array, so the sorted data ends up in the
 * auxiliary array when the number of executed passes is odd. The driver
 * does not learn the parity on the host, so the copy is launched
 * unconditionally and the kernel exits immediately when the parity flag is
 * even - including the case of zero executed passes, i.e. when the input is
 * already sorted.
 *
 * \param view is the view of the whole array being sorted (the destination).
 * \param aux is the view of the whole auxiliary array (the source).
 * \param flags are the pass flags computed by \ref radixSortProcessHistogramsKernel;
 *              the copy is performed only when `flags[ 2 * passes ]` is odd.
 */
template< typename Value, typename Index >
__global__
void
radixSortCopyBackKernel(
   Containers::ArrayView< Value, Devices::GPU, Index > view,
   const Containers::ArrayView< Value, Devices::GPU, Index > aux,
   const Containers::ArrayView< const int, Devices::GPU, Index > flags )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   Backend::gridDependencySynchronize();
   constexpr int passes = static_cast< int >( sizeof( Value ) );
   if( flags[ 2 * passes ] == 0 )
      return;
   const Index n = view.getSize();
   const Index stride = static_cast< Index >( gridDim.x ) * blockDim.x;
   const Index first = static_cast< Index >( blockIdx.x ) * blockDim.x + threadIdx.x;
   if( first >= n )
      return;
   // computed without accumulation to avoid overflow of the index type when
   // n is close to its maximum (first + steps * stride can exceed it)
   const Index steps = ( n - first ) / stride + static_cast< Index >( ( n - first ) % stride != 0 );
   for( Index k = 0; k < steps; k++ )
      view[ first + k * stride ] = aux[ first + k * stride ];
#endif
}

#if defined( __CUDACC__ ) || defined( __HIP__ )

/**
 * \brief Returns the size, in bytes, of the shared key exchange tile of
 * \ref radixSortBlockSortBody for the given tile geometry.
 *
 * The tile holds `blockThreads * itemsPerThread` radix sort keys - the
 * register keys of one pass are staged into it by their rank offsets and
 * read back in the new warp-major ownership (see \ref
 * radixSortBlockSortBody).
 *
 * \tparam Value is the value type sorted by the body.
 * \tparam blockThreads is the block size the caller launches.
 * \tparam itemsPerThread is the number of elements per thread of the
 *                        caller's tile geometry.
 */
template< typename Value, int blockThreads, int itemsPerThread >
constexpr int
radixSortBlockSortExchangeBytes()
{
   return static_cast< int >( sizeof( RadixSortKey< Value > ) ) * blockThreads * itemsPerThread;
}

/**
 * \brief Sorts `count` elements in one thread block, reading them from
 * \p input and writing the sorted sequence to \p output.
 *
 * This is the body of \ref radixSortSingleTileKernel, extracted so that the
 * block-sort kernel of the small-size path (see \ref
 * radixSortBlockSortKernel) can reuse it on its slice of the array: the
 * function performs all digit-binning passes of an in-block LSD radix
 * sort and needs no temporary buffers. The items are loaded into
 * REGISTERS once, transformed to the radix sort keys once (the digit of
 * a pass is then a shift-and-mask of the register key, not a repeated
 * transformation of the value), and stay register-resident between the
 * passes: each pass permutes them through ONE shared exchange tile -
 * the register keys are staged into the tile by their rank offsets and
 * read back in the new warp-major ownership - so the two ping-pong
 * tiles of the previous structure are replaced by one buffer, kept in
 * its own shared region (sized by \ref radixSortBlockSortExchangeBytes)
 * next to the per-(warp, digit) counter table. Keeping the regions
 * separate lets the readback of one pass overlap the counter zeroing of
 * the next one without a barrier between them.
 *
 * The stable ranking of the items follows \ref radixSortOnesweepKernel
 * (warp match + raking scan); the last round of a partial tile runs on
 * a partial warp, which the masked overload of \ref
 * radixSortWarpMatchAny handles by passing the active lanes as the
 * member mask - no padding keys exist at all, so a partial slice of the
 * array is sorted exactly like the single-tile kernel sorts a partial
 * tile. A pass mapping all elements to the same digit is the identity
 * permutation, so its permute is skipped and the keys stay in their
 * registers. The sorted keys are decoded back to the values on the
 * final store (the key mapping is a bit-pattern bijection, see \ref
 * radixSortKeyValue), so the output is identical to sorting the values
 * directly.
 *
 * The caller must launch `blockThreads` threads and `count` must be
 * positive and at most `blockThreads * itemsPerThread`. The shared-memory
 * buffers are declared by the CALLER and passed by reference: declared
 * inside the function, they would become module-scope shared symbols
 * named after the body's instantiation, which the linker charges to every
 * kernel of the module once two kernels share one instantiation (the
 * single-tile and block-sort kernels at the full 2,048-element capacity)
 * - measured as a launch failure of unrelated kernels on CUDA with
 * `-rdc=true`. With caller-owned buffers, each kernel gets its own
 * symbols, exactly like the original single-tile kernel.
 *
 * \param input points to the elements to be sorted.
 * \param output points to the destination of the sorted sequence; it may
 *               alias \p input (the input is loaded into registers before
 *               the first store).
 * \param count is the number of elements to be sorted.
 * \param s_exchange is the key exchange tile of the caller
 *                   (`blockThreads * itemsPerThread` radix sort keys).
 * \param s_warpOffsets are the per-(warp, digit) ranking offsets of the
 *                      caller (`radixSortWarpsPerBlock( blockThreads ) *
 *                      radixSortBuckets` entries).
 * \param s_digitStart are the tile-local digit-run starts of the caller
 *                     (`radixSortBuckets + 1` entries).
 * \param s_singleDigit is the single-digit flag of the caller.
 * \tparam descending tells whether to sort in descending order.
 * \tparam blockThreads is the block size the caller launches.
 * \tparam itemsPerThread is the number of elements per thread of the
 *                        caller's tile geometry.
 * \tparam fullTile tells whether the caller guarantees that the slice fills
 *                 the whole tile, which lets the ranking skip the partial-tile
 *                 masks and bounds.
 */
template< typename Value, bool descending, int blockThreads, int itemsPerThread, bool fullTile = false >
__device__
__forceinline__ void
radixSortBlockSortBody(
   const Value* input,
   Value* output,
   int count,
   RadixSortKey< Value >* s_exchange,
   int* s_warpOffsets,
   int ( &s_digitStart )[ radixSortBuckets + 1 ],
   int& s_singleDigit )
{
   using Key = RadixSortKey< Value >;
   constexpr int passes = static_cast< int >( sizeof( Value ) );
   constexpr int maxWarps = radixSortWarpsPerBlock( blockThreads );

   // the slice being sorted is at most one tile, so the tile size is the
   // slice size
   const int n = count;
   const int digit = static_cast< int >( threadIdx.x );
   const int warpId = static_cast< int >( threadIdx.x ) / warpSize;
   const int lane = static_cast< int >( threadIdx.x ) % warpSize;
   const RadixSortWarpMask fullMask = Backend::getWarpFullMask();
   const RadixSortWarpMask laneMaskLt =
      ( static_cast< RadixSortWarpMask >( 1 ) << lane ) - static_cast< RadixSortWarpMask >( 1 );

   // load the items into registers in the warp-major geometry of
   // radixSortOnesweepKernel: each warp owns a contiguous span of the tile,
   // split into consecutive rounds of warpSize elements. The items are
   // transformed to the radix sort keys ONCE - the keys stay in registers
   // through all passes and the digit of a pass is a shift-and-mask of the
   // register key. Missing items of a partial slice load key 0: every
   // collective and store below is guarded by the item index, so the
   // padding value is never observed.
   Key keys[ itemsPerThread ]{};
   if constexpr( fullTile ) {
      #pragma unroll
      for( int j = 0; j < itemsPerThread; j++ ) {
         const int idxInTile = warpId * ( warpSize * itemsPerThread ) + j * static_cast< int >( warpSize ) + lane;
         keys[ j ] = radixSortKey< Value, descending >( input[ idxInTile ] );
      }
   }
   else {
      #pragma unroll
      for( int j = 0; j < itemsPerThread; j++ ) {
         const int idxInTile = warpId * ( warpSize * itemsPerThread ) + j * static_cast< int >( warpSize ) + lane;
         if( idxInTile < n )
            keys[ j ] = radixSortKey< Value, descending >( input[ idxInTile ] );
      }
   }
   s_digitStart[ 0 ] = 0;

   // the permutations of the passes go through the single exchange tile
   for( int pass = 0; pass < passes; pass++ ) {
      // zero the per-(warp, digit) offsets of this pass
      for( int i = digit; i < maxWarps * radixSortBuckets; i += static_cast< int >( blockDim.x ) )
         s_warpOffsets[ i ] = 0;
      __syncthreads();

      // rank the items (identical to radixSortOnesweepKernel): the lowest
      // lane of each group of equal digits atomically adds the group size to
      // the running (warp, digit) offset and broadcasts the returned value
      // within the group, which gives the offset of the item's round within
      // the warp
      int itemOffsets[ itemsPerThread ]{};
      unsigned char digits[ itemsPerThread ]{};
      if constexpr( fullTile ) {
         #pragma unroll
         for( int j = 0; j < itemsPerThread; j++ )
            digits[ j ] = static_cast< unsigned char >( ( keys[ j ] >> ( radixSortBits * pass ) ) & ( radixSortBuckets - 1 ) );
         #pragma unroll
         for( int j = 0; j < itemsPerThread; j++ ) {
            const RadixSortWarpMask match = radixSortWarpMatchAny( digits[ j ] );
            const int rank = radixSortPopcount( match & laneMaskLt );
            int roundOffset = 0;
            if( rank == 0 )
               roundOffset = atomicAdd( &s_warpOffsets[ warpId * radixSortBuckets + digits[ j ] ], radixSortPopcount( match ) );
            roundOffset = __shfl_sync( fullMask, roundOffset, radixSortWarpFirstLane( match ) );
            itemOffsets[ j ] = roundOffset + rank;
         }
      }
      else {
         #pragma unroll
         for( int j = 0; j < itemsPerThread; j++ ) {
            const int idxInTile = warpId * ( warpSize * itemsPerThread ) + j * static_cast< int >( warpSize ) + lane;
            if( idxInTile < n )
               digits[ j ] =
                  static_cast< unsigned char >( ( keys[ j ] >> ( radixSortBits * pass ) ) & ( radixSortBuckets - 1 ) );
         }
         #pragma unroll
         for( int j = 0; j < itemsPerThread; j++ ) {
            // active lanes of the warp form a prefix of the warp, so the mask
            // of lanes participating in the warp match can be computed directly
            const int activeInWarp = TNL::max(
               0,
               TNL::min(
                  static_cast< int >( warpSize ),
                  n - warpId * ( warpSize * itemsPerThread ) - j * static_cast< int >( warpSize ) ) );
            const int idxInTile = warpId * ( warpSize * itemsPerThread ) + j * static_cast< int >( warpSize ) + lane;
            if( activeInWarp > 0 && idxInTile < n ) {
               const RadixSortWarpMask activeMask =
                  activeInWarp >= static_cast< int >( warpSize )
                     ? fullMask
                     : ( static_cast< RadixSortWarpMask >( 1 ) << activeInWarp ) - static_cast< RadixSortWarpMask >( 1 );
               const RadixSortWarpMask match = radixSortWarpMatchAny( activeMask, digits[ j ] );
               const int rank = radixSortPopcount( match & laneMaskLt );
               volatile int* counter = &s_warpOffsets[ warpId * radixSortBuckets + digits[ j ] ];
               const int roundOffset = *counter;
               __syncwarp( activeMask );
               if( rank == 0 )
                  *counter = roundOffset + radixSortPopcount( match );
               __syncwarp( activeMask );
               itemOffsets[ j ] = roundOffset + rank;
            }
         }
      }
      __syncthreads();

      // exclusive scan of the warp offsets of each digit (in place), with
      // one thread per digit, and the per-digit counts into s_digitStart
      // with 512-thread blocks only the first radixSortBuckets threads
      // own a digit of the scan
      if( digit < radixSortBuckets ) {
         int digitCount = 0;
         #pragma unroll
         for( int w = 0; w < maxWarps; w++ ) {
            const int idx = w * radixSortBuckets + digit;
            const int countInWarp = s_warpOffsets[ idx ];
            s_warpOffsets[ idx ] = digitCount;
            digitCount += countInWarp;
         }
         s_digitStart[ digit + 1 ] = digitCount;
      }
      __syncthreads();

      // fold the warp part of the rank offsets into the items in THIS
      // window, before the raking barrier: it overlaps the raking scan of
      // the first warp (the rake touches only s_digitStart), so the other
      // warps hide the fold's latency behind it
      if constexpr( fullTile ) {
         #pragma unroll
         for( int j = 0; j < itemsPerThread; j++ )
            itemOffsets[ j ] += s_warpOffsets[ warpId * radixSortBuckets + digits[ j ] ];
      }
      else {
         #pragma unroll
         for( int j = 0; j < itemsPerThread; j++ ) {
            const int idxInTile = warpId * ( warpSize * itemsPerThread ) + j * static_cast< int >( warpSize ) + lane;
            if( idxInTile < n )
               itemOffsets[ j ] += s_warpOffsets[ warpId * radixSortBuckets + digits[ j ] ];
         }
      }

      // turn the digit counts into the tile-local starts of the digit runs
      // by a raking scan of the first warp (identical to
      // radixSortOnesweepKernel), and detect the single-digit case
      if( warpId == 0 ) {
         constexpr int digitsPerThread = radixSortBuckets / Backend::getWarpSize();
         int counts[ digitsPerThread ];
         int sum = 0;
         #pragma unroll
         for( int k = 0; k < digitsPerThread; k++ ) {
            counts[ k ] = s_digitStart[ lane * digitsPerThread + k + 1 ];
            sum += counts[ k ];
         }
         int inclusive = sum;
         #pragma unroll
         for( int off = 1; off < warpSize; off <<= 1 ) {
            const int v = __shfl_up_sync( fullMask, inclusive, off );
            if( lane >= off )
               inclusive += v;
         }
         int running = inclusive - sum;
         #pragma unroll
         for( int k = 0; k < digitsPerThread; k++ ) {
            running += counts[ k ];
            s_digitStart[ lane * digitsPerThread + k + 1 ] = running;
         }

         // if all items fall into the same digit bin, the bin is recorded so
         // that the permute (an identity permutation) can be skipped;
         // at most one bin can own all items, since the counts sum to the
         // tile size, so the write below has a single writer
         int single = -1;
         #pragma unroll
         for( int k = 0; k < digitsPerThread; k++ )
            if( counts[ k ] == n )
               single = lane * digitsPerThread + k;
         const RadixSortWarpMask ballot = __ballot_sync( fullMask, single >= 0 );
         if( single >= 0 )
            s_singleDigit = single;
         else if( lane == 0 && ballot == 0 )
            s_singleDigit = -1;
      }
      __syncthreads();

      // a single-digit pass is the identity permutation: skip the permute
      // and keep the keys in their registers (the branch is uniform across
      // the block)
      if( s_singleDigit < 0 ) {
         // fold the digit starts and stage the register keys into the
         // exchange tile, grouped by digit
         if constexpr( fullTile ) {
            #pragma unroll
            for( int j = 0; j < itemsPerThread; j++ ) {
               itemOffsets[ j ] += s_digitStart[ digits[ j ] ];
               s_exchange[ itemOffsets[ j ] ] = keys[ j ];
            }
         }
         else {
            #pragma unroll
            for( int j = 0; j < itemsPerThread; j++ ) {
               const int idxInTile = warpId * ( warpSize * itemsPerThread ) + j * static_cast< int >( warpSize ) + lane;
               if( idxInTile < n ) {
                  itemOffsets[ j ] += s_digitStart[ digits[ j ] ];
                  s_exchange[ itemOffsets[ j ] ] = keys[ j ];
               }
            }
         }

         // read the keys back into the registers in the new warp-major
         // ownership; the exchange is in its own shared region, so the
         // counter zeroing of the next pass may overlap these reads without
         // a barrier between them
         __syncthreads();
         if constexpr( fullTile ) {
            #pragma unroll
            for( int j = 0; j < itemsPerThread; j++ ) {
               const int idxInTile = warpId * ( warpSize * itemsPerThread ) + j * static_cast< int >( warpSize ) + lane;
               keys[ j ] = s_exchange[ idxInTile ];
            }
         }
         else {
            #pragma unroll
            for( int j = 0; j < itemsPerThread; j++ ) {
               const int idxInTile = warpId * ( warpSize * itemsPerThread ) + j * static_cast< int >( warpSize ) + lane;
               if( idxInTile < n )
                  keys[ j ] = s_exchange[ idxInTile ];
            }
         }
      }
   }

   // write the sorted keys back with coalesced stores, decoding them to the
   // values (the key mapping is a bit-pattern bijection, so the output is
   // identical to sorting the values directly)
   if constexpr( fullTile ) {
      #pragma unroll
      for( int j = 0; j < itemsPerThread; j++ ) {
         const int idxInTile = warpId * ( warpSize * itemsPerThread ) + j * static_cast< int >( warpSize ) + lane;
         output[ idxInTile ] = radixSortKeyValue< Value, descending >( keys[ j ] );
      }
   }
   else {
      #pragma unroll
      for( int j = 0; j < itemsPerThread; j++ ) {
         const int idxInTile = warpId * ( warpSize * itemsPerThread ) + j * static_cast< int >( warpSize ) + lane;
         if( idxInTile < n )
            output[ idxInTile ] = radixSortKeyValue< Value, descending >( keys[ j ] );
      }
   }
}

#endif

/**
 * \brief Kernel sorting a single tile of at most \ref radixSortTileSize
 * elements in shared memory.
 *
 * Arrays of at most one tile do not benefit from the multi-tile machinery
 * of the general driver: the histograms, the decoupled lookback and the
 * ping-pong buffers are pure overhead at this size. A single thread block
 * loads the whole array into shared memory, performs all digit-binning
 * passes there, and writes the sorted data back, so the sort costs a single
 * kernel launch and needs no temporary buffers at all (the sorting itself
 * is \ref radixSortBlockSortBody).
 *
 * \param view is the view of the array to be sorted in place; its size must
 *              be at most \ref radixSortTileSize.
 */
template< typename Value, typename Index, bool descending, bool fullTile = false >
__global__
void
radixSortSingleTileKernel( Containers::ArrayView< Value, Devices::GPU, Index > view )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   constexpr int exchangeBytes = radixSortBlockSortExchangeBytes< Value, radixSortBlockSize, radixSortItemsPerThread >();
   constexpr int maxWarps = radixSortWarpsPerBlock( radixSortBlockSize );
   // the exchange tile is aligned for the radix sort key
   __shared__ __align__( 8 ) unsigned char s_exchange[ exchangeBytes ];
   __shared__ int s_warpOffsets[ maxWarps * radixSortBuckets ];
   __shared__ int s_digitStart[ radixSortBuckets + 1 ];
   __shared__ int s_singleDigit;
   radixSortBlockSortBody< Value, descending, radixSortBlockSize, radixSortItemsPerThread, fullTile >(
      view.getData(),
      view.getData(),
      static_cast< int >( view.getSize() ),
      reinterpret_cast< RadixSortKey< Value >* >( s_exchange ),
      s_warpOffsets,
      s_digitStart,
      s_singleDigit );
#endif
}

/**
 * \brief Kernel sorting one slice of the array per block, fully in shared
 * memory (the block-sort stage of the block-sort + merge path).
 *
 * Each block loads its `blockThreads * itemsPerThread`-element slice of the
 * input, sorts it by all digit passes in shared memory (reusing \ref
 * radixSortBlockSortBody), and stores the sorted slice into the selected
 * destination buffer. The last block handles the tail of the array exactly
 * like the single-tile kernel handles a partial tile - masked warp
 * collectives without any padding keys - so the stored slices contain only
 * real keys and the merge stage never reads past the array end.
 *
 * \param view is the view of the array to be sorted (the input and, unless
 *             \p dstIsAux is set, also the destination).
 * \param aux is the view of the auxiliary array of the workspace; it is used
 *            as the destination when \p dstIsAux is set and ignored
 *            otherwise (its size is at least the size of \p view).
 * \param dstIsAux selects the destination of the sorted slices: the
 *                 auxiliary array when non-zero, the sorted array itself
 *                 otherwise. The host knows the merge count before the
 *                 launch and picks the destination so that the final merge
 *                 writes the array being sorted.
 * \tparam blockThreads is the block size of the kernel (defaults to \ref
 *                     radixSortBlockSize).
 * \tparam itemsPerThread is the number of elements per thread; the block
 *                        capacity is `blockThreads * itemsPerThread`
 *                        elements.
 */
template<
   typename Value,
   typename Index,
   bool descending,
   int blockThreads = radixSortBlockSize,
   int itemsPerThread = radixSortItemsPerThread >
__global__
void
radixSortBlockSortKernel(
   Containers::ArrayView< Value, Devices::GPU, Index > view,
   Containers::ArrayView< Value, Devices::GPU, Index > aux,
   int dstIsAux )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   Backend::gridDependencySynchronize();
   constexpr int capacity = blockThreads * itemsPerThread;
   constexpr int exchangeBytes = radixSortBlockSortExchangeBytes< Value, blockThreads, itemsPerThread >();
   constexpr int maxWarps = radixSortWarpsPerBlock( blockThreads );
   const Index n = view.getSize();
   const Index begin = static_cast< Index >( blockIdx.x ) * static_cast< Index >( capacity );
   if( begin >= n )
      return;
   const int count = static_cast< int >( TNL::min( static_cast< Index >( capacity ), n - begin ) );
   Value* const dst = dstIsAux != 0 ? aux.getData() : view.getData();
   // the exchange tile is aligned for the radix sort key
   __shared__ __align__( 8 ) unsigned char s_exchange[ exchangeBytes ];
   __shared__ int s_warpOffsets[ maxWarps * radixSortBuckets ];
   __shared__ int s_digitStart[ radixSortBuckets + 1 ];
   __shared__ int s_singleDigit;
   #if defined( __CUDACC__ )
   // the 4-byte blocks of the block-merge path are full except for the
   // last one, so they can skip the partial-tile bounds and masks
   if constexpr( sizeof( Value ) == 4 ) {
      if( count == capacity ) {
         radixSortBlockSortBody< Value, descending, blockThreads, itemsPerThread, true >(
            view.getData() + begin,
            dst + begin,
            count,
            reinterpret_cast< RadixSortKey< Value >* >( s_exchange ),
            s_warpOffsets,
            s_digitStart,
            s_singleDigit );
         Backend::triggerProgrammaticLaunchCompletion();
         return;
      }
   }
   #endif
   radixSortBlockSortBody< Value, descending, blockThreads, itemsPerThread >(
      view.getData() + begin,
      dst + begin,
      count,
      reinterpret_cast< RadixSortKey< Value >* >( s_exchange ),
      s_warpOffsets,
      s_digitStart,
      s_singleDigit );
   Backend::triggerProgrammaticLaunchCompletion();
#endif
}

#if defined( __CUDACC__ ) || defined( __HIP__ )

/**
 * \brief Returns the number of items of a sorted run that must precede
 * the item with the given radix sort key (the rank of the key).
 *
 * The run is a segment `src[ start, start + length )` of the source
 * buffer, sorted in the order of the radix sort keys (\ref radixSortKey
 * with the sort order). The rank is found by one binary search over the
 * run: when \p equalPrecedes is false, the partner items with an equal
 * key follow the ranked item, so the rank is the lower bound of the key;
 * when it is true, they precede it and the rank is the upper bound. The
 * asymmetry makes the ties of the merge favour the earlier run, which
 * keeps the merged output identical to the merge-path split it replaced
 * (and would preserve the stability of the sort if payloads were ever
 * added). The comparisons are done on the order-preserving sort keys,
 * never on the values, so the merge agrees with the radix passes for
 * every input the sort accepts (including floating-point NaNs and
 * negative zeros, whose value comparisons would disagree with the key
 * order). An empty run yields a zero rank, so an item with an unpaired
 * trailing run is copied by the merge kernel as-is.
 *
 * \param src points to the buffer holding the run.
 * \param start is the offset of the run in \p src.
 * \param length is the length of the run.
 * \param key is the already-transformed radix sort key of the ranked item.
 * \param equalPrecedes tells whether the partner items with an equal key
 *                      precede the ranked item (the upper bound) or
 *                      follow it (the lower bound).
 *
 * \return The number of run items that must precede the ranked item.
 */
template< typename Value, bool descending >
__device__
__forceinline__ int
radixSortPartnerRank( const Value* src, int start, int length, RadixSortKey< Value > key, bool equalPrecedes )
{
   int lo = 0;
   int hi = length;
   while( lo < hi ) {
      const int mid = ( lo + hi ) / 2;
      // the partner item at mid precedes the ranked item when it is
      // strictly smaller, or also when it is equal and the ties of the
      // merge send the partner items first
      const auto partnerKey = radixSortKey< Value, descending >( src[ start + mid ] );
      const bool advance = equalPrecedes ? partnerKey <= key : partnerKey < key;
      if( advance )
         lo = mid + 1;
      else
         hi = mid;
   }
   return lo;
}

/**
 * \brief Overload of \ref radixSortPartnerRank ranking against a run of
 * already-transformed keys (the staged partner run of the merge kernel).
 *
 * \param src points to the staged radix sort keys of the partner run.
 * \param length is the length of the run.
 * \param key is the already-transformed radix sort key of the ranked item.
 * \param equalPrecedes tells whether the partner items with an equal key
 *                      precede the ranked item (the upper bound) or
 *                      follow it (the lower bound).
 *
 * \return The number of run items that must precede the ranked item.
 */
template< typename Value >
__device__
__forceinline__ int
radixSortPartnerRankKeys( const RadixSortKey< Value >* src, int length, RadixSortKey< Value > key, bool equalPrecedes )
{
   int lo = 0;
   int hi = length;
   while( lo < hi ) {
      const int mid = ( lo + hi ) / 2;
      const auto partnerKey = src[ mid ];
      const bool advance = equalPrecedes ? partnerKey <= key : partnerKey < key;
      if( advance )
         lo = mid + 1;
      else
         hi = mid;
   }
   return lo;
}

//! \brief Returns the number of partner keys staged in shared memory by the
//! merge kernel when partner staging is enabled (the 2,048-element runs of
//! the 4-byte small-size path, 8 KiB).
__cuda_callable__
constexpr int
radixSortMergeStagedPartnerKeys()
{
   return 2048;
}

/**
 * \brief Kernel merging adjacent sorted blocks of the block-sort + merge
 * path (the merge stage).
 *
 * One kernel of the sequence merges the adjacent sorted runs of length
 * \p runLength into runs of `2 * runLength`, ping-ponging between the
 * sorted array and the auxiliary array (the host knows the number of merge
 * passes, so it picks the destinations such that the final merge writes
 * the sorted array). Each block owns a contiguous tile of `blockThreads *
 * itemsPerThread` items of the *source* buffer: since the tile size
 * divides the block-sort capacity, the capacity divides every run length,
 * and the merge units start at multiples of the unit length, a tile never
 * crosses a run boundary, so every item of the tile belongs to the same
 * run of its merge unit (a trailing unit with a short first run has an
 * empty second run, which cannot start a tile's run either). Every thread
 * loads its own item, transforms it to the radix sort key once, and ranks
 * it against the items of the *partner* run by one binary search (see
 * \ref radixSortPartnerRank). The basic variant re-reads the partner run
 * from the global memory and transforms its items to keys at every search
 * step - no shared memory and no block synchronization. When \p
 * stagePartner is set, the block stages the keys of the partner run into
 * the shared memory once, guarded by one block synchronization, and the
 * searches rank against the staged keys. The item is then stored directly
 * to its merged position:
 *
 * - an item of the first run goes to `own index + rank`, since the merged
 *   pair starts at the first run;
 * - an item of the second run goes to
 *   `first + (own index - second) + rank`.
 *
 * All indices are clamped to the array size - the runs need not have
 * equal lengths and their number need not be a power of two: a trailing
 * unit with an empty second run degenerates into a copy pass (the rank
 * of an empty partner run is zero).
 *
 * \param view is the view of the array being sorted (one of the two
 *             ping-pong buffers).
 * \param aux is the view of the auxiliary array of the workspace (the
 *            other ping-pong buffer; its size is at least the size of
 *            \p view).
 * \param runLength is the length of the runs merged by this pass.
 * \param dstIsAux selects the destination of this pass: the auxiliary
 *                 array when non-zero, the sorted array otherwise (the
 *                 source is the other buffer).
 * \tparam blockThreads is the block size of the kernel.
 * \tparam itemsPerThread is the number of merged items per thread; the
 *                        tile size `blockThreads * itemsPerThread` must
 *                        divide the block-sort capacity so that tiles
 *                        never cross merge-unit boundaries.
 * \tparam stagePartner selects the staged variant of the ranking: the block
 *                      loads the partner run's keys into the shared memory
 *                      once and ranks against them instead of re-reading
 *                      the global memory in every search step.
 */
template<
   typename Value,
   typename Index,
   bool descending,
   int blockThreads = radixSortBlockSize,
   int itemsPerThread = radixSortBlockMergeSmallMergeItemsPerThread,
   bool stagePartner = false >
__global__
void
radixSortMergeKernel(
   Containers::ArrayView< Value, Devices::GPU, Index > view,
   Containers::ArrayView< Value, Devices::GPU, Index > aux,
   Index runLength,
   int dstIsAux )
{
   Backend::gridDependencySynchronize();
   constexpr int tileSize = blockThreads * itemsPerThread;
   const Index n = view.getSize();
   const Index tileStart = static_cast< Index >( blockIdx.x ) * static_cast< Index >( tileSize );
   if( tileStart >= n )
      return;
   const Index tileEnd = TNL::min( tileStart + static_cast< Index >( tileSize ), n );

   const Value* const src = dstIsAux != 0 ? view.getData() : aux.getData();
   Value* const dst = dstIsAux != 0 ? aux.getData() : view.getData();

   // the merge unit of the tile: adjacent runs of runLength items each,
   // clamped to the array end (the second run of the last unit may be
   // empty or short, the first one is never empty since the tile exists)
   const Index unit = tileStart / ( runLength + runLength );
   const Index unitStart = unit * ( runLength + runLength );
   const Index first = unitStart;
   const Index firstLength = TNL::min( runLength, n - unitStart );
   const Index second = unitStart + firstLength;
   const Index secondLength = TNL::min( runLength, n - second );

   // the tile lies inside one run, so the whole block ranks its items
   // against the same partner run: the second run for a tile of the
   // first run, the first run for a tile of the second run
   const bool tileInFirst = tileStart < second;
   const Index partnerStart = tileInFirst ? second : first;
   const Index partnerLength = tileInFirst ? secondLength : firstLength;

   // the partner run is shared by the whole block, so the staged path
   // loads it once into shared memory and ranks against the keys there
   // instead of re-reading the global memory in every search step
   __shared__ RadixSortKey< Value > s_partner[ stagePartner ? radixSortMergeStagedPartnerKeys() : 1 ];
   if constexpr( stagePartner ) {
      const int stagedLength = static_cast< int >( partnerLength );
      TNL_ASSERT_LE(
         stagedLength, radixSortMergeStagedPartnerKeys(), "the staged partner run must fit into the shared-memory buffer" );
      for( int i = static_cast< int >( threadIdx.x ); i < stagedLength; i += blockThreads )
         s_partner[ i ] = radixSortKey< Value, descending >( src[ partnerStart + i ] );
      __syncthreads();
   }

   // place the block-strided items of the tile: each item is stored to
   // its merged position given by its rank in the partner run
   const int tileLength = static_cast< int >( tileEnd - tileStart );
   #pragma unroll
   for( int j = 0; j < itemsPerThread; j++ ) {
      const int m = static_cast< int >( threadIdx.x ) + j * blockThreads;
      if( m < tileLength ) {
         const Index ownAbsIndex = tileStart + static_cast< Index >( m );
         const Value ownValue = src[ ownAbsIndex ];
         const auto ownKey = radixSortKey< Value, descending >( ownValue );
         int rank;
         if constexpr( stagePartner )
            rank = radixSortPartnerRankKeys< Value >( s_partner, static_cast< int >( partnerLength ), ownKey, ! tileInFirst );
         else
            rank = radixSortPartnerRank< Value, descending >(
               src, static_cast< int >( partnerStart ), static_cast< int >( partnerLength ), ownKey, ! tileInFirst );
         if( tileInFirst )
            dst[ ownAbsIndex + static_cast< Index >( rank ) ] = ownValue;
         else
            dst[ first + ( ownAbsIndex - second ) + static_cast< Index >( rank ) ] = ownValue;
      }
   }
   Backend::triggerProgrammaticLaunchCompletion();
}

#endif

#if defined( __CUDACC__ ) || defined( __HIP__ )

   //! \brief CUDA/HIP graph type aliases used by \ref RadixSortGraphCache.
   #if defined( __CUDACC__ )
using RadixSortGraphT = cudaGraph_t;
using RadixSortGraphExecT = cudaGraphExec_t;
using RadixSortGraphNodeT = cudaGraphNode_t;
using RadixSortKernelNodeParams = cudaKernelNodeParams;
   #else
using RadixSortGraphT = hipGraph_t;
using RadixSortGraphExecT = hipGraphExec_t;
using RadixSortGraphNodeT = hipGraphNode_t;
using RadixSortKernelNodeParams = hipKernelNodeParams;
   #endif

//! \brief Begins the capture of the launches issued to `stream` (the
//! thread-local mode keeps the capture unaffected by the other threads).
inline void
radixSortGraphBeginCapture( Backend::stream_t stream )
{
   #if defined( __CUDACC__ )
   TNL_BACKEND_SAFE_CALL( cudaStreamBeginCapture( stream, cudaStreamCaptureModeThreadLocal ) );
   #else
   TNL_BACKEND_SAFE_CALL( hipStreamBeginCapture( stream, hipStreamCaptureModeThreadLocal ) );
   #endif
}

//! \brief Ends the capture and returns the captured graph template.
inline RadixSortGraphT
radixSortGraphEndCapture( Backend::stream_t stream )
{
   RadixSortGraphT graph;
   #if defined( __CUDACC__ )
   TNL_BACKEND_SAFE_CALL( cudaStreamEndCapture( stream, &graph ) );
   #else
   TNL_BACKEND_SAFE_CALL( hipStreamEndCapture( stream, &graph ) );
   #endif
   return graph;
}

/**
 * \brief Returns the handle of the node that the next operation captured by
 * `stream` would depend on.
 *
 * The captured launch sequence is a linear chain, so the single dependency
 * is the handle of the last appended node. The handle belongs to the
 * captured graph template, which must stay alive for the executable-graph
 * parameter updates (the graph API refers the updated nodes by their
 * template handles).
 */
inline RadixSortGraphNodeT
radixSortGraphLastNode( Backend::stream_t stream )
{
   #if defined( __CUDACC__ )
   cudaStreamCaptureStatus status;
   cudaGraph_t graph;
   const cudaGraphNode_t* dependencies = nullptr;
   std::size_t dependenciesCount = 0;
      #if CUDART_VERSION >= 13000
   TNL_BACKEND_SAFE_CALL(
      cudaStreamGetCaptureInfo( stream, &status, nullptr, &graph, &dependencies, nullptr, &dependenciesCount ) );
      #else
   TNL_BACKEND_SAFE_CALL( cudaStreamGetCaptureInfo( stream, &status, nullptr, &graph, &dependencies, &dependenciesCount ) );
      #endif
   #else
   hipStreamCaptureStatus status;
   hipGraph_t graph;
   const hipGraphNode_t* dependencies = nullptr;
   std::size_t dependenciesCount = 0;
   TNL_BACKEND_SAFE_CALL( hipStreamGetCaptureInfo_v2( stream, &status, nullptr, &graph, &dependencies, &dependenciesCount ) );
   #endif
   TNL_ASSERT_EQ( dependenciesCount, 1U, "the captured sequence is a linear chain" );
   return dependencies[ 0 ];
}

//! \brief Instantiates the captured graph template into an executable graph.
inline void
radixSortGraphInstantiate( RadixSortGraphExecT& graphExec, RadixSortGraphT graph )
{
   #if defined( __CUDACC__ )
   TNL_BACKEND_SAFE_CALL( cudaGraphInstantiate( &graphExec, graph, 0 ) );
   #else
   TNL_BACKEND_SAFE_CALL( hipGraphInstantiate( &graphExec, graph, nullptr, nullptr, 0 ) );
   #endif
}

//! \brief Launches the executable graph on `stream`.
inline void
radixSortGraphLaunch( RadixSortGraphExecT graphExec, Backend::stream_t stream )
{
   #if defined( __CUDACC__ )
   TNL_BACKEND_SAFE_CALL( cudaGraphLaunch( graphExec, stream ) );
   #else
   TNL_BACKEND_SAFE_CALL( hipGraphLaunch( graphExec, stream ) );
   #endif
}

//! \brief Updates the parameters of one kernel node of the executable
//! graph (the node handle refers to the template the executable was
//! instantiated from).
inline void
radixSortGraphExecSetKernelNodeParams(
   RadixSortGraphExecT graphExec,
   RadixSortGraphNodeT node,
   const RadixSortKernelNodeParams& params )
{
   #if defined( __CUDACC__ )
   TNL_BACKEND_SAFE_CALL( cudaGraphExecKernelNodeSetParams( graphExec, node, &params ) );
   #else
   TNL_BACKEND_SAFE_CALL( hipGraphExecKernelNodeSetParams( graphExec, node, &params ) );
   #endif
}

//! \brief Destroys the executable graph.
inline void
radixSortGraphExecDestroy( RadixSortGraphExecT& graphExec )
{
   #if defined( __CUDACC__ )
   TNL_BACKEND_SAFE_CALL( cudaGraphExecDestroy( graphExec ) );
   #else
   TNL_BACKEND_SAFE_CALL( hipGraphExecDestroy( graphExec ) );
   #endif
   graphExec = nullptr;
}

//! \brief Destroys the graph template.
inline void
radixSortGraphDestroy( RadixSortGraphT& graph )
{
   #if defined( __CUDACC__ )
   TNL_BACKEND_SAFE_CALL( cudaGraphDestroy( graph ) );
   #else
   TNL_BACKEND_SAFE_CALL( hipGraphDestroy( graph ) );
   #endif
   graph = nullptr;
}

//! \brief Creates the non-blocking stream used for the graph capture.
inline void
radixSortGraphCreateCaptureStream( Backend::stream_t& stream )
{
   #if defined( __CUDACC__ )
   TNL_BACKEND_SAFE_CALL( cudaStreamCreateWithFlags( &stream, cudaStreamNonBlocking ) );
   #else
   TNL_BACKEND_SAFE_CALL( hipStreamCreateWithFlags( &stream, hipStreamNonBlocking ) );
   #endif
}

//! \brief Destroys the capture stream.
inline void
radixSortGraphDestroyStream( Backend::stream_t& stream )
{
   #if defined( __CUDACC__ )
   TNL_BACKEND_SAFE_CALL( cudaStreamDestroy( stream ) );
   #else
   TNL_BACKEND_SAFE_CALL( hipStreamDestroy( stream ) );
   #endif
   stream = nullptr;
}

/**
 * \brief Cache of the captured kernel-launch sequence of the radix sort
 * driver.
 *
 * The host-side launch sequence of the radix sort is static for a given
 * (array size, sort order, device, set of workspace buffer pointers): all
 * grid sizes and kernel arguments are computed on the host and only the
 * pass-skip decisions are made on the device. A workspace therefore caches
 * one captured CUDA/HIP graph and replays it with a single graph launch on
 * the calls with a matching key, which removes the per-kernel launch
 * overhead of the driver.
 *
 * The kernels referencing the user array (the total histogram, the binnings
 * and the copy-back) take it as their first argument, so a sort of a
 * *different* array of the cached size and order patches only the data
 * pointer of the recorded kernel arguments (the array views carry the data
 * pointer as their first member).
 *
 * \note The cache is thread-compatible with the workspace contract: the
 * sorts sharing one workspace must be ordered on the same stream, which
 * also orders the replays of the cached graph. One executable graph must
 * not be relaunched while its previous launch is still pending on another
 * stream; the single-stream contract implies that.
 */
struct RadixSortGraphCache
{
   //! Maximum number of kernel arguments of a recorded node (the widest
   //! signature is the binning kernel with 9 arguments).
   static constexpr std::size_t maxNodeArgs = 10;

   //! \brief Recorded kernel node referencing the user array, with owned
   //! copies of its arguments.
   struct ViewNode
   {
      //! Handle of the node in the captured graph template.
      RadixSortGraphNodeT node = nullptr;
      //! Kernel parameters referencing `argStorage`.
      RadixSortKernelNodeParams params{};
      //! Pointers to the arguments stored in `argStorage`.
      void* argPointers[ maxNodeArgs ] = {};
      //! Owned copies of the kernel arguments, 16-byte aligned per
      //! argument; the first argument is always the array view of the
      //! user data, whose data pointer is its first member.
      alignas( 16 ) unsigned char argStorage[ 16 * maxNodeArgs ] = {};
   };

   RadixSortGraphCache() = default;

   //! Destroys the graph objects and the capture stream.
   ~RadixSortGraphCache()
   {
      clearGraph();
      if( captureStream != nullptr )
         radixSortGraphDestroyStream( captureStream );
   }

   // the graph handles are uniquely owned; copying is implemented by the
   // workspace (it copies the buffers and leaves a default-constructed
   // cache which captures its own graph on demand)
   RadixSortGraphCache( const RadixSortGraphCache& ) = delete;
   RadixSortGraphCache&
   operator=( const RadixSortGraphCache& ) = delete;

   RadixSortGraphCache( RadixSortGraphCache&& other ) noexcept
   {
      stealFrom( other );
   }

   RadixSortGraphCache&
   operator=( RadixSortGraphCache&& other ) noexcept
   {
      if( this != &other ) {
         clearGraph();
         if( captureStream != nullptr )
            radixSortGraphDestroyStream( captureStream );
         stealFrom( other );
      }
      return *this;
   }

   //! \brief Destroys the captured graph objects and drops the cache key
   //! (the capture stream is kept for the next capture).
   void
   clearGraph()
   {
      if( graphExec != nullptr )
         radixSortGraphExecDestroy( graphExec );
      if( graph != nullptr )
         radixSortGraphDestroy( graph );
      size = 0;
      descending = false;
      device = -1;
      auxData = nullptr;
      digitBaseData = nullptr;
      tileStatusData = nullptr;
      passFlagsData = nullptr;
      viewData = nullptr;
      viewNodes.clear();
   }

   /**
    * \brief Patches the user-array pointer in the recorded kernel nodes.
    *
    * Every recorded kernel takes the user array view as its first argument
    * and the array view stores the data pointer as its first member, so
    * patching the pointer of the first argument redirects the kernels to
    * the new array (the view size stays the cached size).
    */
   void
   patchViews( const void* newData )
   {
      for( auto& viewNode : viewNodes ) {
         std::memcpy( viewNode.argStorage, &newData, sizeof( newData ) );
         radixSortGraphExecSetKernelNodeParams( graphExec, viewNode.node, viewNode.params );
      }
      viewData = newData;
   }

   //! \brief Stream used for the graph capture (owned, created lazily). The
   //! capture cannot use the driver's stream: the launches issued during
   //! the capture would otherwise become an implicit part of the graph of
   //! the caller instead of being replayed on it.
   Backend::stream_t captureStream = nullptr;

   //! \brief Captured launch sequence; the node handles of `viewNodes`
   //! refer to this template, which must therefore stay alive.
   RadixSortGraphT graph = nullptr;

   //! \brief Executable graph replayed by the sorts with a matching key.
   RadixSortGraphExecT graphExec = nullptr;

   //! \brief Array size the graph was captured for (the launch
   //! configuration depends on it).
   std::size_t size = 0;

   //! \brief Sort order the graph was captured for (a workspace shared by
   //! ascending and descending sorts).
   bool descending = false;

   //! \brief Device the graph was captured on (-1 while no graph is held).
   int device = -1;

   //! \brief Buffer pointers referenced by the captured kernels; a change
   //! (e.g., after the workspace grows) invalidates the graph.
   const void* auxData = nullptr;
   const void* digitBaseData = nullptr;
   const void* tileStatusData = nullptr;
   const void* passFlagsData = nullptr;

   //! \brief User-array pointer referenced by the recorded kernel nodes.
   const void* viewData = nullptr;

   //! \brief Recorded kernel nodes referencing the user array (the total
   //! histogram, the binnings and the copy-back). A deque keeps the node
   //! objects address-stable, which the parameters' pointers into
   //! `argStorage` rely on.
   std::deque< ViewNode > viewNodes;

private:
   //! \brief Takes the ownership of \p other (leaving it empty).
   void
   stealFrom( RadixSortGraphCache& other ) noexcept
   {
      captureStream = other.captureStream;
      graph = other.graph;
      graphExec = other.graphExec;
      size = other.size;
      descending = other.descending;
      device = other.device;
      auxData = other.auxData;
      digitBaseData = other.digitBaseData;
      tileStatusData = other.tileStatusData;
      passFlagsData = other.passFlagsData;
      viewData = other.viewData;
      viewNodes = std::move( other.viewNodes );
      other.captureStream = nullptr;
      other.graph = nullptr;
      other.graphExec = nullptr;
      other.size = 0;
      other.device = -1;
      other.viewData = nullptr;
   }
};

/**
 * \brief Records the kernel that was just launched into the capturing
 * stream as a view-referencing node of the cache.
 *
 * The arguments are copied into the node record so that the user-array
 * pointer can be patched later (see \ref RadixSortGraphCache); the argument
 * values must be identical to the ones of the launch.
 */
template< typename KernelFunction, typename... Args >
void
radixSortRecordGraphViewNode(
   RadixSortGraphCache& cache,
   Backend::stream_t stream,
   KernelFunction kernel,
   const Backend::LaunchConfiguration& launch_config,
   const Args&... args )
{
   static_assert( sizeof...( Args ) <= RadixSortGraphCache::maxNodeArgs );
   // the record is built in place: the kernel parameters point into the
   // node's own storage, which must stay address-stable (see the deque of
   // RadixSortGraphCache)
   auto& viewNode = cache.viewNodes.emplace_back();
   std::size_t offset = 0;
   std::size_t argIndex = 0;
   const auto storeArg = [ &viewNode, &offset, &argIndex ]( const auto& arg )
   {
      // the kernel arguments are plain aggregates (pointers, sizes and the
      // (pointer, size) array views), so they are copied as bytes; note
      // that the views are not "trivially copyable" in the sense of the
      // type traits when compiled with -rdc=true, but they stay
      // standard-layout aggregates here
      static_assert( std::is_standard_layout_v< std::decay_t< decltype( arg ) > > );
      std::memcpy( viewNode.argStorage + offset, &arg, sizeof( arg ) );
      viewNode.argPointers[ argIndex ] = viewNode.argStorage + offset;
      argIndex++;
      offset += ( sizeof( arg ) + 15 ) / 16 * 16;
   };
   ( storeArg( args ), ... );
   TNL_ASSERT_LE( offset, sizeof( viewNode.argStorage ), "the recorded arguments must fit the node storage" );
   viewNode.params.func = reinterpret_cast< void* >( kernel );
   viewNode.params.gridDim = launch_config.gridSize;
   viewNode.params.blockDim = launch_config.blockSize;
   viewNode.params.sharedMemBytes = static_cast< unsigned int >( launch_config.dynamicSharedMemorySize );
   viewNode.params.kernelParams = viewNode.argPointers;
   viewNode.params.extra = nullptr;
   viewNode.node = radixSortGraphLastNode( stream );
}

#endif

/**
 * \brief Workspace of the temporary buffers of the radix sort driver.
 *
 * The radix sort driver needs an auxiliary array of the size of the input
 * (the ping-pong buffer of the sweeps), the digit histograms of the passes,
 * the tile status counters of the decoupled lookback and the pass flags.
 * The latter three metadata buffers are views into a single allocation to
 * reduce the host-side allocation cost of a fresh workspace.
 * A default-constructed workspace owns no memory; \ref setSize grows the
 * buffers to the requested size and they are never shrunk, so a workspace
 * reused across sorts performs no device memory allocation at all once the
 * buffers fit the input. The auxiliary array is the dominant buffer (one
 * value per element), but even the small metadata allocations cost host
 * time when a fresh workspace is constructed and destroyed for every sort.
 *
 * The value, device and index types of the buffers must match the sorted
 * array, which is enforced by the `sort` overloads of \ref RadixSort
 * taking the workspace.
 *
 * \note Like the lookback states cache of the GPU scan (see
 * \ref TNL::Algorithms::detail::lookbackStatesCache), the workspace carries
 * state between asynchronous kernel launches, so the sorts sharing one
 * workspace must be ordered on the same stream and must not overlap.
 *
 * \tparam Value is the value type of the arrays to be sorted.
 * \tparam Device is the device type, only \ref Devices::GPU is implemented.
 * \tparam Index is the index type of the arrays to be sorted.
 */
template< typename Value, typename Device, typename Index >
struct RadixSortWorkspace
{
   static_assert( std::is_same_v< Device, Devices::GPU >, "RadixSort is implemented only for the GPU device" );
   static_assert( std::is_arithmetic_v< Value >, "RadixSort supports only arithmetic value types" );
   static_assert( sizeof( Value ) <= 8, "RadixSort supports value types with at most 8 bytes" );

   RadixSortWorkspace() = default;
   ~RadixSortWorkspace() = default;

   /**
    * \brief Copying a workspace copies the buffers; the cached graph is
    * not copied (the copy captures its own graph on the first use).
    */
   RadixSortWorkspace( const RadixSortWorkspace& other )
   : aux( other.aux ),
     smallBuffers( other.smallBuffers )
   {
      bindSmallBuffers( other.tileStatus.getSize() );
   }

   RadixSortWorkspace&
   operator=( const RadixSortWorkspace& other )
   {
      const Index tileStatusSize = other.tileStatus.getSize();
      aux = other.aux;
      smallBuffers = other.smallBuffers;
      bindSmallBuffers( tileStatusSize );
#if defined( __CUDACC__ ) || defined( __HIP__ )
      // the buffers were deep-copied, so a cached graph of the assigned
      // workspace must not be replayed against them
      graphCache.clearGraph();
#endif
      return *this;
   }

   RadixSortWorkspace( RadixSortWorkspace&& other ) noexcept
   : aux( std::move( other.aux ) ),
     smallBuffers( std::move( other.smallBuffers ) )
#if defined( __CUDACC__ ) || defined( __HIP__ )
     ,
     graphCache( std::move( other.graphCache ) )
#endif
   {
      bindSmallBuffers( other.tileStatus.getSize() );
      other.resetSmallBufferViews();
   }

   RadixSortWorkspace&
   operator=( RadixSortWorkspace&& other ) noexcept( false )
   {
      if( this != &other ) {
         const Index tileStatusSize = other.tileStatus.getSize();
         aux = std::move( other.aux );
         smallBuffers = std::move( other.smallBuffers );
#if defined( __CUDACC__ ) || defined( __HIP__ )
         graphCache = std::move( other.graphCache );
#endif
         bindSmallBuffers( tileStatusSize );
         other.resetSmallBufferViews();
      }
      return *this;
   }

   /**
    * \brief Grows the buffers so that an array of `size` elements can be
    * sorted.
    *
    * The buffers keep their capacity when `size` shrinks - only the
    * buffers which cannot hold a `size`-element array are reallocated.
    */
   void
   setSize( const Index size )
   {
      // the sweeps ping-pong the whole array, so the auxiliary array must
      // hold the whole input; it is by far the largest buffer
      if( aux.getSize() < size )
         aux.setSize( size );

      constexpr int passes = static_cast< int >( sizeof( Value ) );
      Index requiredTileStatusSize = tileStatus.getSize();

      // one status counter per (tile, digit) plus the work counter, with
      // one such region per radix pass; the number of tiles of a strip is
      // capped by the maximum strip size of 2^28 elements, so the buffer
      // stops growing once it can hold the counters of a full strip
      if( size > 0 ) {
         const Index tileSize = radixSortOnesweepTileSizeFor< Value >( size, Backend::getWarpSize( Backend::getDevice() ) );
         // computed without rounding up to avoid overflow of the index
         // type when the size is close to its maximum; the tiles of a full
         // strip are rounded up (a partial tile of a strip gets its own
         // status counters, plus one work counter at the end)
         const Index numTiles = size / tileSize + static_cast< Index >( size % tileSize != 0 );
         const Index maxStripTiles = TNL::min( numTiles, ( ( static_cast< Index >( 1 ) << 28 ) + tileSize - 1 ) / tileSize );
         // padded to a multiple of the bucket count so that every region
         // starts 1 KiB-aligned (keep in sync with the driver in radixSort)
         const Index requiredSize = static_cast< Index >( passes ) * ( ( maxStripTiles + 1 ) * radixSortBuckets );
         requiredTileStatusSize = TNL::max( requiredTileStatusSize, requiredSize );
      }

      // the histogram and flag sizes depend only on the value type; their
      // fixed offsets leave the variable-sized tile status region at the end
      if( smallBuffers.getSize() == 0 || tileStatus.getSize() < requiredTileStatusSize ) {
         smallBuffers.setSize( getSmallBufferWords( requiredTileStatusSize ) );
         bindSmallBuffers( requiredTileStatusSize );
      }
   }

   /**
    * \brief Zeroes the digit base offsets, the pass flags and the needed
    * prefix of the tile status counters by a single fill.
    *
    * The three metadata buffers are views into one contiguous allocation
    * (see \ref smallBuffers), so one fill covers them all: the digit base
    * offsets and the pass flags in full, plus \p tileStatusFill entries of
    * the tile status buffer. Only the needed prefix of the allocation is
    * zeroed - the buffers keep their capacity when the sorted arrays
    * shrink. Zeroing the pass flags is safe: the total histogram kernel
    * rewrites the skip slots as pending only after the fill has completed
    * and the histogram processing kernel rewrites the parity slots before
    * any sweep reads them.
    *
    * \param tileStatusFill is the number of tile status entries to zero
    *                      together with the metadata buffers.
    * \param config is the launch configuration of the fill kernel.
    */
   void
   zeroSmallBuffers( const Index tileStatusFill, const Backend::LaunchConfiguration& config )
   {
      const std::size_t bytes = tileStatusOffset + static_cast< std::size_t >( tileStatusFill ) * sizeof( unsigned int );
      const Index words = static_cast< Index >( ( bytes + sizeof( std::uint64_t ) - 1 ) / sizeof( std::uint64_t ) );
      Algorithms::fill< Devices::GPU >( smallBuffers.getData(), std::uint64_t{ 0 }, words, config );
   }

   //! \brief Auxiliary (ping-pong) array of at least the sorted size.
   Containers::Array< Value, Device, Index > aux;

private:
   // 64-bit words align all supported index types; 1 KiB-relative region
   // offsets preserve the tile status alignment assumed by the driver
   static constexpr std::size_t smallBufferAlignment = 1024;

   static constexpr std::size_t
   alignSmallBufferOffset( const std::size_t offset )
   {
      return ( offset + smallBufferAlignment - 1 ) / smallBufferAlignment * smallBufferAlignment;
   }

   static constexpr std::size_t digitBaseBytes = sizeof( Value ) * radixSortBuckets * sizeof( Index );
   static constexpr std::size_t passFlagsOffset = alignSmallBufferOffset( digitBaseBytes );
   // the skip flags and the buffer parities of the passes need `2 * passes + 1`
   // entries; the ticket slot of the fused histogram processing (see
   // radixSortTotalHistogramKernel) adds one when the fusion is enabled
   static constexpr int passFlagsEntries =
      2 * static_cast< int >( sizeof( Value ) ) + 1 + ( TNL_RADIX_SORT_FUSED_HISTOGRAMS ? 1 : 0 );
   static constexpr std::size_t passFlagsBytes = passFlagsEntries * sizeof( int );
   static constexpr std::size_t tileStatusOffset = alignSmallBufferOffset( passFlagsOffset + passFlagsBytes );

   static Index
   getSmallBufferWords( const Index tileStatusSize )
   {
      const std::size_t bytes = tileStatusOffset + static_cast< std::size_t >( tileStatusSize ) * sizeof( unsigned int );
      return static_cast< Index >( ( bytes + sizeof( std::uint64_t ) - 1 ) / sizeof( std::uint64_t ) );
   }

   //! \brief Owning allocation shared by the three metadata views.
   Containers::Array< std::uint64_t, Device, Index > smallBuffers;

   void
   bindSmallBuffers( const Index tileStatusSize )
   {
      if( smallBuffers.getSize() == 0 ) {
         resetSmallBufferViews();
         return;
      }
      auto* const base = reinterpret_cast< std::uint8_t* >( smallBuffers.getData() );
      constexpr int passes = static_cast< int >( sizeof( Value ) );
      digitBase.bind( reinterpret_cast< Index* >( base ), passes * radixSortBuckets );
      passFlags.bind( reinterpret_cast< int* >( base + passFlagsOffset ), static_cast< Index >( passFlagsEntries ) );
      if( tileStatusSize > 0 )
         tileStatus.bind( reinterpret_cast< unsigned int* >( base + tileStatusOffset ), tileStatusSize );
      else
         tileStatus.reset();
   }

   void
   resetSmallBufferViews()
   {
      digitBase.reset();
      tileStatus.reset();
      passFlags.reset();
   }

public:
   //! \brief Base offsets of the digit runs: `passes` x `radixSortBuckets` entries.
   Containers::ArrayView< Index, Device, Index > digitBase;

   //! \brief Status counters of the lookback tiles plus the work counter,
   //! with one region per radix pass (see \ref radixSort).
   Containers::ArrayView< unsigned int, Device, Index > tileStatus;

   //! \brief Skip flags and buffer-parity flags of the passes plus the fused-histogram ticket:
   //! `2 * passes + 1` entries, one more when the histogram fusion is enabled.
   Containers::ArrayView< int, Device, Index > passFlags;

#if defined( __CUDACC__ ) || defined( __HIP__ )
   /**
    * \brief Cache of the captured kernel-launch sequence replayed by the
    * sorts of a matching (array size, sort order, device and buffer
    * pointers), removing the per-kernel launch overhead of the driver.
    */
   RadixSortGraphCache graphCache;
#endif
};

#if defined( __CUDACC__ ) || defined( __HIP__ )

   #if TNL_RADIX_SORT_BLOCK_MERGE_SMALL

/**
 * \brief Launches the block-sort + merge kernel sequence of the small-size
 * path (see \ref TNL_RADIX_SORT_BLOCK_MERGE_SMALL).
 *
 * The sequence is host-static for a given array size: one block-sort
 * kernel (each block sorts its slice fully in shared memory) followed by
 * `ceil(log2(numBlocks))` merge kernels which merge the adjacent sorted
 * blocks. There are no fills, no global histograms and no copy-back: the
 * number of blocks (and hence of merge passes) is known before the first
 * launch, so the destination of every kernel is picked on the host such
 * that the final merge writes the array being sorted - the block sort
 * writes the auxiliary array when the number of merge passes is odd (the
 * first merge then copies back into the sorted array) and the sorted array
 * itself otherwise (the first merge writes into the auxiliary array). The
 * sequence uses no metadata buffers of the workspace, only the auxiliary
 * array, and like the sweep sequence it is graph-capturable: when \p cache
 * is not null, the stream must be under graph capture and the kernels are
 * recorded as view-referencing nodes.
 */
template<
   int itemsPerThread,
   typename Value,
   typename Device,
   typename Index,
   bool descending,
   int blockThreads = radixSortBlockSize,
   bool stageMergePartner = false >
void
radixSortBlockMergeSmallSequenceImpl(
   Containers::ArrayView< Value, Device, Index > view,
   RadixSortWorkspace< Value, Device, Index >& workspace,
   const Index n,
   Backend::stream_t stream,
   RadixSortGraphCache* cache )
{
   static_assert(
      itemsPerThread % radixSortBlockMergeSmallMergeItemsPerThread == 0, "the merge tile must divide the block-sort capacity" );
   constexpr int capacity = blockThreads * itemsPerThread;
   // the staged partner run of the merge kernel is bounded by the debug-only
   // TNL_ASSERT_LE in radixSortMergeKernel, so the invariant must also hold
   // at compile time: the block-sort capacity of the staged path is the whole
   // staged-partner buffer
   static_assert(
      ! stageMergePartner || capacity <= radixSortMergeStagedPartnerKeys(),
      "the staged partner run of the merge kernel must fit into the shared-memory buffer" );
   constexpr int mergeTileSize = radixSortBlockSize * radixSortBlockMergeSmallMergeItemsPerThread;
   constexpr auto blockSortKernel = radixSortBlockSortKernel< Value, Index, descending, blockThreads, itemsPerThread >;
   constexpr auto mergeKernel = radixSortMergeKernel<
      Value,
      Index,
      descending,
      radixSortBlockSize,
      radixSortBlockMergeSmallMergeItemsPerThread,
      stageMergePartner >;
   constexpr int maxBlocks = 1 << 20;

   // computed without rounding up to avoid overflow of the index type
   const Index numBlocks = n / capacity + static_cast< Index >( n % capacity != 0 );

   // the number of merge passes doubles the run length in every pass, so
   // the smallest power of two covering numBlocks is the pass count; the
   // block-sort destination follows from its parity (see the comment above)
   int mergePasses = 0;
   while( ( static_cast< Index >( 1 ) << mergePasses ) < numBlocks )
      mergePasses++;
   const bool blockSortWritesAux = mergePasses % 2 == 1;

   const auto aux = workspace.aux.getView( 0, n );
   Backend::LaunchConfiguration blockSortConfig;
   blockSortConfig.stream = stream;
   blockSortConfig.blockSize.x = blockThreads;
   blockSortConfig.gridSize.x = static_cast< unsigned >( TNL::min( numBlocks, static_cast< Index >( maxBlocks ) ) );
   // the block sort reads the input produced before the sequence, so it
   // must serialize with it (like the first fill of the sweep sequence);
   // the merges are dependent launches on CUDA devices that support it
   blockSortConfig.programmaticStreamSerialization = false;
   Backend::launchKernelAsyncWithAttributes( blockSortKernel, blockSortConfig, view, aux, blockSortWritesAux ? 1 : 0 );
   if( cache != nullptr )
      radixSortRecordGraphViewNode( *cache, stream, blockSortKernel, blockSortConfig, view, aux, blockSortWritesAux ? 1 : 0 );

   Backend::LaunchConfiguration mergeConfig = blockSortConfig;
   mergeConfig.blockSize.x = radixSortBlockSize;
   mergeConfig.programmaticStreamSerialization = true;
   const Index mergeTileCount = n / mergeTileSize + static_cast< Index >( n % mergeTileSize != 0 );
   mergeConfig.gridSize.x = static_cast< unsigned >( TNL::min( mergeTileCount, static_cast< Index >( maxBlocks ) ) );
   for( int pass = 0; pass < mergePasses; pass++ ) {
      // pass p merges runs of length L into 2L; the destinations
      // alternate between the buffers, starting from the buffer the block
      // sort did not write
      const Index runLength = static_cast< Index >( capacity ) << pass;
      const bool writesAux = ( pass % 2 == 0 ) != blockSortWritesAux;
      Backend::launchKernelAsyncWithAttributes( mergeKernel, mergeConfig, view, aux, runLength, writesAux ? 1 : 0 );
      if( cache != nullptr )
         radixSortRecordGraphViewNode( *cache, stream, mergeKernel, mergeConfig, view, aux, runLength, writesAux ? 1 : 0 );
   }
}

/**
 * \brief Launches the block-sort + merge sequence with the block-sort
 * geometry selected for the array size, value type and wavefront width.
 *
 * On wave64 devices the small sorts spread over more blocks than the wave32
 * geometry: one item per thread up to 4,096 elements (16,384 for 8-byte
 * values), two up to 32,768 and the wave32 geometry above, which keeps the
 * merge-pass count and the per-block work balanced for the 64-thread
 * wavefronts. On the wave32 HIP devices the 8-byte values select their
 * geometry by the merge-pass count (2 or 3 items per thread) up to the
 * 131,072-element limit of their block-sort + merge path. On the wave32
 * CUDA devices the 4-byte arrays just above the single-tile threshold
 * (2,048 < n <= 4,096) use 512-thread blocks with 4 items per thread and
 * the staged-partner merge. All the other wave32 sorts keep the
 * compile-time geometry.
 */
template< typename Value, typename Device, typename Index, bool descending >
void
radixSortBlockMergeSmallSequence(
   Containers::ArrayView< Value, Device, Index > view,
   RadixSortWorkspace< Value, Device, Index >& workspace,
   const Index n,
   Backend::stream_t stream,
   RadixSortGraphCache* cache )
{
   int itemsPerThread = radixSortBlockMergeSmallItemsPerThread< Value >;
   if( Backend::getWarpSize( Backend::getDevice() ) == 64 ) {
      if constexpr( sizeof( Value ) == 4 ) {
         if( n <= 1024 )
            itemsPerThread = 4;
         else if( n <= 4096 )
            itemsPerThread = 1;
         else if( n <= 32768 )
            itemsPerThread = 2;
         else
            itemsPerThread = 4;
      }
      else if constexpr( sizeof( Value ) == 8 ) {
         if( n <= 16384 )
            itemsPerThread = 1;
         else if( n <= 32768 )
            itemsPerThread = 2;
         else
            itemsPerThread = 4;
      }
   }
      #if defined( __HIP__ )
   else if constexpr( sizeof( Value ) == 8 ) {
      // The wave32 HIP merge path sorts 512-element blocks (2 items per
      // thread): the extra block parallelism outweighs the one additional
      // merge pass over the 1,024-element geometry of the other wave32 paths.
      // The 768-element blocks (3 items) win when they save a whole merge
      // pass, e.g. at 10,000 elements (14 blocks and 4 merges instead of 20
      // blocks and 5 merges).
      constexpr Index capacity2 = 2 * radixSortBlockSize;
      constexpr Index capacity3 = 3 * radixSortBlockSize;
      const Index blocks2 = n / capacity2 + static_cast< Index >( n % capacity2 != 0 );
      const Index blocks3 = n / capacity3 + static_cast< Index >( n % capacity3 != 0 );
      itemsPerThread = radixSortBlockMergePasses( blocks3 ) < radixSortBlockMergePasses( blocks2 ) ? 3 : 2;
   }
      #endif
      #if defined( __CUDACC__ )
   // on wave32 the 4-byte arrays just above the single-tile threshold use
   // 2,048-element block-sort tiles of 512 threads with 4 items: at 4,096
   // elements this halves the block count and the merge passes (one
   // instead of two), removing the fixed cost of a merge kernel from the
   // sizes that just miss the single-tile path
   if constexpr( sizeof( Value ) == 4 ) {
      if( n > static_cast< Index >( radixSortTileSize ) ) {
         radixSortBlockMergeSmallSequenceImpl< 4, Value, Device, Index, descending, 512, true >(
            view, workspace, n, stream, cache );
         return;
      }
   }
      #endif
   // the size-dependent geometries assume a merge tile of one key per thread;
   // with a larger tile only the default geometry is guaranteed to divide it.
   // One-byte values keep the default geometry as well, so that the narrow
   // block-sort specializations are not instantiated (see the note on
   // radixSortBlockMergeSmallItemsPerThread)
   if constexpr( sizeof( Value ) == 1 || radixSortBlockMergeSmallMergeItemsPerThread != 1 )
      radixSortBlockMergeSmallSequenceImpl< radixSortBlockMergeSmallItemsPerThread< Value >, Value, Device, Index, descending >(
         view, workspace, n, stream, cache );
   else
      switch( itemsPerThread ) {
         case 1:
            radixSortBlockMergeSmallSequenceImpl< 1, Value, Device, Index, descending >( view, workspace, n, stream, cache );
            break;
         case 2:
            radixSortBlockMergeSmallSequenceImpl< 2, Value, Device, Index, descending >( view, workspace, n, stream, cache );
            break;
         case 3:
            radixSortBlockMergeSmallSequenceImpl< 3, Value, Device, Index, descending >( view, workspace, n, stream, cache );
            break;
         case 4:
            radixSortBlockMergeSmallSequenceImpl< 4, Value, Device, Index, descending >( view, workspace, n, stream, cache );
            break;
         default:
            radixSortBlockMergeSmallSequenceImpl<
               radixSortBlockMergeSmallItemsPerThread< Value >,
               Value,
               Device,
               Index,
               descending >( view, workspace, n, stream, cache );
            break;
      }
}

   #endif

/**
 * \brief Launches the kernel sequence of the radix sort driver on the
 * given stream.
 *
 * The sequence is host-static for a given (array size, sort order, device
 * and set of workspace buffer pointers): all kernels are launched
 * unconditionally with host-computed launch configurations and the
 * pass-skip decisions are read by the sweeps on the device (see \ref
 * radixSortProcessHistogramsKernel). When \p cache is not null, the stream
 * must be under graph capture and the sequence additionally records the
 * kernels referencing the user array view into the cache; the captured
 * kernels do not execute, so the caller replays the instantiated graph to
 * perform the sort.
 */
template< typename Value, typename Device, typename Index, bool descending >
void
radixSortLaunchSequence(
   Containers::ArrayView< Value, Device, Index > view,
   RadixSortWorkspace< Value, Device, Index >& workspace,
   const Index n,
   Backend::stream_t stream,
   RadixSortGraphCache* cache )
{
   constexpr int passes = static_cast< int >( sizeof( Value ) );
   const int waveSize = Backend::getWarpSize( Backend::getDevice() );

   #if TNL_RADIX_SORT_BLOCK_MERGE_SMALL
   // the block-sort + merge sequence replaces the whole sweep machinery
   // below for the sizes it covers (the caller only reaches this point
   // with more than one tile of elements, so the block count is at least
   // two and the merge passes exist; the one-block case is dispatched
   // before the single-tile fast path in radixSortImpl)
   if( n <= static_cast< Index >( radixSortBlockMergeSmallWave32Limit< Value >() )
       || radixSortUseWave64BlockMerge< Value >( n, waveSize ) )
   {
      radixSortBlockMergeSmallSequence< Value, Device, Index, descending >( view, workspace, n, stream, cache );
      return;
   }
   #endif

   const bool usePdl = n <= static_cast< Index >( radixSortPdlLimit );

   // computed without rounding up to avoid overflow of n + tileSize when
   // the index type is signed and n is close to its maximum; the small
   // arrays take the short-tile configuration of the sweep (see
   // radixSortOnesweepSmallTileLimit)
   const Index tileSize = radixSortOnesweepTileSizeFor< Value >( n, waveSize );
   const Index numTiles = n / tileSize + static_cast< Index >( n % tileSize != 0 );
   const int multiprocessors = Backend::getDeviceMultiprocessors( Backend::getDevice() );
   const Index maxBlocks = static_cast< Index >( multiprocessors ) * 32;

   // the input is processed in strips of up to 2^28 elements: the values
   // exchanged by the decoupled lookback must fit into 30 bits, and the
   // tile status array (half a byte per element, one counter per tile and
   // digit) stays reasonably small
   constexpr Index onesweepStripSize = ( static_cast< Index >( 1 ) << 28 );
   const Index numStrips = n / onesweepStripSize + static_cast< Index >( n % onesweepStripSize != 0 );
   const Index maxStripTiles = TNL::min( numTiles, ( onesweepStripSize + tileSize - 1 ) / tileSize );

   // the sweeps of the executed passes alternate between view and the
   // auxiliary array of the workspace
   auto aux = workspace.aux.getView( 0, n );

   Backend::LaunchConfiguration launch_config;
   launch_config.programmaticStreamSerialization = usePdl;
   launch_config.stream = stream;
   launch_config.blockSize.x = radixSortBlockSize;
   launch_config.gridSize.x = static_cast< unsigned >( TNL::min( numTiles, maxBlocks ) );

   // the sweep kernel decouples its block size from the bucket count (the
   // per-digit phases are guarded inside the kernel); both dispatches are
   // pure functions of the array size, value type and device properties, so
   // they are also graph-capturable
   Backend::LaunchConfiguration onesweepConfig = launch_config;
   const bool deferLookback =
      2 * static_cast< std::size_t >( n ) * sizeof( Value ) <= radixSortDeferredLookbackLimit( Backend::getDevice() );
   // The large 4- and 8-byte wave64 tiles are processed by one block per
   // tile, so their grid must cover all tiles of the strip; the other
   // configurations claim tiles from the work counter with a bounded grid.
   const bool oneTilePerBlock =
      deferLookback && ( sizeof( Value ) == 4 || sizeof( Value ) == 8 ) && waveSize == 64 && tileSize > 4096;
   // On wave32 the grid normally covers all tiles of the small and medium
   // sizes, but the sweep still pays the work-counter loop and its live
   // ranges. Use the compile-time one-tile exit there whenever every strip
   // fits into the maximum grid, which also covers 20M 8-byte elements.
   // Keep the HIP wave32 path unchanged until it is measured separately.
   #if defined( __CUDACC__ )
   const bool wave32OneTile = waveSize == 32 && sizeof( Value ) == 8 && maxStripTiles <= maxBlocks;
   #else
   const bool wave32OneTile = false;
   #endif
   constexpr auto onesweepKernelSmallEarly =
      radixSortOnesweepKernel< Value, Index, descending, false, radixSortBlockSize, radixSortItemsPerThread >;
   constexpr auto onesweepKernelSmallDeferred =
      radixSortOnesweepKernel< Value, Index, descending, true, radixSortBlockSize, radixSortItemsPerThread >;
   constexpr auto onesweepKernelMediumEarly = radixSortOnesweepKernel<
      Value,
      Index,
      descending,
      false,
      radixSortOnesweepMediumBlockSize,
      radixSortOnesweepMediumItemsPerThread >;
   constexpr auto onesweepKernelMediumDeferred = radixSortOnesweepKernel<
      Value,
      Index,
      descending,
      true,
      radixSortOnesweepMediumBlockSize,
      radixSortOnesweepMediumItemsPerThread >;
   constexpr auto onesweepKernelBigEarly = radixSortOnesweepKernel< Value, Index, descending, false >;
   constexpr auto onesweepKernelBigDeferred = radixSortOnesweepKernel< Value, Index, descending, true >;
   constexpr auto onesweepKernelWave64BigEarly = radixSortOnesweepKernel<
      Value,
      Index,
      descending,
      false,
      radixSortOnesweepWave64BigBlockSize< Value >(),
      radixSortOnesweepWave64BigItemsPerThread< Value >() >;
   constexpr auto onesweepKernelWave64BigDeferred = radixSortOnesweepKernel<
      Value,
      Index,
      descending,
      true,
      radixSortOnesweepWave64BigBlockSize< Value >(),
      radixSortOnesweepWave64BigItemsPerThread< Value >() >;
   // The two-phase ranking reuses the packed per-(warp, digit) counters for
   // the staging, which pays off for large tiles of 1- and 2-byte integral
   // values where the one-pass ranking's register-resident ranks become
   // expensive.
   constexpr auto onesweepKernelWave64BigDeferredTwoPhase = radixSortOnesweepKernel<
      Value,
      Index,
      descending,
      true,
      radixSortOnesweepWave64BigBlockSize< Value >(),
      radixSortOnesweepWave64BigItemsPerThread< Value >(),
      false >;
   const Index mediumTileLimit = waveSize == 64 ? static_cast< Index >( radixSortOnesweepWave64MediumTileLimit< Value > )
                                                : static_cast< Index >( radixSortOnesweepMediumTileLimit< Value > );
   auto onesweepKernel = deferLookback ? onesweepKernelBigDeferred : onesweepKernelBigEarly;
   onesweepConfig.blockSize.x = radixSortOnesweepBlockSize;
   if( n <= static_cast< Index >( radixSortOnesweepSmallTileLimit< Value > ) ) {
      onesweepKernel = deferLookback ? onesweepKernelSmallDeferred : onesweepKernelSmallEarly;
      onesweepConfig.blockSize.x = radixSortBlockSize;
   }
   else if( n <= mediumTileLimit ) {
      if( wave32OneTile ) {
         if constexpr( sizeof( Value ) == 8 ) {
            constexpr auto oneTileEarly = radixSortOnesweepKernel<
               Value,
               Index,
               descending,
               false,
               radixSortOnesweepMediumBlockSize,
               radixSortOnesweepMediumItemsPerThread,
               true,
               true >;
            constexpr auto oneTileDeferred = radixSortOnesweepKernel<
               Value,
               Index,
               descending,
               true,
               radixSortOnesweepMediumBlockSize,
               radixSortOnesweepMediumItemsPerThread,
               true,
               true >;
            onesweepKernel = deferLookback ? oneTileDeferred : oneTileEarly;
         }
      }
      else {
         onesweepKernel = deferLookback ? onesweepKernelMediumDeferred : onesweepKernelMediumEarly;
      }
      onesweepConfig.blockSize.x = radixSortOnesweepMediumBlockSize;
   }
   else if( waveSize == 64 ) {
      // The large 4- and 8-byte tiles use the one-pass ranking for all sizes;
      // for the 1- and 2-byte integral types the two-phase ranking is faster
      // above 32M elements.
      constexpr Index twoPhaseRankingThreshold = static_cast< Index >( 1 ) << 25;
      if( ! deferLookback )
         onesweepKernel = onesweepKernelWave64BigEarly;
      else if( std::is_integral_v< Value > && sizeof( Value ) < 4 && n > twoPhaseRankingThreshold )
         onesweepKernel = onesweepKernelWave64BigDeferredTwoPhase;
      else
         onesweepKernel = onesweepKernelWave64BigDeferred;
      onesweepConfig.blockSize.x = radixSortOnesweepWave64BigBlockSize< Value >();
   }
   else if( wave32OneTile ) {
      if constexpr( sizeof( Value ) == 8 ) {
         constexpr auto oneTileEarly =
            radixSortOnesweepKernel< Value, Index, descending, false, radixSortOnesweepBlockSize, 16, true, true >;
         constexpr auto oneTileDeferred =
            radixSortOnesweepKernel< Value, Index, descending, true, radixSortOnesweepBlockSize, 16, true, true >;
         onesweepKernel = deferLookback ? oneTileDeferred : oneTileEarly;
      }
   }

   // launch configuration for zero-filling the work buffers: the fills are
   // ordered with the sort kernels on the stream and do not block the
   // host, which keeps them valid also inside the graph capture
   Devices::GPU::LaunchConfiguration fillConfig;
   fillConfig.stream = stream;
   fillConfig.blockHostUntilFinished = false;

   // each pass owns one region of the tile status buffer, holding one
   // status counter per (tile, digit) of a strip plus the work counter;
   // the region size is padded to a multiple of the bucket count, so every
   // region starts on the same 1 KiB alignment as the single-region layout
   // and the per-tile counter bursts stay line-aligned in all passes;
   // the buffer is reused, so it may be larger than needed, but the kernels
   // of this call touch only the used prefix of the buffer
   auto& digitBase = workspace.digitBase;
   auto& passFlags = workspace.passFlags;
   auto& tileStatus = workspace.tileStatus;
   const Index tileStatusSize = ( maxStripTiles + 1 ) * radixSortBuckets;

   // zero the tile status counters of all passes with a single fill when
   // the sort is small enough that the zeroed regions stay cache-hot until
   // their sweeps (see radixSortAggregatedFillLimit); each sweep
   // exclusively owns its pass's region of the buffer - the lookback of a
   // sweep reads only the counters published by the sweeps of the same
   // pass - so zeroing the regions of the later passes upfront is safe;
   // zeroing the status also resets the work counter of each region
   const bool aggregateFill = n <= static_cast< Index >( radixSortAggregatedFillLimit );

   // the digit counts are independent of the order of the elements, which
   // changes between the passes, so the histograms of all passes are
   // computed upfront; the exclusive scan of each histogram then gives the
   // global base offsets of the digit runs
   #if TNL_RADIX_SORT_FUSED_SMALL_BUFFER_FILL
   // One fill zeroes the digit base offsets, the pass flags and the needed
   // prefix of the tile status counters (see RadixSortWorkspace::
   // zeroSmallBuffers): the regions of all passes with the aggregated fill,
   // otherwise the first region. The first fill serializes with the input
   // producer; all later kernels use explicit grid dependency
   // synchronization and may be dependent launches.
   const Index tileStatusFill = aggregateFill ? passes * tileStatusSize : tileStatusSize;
   workspace.zeroSmallBuffers( tileStatusFill, fillConfig );
   #else
   Algorithms::fill< Devices::GPU >( digitBase.getData(), Index( 0 ), digitBase.getSize(), fillConfig );
   // the fused fill also zeroed the tile status regions of all passes and the
   // ticket slot, so they must be zeroed here when it is disabled
   if( aggregateFill )
      Algorithms::fill< Devices::GPU >( tileStatus.getData(), 0U, static_cast< Index >( passes ) * tileStatusSize, fillConfig );
   if constexpr( TNL_RADIX_SORT_FUSED_HISTOGRAMS != 0 && sizeof( Value ) <= 4 )
      Algorithms::fill< Devices::GPU >( passFlags.getData() + 2 * passes + 1, 0, Index( 1 ), fillConfig );
      // The first fill serializes with the input producer; all later kernels use
      // explicit grid dependency synchronization and may be dependent launches.
   #endif
   fillConfig.programmaticStreamSerialization = usePdl;

   constexpr auto totalHistogramKernel = radixSortTotalHistogramKernel< Value, Index, descending >;
   // The histogram blocks accumulate their per-block counters into the same
   // global counters, so the grid only needs enough blocks to fill the
   // multiprocessors: a full sweep-sized grid would multiply the contended
   // global atomics without adding parallelism (measured on gfx90a).
   Backend::LaunchConfiguration histogramConfig = launch_config;
   const Index histogramBlocksPerMultiprocessor = waveSize == 64 ? 4 : 32;
   histogramConfig.gridSize.x = static_cast< unsigned >(
      TNL::min( numTiles, static_cast< Index >( multiprocessors ) * histogramBlocksPerMultiprocessor ) );
   Backend::launchKernelAsyncWithAttributes(
      totalHistogramKernel, histogramConfig, view, digitBase.getView(), passFlags.getView() );
   if( cache != nullptr )
      radixSortRecordGraphViewNode(
         *cache, stream, totalHistogramKernel, histogramConfig, view, digitBase.getView(), passFlags.getView() );

   // scan the digit histograms of all passes and detect the skippable
   // passes together with the source/target buffer parity of each sweep in
   // a single kernel, so that the host can launch the sweeps of all passes
   // without knowing which of them are going to run; the fused kernel
   // replaces the per-pass non-blocking launches of the standalone
   // Algorithms::inplaceExclusiveScan. Value types with more than 4 passes
   // keep this separate kernel: the sequential scan phase of the fused
   // last block would cost more than this launch (measured, see the
   // campaign report).
   constexpr bool fusedHistograms = TNL_RADIX_SORT_FUSED_HISTOGRAMS != 0 && sizeof( Value ) <= 4;
   if constexpr( ! fusedHistograms ) {
      constexpr auto processHistogramsKernel = radixSortProcessHistogramsKernel< Value, Index >;
      Backend::LaunchConfiguration processHistogramsConfig( static_cast< unsigned >( passes ), radixSortBuckets );
      processHistogramsConfig.programmaticStreamSerialization = usePdl;
      processHistogramsConfig.stream = stream;
      Backend::launchKernelAsyncWithAttributes(
         processHistogramsKernel, processHistogramsConfig, digitBase.getView(), passFlags.getView() );
   }

   constexpr auto advanceBaseKernel = radixSortAdvanceBaseKernel< Index >;

   // the host launches the sweeps of all passes: the sweeps of a skipped
   // pass exit immediately, so they permute the array by the identity
   // permutation, and the advance of the pass's base offsets by the still
   // zeroed tile counters is a no-op (see radixSortAdvanceBaseKernel)
   for( int pass = 0; pass < passes; pass++ ) {
      for( Index strip = 0; strip < numStrips; strip++ ) {
         const Index stripBegin = strip * onesweepStripSize;
         // computed from the strip size to avoid overflow of the index type
         // when n is close to its maximum (stripBegin + onesweepStripSize
         // can overflow a signed index type)
         const Index stripSize = TNL::min( n - stripBegin, onesweepStripSize );
         const Index stripEnd = stripBegin + stripSize;
         // computed without rounding up to avoid overflow of the index type
         // when the strip size is close to its maximum
         const Index stripNumTiles = stripSize / tileSize + static_cast< Index >( stripSize % tileSize != 0 );

         // with the aggregated fill the sweep uses its pass's region;
         // without it the sweeps share the first region (zeroed right
         // before each sweep, so that it is still cache-hot when the sweep
         // runs), which keeps the counter addressing identical to the
         // single-region layout; the strips after the first one always
         // re-zero the region (also resetting the work counter)
         const Index regionBegin = aggregateFill ? pass * tileStatusSize : 0;
         auto tileStatusRegion = tileStatus.getView( regionBegin, regionBegin + tileStatusSize );
   #if TNL_RADIX_SORT_FUSED_SMALL_BUFFER_FILL
         // the fused fill has already zeroed the first region (the regions
         // of all passes with the aggregated fill), so only the later
         // passes and strips re-zero it here
         if( ! aggregateFill && ! ( pass == 0 && strip == 0 ) )
            Algorithms::fill< Devices::GPU >( tileStatus.getData() + regionBegin, 0U, tileStatusSize, fillConfig );
   #else
         if( ! aggregateFill || strip > 0 )
            Algorithms::fill< Devices::GPU >( tileStatus.getData() + regionBegin, 0U, tileStatusSize, fillConfig );
   #endif
         onesweepConfig.gridSize.x =
            static_cast< unsigned >( oneTilePerBlock ? stripNumTiles : TNL::min( stripNumTiles, maxBlocks ) );
         Backend::launchKernelAsyncWithAttributes(
            onesweepKernel,
            onesweepConfig,
            view,
            aux,
            digitBase.getView(),
            tileStatusRegion,
            passFlags.getConstView(),
            stripBegin,
            stripEnd,
            stripNumTiles,
            pass );
         if( cache != nullptr )
            radixSortRecordGraphViewNode(
               *cache,
               stream,
               onesweepKernel,
               onesweepConfig,
               view,
               aux,
               digitBase.getView(),
               tileStatusRegion,
               passFlags.getConstView(),
               stripBegin,
               stripEnd,
               stripNumTiles,
               pass );

         // the last tile of the strip has published the strip's digit totals
         // in its tile counters, which advance the base offsets for the next
         // strip
         if( strip + 1 < numStrips ) {
            launch_config.gridSize.x = 1;
            Backend::launchKernelAsyncWithAttributes(
               advanceBaseKernel, launch_config, digitBase.getView(), tileStatusRegion, stripNumTiles, pass );
         }
      }
   }

   // for an odd number of executed passes the sorted data ends up in the
   // auxiliary array and is copied back by the kernel; zero executed passes
   // means that all elements share every digit, i.e. the input is already
   // sorted in place (even parity, no copy)
   constexpr auto copyBackKernel = radixSortCopyBackKernel< Value, Index >;
   launch_config.gridSize.x = static_cast< unsigned >( TNL::min( numTiles, maxBlocks ) );
   Backend::launchKernelAsyncWithAttributes( copyBackKernel, launch_config, view, aux, passFlags.getConstView() );
   if( cache != nullptr )
      radixSortRecordGraphViewNode( *cache, stream, copyBackKernel, launch_config, view, aux, passFlags.getConstView() );
}

#endif

/**
 * \brief Implementation of \ref radixSort with an optional use of the
 * graph cache of the workspace.
 */
template< typename Value, typename Device, typename Index, bool descending >
void
radixSortImpl(
   Containers::ArrayView< Value, Device, Index > view,
   RadixSortWorkspace< Value, Device, Index >& workspace,
   const bool useGraphCache )
{
   static_assert( std::is_same_v< Device, Devices::GPU >, "RadixSort is implemented only for the GPU device" );
   static_assert( std::is_arithmetic_v< Value >, "RadixSort supports only arithmetic value types" );
   static_assert( sizeof( Value ) <= 8, "RadixSort supports value types with at most 8 bytes" );

#if defined( __CUDACC__ ) || defined( __HIP__ )
   // early exit for empty or single-element arrays (already sorted)
   if( view.getSize() <= 1 )
      return;

   const Index n = view.getSize();

   #if TNL_RADIX_SORT_BLOCK_MERGE_SMALL
   const int waveSize = Backend::getWarpSize( Backend::getDevice() );
   const bool wave64BlockMerge = radixSortUseWave64BlockMerge< Value >( n, waveSize );
   // the block-sort + merge path sorts an array that fits one block of the
   // small capacity with a single block-sort kernel straight into the view -
   // the same single-launch structure as the single-tile path below (no
   // workspace, no graph), but with the smaller block-sort geometry, which
   // ranks fewer rounds per pass. The one-block case of the full capacity is
   // exactly the single-tile path, which keeps covering it. On wave64 the
   // 8-byte block-merge geometry is selected per size, so the one-block
   // shortcut is left to the block-merge sequence below; the 4-byte path
   // keeps the direct one-block kernel up to 1024 elements.
   if constexpr( radixSortBlockMergeSmallItemsPerThread< Value > < radixSortItemsPerThread ) {
      constexpr int capacity = radixSortBlockSize * radixSortBlockMergeSmallItemsPerThread< Value >;
      if( n <= static_cast< Index >( capacity ) && ( ! wave64BlockMerge || sizeof( Value ) == 4 ) ) {
         constexpr auto blockSortKernel = radixSortBlockSortKernel<
            Value,
            Index,
            descending,
            radixSortBlockSize,
            radixSortBlockMergeSmallItemsPerThread< Value > >;
         Backend::LaunchConfiguration launch_config( 1, radixSortBlockSize );
         Backend::launchKernelAsync( blockSortKernel, launch_config, view, view, 0 );
         Backend::streamSynchronize( launch_config.stream );
         return;
      }
   }
   #endif

   // an array of at most one tile is sorted by a single block in shared
   // memory, which replaces the whole machinery below with one kernel
   // launch and needs no temporary buffers, so the workspace is left
   // untouched (see radixSortSingleTileKernel)
   if( n <= radixSortTileSize
   #if TNL_RADIX_SORT_BLOCK_MERGE_SMALL
       && ! wave64BlockMerge
   #endif
   )
   {
      Backend::LaunchConfiguration launch_config( 1, radixSortBlockSize );
      if( n == static_cast< Index >( radixSortTileSize ) ) {
         constexpr auto singleTileKernel = radixSortSingleTileKernel< Value, Index, descending, true >;
         Backend::launchKernelAsync( singleTileKernel, launch_config, view );
      }
      else {
         constexpr auto singleTileKernel = radixSortSingleTileKernel< Value, Index, descending >;
         Backend::launchKernelAsync( singleTileKernel, launch_config, view );
      }
      Backend::streamSynchronize( launch_config.stream );
      return;
   }

   // grow the reused buffers to fit the input; the buffers keep their
   // capacity when the input shrinks, so repeated sorts do not allocate
   workspace.setSize( n );

   if( useGraphCache && n <= static_cast< Index >( radixSortGraphLimit ) ) {
      auto& cache = workspace.graphCache;
      // an executable graph is replayed only when everything that the
      // captured kernels refer to is unchanged: the array size (the launch
      // configuration), the sort order, the device, and the pointers of
      // the workspace buffers (a growth of the workspace reallocates them)
      const bool ready = cache.graphExec != nullptr && cache.size == static_cast< std::size_t >( n )
                      && cache.descending == descending && cache.device == Backend::getDevice()
                      && cache.auxData == static_cast< const void* >( workspace.aux.getData() )
                      && cache.digitBaseData == static_cast< const void* >( workspace.digitBase.getData() )
                      && cache.tileStatusData == static_cast< const void* >( workspace.tileStatus.getData() )
                      && cache.passFlagsData == static_cast< const void* >( workspace.passFlags.getData() );
      if( ready ) {
         // the kernels reference the user array by their first argument:
         // a sort of a different array of the cached size and order only
         // patches the recorded pointers, which costs a fraction of a
         // microsecond per node
         if( cache.viewData != static_cast< const void* >( view.getData() ) )
            cache.patchViews( view.getData() );
         radixSortGraphLaunch( cache.graphExec, 0 );
         Backend::streamSynchronize( 0 );  // NOLINT(modernize-use-nullptr)
         return;
      }

      // no usable executable graph: drop the stale state and capture the
      // launch sequence on the internal stream; the captured kernels do
      // not execute, so the cold call ends by replaying the fresh
      // executable graph on the driver's stream
      cache.clearGraph();
      if( cache.captureStream == nullptr )
         radixSortGraphCreateCaptureStream( cache.captureStream );
      radixSortGraphBeginCapture( cache.captureStream );
      radixSortLaunchSequence< Value, Device, Index, descending >( view, workspace, n, cache.captureStream, &cache );
      cache.graph = radixSortGraphEndCapture( cache.captureStream );
      radixSortGraphInstantiate( cache.graphExec, cache.graph );
      cache.size = static_cast< std::size_t >( n );
      cache.descending = descending;
      cache.device = Backend::getDevice();
      cache.auxData = workspace.aux.getData();
      cache.digitBaseData = workspace.digitBase.getData();
      cache.tileStatusData = workspace.tileStatus.getData();
      cache.passFlagsData = workspace.passFlags.getData();
      cache.viewData = view.getData();
      radixSortGraphLaunch( cache.graphExec, 0 );
      Backend::streamSynchronize( 0 );  // NOLINT(modernize-use-nullptr)
      return;
   }

   radixSortLaunchSequence< Value, Device, Index, descending >( view, workspace, n, 0, nullptr );
   Backend::streamSynchronize( 0 );  // NOLINT(modernize-use-nullptr)
#else
   (void) useGraphCache;
   throw Exceptions::NotImplementedError( "RadixSort is supported only when CUDA or HIP is enabled." );
#endif
}

/**
 * \brief Sorts the given view using LSD radix sort, reusing the given
 * workspace of temporary buffers.
 *
 * The algorithm processes the bytes of the order-preserving sort key
 * (see \ref valueToRadixSortKey) from the least significant to the most
 * significant one. All passes are stable, so the overall sort is stable.
 *
 * The single-pass variant is used: the digit histograms of all passes are
 * computed from the input in one upfront pass (the digit counts do not
 * depend on the order of the elements, which changes between the passes),
 * and each pass then consists of a single binning kernel which exchanges
 * the per-(tile, digit) aggregates and inclusive prefixes with the
 * preceding blocks via decoupled lookback (see \ref radixSortOnesweepKernel),
 * so that each element is read and written only once per pass.
 *
 * The input is processed in strips of at most `2^28` elements, which bounds
 * the lookback values to 30 bits; the base offsets of the digit runs are
 * advanced between the strips (see \ref radixSortAdvanceBaseKernel). The
 * tile status counters of the lookback are laid out in the workspace as one
 * region per pass, so that a single fill can zero the counters of all
 * passes; the aggregated fill is used for arrays of at most
 * \ref radixSortAggregatedFillLimit elements, larger sorts share the first
 * region and zero it right before each sweep.
 *
 * Arrays of at most one tile (\ref radixSortTileSize elements) take a
 * separate fast path (see \ref radixSortSingleTileKernel): the whole array
 * is sorted by one block in shared memory with a single kernel launch and
 * the workspace is not touched at all.
 *
 * A pass whose histogram consists of a single non-zero bucket maps all
 * elements to the same digit, so its stable partition is the identity
 * permutation and its sweeps can be skipped in all strips; the digit counts
 * are permutation-invariant, so the histograms of the later passes stay
 * valid regardless of which earlier passes are skipped. The skippable
 * passes are detected on the device (see \ref radixSortProcessHistogramsKernel),
 * together with the parity of the executed passes, which selects the source
 * and target buffer of each sweep, so the host never learns which passes
 * are going to run: all kernels are launched asynchronously on the same
 * stream and the host synchronizes only once, at the very end.
 *
 * The launch sequence of a sort is host-static for a given (array size,
 * sort order, device and set of workspace buffer pointers): the driver
 * captures it into an executable CUDA/HIP graph on the first call with a
 * given workspace and the calls with a matching key replay it with a
 * single graph launch, which removes most of the host-side launch overhead
 * of the driver. Sorting a different array of the cached size and order
 * reuses the graph as well: the kernels take the array as their first
 * argument, so only the recorded pointer is patched before the replay. A
 * sort with a different size or order recaptures the sequence in its
 * workspace (a handful of microseconds). The replay is limited to arrays
 * of at most \ref radixSortGraphLimit elements: longer arrays keep the
 * direct launches, which hide their own overhead once their kernels are
 * long enough to keep the device busy while the host issues the sequence
 * (a replayed graph would still pay the device-side node scheduling).
 *
 * The temporary buffers are taken from \p workspace (see
 * \ref RadixSortWorkspace), which the caller can reuse across sorts to
 * avoid the per-call device memory allocations.
 *
 * \param view is the view of the array to be sorted in place.
 * \param workspace is the scratch space whose buffers are grown to fit
 *                  `view` (they keep their capacity for the next call).
 * \tparam descending tells whether to sort in descending order.
 */
template< typename Value, typename Device, typename Index, bool descending >
void
radixSort( Containers::ArrayView< Value, Device, Index > view, RadixSortWorkspace< Value, Device, Index >& workspace )
{
   radixSortImpl< Value, Device, Index, descending >( view, workspace, true );
}

/**
 * \brief One-shot overload of \ref radixSort which allocates a fresh
 * workspace per call.
 *
 * Repeated sorts should prefer the overload taking \ref RadixSortWorkspace,
 * which removes the per-call device memory allocations.
 *
 * Unlike the workspace overload, the launch sequence is never captured
 * into an executable graph: the fresh workspace would have to recapture it
 * on every call, which costs more than the kernel launches it saves.
 */
template< typename Value, typename Device, typename Index, bool descending >
void
radixSort( Containers::ArrayView< Value, Device, Index > view )
{
   RadixSortWorkspace< Value, Device, Index > workspace;
   radixSortImpl< Value, Device, Index, descending >( view, workspace, false );
}

}  // namespace TNL::Algorithms::Sorting::detail
