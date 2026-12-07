// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Containers/Array.h>
#include <TNL/Devices/GPU.h>

#include "QuicksortTask.h"

namespace TNL::Algorithms::Sorting::detail {

/**
 * \brief Writes the initial task of the sort and resets the task counters.
 *
 * This replaces a synchronous host-to-device transfer of the initial task and
 * a value-initialization kernel for the counters (both synchronizing the
 * host) with one asynchronous kernel, so that the first round of the sort
 * starts immediately after it on the same stream.
 *
 * \param firstPhaseTasks rotating set of the first-phase tasks, written when
 *                       the input is larger than the second-phase threshold
 * \param secondPhaseTasks second-phase task set, written otherwise
 * \param taskCounters both task counters reset to zero
 * \param size number of elements to be sorted
 * \param maxElementsForSecondPhase second-phase threshold in elements
 */
template< typename Index >
__global__
void
GPUQuicksortKernelInitSort(
   Containers::ArrayView< QuicksortTask< Index >, Devices::GPU > firstPhaseTasks,
   Containers::ArrayView< QuicksortTask< Index >, Devices::GPU > secondPhaseTasks,
   Containers::ArrayView< int, Devices::GPU > taskCounters,
   Index size,
   int maxElementsForSecondPhase )
{
#if defined( __CUDACC__ ) || defined( __HIP__ )
   if( blockIdx.x != 0 || threadIdx.x != 0 )
      return;
   taskCounters[ 0 ] = 0;
   taskCounters[ 1 ] = 0;
   if( size > static_cast< Index >( maxElementsForSecondPhase ) )
      firstPhaseTasks[ 0 ] = QuicksortTask< Index >::make( 0, size, 0 );
   else
      secondPhaseTasks[ 0 ] = QuicksortTask< Index >::make( 0, size, 0 );
#endif
}

}  // namespace TNL::Algorithms::Sorting::detail
