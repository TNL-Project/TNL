// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <type_traits>

#include <TNL/Devices/GPU.h>
#include <TNL/Devices/Host.h>
#include <TNL/Devices/Sequential.h>

#include "detail/HostQuicksort.h"
#include "detail/Quicksort.h"

namespace TNL::Algorithms::Sorting {

/**
 * \brief Parallel quicksort.
 *
 * The sort is not stable and sorts the array in place.
 * The implementation is selected by the device type of the array:
 *
 * - on \ref TNL::Devices::Host, a three-way quicksort sorts the partitioned
 *   parts in parallel in OpenMP tasks, so it needs only `O( log N )` additional
 *   memory for the recursion and no auxiliary array of the input size. It is
 *   serial when TNL was built without OpenMP or when the OpenMP threads are
 *   disabled at runtime.
 * - on \ref TNL::Devices::Sequential, the same three-way quicksort runs
 *   without the parallel tasks.
 * - on \ref TNL::Devices::GPU, a grid-wide quicksort needs `O( N )` auxiliary
 *   storage.
 *
 * \tparam Array type of the array to be sorted. Its value type, device type and
 *               index type determine the instantiation of the implementation.
 */
struct Quicksort
{
   template< typename Array >
   void static sort( Array& array )
   {
      Quicksort::sort( array, std::less<>{} );
   }

   template< typename Array, typename Compare >
   void static sort( Array& array, const Compare& compare )
   {
      using Device = typename Array::DeviceType;
      if constexpr( std::is_same_v< Device, Devices::Host > || std::is_same_v< Device, Devices::Sequential > ) {
         detail::HostQuicksort< typename Array::ValueType, Device, typename Array::IndexType >::sort( array, compare );
      }
      else if constexpr( std::is_same_v< Device, Devices::GPU > ) {
         detail::Quicksort< typename Array::ValueType, Device, typename Array::IndexType > qs;
         qs.sort( array, compare );
      }
      else {
         static_assert(
            std::is_same_v< Device, Devices::Host > || std::is_same_v< Device, Devices::Sequential >
               || std::is_same_v< Device, Devices::GPU >,
            "Quicksort is not implemented for this device type" );
      }
   }
};

}  // namespace TNL::Algorithms::Sorting
