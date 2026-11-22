// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Backend/Macros.h>

namespace TNL::Algorithms::Sorting::detail {

template< typename Index >
struct QuicksortTask
{
   //! \brief Signed index type, so the destination offsets can hold the
   //! negative sentinel values that mark an unclaimed task.
   using Offset = std::make_signed_t< Index >;

   //! \brief Index of the first element of the range to partition.
   Index partitionBegin;

   //! \brief Index one past the last element of the range to partition.
   Index partitionEnd;

   //! \brief Index of the partitioning round the task belongs to; it selects
   //! the source and destination arrays.
   int iteration;

   //! \brief Index of the pivot element in the source array.
   Index pivotIdx;

   //! \brief End of the elements smaller than the pivot in the destination
   //! array, relative to \ref partitionBegin.
   Offset dstBegin;

   //! \brief Beginning of the elements greater than the pivot in the
   //! destination array, relative to \ref partitionBegin.
   Offset dstEnd;

   //! \brief Index of the first block assigned to the task.
   int firstBlock;

   //! \brief Number of blocks assigned to the task.
   int blockCount;

   /**
    * \brief Returns a task for the range `[begin, end)` with the helper
    * variables set to sentinel values that mark the task as not yet claimed
    * by any block.
    *
    * The struct deliberately has no user-provided constructor: as an
    * aggregate of fundamental types it stays trivially constructible and
    * trivially destructible, which lets the task storage skip element
    * construction and destruction (only the slots claimed by the task
    * counters are ever read and each of them is written before the read).
    *
    * \param begin index of the first element of the partitioned range
    * \param end index one past the last element of the partitioned range
    * \param iteration index of the partitioning round the task belongs to
    */
   [[nodiscard]] __cuda_callable__
   static QuicksortTask
   make( Index begin, Index end, int iteration )
   {
      return QuicksortTask{
         begin, end,  iteration, static_cast< Index >( -1 ), static_cast< Offset >( -151561 ), static_cast< Offset >( -151561 ),
         -100,  -100,
      };
   }

   __cuda_callable__
   void
   init( int firstBlock, int blocks, Index pivotIdx )
   {
      dstBegin = 0;
      dstEnd = partitionEnd - partitionBegin;
      this->firstBlock = firstBlock;
      blockCount = blocks;
      this->pivotIdx = pivotIdx;
   }

   [[nodiscard]] __cuda_callable__
   Index
   getSize() const
   {
      return partitionEnd - partitionBegin;
   }
};

}  // namespace TNL::Algorithms::Sorting::detail
