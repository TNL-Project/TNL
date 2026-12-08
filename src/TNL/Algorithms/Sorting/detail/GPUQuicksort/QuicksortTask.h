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

   __cuda_callable__
   QuicksortTask( Index begin, Index end, int iteration )
   : partitionBegin( begin ),
     partitionEnd( end ),
     iteration( iteration ),
     pivotIdx( static_cast< Index >( -1 ) ),
     dstBegin( static_cast< Offset >( -151561 ) ),
     dstEnd( static_cast< Offset >( -151561 ) ),
     firstBlock( -100 ),
     blockCount( -100 )
   {}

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

   QuicksortTask() = default;
};

}  // namespace TNL::Algorithms::Sorting::detail
