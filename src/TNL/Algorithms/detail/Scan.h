// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Devices/Sequential.h>
#include <TNL/Devices/Host.h>
#include <TNL/Devices/Cuda.h>
#include <TNL/Algorithms/detail/ScanType.h>

namespace TNL::Algorithms::detail {

template< typename Device, ScanType Type, ScanPhaseType PhaseType = ScanPhaseType::WriteInSecondPhase >
struct Scan;

template< ScanType Type, ScanPhaseType PhaseType >
struct Scan< Devices::Sequential, Type, PhaseType >
{
   template< typename InputArray, typename OutputArray, typename Reduction >
   // returns the last value of inclusive scan (reduction of the whole input)
   static OutputArray::ValueType
   perform(
      const InputArray& input,
      OutputArray& output,
      InputArray::IndexType begin,
      InputArray::IndexType end,
      OutputArray::IndexType outputBegin,
      Reduction&& reduction,
      OutputArray::ValueType identity,
      Devices::Sequential::LaunchConfiguration launch_config = {} );

   template< typename InputArray, typename OutputArray, typename Reduction >
   static auto
   performFirstPhase(
      const InputArray& input,
      OutputArray& output,
      InputArray::IndexType begin,
      InputArray::IndexType end,
      OutputArray::IndexType outputBegin,
      Reduction&& reduction,
      OutputArray::ValueType identity );

   template< typename InputArray, typename OutputArray, typename BlockShifts, typename Reduction >
   static void
   performSecondPhase(
      const InputArray& input,
      OutputArray& output,
      const BlockShifts& blockShifts,
      InputArray::IndexType begin,
      InputArray::IndexType end,
      OutputArray::IndexType outputBegin,
      Reduction&& reduction,
      OutputArray::ValueType identity,
      OutputArray::ValueType shift );
};

template< ScanType Type, ScanPhaseType PhaseType >
struct Scan< Devices::Host, Type, PhaseType >
{
   template< typename InputArray, typename OutputArray, typename Reduction >
   static void
   perform(
      const InputArray& input,
      OutputArray& output,
      InputArray::IndexType begin,
      InputArray::IndexType end,
      OutputArray::IndexType outputBegin,
      Reduction&& reduction,
      OutputArray::ValueType identity,
      Devices::Host::LaunchConfiguration launch_config = {} );

   template< typename InputArray, typename OutputArray, typename Reduction >
   static auto
   performFirstPhase(
      const InputArray& input,
      OutputArray& output,
      InputArray::IndexType begin,
      InputArray::IndexType end,
      OutputArray::IndexType outputBegin,
      Reduction&& reduction,
      OutputArray::ValueType identity );

   template< typename InputArray, typename OutputArray, typename BlockShifts, typename Reduction >
   static void
   performSecondPhase(
      const InputArray& input,
      OutputArray& output,
      const BlockShifts& blockShifts,
      InputArray::IndexType begin,
      InputArray::IndexType end,
      OutputArray::IndexType outputBegin,
      Reduction&& reduction,
      OutputArray::ValueType identity,
      OutputArray::ValueType shift );
};

template< ScanType Type, ScanPhaseType PhaseType >
struct Scan< Devices::Cuda, Type, PhaseType >
{
   template< typename InputArray, typename OutputArray, typename Reduction >
   static void
   perform(
      const InputArray& input,
      OutputArray& output,
      InputArray::IndexType begin,
      InputArray::IndexType end,
      OutputArray::IndexType outputBegin,
      Reduction&& reduction,
      OutputArray::ValueType identity,
      Devices::Cuda::LaunchConfiguration launch_config = {} );

   template< typename InputArray, typename OutputArray, typename Reduction >
   static auto
   performFirstPhase(
      const InputArray& input,
      OutputArray& output,
      InputArray::IndexType begin,
      InputArray::IndexType end,
      OutputArray::IndexType outputBegin,
      Reduction&& reduction,
      OutputArray::ValueType identity );

   template< typename InputArray, typename OutputArray, typename BlockShifts, typename Reduction >
   static void
   performSecondPhase(
      const InputArray& input,
      OutputArray& output,
      const BlockShifts& blockShifts,
      InputArray::IndexType begin,
      InputArray::IndexType end,
      OutputArray::IndexType outputBegin,
      Reduction&& reduction,
      OutputArray::ValueType identity,
      OutputArray::ValueType shift );
};

}  // namespace TNL::Algorithms::detail

#include "Scan.hpp"
