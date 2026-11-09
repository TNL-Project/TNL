// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <exception>
#include <ios>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include <TNL/Assert.h>
#include <TNL/Backend.h>
#include <TNL/Benchmarks/Benchmark.h>
#include <TNL/Devices/GPU.h>
#include <TNL/Timer.h>

namespace TNL::Benchmarks::MatrixAssembly {

/**
 * \brief Returns true for the formats which pad all rows to the length of the longest row.
 *
 * The size of such matrices is the number of rows times the maximal row length, which can exceed
 * the range of the index type (or the memory) for matrices with very different row lengths.
 */
inline bool
isEllpackFormat( const std::string& format )
{
   return format == "Ellpack" || format == "SortedEllpack";
}

//! \brief Reset function which does nothing.
inline void
noReset()
{}

/**
 * \brief Result of an operation consisting of two phases which are measured in the same run.
 *
 * In addition to the total time, it reports the mean time of each phase and its share in the
 * time of both phases. The means are computed from the same samples as the mean of the total time.
 */
struct PhasesResult : public BenchmarkResult
{
   PhasesResult( const std::string& firstPhase, const std::string& secondPhase )
   : names{ firstPhase, secondPhase }
   {}

   //! \brief Adds the times of both phases measured in one iteration (including the warmup iterations).
   void
   addSample( double firstTime, double secondTime )
   {
      samples.push_back( { firstTime, secondTime } );
   }

   void
   setTimeResults(
      std::size_t loops_,
      double time_,
      double time_median_,
      double time_stddev_,
      double cpu_cycles_,
      double cpu_cycles_median_,
      double cpu_cycles_stddev_ ) override
   {
      BenchmarkResult::setTimeResults(
         loops_, time_, time_median_, time_stddev_, cpu_cycles_, cpu_cycles_median_, cpu_cycles_stddev_ );
      // the last loops_ iterations were measured, the previous ones were the warmup
      TNL_ASSERT_LE( loops_, samples.size(), "each measured iteration must add a sample" );
      phaseTimes = { 0.0, 0.0 };
      for( std::size_t i = samples.size() - loops_; i < samples.size(); i++ )
         for( std::size_t phase = 0; phase < 2; phase++ )
            phaseTimes[ phase ] += samples[ i ][ phase ] / static_cast< double >( loops_ );
   }

   [[nodiscard]] HeaderElements
   getTableHeader() const override
   {
      HeaderElements header = BenchmarkResult::getTableHeader();
      for( const auto& name : names ) {
         header.emplace_back( name + " time" );
         header.emplace_back( name + " %" );
      }
      return header;
   }

   [[nodiscard]] RowElements
   getRowElements() const override
   {
      RowElements elements = BenchmarkResult::getRowElements();
      elements << std::scientific;
      for( const double time : phaseTimes )
         elements << time << 100.0 * time / ( phaseTimes[ 0 ] + phaseTimes[ 1 ] );
      return elements;
   }

   std::array< std::string, 2 > names;
   std::array< double, 2 > phaseTimes{ std::numeric_limits< double >::quiet_NaN(), std::numeric_limits< double >::quiet_NaN() };
   std::vector< std::array< double, 2 > > samples;
};

/**
 * \brief Sets the operation and measures the compute function.
 *
 * Exceptions thrown from the reset or compute functions (e.g. failed allocations) are reported by
 * \ref Benchmark::time as errors and do not stop the benchmark (unless `--catch-exceptions` is disabled).
 *
 * \return \e true if the operation was measured successfully, \e false if it failed. In the latter case, the
 * data computed by the operation are not valid, so they must not be verified or used by other operations.
 */
template< typename Device, typename ResetFunction, typename ComputeFunction >
bool
timeOperation(
   Benchmark& benchmark,
   const std::string& operation,
   const std::string& performer,
   ResetFunction&& reset,
   ComputeFunction& compute )
{
   benchmark.setOperation( operation );
   // no loops are recorded when an exception was caught
   return benchmark.time< Device >( reset, performer, compute ).loops > 0;
}

/**
 * \brief Measures an operation which consists of two phases executed one right after the other.
 *
 * Nothing is destroyed or created between the phases, i.e. the second phase works with the data
 * prepared by the first one. The reset function is called before the first phase and it is not measured.
 *
 * \return see \ref timeOperation.
 */
template< typename Device, typename ResetFunction, typename FirstPhase, typename SecondPhase >
bool
timePhases(
   Benchmark& benchmark,
   const std::string& operation,
   const std::string& performer,
   const std::string& firstName,
   const std::string& secondName,
   ResetFunction&& reset,
   FirstPhase& firstPhase,
   SecondPhase& secondPhase )
{
   PhasesResult result( firstName, secondName );
   auto synchronize = []()
   {
      if constexpr( std::is_same_v< Device, Devices::GPU > )
         Backend::deviceSynchronize();
   };
   auto compute = [ & ]()
   {
      Timer timer;
      timer.start();
      firstPhase();
      synchronize();
      const double firstTime = timer.getRealTime();
      secondPhase();
      synchronize();
      result.addSample( firstTime, timer.getRealTime() - firstTime );
   };
   benchmark.setOperation( operation );
   benchmark.time< Device >( reset, performer, compute, result );
   return result.loops > 0;
}

/**
 * \brief Measures the assembly of a matrix, i.e. its allocation immediately followed by the filling.
 *
 * \param destroy destroys the matrix and all auxiliary data.
 * \param allocate does everything that can be done before the values of the elements are known.
 * \param fill fills the matrix which was just allocated.
 * \return see \ref timeOperation.
 */
template< typename Device, typename Destroy, typename Allocate, typename Fill >
bool
timeAssembly( Benchmark& benchmark, const std::string& performer, Destroy&& destroy, Allocate& allocate, Fill& fill )
{
   return timePhases< Device >( benchmark, "assembly", performer, "allocation", "filling", destroy, allocate, fill );
}

/**
 * \brief Measures the recomputation of the values of a matrix which has already been assembled.
 *
 * It must be called after a successful \ref timeAssembly. The sparsity pattern does not change, so everything
 * prepared by the assembly is reused and nothing is reset between the iterations.
 *
 * \return see \ref timeOperation.
 */
template< typename Device, typename Refill >
bool
timeRefill( Benchmark& benchmark, const std::string& performer, Refill& refill )
{
   return timeOperation< Device >( benchmark, "refill", performer, noReset, refill );
}

/**
 * \brief Measures the assembly of a matrix on the host followed by its transfer to the GPU.
 *
 * \param destroy destroys both the host and the GPU matrix.
 * \param hostAssemble assembles the matrix on the host.
 * \param transfer copies the matrix assembled on the host to the GPU.
 * \return see \ref timeOperation.
 */
template< typename Device, typename Destroy, typename HostAssemble, typename Transfer >
bool
timeHostAssemblyAndTransfer(
   Benchmark& benchmark,
   const std::string& performer,
   Destroy&& destroy,
   HostAssemble& hostAssemble,
   Transfer& transfer )
{
   return timePhases< Device >(
      benchmark, "host assembly + transfer", performer, "host assembly", "transfer", destroy, hostAssemble, transfer );
}

//! \brief Number of failed verifications, the benchmark returns an error code when it is not zero.
inline int failedVerifications = 0;

/**
 * \brief Verifies an assembled matrix and reports the failure.
 *
 * \param compare is a function returning an empty string on success or the description of the error.
 */
template< typename Compare >
void
verifyMatrix( Benchmark& benchmark, const std::string& performer, const std::string& operation, Compare&& compare )
{
   std::string error;
   try {
      error = compare();
   }
   catch( const std::exception& e ) {
      if( ! benchmark.getCatchExceptions() )
         throw;
      error = e.what();
   }
   if( ! error.empty() ) {
      failedVerifications++;
      benchmark.addErrorMessage( performer + ": verification of the matrix after " + operation + " failed: " + error );
   }
}

}  // namespace TNL::Benchmarks::MatrixAssembly
