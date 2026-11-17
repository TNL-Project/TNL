// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <iostream>
#include <exception>
#include <string>

#include <TNL/MPI/Comm.h>

#include "Benchmark.h"
#include "Devices.h"
#include "JsonLogging.h"
#include "TerminalLogging.h"
#include "Utils.h"

namespace TNL::Benchmarks {

inline void
Benchmark::configSetup( Config::ConfigDescription& config )
{
   config.addDelimiter( "General benchmark settings:" );
   config.addEntry< String >( "log-file", "Log file name for JSONL output (default: <program>.log).", "" );
   config.addEntry< String >( "output-mode", "Mode for opening the log file.", "overwrite" );
   config.addEntryEnum( "append" );
   config.addEntryEnum( "overwrite" );
   config.addEntry< std::size_t >( "loops", "Maximal number of iterations for every computation.", 10 );
   config.addEntry< double >(
      "max-time",
      "Real time in seconds after which no further iteration of the computation is started (0 for no limit).",
      0.0 );
   config.addEntry< std::size_t >( "warmup-loops", "Maximal number of warmup iterations before timing (0 to disable).", 1 );
   config.addEntry< double >(
      "warmup-max-time", "Real time in seconds after which no further warmup iteration is started (0 for no limit).", 0.0 );
   config.addEntry< bool >(
      "reuse-long-warmup", "Use a warmup iteration taking at least max-time as the only timing sample.", false );
   config.addEntry< int >( "verbose", "Verbose mode for terminal output, the higher number the more verbosity.", 1 );
   config.addEntry< bool >( "catch-exceptions", "Catch exceptions during timing.", true );
}

inline void
Benchmark::setup( const Config::ParameterContainer& parameters, const std::string& programName )
{
   this->loops = parameters.getParameter< std::size_t >( "loops" );
   this->maxTime = parameters.getParameter< double >( "max-time" );
   this->warmupLoops = parameters.getParameter< std::size_t >( "warmup-loops" );
   this->warmupMaxTime = parameters.getParameter< double >( "warmup-max-time" );
   this->reuseLongWarmup = parameters.getParameter< bool >( "reuse-long-warmup" );
   const int verbose = parameters.getParameter< int >( "verbose" );
   this->catchExceptions = parameters.getParameter< bool >( "catch-exceptions" );

   // Only root rank initializes loggers (some benchmarks do not initialize MPI even when they are
   // built with HAVE_MPI and thus MPI::GetRank() cannot be used blindly)
   const int rank = TNL::MPI::Initialized() ? TNL::MPI::GetRank() : 0;
   if( rank > 0 )
      return;

   // Set up JSON logging
   String logFileName = parameters.getParameter< String >( "log-file" );
   if( logFileName.empty() && ! programName.empty() )
      logFileName = std::filesystem::path( programName ).stem().string() + ".log";
   if( ! logFileName.empty() ) {
      const String& outputMode = parameters.getParameter< String >( "output-mode" );
      auto mode = std::ios::out;
      if( outputMode == "append" )
         mode |= std::ios::app;
      logFile.open( logFileName.getString(), mode );
      addLogger( std::make_unique< JsonLogging >( logFile, verbose ) );

      // Write global metadata into a separate file
      std::map< std::string, std::string > metadata = getHardwareMetadata();
      writeMapAsJson( metadata, logFileName, ".metadata.json" );
   }

   // Set up terminal logging
   addLogger( std::make_unique< TerminalLogger >( std::cout, verbose ) );
}

inline void
Benchmark::setLoops( std::size_t loops )
{
   this->loops = loops;
}

inline void
Benchmark::setMaxTime( double maxTime )
{
   this->maxTime = maxTime;
}

inline void
Benchmark::setWarmupLoops( std::size_t warmupLoops )
{
   this->warmupLoops = warmupLoops;
}

inline void
Benchmark::setWarmupMaxTime( double warmupMaxTime )
{
   this->warmupMaxTime = warmupMaxTime;
}

inline void
Benchmark::setReuseLongWarmup( bool reuseLongWarmup )
{
   this->reuseLongWarmup = reuseLongWarmup;
}

inline void
Benchmark::setMetadataColumns( const MetadataColumns& metadata )
{
   for( auto& logger : loggers )
      logger->setMetadataColumns( metadata );
}

inline void
Benchmark::setMetadataElement( const typename MetadataColumns::value_type& element )
{
   for( auto& logger : loggers )
      logger->setMetadataElement( element );
}

inline void
Benchmark::setDatasetSize( std::size_t datasetSize )
{
   this->datasetSize = datasetSize;
}

inline void
Benchmark::setOperationsPerLoop( std::size_t operationsPerLoop )
{
   this->operations_per_loop = operationsPerLoop;
}

inline void
Benchmark::setOperation( const std::string& operation )
{
   monitor.setStage( operation );
   for( auto& logger : loggers )
      logger->setMetadataElement( { "operation", operation }, 0 );
}

template< typename Device, typename ResetFunction, typename ComputeFunction >
void
Benchmark::time( ResetFunction reset, const std::string& performer, ComputeFunction& compute, BenchmarkResult& result )
{
   setMetadataElement( { "device", getDeviceName< Device >() } );

   // run the monitor main loop
   Solvers::SolverMonitorThread monitor_thread( monitor );
   if( ! loggers.empty() && loggers.front()->getVerbose() <= 1 )
      // stop the main loop when not verbose
      monitor.stopMainLoop();

   std::string errorMessage;
   if( catchExceptions ) {
      try {
         timeFunction< Device >( compute, reset, loops, maxTime, warmupLoops, warmupMaxTime, reuseLongWarmup, monitor, result );
      }
      catch( const std::exception& e ) {
         errorMessage = "timeFunction failed due to a C++ exception with description: " + std::string( e.what() );
         std::cerr << errorMessage << '\n';
      }
   }
   else {
      timeFunction< Device >( compute, reset, loops, maxTime, warmupLoops, warmupMaxTime, reuseLongWarmup, monitor, result );
   }

   result.setDerivedResults( datasetSize, operations_per_loop );

   for( auto& logger : loggers )
      logger->logResult( performer, result.getTableHeader(), result.getRowElements(), errorMessage );
}

template< typename Device, typename ResetFunction, typename ComputeFunction >
BenchmarkResult
Benchmark::time( ResetFunction reset, const std::string& performer, ComputeFunction& compute )
{
   BenchmarkResult result;
   time< Device >( reset, performer, compute, result );
   return result;
}

template< typename Device, typename ComputeFunction >
void
Benchmark::time( const std::string& performer, ComputeFunction& compute, BenchmarkResult& result )
{
   auto noReset = []() {};
   time< Device >( noReset, performer, compute, result );
}

template< typename Device, typename ComputeFunction >
BenchmarkResult
Benchmark::time( const std::string& performer, ComputeFunction& compute )
{
   BenchmarkResult result;
   time< Device >( performer, compute, result );
   return result;
}

inline void
Benchmark::addLogger( std::unique_ptr< Logging > logger )
{
   loggers.push_back( std::move( logger ) );
}

inline void
Benchmark::addErrorMessage( const std::string& message )
{
   for( auto& logger : loggers )
      logger->writeErrorMessage( message );
   std::cerr << message << '\n';
}

inline auto
Benchmark::getMonitor() -> SolverMonitorType&
{
   return monitor;
}

inline void
Benchmark::setCatchExceptions( bool catchExceptions )
{
   this->catchExceptions = catchExceptions;
}

[[nodiscard]] inline bool
Benchmark::getCatchExceptions() const
{
   return catchExceptions;
}

}  // namespace TNL::Benchmarks
