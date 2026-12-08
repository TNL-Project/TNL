// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <exception>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <TNL/Algorithms/Segments/AdaptiveCSR.h>
#include <TNL/Algorithms/Segments/BiEllpack.h>
#include <TNL/Algorithms/Segments/CSR.h>
#include <TNL/Algorithms/Segments/ChunkedEllpack.h>
#include <TNL/Algorithms/Segments/Ellpack.h>
#include <TNL/Algorithms/Segments/SlicedEllpack.h>
#include <TNL/Benchmarks/Benchmark.h>
#include <TNL/Config/ParameterContainer.h>
#include <TNL/Devices/GPU.h>
#include <TNL/Devices/Host.h>
#include <TNL/TypeInfo.h>

#include "GinkgoAssembly.h"
#include "GPUSparseAssembly.h"
#include "GraphProblem.h"
#include "HierarchicalFEMProblem.h"
#include "HypreAssembly.h"
#include "LaplaceProblem.h"
#include "PetscAssembly.h"
#include "TNLAssembly.h"

namespace TNL::Benchmarks::MatrixAssembly {

inline const std::vector< std::string > validLibraries = {
   "TNL", "TNL-elements", "Ginkgo", "Hypre", "PETSc", "cuSPARSE", "hipSPARSE",
};
inline const std::vector< std::string > validFormats = {
   "CSR",       "AdaptiveCSR",       "Ellpack",       "SlicedEllpack",       "ChunkedEllpack",       "BiEllpack",
   "SortedCSR", "SortedAdaptiveCSR", "SortedEllpack", "SortedSlicedEllpack", "SortedChunkedEllpack", "SortedBiEllpack"
};

//! \brief Resolves a list of values from the command line where "all" stands for all valid values.
inline std::set< std::string >
resolveList( const std::vector< std::string >& list, const std::vector< std::string >& validValues, const std::string& name )
{
   std::set< std::string > result;
   for( const auto& value : list ) {
      if( value == "all" )
         result.insert( validValues.begin(), validValues.end() );
      else if( std::find( validValues.begin(), validValues.end(), value ) != validValues.end() )
         result.insert( value );
      else
         throw std::invalid_argument( "Invalid value '" + value + "' of the parameter '" + name + "'." );
   }
   return result;
}

//! \brief Runs the benchmark of one library and reports exceptions as errors.
template< typename Function >
void
runSafely( Benchmark& benchmark, const std::string& library, Function&& function )
{
   try {
      function();
   }
   catch( const std::exception& e ) {
      if( ! benchmark.getCatchExceptions() )
         throw;
      benchmark.addErrorMessage( library + " benchmark failed: " + e.what() );
   }
}

//! \brief Checks if the library was compiled in and supports the device.
template< typename Device >
bool
isLibraryAvailable( const std::string& library )
{
   if( library == "TNL" || library == "TNL-elements" )
      return true;
#ifdef HAVE_GINKGO
   if( library == "Ginkgo" )
      return true;
#endif
#ifdef HAVE_HYPRE
   if( library == "Hypre" )
      return true;
#endif
#ifdef HAVE_PETSC
   if( library == "PETSc" )
      return true;
#endif
#if defined( __CUDACC__ ) || defined( __HIP__ )
   if( library == GPUSparse::name )
      return std::is_same_v< Device, Devices::GPU >;
#endif
   return false;
}

//! \brief Reports the libraries which were selected explicitly (i.e. not by "all") but are not available.
template< typename Device >
void
reportUnavailableLibraries( Benchmark& benchmark, const std::vector< std::string >& selectedLibraries )
{
   for( const auto& library : selectedLibraries )
      if( library != "all" && ! isLibraryAvailable< Device >( library ) )
         benchmark.addErrorMessage(
            library + " skipped: the benchmark was built without it or it does not support the device " + getType< Device >() );
}

//! \brief Settings of the TNL benchmarks from the command line.
struct TNLSettings
{
   //! \brief Benchmark the assembly by rows (one thread per row, library `TNL`).
   bool byRows = true;
   //! \brief Benchmark the assembly by elements (library `TNL-elements`).
   bool byElements = true;
   //! \brief Benchmark the assembly by elements with all launch configurations, not only the default one.
   bool allLaunchConfigs = true;
   //! \brief Measure the SpMV with the matrices assembled by rows (see \ref benchmarkTNLSpMV).
   bool spmv = true;
   //! \brief Measure the SpMV with all launch configurations, not only the default one.
   bool spmvAllLaunchConfigs = true;
   //! \brief Maximal number of iterations of the SpMV and of the other operations.
   std::size_t spmvLoops = 100;
   std::size_t loops = 10;
};

//! \brief Benchmarks the TNL sparse matrix with the given segments if the format is selected.
template<
   typename Real,
   typename Device,
   typename Index,
   template< typename, typename, typename > class Segments,
   typename Problem >
void
runTNLFormat(
   Benchmark& benchmark,
   const Problem& problem,
   const std::set< std::string >& formats,
   const std::string& format,
   bool verify,
   const TNLSettings& settings )
{
   if( formats.count( format ) == 0 )
      return;
   if( settings.byRows )
      runSafely(
         benchmark,
         "TNL",
         [ & ]()
         {
            benchmarkTNL< Real, Device, Index, Segments >(
               benchmark, problem, format, verify, settings.spmv, settings.spmvAllLaunchConfigs, settings.spmvLoops, settings.loops );
         } );
   if( settings.byElements )
      runSafely(
         benchmark,
         "TNL-elements",
         [ & ]()
         {
            benchmarkTNLElements< Real, Device, Index, Segments >(
               benchmark, problem, format, verify, settings.allLaunchConfigs );
         } );
}

template< typename Real, typename Device, typename Index, typename Problem >
void
runOnDevice(
   Benchmark& benchmark,
   const Problem& problem,
   const std::set< std::string >& libraries,
   const std::set< std::string >& formats,
   bool verify,
   TNLSettings settings )
{
   settings.byRows = libraries.count( "TNL" ) > 0;
   settings.byElements = libraries.count( "TNL-elements" ) > 0;
   if( settings.byRows || settings.byElements ) {
      using namespace Algorithms::Segments;
      runTNLFormat< Real, Device, Index, CSR >( benchmark, problem, formats, "CSR", verify, settings );
      runTNLFormat< Real, Device, Index, AdaptiveCSR >( benchmark, problem, formats, "AdaptiveCSR", verify, settings );
      runTNLFormat< Real, Device, Index, Ellpack >( benchmark, problem, formats, "Ellpack", verify, settings );
      runTNLFormat< Real, Device, Index, SlicedEllpack >( benchmark, problem, formats, "SlicedEllpack", verify, settings );
      runTNLFormat< Real, Device, Index, ChunkedEllpack >( benchmark, problem, formats, "ChunkedEllpack", verify, settings );
      runTNLFormat< Real, Device, Index, BiEllpack >( benchmark, problem, formats, "BiEllpack", verify, settings );
      runTNLFormat< Real, Device, Index, SortedCSR >( benchmark, problem, formats, "SortedCSR", verify, settings );
      runTNLFormat< Real, Device, Index, SortedAdaptiveCSR >(
         benchmark, problem, formats, "SortedAdaptiveCSR", verify, settings );
      runTNLFormat< Real, Device, Index, SortedEllpack >( benchmark, problem, formats, "SortedEllpack", verify, settings );
      runTNLFormat< Real, Device, Index, SortedSlicedEllpack >(
         benchmark, problem, formats, "SortedSlicedEllpack", verify, settings );
      runTNLFormat< Real, Device, Index, SortedChunkedEllpack >(
         benchmark, problem, formats, "SortedChunkedEllpack", verify, settings );
      runTNLFormat< Real, Device, Index, SortedBiEllpack >( benchmark, problem, formats, "SortedBiEllpack", verify, settings );
   }

#ifdef HAVE_GINKGO
   if( libraries.count( "Ginkgo" ) > 0 )
      runSafely(
         benchmark,
         "Ginkgo",
         [ & ]()
         {
            benchmarkGinkgo< Real, Device, Index >( benchmark, problem, formats, verify );
         } );
#endif

#ifdef HAVE_HYPRE
   if( libraries.count( "Hypre" ) > 0 && formats.count( "CSR" ) > 0 )
      runSafely(
         benchmark,
         "Hypre",
         [ & ]()
         {
            benchmarkHypre< Real, Device, Index >( benchmark, problem, verify );
         } );
#endif

#ifdef HAVE_PETSC
   if( libraries.count( "PETSc" ) > 0 )
      runSafely(
         benchmark,
         "PETSc",
         [ & ]()
         {
            benchmarkPetsc< Real, Device, Index >( benchmark, problem, formats, verify );
         } );
#endif

#if defined( __CUDACC__ ) || defined( __HIP__ )
   if constexpr( std::is_same_v< Device, Devices::GPU > ) {
      if( libraries.count( GPUSparse::name ) > 0 && formats.count( "CSR" ) > 0 )
         runSafely(
            benchmark,
            GPUSparse::name,
            [ & ]()
            {
               benchmarkGPUSparse< GPUSparse, Real, Index >( benchmark, problem, verify );
            } );
   }
#endif
}

//! \brief Returns the grid size along the given axis (the default size is used if the parameter is zero).
inline int
getAxisSize( const Config::ParameterContainer& parameters, const std::string& axis, int dimension )
{
   const int size = parameters.getParameter< int >( axis + "-size" );
   if( size > 0 )
      return size;
   // default sizes give matrices with about 10^6 rows
   switch( dimension ) {
      case 1:
         return 1000000;
      case 2:
         return 1000;
      default:
         return 100;
   }
}

//! \brief Sets the metadata of the problem and runs the benchmark on the selected devices.
template< typename Real, typename Index, typename Problem >
void
runProblem( Benchmark& benchmark, const Config::ParameterContainer& parameters, Problem& problem )
{
   const auto& device = parameters.getParameter< std::string >( "device" );
   const bool verify = parameters.getParameter< bool >( "verify" );
   const auto selectedLibraries = parameters.getList< std::string >( "libraries" );
   const auto libraries = resolveList( selectedLibraries, validLibraries, "libraries" );
   const auto formats = resolveList( parameters.getList< std::string >( "formats" ), validFormats, "formats" );
   TNLSettings tnlSettings;
   tnlSettings.allLaunchConfigs = parameters.getParameter< std::string >( "tnl-launch-configs" ) == "all";
   const auto& spmv = parameters.getParameter< std::string >( "tnl-spmv" );
   tnlSettings.spmv = spmv != "none";
   tnlSettings.spmvAllLaunchConfigs = spmv == "all";
   tnlSettings.spmvLoops = parameters.getParameter< int >( "tnl-spmv-loops" );
   tnlSettings.loops = parameters.getParameter< std::size_t >( "loops" );

   benchmark.setMetadataColumns(
      Benchmark::MetadataColumns(
         {
            { "precision", getType< Real >() },
            { "problem", problem.getName() },
            { "size", problem.getSizeString() },
            { "rows", std::to_string( problem.getRows() ) },
            { "nonzeros", std::to_string( problem.getNonzeroElementsCount() ) },
            { "max row length", std::to_string( problem.getMaxRowLength() ) },
         } ) );
   // amount of data of the assembled matrix in the CSR format
   benchmark.setDatasetSize(
      problem.getNonzeroElementsCount() * ( sizeof( Real ) + sizeof( Index ) ) + ( problem.getRows() + 1 ) * sizeof( Index ) );

   auto run = [ & ]( auto deviceInstance )
   {
      using Device = decltype( deviceInstance );
      // some messages are logged before the first measurement on the device
      benchmark.setMetadataElement( { "device", getDeviceName< Device >() } );
      reportUnavailableLibraries< Device >( benchmark, selectedLibraries );
      runSafely(
         benchmark,
         getDeviceName< Device >(),
         [ & ]()
         {
            problem.template prepare< Device >();
            runOnDevice< Real, Device, Index >( benchmark, problem, libraries, formats, verify, tnlSettings );
         } );
   };

   if( device == "host" || device == "all" )
      run( Devices::Host{} );

#if defined( __CUDACC__ ) || defined( __HIP__ )
   if( device != "host" )
      run( Devices::GPU{} );
#endif
}

template< typename Real, typename Index >
void
runBenchmark( Benchmark& benchmark, const Config::ParameterContainer& parameters )
{
   const auto& problemParameter = parameters.getParameter< std::string >( "problem" );
   const auto& dimensionParameter = parameters.getParameter< std::string >( "dimension" );
   const auto& device = parameters.getParameter< std::string >( "device" );

#if defined( __CUDACC__ )
   const std::string gpuDevice = "cuda";
#elif defined( __HIP__ )
   const std::string gpuDevice = "hip";
#else
   const std::string gpuDevice;
#endif
   if( device != "host" && device != "all" && device != gpuDevice )
      throw std::invalid_argument( "the device " + device + " is not supported by this build of the benchmark" );

   if( problemParameter == "laplace" || problemParameter == "all" ) {
      for( int dimension = 1; dimension <= 3; dimension++ ) {
         if( dimensionParameter != "all" && dimensionParameter != std::to_string( dimension ) )
            continue;
         LaplaceProblem< Real, Index > problem(
            dimension,
            getAxisSize( parameters, "x", dimension ),
            getAxisSize( parameters, "y", dimension ),
            getAxisSize( parameters, "z", dimension ) );
         runProblem< Real, Index >( benchmark, parameters, problem );
      }
   }

   if( problemParameter == "graph" || problemParameter == "all" ) {
      GraphProblem< Real, Index > problem(
         parameters.getParameter< int >( "graph-scale" ),
         parameters.getParameter< int >( "graph-edge-factor" ),
         parameters.getParameter< int >( "graph-seed" ) );
      runProblem< Real, Index >( benchmark, parameters, problem );
   }

   if( problemParameter == "fem" || problemParameter == "all" ) {
      HierarchicalFEMProblem< Real, Index > problem(
         parameters.getParameter< int >( "fem-max-level" ), parameters.getParameter< int >( "fem-elements" ) );
      runProblem< Real, Index >( benchmark, parameters, problem );
   }
}

}  // namespace TNL::Benchmarks::MatrixAssembly
