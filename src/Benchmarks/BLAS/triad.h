// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <numbers>

#include <TNL/Benchmarks/Benchmark.h>

#include <TNL/Containers/Array.h>
#include <TNL/Allocators/CudaHost.h>
#include <TNL/Allocators/CudaManaged.h>
#include <TNL/Allocators/HipHost.h>
#include <TNL/Allocators/HipManaged.h>

namespace TNL::Benchmarks {

template< typename Real = double, typename Index = int >
void
benchmarkTriad( Benchmark& benchmark, const long& size )
{
   using HostAllocator = Allocators::Host< Real >;
#if defined( __HIP__ )
   using CudaAllocator = Allocators::Hip< Real >;
   using CudaHostAllocator = Allocators::HipHost< Real >;
   using CudaManagedAllocator = Allocators::HipManaged< Real >;
#else
   using CudaAllocator = Allocators::Cuda< Real >;
   using CudaHostAllocator = Allocators::CudaHost< Real >;
   using CudaManagedAllocator = Allocators::CudaManaged< Real >;
#endif

   std::size_t datasetSize = size * sizeof( Real );
   benchmark.setOperation( "triad" );
   benchmark.setDatasetSize( 3 * datasetSize );

   const Real scalar = std::numbers::pi;

   // pageable
   {
      using HostArray = Containers::Array< Real, Devices::Host, Index, HostAllocator >;
      using CudaArray = Containers::Array< Real, Devices::GPU, Index, CudaAllocator >;

      HostArray a_h;
      HostArray b_h;
      HostArray c_h;
      CudaArray a_d;
      CudaArray b_d;
      CudaArray c_d;
      a_h.setSize( size );
      b_h.setSize( size );
      c_h.setSize( size );
      a_d.setSize( size );
      b_d.setSize( size );
      c_d.setSize( size );

      auto reset = [ & ]()
      {
         a_h.setValue( 1.0 );
         b_h.setValue( 1.0 );
         c_h.setValue( 1.0 );
         a_d.setValue( 0.0 );
         b_d.setValue( 0.0 );
         c_d.setValue( 0.0 );
      };

      auto triad = [ & ]()
      {
         b_d = b_h;
         c_d = c_h;

         auto a_v = a_d.getView();
         const auto b_v = b_d.getConstView();
         const auto c_v = c_d.getConstView();
         auto kernel = [ = ] __cuda_callable__( Index i ) mutable
         {
            a_v[ i ] = b_v[ i ] + scalar * c_v[ i ];
         };
         Algorithms::parallelFor< Devices::GPU >( 0, size, kernel );

         a_h = a_d;
      };

      benchmark.time< Devices::GPU >( reset, "pageable", triad );
   }

   // pinned
   {
      using HostArray = Containers::Array< Real, Devices::Host, Index, CudaHostAllocator >;
      using CudaArray = Containers::Array< Real, Devices::GPU, Index, CudaAllocator >;

      HostArray a_h;
      HostArray b_h;
      HostArray c_h;
      CudaArray a_d;
      CudaArray b_d;
      CudaArray c_d;
      a_h.setSize( size );
      b_h.setSize( size );
      c_h.setSize( size );
      a_d.setSize( size );
      b_d.setSize( size );
      c_d.setSize( size );

      auto reset = [ & ]()
      {
         a_h.setValue( 1.0 );
         b_h.setValue( 1.0 );
         c_h.setValue( 1.0 );
         a_d.setValue( 0.0 );
         b_d.setValue( 0.0 );
         c_d.setValue( 0.0 );
      };

      auto triad = [ & ]()
      {
         b_d = b_h;
         c_d = c_h;

         auto a_v = a_d.getView();
         const auto b_v = b_d.getConstView();
         const auto c_v = c_d.getConstView();
         auto kernel = [ = ] __cuda_callable__( Index i ) mutable
         {
            a_v[ i ] = b_v[ i ] + scalar * c_v[ i ];
         };
         Algorithms::parallelFor< Devices::GPU >( 0, size, kernel );

         a_h = a_d;
      };

      benchmark.time< Devices::GPU >( reset, "pinned", triad );
   }

   // zero-copy
   {
      using HostArray = Containers::Array< Real, Devices::Host, Index, CudaHostAllocator >;

      HostArray a_h;
      HostArray b_h;
      HostArray c_h;
      a_h.setSize( size );
      b_h.setSize( size );
      c_h.setSize( size );

      auto reset = [ & ]()
      {
         a_h.setValue( 1.0 );
         b_h.setValue( 1.0 );
         c_h.setValue( 1.0 );
      };

      auto a_v = a_h.getView();
      const auto b_v = b_h.getConstView();
      const auto c_v = c_h.getConstView();
      auto kernel = [ = ] __cuda_callable__( Index i ) mutable
      {
         a_v[ i ] = b_v[ i ] + scalar * c_v[ i ];
      };
      auto triad = [ & ]()
      {
         Algorithms::parallelFor< Devices::GPU >( 0, size, kernel );
      };

      benchmark.time< Devices::GPU >( reset, "zero-copy", triad );
   }

   // unified memory
   {
      using Array = Containers::Array< Real, Devices::Host, Index, CudaManagedAllocator >;

      Array a;
      Array b;
      Array c;
      a.setSize( size );
      b.setSize( size );
      c.setSize( size );

      auto reset = [ & ]()
      {
         a.setValue( 1.0 );
         b.setValue( 1.0 );
         c.setValue( 1.0 );
      };

      auto a_v = a.getView();
      const auto b_v = b.getConstView();
      const auto c_v = c.getConstView();
      auto kernel = [ = ] __cuda_callable__( Index i ) mutable
      {
         a_v[ i ] = b_v[ i ] + scalar * c_v[ i ];
      };
      auto triad = [ & ]()
      {
         Algorithms::parallelFor< Devices::GPU >( 0, size, kernel );
      };

      benchmark.time< Devices::GPU >( reset, "unified memory", triad );
   }

   // TODO: unified memory with AccessedBy hint and/or prefetching - see https://github.com/cwpearson/triad-gpu-bandwidth
}

}  // namespace TNL::Benchmarks
