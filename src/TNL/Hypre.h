// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#ifdef HAVE_HYPRE

   #include <mpi.h>

   // Hypre header files
   #include <_hypre_seq_mv.h>
   #include <_hypre_parcsr_mv.h>
   #include <_hypre_parcsr_ls.h>

   #ifdef HYPRE_MIXEDINT
      #error "TNL does not work with HYPRE's mixed-int support (i.e. when HYPRE_Int and HYPRE_BigInt are different types)"
   #endif
   #ifdef HYPRE_COMPLEX
      #error "TNL does not work with HYPRE's complex numbers support"
   #endif

   #if defined( HYPRE_USING_GPU ) && ! ( defined( HYPRE_USING_CUDA ) || defined( HYPRE_USING_HIP ) )
      #error "Unsupported GPU build of HYPRE! Only CUDA and HIP builds are supported."
   #endif
   #if defined( HYPRE_USING_CUDA ) && ! defined( __CUDACC__ )
      #error "__CUDACC__ is required when HYPRE is built with CUDA!"
   #endif
   #if defined( HYPRE_USING_HIP ) && ! defined( __HIP__ )
      #error "__HIP__ is required when HYPRE is built with HIP!"
   #endif

namespace TNL {

/**
 * \defgroup Hypre  Wrappers for the Hypre library
 *
 * This group includes various wrapper classes for data structures and
 * algorithms implemented in the [Hypre library][hypre]. See the
 * [example][example] for how these wrappers can be used.
 *
 * [hypre]: https://github.com/hypre-space/hypre
 * [example]: https://gitlab.com/tnl-project/tnl/-/blob/main/src/Examples/Hypre/tnl-hypre-ex5.cpp
 */

/**
 * \brief A simple RAII wrapper for Hypre's initialization and finalization.
 *
 * When the object is constructed, it calls `HYPRE_Init()` and sets some
 * GPU-relevant options. If Hypre is built with GPU support, Hypre is also bound
 * to the GPU which is active in the calling thread, so the GPU must be selected
 * before the object is created. The `HYPRE_Finalize()` function is called
 * automatically from the object's destructor.
 *
 * \ingroup Hypre
 */
struct Hypre
{
   //! \brief Constructor initializes Hypre by calling `HYPRE_Init()` and sets default options.
   Hypre()
   {
      HYPRE_Init();

   // Since Hypre 2.31, HYPRE_Init() does not initialize the GPU. Hypre would allocate its Umpire pool on the GPU 0
   // even if another one is active.
   #if defined( HYPRE_USING_GPU ) && HYPRE_RELEASE_NUMBER >= 23100
      HYPRE_DeviceInitialize();
   #endif

      setDefaultOptions();
   }

   //! \brief Sets the default Hypre global options (mostly GPU-relevant).
   static void
   setDefaultOptions()
   {
      // Global Hypre options, see
      // https://hypre.readthedocs.io/en/latest/solvers-boomeramg.html#gpu-supported-options

      // Use Hypre's SpGEMM instead of vendor (cuSPARSE, rocSPARSE, etc.) for performance reasons
      HYPRE_SetSpGemmUseVendor( 0 );

      // The following options are Hypre's defaults as of version 2.24

      // Allocate Hypre objects in GPU memory (default)
      // HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE);

      // Where to execute when using UVM (default)
      // HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE);

      // Use GPU-based random number generator (default)
      // HYPRE_SetUseGpuRand(1);
   }

   //! \brief Destructor that finalizes Hypre by calling `HYPRE_Finalize()` when the object goes out of scope.
   ~Hypre()
   {
      HYPRE_Finalize();
   }
};

//! \brief Returns the memory location used by Hypre objects.
constexpr HYPRE_MemoryLocation
getHypreMemoryLocation()
{
   #ifdef HYPRE_USING_GPU
   return HYPRE_MEMORY_DEVICE;
   #else
   return HYPRE_MEMORY_HOST;
   #endif
}

}  // namespace TNL

// clang-format off
   #if defined( HYPRE_USING_CUDA ) || defined( HYPRE_USING_HIP )
      #include <TNL/Devices/GPU.h>
      namespace TNL {
         using HYPRE_Device = Devices::GPU;
      }
   #else
      #include <TNL/Devices/Host.h>
      namespace TNL {
         /**
          * \brief The \ref TNL::Devices "device" compatible with Hypre's data
          * structures.
          *
          * The type depends on how the Hypre library was configured. By
          * default, it is \ref Devices::Host. When using Hypre built with CUDA
          * or HIP support, it is \ref Devices::GPU.
          *
          * \ingroup Hypre
          */
         using HYPRE_Device = Devices::Host;
      }
   #endif
// clang-format on

#endif  // HAVE_HYPRE
