// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Meshes/MeshDetails/traits/MeshEntityTraits.h>

namespace TNL::Meshes {

template< typename MeshConfig, typename Device, typename EntityTopology, int Dimension >
class MeshSuperentityTraits
{
   using GlobalIndexType = MeshConfig::GlobalIndexType;
   using LocalIndexType = MeshConfig::LocalIndexType;

public:
   static_assert( 0 <= Dimension && Dimension <= MeshConfig::meshDimension, "invalid dimension" );
   static_assert( EntityTopology::dimension < Dimension, "Superentity dimension must be higher than the entity dimension." );

   static constexpr bool storageEnabled = MeshConfig::superentityStorage( EntityTopology::dimension, Dimension );

   using SuperentityTopology = MeshEntityTraits< MeshConfig, Device, Dimension >::EntityTopology;
   using SuperentityType = MeshEntityTraits< MeshConfig, Device, Dimension >::EntityType;
};

}  // namespace TNL::Meshes
