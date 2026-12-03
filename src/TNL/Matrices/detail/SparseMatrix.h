// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/TypeTraits.h>

namespace TNL::Matrices::detail {

template< typename VectorOrView >
   requires HasSetSizeMethod< VectorOrView >::value
static void
set_size_if_resizable( VectorOrView& v, typename VectorOrView::IndexType size )
{
   v.setSize( size );
}

template< typename VectorOrView >
   requires( ! HasSetSizeMethod< VectorOrView >::value )
static void
set_size_if_resizable( VectorOrView& v, typename VectorOrView::IndexType size )
{
   TNL_ASSERT_EQ( v.getSize(), size, "view has wrong size" );
}

}  // namespace TNL::Matrices::detail
