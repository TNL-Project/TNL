#pragma once

#include <iostream>
#include <string>
#include <filesystem>

// TNL_MESH_TESTS_DATA_DIR is defined by CMake for the test targets. Provide a
// fallback so the header can be parsed on its own (e.g. by clang-tidy).
#if defined( __INCLUDE_LEVEL__ ) && __INCLUDE_LEVEL__ == 0
   #define TNL_MESH_TESTS_DATA_DIR ""
#endif

#ifndef TNL_MESH_TESTS_DATA_DIR
   #error "The TNL_MESH_TESTS_DATA_DIR macro is not defined."
#endif

template< typename MeshType, typename ReaderType >
MeshType
loadMeshFromFile( const std::string& relative_path )
{
   namespace fs = std::filesystem;
   const fs::path full_path = fs::path( TNL_MESH_TESTS_DATA_DIR ) / fs::path( relative_path );
   std::cout << "Reading a mesh from file " << full_path << '\n';

   MeshType mesh;
   ReaderType reader( full_path.string() );
   reader.loadMesh( mesh );
   return mesh;
}
