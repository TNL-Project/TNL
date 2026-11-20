// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#include <iostream>
#include <vector>

#include <TNL/Algorithms/pivotPartition.h>
#include <TNL/Containers/Array.h>

using namespace TNL;
using namespace TNL::Containers;
using namespace TNL::Algorithms;

/* A value with a comparison key and a distinct payload id. The comparator
 * below orders the values by the key only, so all values with the same key
 * are equivalent, although they carry different payloads.
 */
struct KeyPayload
{
   int key;
   int id;
};

/* Equality of the values, i.e. the same key and the same payload id. This is
 * not the equivalence used by the partitioning, which is defined by the
 * comparator below. The operator is __cuda_callable__, so the array
 * comparison can use it also on the GPU.
 */
__cuda_callable__
bool
operator==( const KeyPayload& left, const KeyPayload& right )
{
   return left.key == right.key && left.id == right.id;
}

/* Orders the values by the comparison key, the payload id is ignored. The
 * call operator is __cuda_callable__, so the comparator can be passed to
 * pivotPartition also for arrays allocated on the GPU.
 */
struct CompareKeys
{
   __cuda_callable__
   bool
   operator()( const KeyPayload& left, const KeyPayload& right ) const
   {
      return left.key < right.key;
   }
};

/* Prints the elements of the array in the range [from, to). The elements are
 * read with getElement, which is safe to call from the host code even for
 * arrays allocated on the GPU.
 */
template< typename Array >
void
printElements( const Array& data, int from, int to )
{
   for( int i = from; i < to; i++ ) {
      const auto element = data.getElement( i );
      std::cout << " (key = " << element.key << ", id = " << element.id << ")";
   }
   std::cout << '\n';
}

template< typename Array >
void
printBuckets( const Array& data, int lessEnd, int greaterBegin )
{
   std::cout << "   Less bucket ( " << lessEnd << " elements ):";
   printElements( data, 0, lessEnd );
   std::cout << "   Equal bucket ( " << greaterBegin - lessEnd << " elements ):";
   printElements( data, lessEnd, greaterBegin );
   std::cout << "   Greater bucket ( " << data.getSize() - greaterBegin << " elements ):";
   printElements( data, greaterBegin, data.getSize() );
}

/* Demonstrates the in-place and the out-of-place pivotPartition on the given
 * type of the array, which can be allocated on the host as well as on the
 * GPU.
 */
template< typename Array >
void
pivotPartitionDemo( Array& input )
{
   // Input of 16 elements with keys i % 3 and distinct ids, so every key
   // occurs multiple times and all elements with the same key are equivalent.
   // The input is created on the host and copied to the array, which works
   // regardless of the device the array is allocated on.
   std::vector< KeyPayload > hostInput( 16 );
   for( int i = 0; i < 16; i++ )
      hostInput[ i ] = { i % 3, i };
   input = hostInput;

   // The pivot is equivalent to all elements with key = 1, but its payload
   // id does not occur in the input.
   const KeyPayload pivot{ 1, -1 };

   std::cout << "Input:";
   printElements( input, 0, input.getSize() );
   std::cout << "Pivot: (key = " << pivot.key << ", id = " << pivot.id << ")\n";

   // In-place partitioning.
   Array data( input );
   const auto inPlaceResult = pivotPartition( data, pivot, CompareKeys{} );

   std::cout << "\nIn-place partitioning:\n";
   std::cout << "   lessEnd = " << inPlaceResult.lessEnd << ", greaterBegin = " << inPlaceResult.greaterBegin << '\n';
   printBuckets( data, inPlaceResult.lessEnd, inPlaceResult.greaterBegin );

   // Out-of-place partitioning.
   const Array inputBefore( input );
   Array output( input.getSize() );
   const auto outOfPlaceResult = pivotPartition( input, output, pivot, CompareKeys{} );

   std::cout << "\nOut-of-place partitioning:\n";
   std::cout << "   lessEnd = " << outOfPlaceResult.lessEnd << ", greaterBegin = " << outOfPlaceResult.greaterBegin << '\n';
   printBuckets( output, outOfPlaceResult.lessEnd, outOfPlaceResult.greaterBegin );
   if( input == inputBefore ) {
      std::cout << "   The input is unchanged by the out-of-place call:\n";
      std::cout << "      Input:";
      printElements( input, 0, input.getSize() );
   }
}

int
main()
{
   std::cout << "Partitioning on CPU ...\n";
   Array< KeyPayload, Devices::Host > host_input;
   pivotPartitionDemo( host_input );

#if defined( __CUDACC__ ) || defined( __HIP__ )
   std::cout << "Partitioning on GPU ...\n";
   Array< KeyPayload, Devices::GPU > gpu_input;
   pivotPartitionDemo( gpu_input );
#endif
   return EXIT_SUCCESS;
}
