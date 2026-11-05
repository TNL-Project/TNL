#include <TNL/Containers/Vector.h>
#include <TNL/Algorithms/compress.h>

template< typename Device >
void
compressExample()
{
   using Vector = TNL::Containers::Vector< int, Device >;

   // clang-format off
   //        0  1  2  3  4  5  6  7  8  9 10
   Vector v1{ 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0 };
   Vector v2{ 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0 };
   // clang-format on
   auto compressed_v = TNL::Algorithms::compress< Vector >( v1 );
   std::cout << "v1 = " << v1 << '\n';
   std::cout << "Positions of marks in v1 are: " << compressed_v << '\n';

   auto n = TNL::Algorithms::compress( v2, compressed_v );
   std::cout << "v2 = " << v2 << '\n';
   std::cout << "Number of marks in v2 is: " << n << '\n';
   std::cout << "Positions of marks in v2 is ( only first " << n << " numbers are valid):" << compressed_v << '\n';

   TNL::Algorithms::compressOverwritingMarks( v2, compressed_v );
   std::cout << "v2 = " << v2 << '\n';
}

int
main( int argc, char* argv[] )
{
   std::cout << "Running example on the host system:\n";
   compressExample< TNL::Devices::Host >();

#if defined( __CUDACC__ ) || defined( __HIP__ )
   std::cout << "Running example on GPU (" << TNL::Backend::getBackendName() << "):\n";
   compressExample< TNL::Devices::GPU >();
#endif
}
