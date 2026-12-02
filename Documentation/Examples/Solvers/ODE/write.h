#include <fstream>

template< typename Vector, typename Real = Vector::RealType, typename Index = Vector::IndexType >
void
write( std::fstream& file, const Vector& u, const Index n, const Real& h, const Real& time )
{
   file << "# time = " << time << '\n';
   for( Index i = 0; i < n; i++ )
      file << i * h << " " << u.getElement( i ) << '\n';
   file << '\n';
}

template< typename Vector, typename Real = Vector::RealType >
void
write( std::fstream& file, const Vector& u, const Real& h, const Real& time )
{
   file << "# time = " << time << '\n';
   const auto localRange = u.getLocalRange();
   for( auto i = localRange.getBegin(); i < localRange.getEnd(); i++ )
      file << i * h << " " << u.getElement( i ) << '\n';
   file << '\n';
}
