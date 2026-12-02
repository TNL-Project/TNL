// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Solvers/IterativeSolver.h>

namespace TNL::Solvers::Optimization {

template< typename Vector, typename SolverMonitor = IterativeSolverMonitor< typename Vector::RealType > >
class GradientDescent : public IterativeSolver< typename Vector::RealType, typename Vector::IndexType, SolverMonitor >
{
public:
   using RealType = Vector::RealType;
   using DeviceType = Vector::DeviceType;
   using IndexType = Vector::IndexType;
   using VectorType = Vector;
   using VectorView = Vector::ViewType;

   GradientDescent() = default;

   static void
   configSetup( Config::ConfigDescription& config, const std::string& prefix = "" );

   bool
   setup( const Config::ParameterContainer& parameters, const std::string& prefix = "" );

   void
   setRelaxation( const RealType& lambda );

   const RealType&
   getRelaxation() const;

   template< typename GradientGetter >
   bool
   solve( VectorView& w, GradientGetter&& getGradient );

protected:
   RealType relaxation = 1.0;

   VectorType gradient;
};

}  // namespace TNL::Solvers::Optimization

#include <TNL/Solvers/Optimization/GradientDescent.hpp>
