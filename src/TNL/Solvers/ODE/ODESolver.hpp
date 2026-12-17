// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#pragma once

#include <TNL/Math.h>
#include <TNL/Config/ParameterContainer.h>
#include <TNL/Containers/LinearCombination.h>
#include <TNL/Solvers/ODE/ODESolver.h>
#include <TNL/Solvers/ODE/detail/ODESolverEvaluator.h>

#ifndef DOXYGEN_ONLY
namespace TNL::Solvers::ODE {

// Specialization for static vectors

template< typename Method, typename Value, typename SolverMonitor >
__cuda_callable__
ODESolver< Method, Value, SolverMonitor, true >::ODESolver()
{
   // It is better to turn off the convergence check for the ODE solver by default.
   this->setConvergenceResidue( 0.0 );
}

template< typename Method, typename Value, typename SolverMonitor >
__cuda_callable__
ODESolver< Method, Value, SolverMonitor, true >::ODESolver( const ODESolver& solver )
: StaticExplicitSolver< GetValueType_t< Value >, std::size_t >( solver )
{
   // It is better to turn off the convergence check for the ODE solver by default.
   this->setConvergenceResidue( 0.0 );
   this->method = solver.method;
}

template< typename Method, typename Value, typename SolverMonitor >
void
ODESolver< Method, Value, SolverMonitor, true >::configSetup( Config::ConfigDescription& config, const String& prefix )
{
   ExplicitSolver< RealType, IndexType >::configSetup( config, prefix );
   config.addEntry< double >(
      prefix + "integrator-adaptivity",
      "Time step adaptivity controlling coefficient (the smaller the more precise the computation is, "
      "zero means no adaptivity).",
      1.0e-4 );
}

template< typename Method, typename Value, typename SolverMonitor >
bool
ODESolver< Method, Value, SolverMonitor, true >::setup( const Config::ParameterContainer& parameters, const String& prefix )
{
   ExplicitSolver< Value, SolverMonitor >::setup( parameters, prefix );
   if( parameters.checkParameter( prefix + "integrator-adaptivity" ) )
      this->setAdaptivity( parameters.getParameter< double >( prefix + "integrator-adaptivity" ) );
   return true;
}

template< typename Method, typename Value, typename SolverMonitor >
__cuda_callable__
Method&
ODESolver< Method, Value, SolverMonitor, true >::getMethod()
{
   return this->method;
}

template< typename Method, typename Value, typename SolverMonitor >
__cuda_callable__
const Method&
ODESolver< Method, Value, SolverMonitor, true >::getMethod() const
{
   return this->method;
}

template< typename Method, typename Value, typename SolverMonitor >
template< typename RHSFunction, typename... Params >
__cuda_callable__
bool
ODESolver< Method, Value, SolverMonitor, true >::solve( VectorType& u, RHSFunction&& rhsFunction, Params&&... params )
{
   this->init( u );

   // Set necessary parameters
   this->resetIterations();
   this->setResidue( this->getConvergenceResidue() + 1.0 );

   // Start the main loop
   while( this->checkNextIteration() ) {
      this->iterate( u, rhsFunction, params... );
   }

   return this->checkConvergence();
}

template< typename Method, typename Value, typename SolverMonitor >
__cuda_callable__
void
ODESolver< Method, Value, SolverMonitor, true >::init( const VectorType& u )
{
   for( int i = 0; i < Stages; i++ )
      k_vectors[ i ] = 0;
   kAux = 0;
}

template< typename Method, typename Value, typename SolverMonitor >
template< typename RHSFunction, typename... Params >
__cuda_callable__
void
ODESolver< Method, Value, SolverMonitor, true >::iterate( VectorType& u, RHSFunction&& rhsFunction, Params&&... params )
{
   using ErrorCoefficients = detail::ErrorCoefficientsProxy< Method >;
   using UpdateCoefficients = detail::UpdateCoefficientsProxy< Method >;
   using Containers::linearCombination;

   TNL_ASSERT_GT( this->getTau(), 0, "The time step for the ODE solver must be positive." );

   // Time step proposed for the next iteration, it is not shortened by stopTime
   RealType nextTau = min( this->getTau(), this->getMaxTau() );

   // Time step of the current iteration, shortened so that it does not overshoot stopTime
   RealType currentTau = nextTau;
   if( this->getTime() + currentTau > this->getStopTime() )
      currentTau = this->getStopTime() - this->getTime();
   if( currentTau <= 0 )
      return;

   RealType residue = this->getResidue();

   auto updateSolutionAndResidue = [ & ]()
   {
      residue = addAndReduceAbs( u, currentTau * linearCombination< UpdateCoefficients >( k_vectors ), TNL::Plus(), 0.0 )
              / ( currentTau * u.getSize() );

      // Go to the next time step with the step size used in the update
      this->setTau( currentTau );
      this->nextIteration();
   };

   // Adaptivity works by estimating the error of a single iteration using two
   // interweaved methods of order p and p-1, repeating the iteration with
   // smaller time step if the error is too large, and increasing the time step
   // if the error is small enough.
   while( true ) {
      detail::StaticODESolverEvaluator< Method >::computeKVectors(
         k_vectors, this->getTime(), currentTau, u, kAux, rhsFunction, params... );

      if constexpr( Method::isAdaptive() ) {
         if( this->adaptivity == 0 ) {
            // Update the solution vector and compute the residue
            updateSolutionAndResidue();
            break;
         }

         const RealType error = currentTau * max( abs( linearCombination< ErrorCoefficients >( k_vectors ) ) );

         // Compute the new time step from the error estimate (keep the current one if the error is zero)
         RealType newTau = nextTau;
         if( error > 0 )
            newTau = min( currentTau * 0.8 * TNL::pow( this->adaptivity / error, 0.2 ), this->getMaxTau() );

         if( error < this->adaptivity ) {
            // Accept the step and use the new time step in the next iteration
            updateSolutionAndResidue();
            nextTau = newTau;
            break;
         }

         // Reject the step and repeat it with a smaller time step
         // (error >= adaptivity > 0 implies newTau < currentTau, so it does not overshoot stopTime)
         nextTau = currentTau = newTau;
      }
      else {
         // Update the solution vector and compute the residue
         updateSolutionAndResidue();
         break;
      }
   }
   // Store the time step for the next iteration
   this->setTau( nextTau );

   // When time is close to stopTime the new residue may be inaccurate significantly.
   // In that case we do not update the residue and keep the old value.
   if( TNL::abs( this->getTime() - this->getStopTime() ) >= 1.0e-7 )
      this->setResidue( residue );
}

template< typename Method, typename Value, typename SolverMonitor >
__cuda_callable__
void
ODESolver< Method, Value, SolverMonitor, true >::reset()
{}

// Specialization for dynamic vectors
template< typename Method, typename Vector, typename SolverMonitor >
ODESolver< Method, Vector, SolverMonitor, false >::ODESolver()
{
   // It is better to turn off the convergence check for the ODE solver by default.
   this->setConvergenceResidue( 0.0 );
}

template< typename Method, typename Vector, typename SolverMonitor >
void
ODESolver< Method, Vector, SolverMonitor, false >::configSetup( Config::ConfigDescription& config, const String& prefix )
{
   ExplicitSolver< RealType, IndexType >::configSetup( config, prefix );
   config.addEntry< double >(
      prefix + "integrator-adaptivity",
      "Time step adaptivity controlling coefficient (the smaller the more precise the computation is, "
      "zero means no adaptivity).",
      1.0e-4 );
}

template< typename Method, typename Vector, typename SolverMonitor >
bool
ODESolver< Method, Vector, SolverMonitor, false >::setup( const Config::ParameterContainer& parameters, const String& prefix )
{
   ExplicitSolver< Vector, SolverMonitor >::setup( parameters, prefix );
   if( parameters.checkParameter( prefix + "integrator-adaptivity" ) )
      this->setAdaptivity( parameters.getParameter< double >( prefix + "integrator-adaptivity" ) );
   return true;
}

template< typename Method, typename Vector, typename SolverMonitor >
Method&
ODESolver< Method, Vector, SolverMonitor, false >::getMethod()
{
   return this->method;
}

template< typename Method, typename Vector, typename SolverMonitor >
const Method&
ODESolver< Method, Vector, SolverMonitor, false >::getMethod() const
{
   return this->method;
}

template< typename Method, typename Vector, typename SolverMonitor >
template< typename RHSFunction, typename... Params >
bool
ODESolver< Method, Vector, SolverMonitor, false >::solve( VectorType& u, RHSFunction&& rhsFunction, Params&&... params )
{
   this->init( u );

   // Set necessary parameters
   this->resetIterations();
   this->setResidue( this->getConvergenceResidue() + 1.0 );

   // Start the main loop
   while( this->checkNextIteration() ) {
      this->iterate( u, rhsFunction, params... );
   }

   return this->checkConvergence();
}

template< typename Method, typename Vector, typename SolverMonitor >
void
ODESolver< Method, Vector, SolverMonitor, false >::init( const VectorType& u )
{
   for( int i = 0; i < Stages; i++ ) {
      k_vectors[ i ].setLike( u );
      k_vectors[ i ] = 0;
   }
   kAux.setLike( u );
   kAux = 0;
}

template< typename Method, typename Vector, typename SolverMonitor >
template< typename RHSFunction, typename... Params >
void
ODESolver< Method, Vector, SolverMonitor, false >::iterate( VectorType& u, RHSFunction&& rhsFunction, Params&&... params )
{
   using ErrorCoefficients = detail::ErrorCoefficientsProxy< Method >;
   using UpdateCoefficients = detail::UpdateCoefficientsProxy< Method >;
   using Containers::linearCombination;

   if( this->getTau() <= 0 )
      throw std::logic_error( "The time step for the ODE solver must be positive." );

   // Set up the supporting vectors views which will be passed to rhsFunction
   using VectorView = typename Vector::ViewType;
   std::array< VectorView, Stages > k_views;
   for( int i = 0; i < Stages; i++ ) {
      k_views[ i ].bind( k_vectors[ i ] );
   }

   // Time step proposed for the next iteration, it is not shortened by stopTime
   RealType nextTau = min( this->getTau(), this->getMaxTau() );

   // Time step of the current iteration, shortened so that it does not overshoot stopTime
   RealType currentTau = nextTau;
   if( this->getTime() + currentTau > this->getStopTime() )
      currentTau = this->getStopTime() - this->getTime();
   if( currentTau <= 0 )
      return;

   RealType residue = this->getResidue();

   auto updateSolutionAndResidue = [ & ]()
   {
      residue = addAndReduceAbs( u, currentTau * linearCombination< UpdateCoefficients >( k_vectors ), TNL::Plus(), 0.0 )
              / ( currentTau * u.getSize() );

      // Go to the next time step with the step size used in the update
      this->setTau( currentTau );
      this->nextIteration();
   };

   // Adaptivity works by estimating the error of a single iteration using two
   // interweaved methods of order p and p-1, repeating the iteration with
   // smaller time step if the error is too large, and increasing the time step
   // if the error is small enough.
   while( true ) {
      detail::ODESolverEvaluator< Method >::computeKVectors(
         k_views, this->getTime(), currentTau, u.getView(), kAux.getView(), rhsFunction, params... );

      if constexpr( Method::isAdaptive() ) {
         if( this->adaptivity == 0 ) {
            // Update the solution vector and compute the residue
            updateSolutionAndResidue();
            break;
         }

         const RealType error = currentTau * max( abs( linearCombination< ErrorCoefficients >( k_vectors ) ) );

         // Compute the new time step from the error estimate (keep the current one if the error is zero)
         RealType newTau = nextTau;
         if( error > 0 )
            newTau = min( currentTau * 0.8 * TNL::pow( this->adaptivity / error, 0.2 ), this->getMaxTau() );

         if( error < this->adaptivity ) {
            // Accept the step and use the new time step in the next iteration
            updateSolutionAndResidue();
            nextTau = newTau;
            break;
         }

         // Reject the step and repeat it with a smaller time step
         // (error >= adaptivity > 0 implies newTau < currentTau, so it does not overshoot stopTime)
         nextTau = currentTau = newTau;
      }
      else {
         // Update the solution vector and compute the residue
         updateSolutionAndResidue();
         break;
      }
   }
   // Store the time step for the next iteration
   this->setTau( nextTau );

   // When time is close to stopTime the new residue may be inaccurate significantly.
   // In that case we do not update the residue and keep the old value.
   if( TNL::abs( this->getTime() - this->getStopTime() ) >= 1.0e-7 )
      this->setResidue( residue );
}

template< typename Method, typename Vector, typename SolverMonitor >
void
ODESolver< Method, Vector, SolverMonitor, false >::reset()
{
   for( int i = 0; i < Stages; i++ ) {
      k_vectors[ i ].reset();
   }
   kAux.reset();
}

}  // namespace TNL::Solvers::ODE
#endif  // DOXYGEN_ONLY
