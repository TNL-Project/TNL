#pragma once

#include <TNL/Solvers/ODE/ODESolver.h>
#include <TNL/Solvers/ODE/Methods/KuttaMerson.h>

template< typename DofVector >
using ODETestSolver = TNL::Solvers::ODE::ODESolver< TNL::Solvers::ODE::Methods::KuttaMerson<>, DofVector >;

#include "ODESolverTest.h"  // IWYU pragma: keep
