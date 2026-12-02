#pragma once

#include <cstdlib>

namespace TNL::UnitTests {

/**
 * \brief Returns true if the test runs in the CI environment.
 */
inline bool
isRunningInCi()
{
   return std::getenv( "GITLAB_CI" ) != nullptr;
}

}  // namespace TNL::UnitTests
