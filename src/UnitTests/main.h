#pragma once

// The header defines the main function of the unit tests, so the files including it do not use any of its symbols.
// IWYU pragma: always_keep

#include <gtest/gtest.h>
#include "GtestPrintToOverrides.h"  // IWYU pragma: keep

int
main( int argc, char* argv[] )
{
   ::testing::InitGoogleTest( &argc, argv );
   return RUN_ALL_TESTS();
}
