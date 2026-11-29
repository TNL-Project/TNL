#include <TNL/Algorithms/Segments/CSR.h>
#include "SparseMatrixTest_types.h"

const char* saveAndLoadFileName = "test_SparseMatrixTest_CS_segments";

using MatrixTypes = MatrixTypesTemplate< TNL::Algorithms::Segments::CSR >;

#include "SparseMatrixTest.h"  // IWYU pragma: keep
#include "../main.h"
