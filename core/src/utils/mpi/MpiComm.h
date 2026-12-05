#pragma once

#include "MpiComm_single.h"

#ifdef DYABLO_USE_MPI
#include "MpiComm_MPI.h"
#endif

namespace dyablo
{

/// MpiComm is the MPI-backed communicator when built with MPI, a single-process stand-in otherwise
#ifdef DYABLO_USE_MPI
using MpiComm = MpiComm_MPI;
#else
using MpiComm = MpiComm_single;
#endif

} // namespace dyablo
