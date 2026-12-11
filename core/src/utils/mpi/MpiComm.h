#pragma once

#include "MpiComm_single.h"

#ifdef DYABLO_USE_MPI
#include "MpiComm_MPI.h"
#ifdef DYABLO_USE_KOKKOS_COMM
#include "MpiComm_kokkos_comm.h"
#endif
#endif

namespace dyablo
{

/// MpiComm is the MPI-backed communicator when built with MPI, a single-process stand-in otherwise
#ifdef DYABLO_USE_MPI
  #ifdef MPI_IS_CUDA_AWARE
    #ifdef DYABLO_USE_KOKKOS_COMM
      using MpiComm = MpiComm_kokkos_comm<>;
    #else
      using MpiComm = MpiComm_MPI<true>;
    #endif
  #else
    using MpiComm = MpiComm_MPI<false>;
  #endif
#else
  using MpiComm = MpiComm_single;
#endif

} // namespace dyablo
