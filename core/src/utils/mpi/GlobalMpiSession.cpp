#include "GlobalMpiSession.h"

#ifdef DYABLO_USE_MPI
#include <mpi.h>
#endif

namespace dyablo {

GlobalMpiSession::GlobalMpiSession( int* argc, char*** argv )
{
  #ifdef DYABLO_USE_MPI
  MPI_Init(argc, argv);
  #endif
  this->comm_world = std::make_unique<MpiComm>();
}
  
GlobalMpiSession::~GlobalMpiSession()
{
  this->comm_world = nullptr;
  #ifdef DYABLO_USE_MPI
  MPI_Finalize();
  #endif
}

std::unique_ptr<MpiComm> GlobalMpiSession::comm_world;

MpiComm& GlobalMpiSession::get_comm_world()
{
  DYABLO_ASSERT_HOST_RELEASE(comm_world, "No MPI Session running");
  return *GlobalMpiSession::comm_world;
}

} // namespace dyablo
