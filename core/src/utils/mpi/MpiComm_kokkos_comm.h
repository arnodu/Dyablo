#pragma once

#include "utils/mpi/MpiComm_MPI.h"

#include <KokkosComm/KokkosComm.hpp>

namespace dyablo {

template< typename KokkosComm_Space_t >
class MpiComm_kokkos_comm
: public MpiComm_MPI<true>
{
private:
  using MpiComm_base = MpiComm_MPI<true>;

#ifdef KOKKOSCOMM_ENABLE_NCCL
  mutable std::shared_ptr<ncclComm_t> ncclComm_ptr;

  void init_nccl() const
  {
    if( ncclComm_ptr )
      return;

    ncclUniqueId id;
    if (rank == 0) ncclGetUniqueId(&id);
    this->MPI_Bcast(&id, 1, 0);

    int rank = this->Mpi_Comm_rank();
    int size = this->Mpi_Comm_size();

    
    ncclComm_t ncclComm;
    ncclResult_t res = ncclCommInitRank(ncclComm, size, id, rank);
    DYABLO_ASSERT_HOST_RELEASE(res == ncclSuccess, "Error while initializing nccl : " << ncclGetErrorString(res));
  
    this->ncclComm_ptr = std::make_unique<ncclComm_t>(
                            std::move(ncclComm), 
                            [](ncclComm_t* comm){
                              ncclCommDestroy(comm);
                              delete comm;
                            })
  }
#else
  void init_nccl()const{}
#endif

  
  /// KokkosComm::Communicator is not copyable but MpiComm is :
  /// build a non-owning one for each call, bound to the caller's execution space
  template <typename ExecutionSpace>
  auto kokkos_comm(const ExecutionSpace& exec) const
  {
    init_nccl();

    if constexpr( std::is_same_v<KokkosComm_Space_t, KokkosComm::MpiSpace> )
    {
      return KokkosComm::Communicator<KokkosComm_Space_t, ExecutionSpace>::from_raw( MpiComm_base::getId(), exec );
    }
#ifdef KOKKOSCOMM_ENABLE_NCCL
    else if constexpr( std::is_same_v<KokkosComm_Space_t, KokkosComm::Experimental::NcclSpace> )
    {
      return KokkosComm::Communicator<KokkosComm_Space_t, ExecutionSpace>::from_raw( ncclComm_raw, exec );
    }
#endif
    else 
    {
      static_assert( false, "unknown MpiComm backend" );
    }
  }

public:
  /// Construct a MpiComm for a given MPI communicator
  MpiComm_kokkos_comm(MPI_Comm_t mpi_comm_id)
  : MpiComm_base(mpi_comm_id)
  {}

  /// Construct MpiComm from MPI_COMM_WORLD
  MpiComm_kokkos_comm() 
  : MpiComm_kokkos_comm(MPI_COMM_WORLD) 
  {}

  using MPI_Request_t = KokkosComm::Request<KokkosComm_Space_t>;

  /// @copydoc MpiComm_MPI::MPI_Isend
  template <typename Kokkos_View_t, typename ExecutionSpace = typename Kokkos_View_t::execution_space>
  MPI_Request_t MPI_Isend(const Kokkos_View_t& view, int dest, int tag, const ExecutionSpace& exec = ExecutionSpace()) const
  {
    auto comm = kokkos_comm(exec);
    return KokkosComm::send(comm, view, dest);
  }

  /// @copydoc MpiComm_MPI::MPI_Irecv
  template <typename Kokkos_View_t, typename ExecutionSpace = typename Kokkos_View_t::execution_space>
  MPI_Request_t MPI_Irecv(const Kokkos_View_t& view, int source, int tag, const ExecutionSpace& exec = ExecutionSpace()) const
  {
    auto comm = kokkos_comm(exec);
    return KokkosComm::recv(comm, view, source);
  }

  /// @copydoc MpiComm_MPI::MPI_Waitall
  void MPI_Waitall(int count, MPI_Request_t* requests) const
  {
    KokkosComm::wait_all(std::span(requests, count));
  }
};

} // namespace dyablo
