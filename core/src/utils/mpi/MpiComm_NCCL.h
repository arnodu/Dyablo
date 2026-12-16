#pragma once

#include "utils/mpi/MpiComm_MPI.h"
#include <nccl.h>

namespace dyablo {

class MpiComm_NCCL
: public MpiComm_MPI<true>
{
private:
  using MpiComm_base = MpiComm_MPI<true>;

  struct NcclState
  {
    bool initialized = false;
    ncclComm_t ncclComm;
  };
  mutable std::shared_ptr<NcclState> ncclState;

  static void check_nccl( const ncclResult_t& res )
  {
    DYABLO_ASSERT_HOST_RELEASE(res == ncclSuccess, "Error in MpiComm_NCCL : " << ncclGetErrorString(res));
  }

  // Lazy initialization of NCCL because MPI/Kokkos init order is
  // undefined and we need both MPI initialized and Cuda device bound
  void init_nccl() const
  {
    if( ncclState->initialized )
      return;

    int rank = this->MPI_Comm_rank();
    int size = this->MPI_Comm_size();

    ncclUniqueId id;
    if (rank == 0) 
      check_nccl( ncclGetUniqueId(&id) );
    // ncclUniqueId has no MPI datatype : broadcast its bytes
    ::MPI_Bcast(&id, static_cast<int>(sizeof(id)), MPI_BYTE, 0, MpiComm_base::getId());

    ncclComm_t ncclComm;
    check_nccl( ncclCommInitRank(&ncclComm, size, id, rank) );

    ncclState->ncclComm = ncclComm;
    ncclState->initialized = true;
  }

public:
  /// Construct a MpiComm for a given MPI communicator
  MpiComm_NCCL(MPI_Comm_t mpi_comm_id)
  : MpiComm_base(mpi_comm_id),
    ncclState(new NcclState{},
              [](NcclState* s){
                if(s->initialized)
                  ncclCommDestroy(s->ncclComm);
                delete s;
              })
  {}

  /// Construct MpiComm from MPI_COMM_WORLD
  MpiComm_NCCL()
  : MpiComm_NCCL(MPI_COMM_WORLD)
  {}

  struct MPI_Request_t
  {
    std::shared_ptr<MpiComm_base::MPI_Request_t> mpi_request;
  };

  /// @copydoc MpiComm_MPI::MPI_Isend
  /// @note does not use nccl
  template <typename Kokkos_View_t, typename ExecutionSpace = typename Kokkos_View_t::execution_space>
  MPI_Request_t MPI_Isend(const Kokkos_View_t& view, int dest, int tag, const ExecutionSpace& exec = ExecutionSpace()) const
  {
    MpiComm_base::MPI_Request_t r =  MpiComm_base::MPI_Isend(view, dest, tag, exec);

    return MPI_Request_t{
      .mpi_request = std::make_shared<MpiComm_base::MPI_Request_t>(std::move(r))
    };
  }

  /// @copydoc MpiComm_MPI::MPI_Irecv
  /// @note does not use nccl
  template <typename Kokkos_View_t, typename ExecutionSpace = typename Kokkos_View_t::execution_space>
  MPI_Request_t MPI_Irecv(const Kokkos_View_t& view, int source, int tag, const ExecutionSpace& exec = ExecutionSpace()) const
  {
    MpiComm_base::MPI_Request_t r =  MpiComm_base::MPI_Irecv(view, source, tag, exec);

    return MPI_Request_t{
      .mpi_request = std::make_shared<MpiComm_base::MPI_Request_t>(std::move(r))
    };
  }

  /// @copydoc MpiComm_MPI::MPI_Ialltoallv
  template <typename Kokkos_View_t, typename ExecutionSpace = typename Kokkos_View_t::execution_space >
  MPI_Request_t MPI_Ialltoallv( const Kokkos_View_t &send_view, std::span<const int> send_counts,
                                const Kokkos_View_t &recv_view, std::span<const int> recv_counts,
                                const ExecutionSpace& exec = ExecutionSpace()) const
  {
    if constexpr ( std::is_same_v<ExecutionSpace, Kokkos::Cuda> )
    {
      ialltoallv_nccl( send_view, send_counts, recv_view, recv_counts, exec.cuda_stream() );
      return MPI_Request_t{};
    }
    else
    {
      MpiComm_base::MPI_Request_t r =  MpiComm_base::MPI_Ialltoallv(send_view, send_counts, recv_view, recv_counts, exec);

      return MPI_Request_t{
        .mpi_request = std::make_unique<MpiComm_base::MPI_Request_t>(std::move(r))
      };   
    }
  }

  /// @copydoc MpiComm_MPI::MPI_Recv_init
  /// @note does not use nccl
  template<typename Kokkos_View_t>
  MPI_Request_t MPI_Recv_init(const Kokkos_View_t& view, int src, int tag) const
  {
    MpiComm_base::MPI_Request_t r =  MpiComm_base::MPI_Recv_init(view, src, tag);

    return MPI_Request_t{
      .mpi_request = std::make_shared<MpiComm_base::MPI_Request_t>(std::move(r))
    };
  }

  /// @copydoc MpiComm_MPI::MPI_Send_init
  /// @note does not use nccl
  template<typename Kokkos_View_t>
  MPI_Request_t MPI_Send_init(const Kokkos_View_t& view, int dest, int tag) const
  {
    MpiComm_base::MPI_Request_t r =  MpiComm_base::MPI_Send_init(view, dest, tag);

    return MPI_Request_t{
      .mpi_request = std::make_shared<MpiComm_base::MPI_Request_t>(std::move(r))
    };
  }

  /// @copydoc MpiComm_MPI::MPI_Startall
  void MPI_Startall(int count, MPI_Request_t* requests) const
  {
    for( int i=0; i<count; i++ )
    {
      if( requests[i].mpi_request )
        MpiComm_base::MPI_Startall( 1, requests[i].mpi_request.get() );
    }
  }

  /// @copydoc MpiComm_MPI::MPI_Waitall
  void MPI_Waitall(int count, MPI_Request_t* requests) const
  {
    std::vector<MpiComm_base::MPI_Request_t> mpi_requests; 
    for( int i=0; i<count; i++ )
    {
      if( requests[i].mpi_request )
        mpi_requests.emplace_back( std::move(*requests[i].mpi_request) );
    }

    if( mpi_requests.size() > 0 )
      MpiComm_base::MPI_Waitall(mpi_requests.size(), mpi_requests.data());

    // Put the requests back : persistent requests can be started again
    size_t i_mpi = 0;
    for( int i=0; i<count; i++ )
    {
      if( requests[i].mpi_request )
        *requests[i].mpi_request = std::move( mpi_requests[i_mpi++] );
    }
  }

private:
  /// NCCL operations inside a group are only enqueued by ncclGroupEnd() : KokkosComm::send/recv
  /// would record their completion event before that. Call NCCL directly and record a single event after the group.
  template <typename Flat_View_t>
  void ialltoallv_nccl( const Flat_View_t &send_flat, std::span<const int> send_counts,
                                const Flat_View_t &recv_flat, std::span<const int> recv_counts,
                                const cudaStream_t& stream ) const
  {
    init_nccl();
    ncclComm_t comm = this->ncclState->ncclComm;
    constexpr size_t elt_size = sizeof(typename Flat_View_t::value_type);
    int mpi_size = this->MPI_Comm_size();

    auto check = [](ncclResult_t res){
      DYABLO_ASSERT_HOST_RELEASE(res == ncclSuccess, "NCCL error in MPI_Ialltoallv : " << ncclGetErrorString(res));
    };

    check( ncclGroupStart() );
    size_t recv_displ = 0;
    for( int r=0; r<mpi_size; r++ )
    {
      if( recv_counts[r] > 0 )
        check( ncclRecv( recv_flat.data()+recv_displ, recv_counts[r]*elt_size, ncclChar, r, comm, stream ) );
      recv_displ += recv_counts[r];
    }
    size_t send_displ = 0;
    for( int r=0; r<mpi_size; r++ )
    {
      if( send_counts[r] > 0 )
        check( ncclSend( send_flat.data()+send_displ, send_counts[r]*elt_size, ncclChar, r, comm, stream ) );
      send_displ += send_counts[r];
    }
    check( ncclGroupEnd() );
  }
};

} // namespace dyablo
