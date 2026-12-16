#pragma once

#include <mpi.h>

#include <array>
#include <span>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
#include <type_traits>

#include <Kokkos_Core.hpp>
#include "utils/misc/Dyablo_assert.h"

namespace dyablo
{

/// \brief Object representation of an MPI communicator, backed by a real MPI library.
template< bool _is_cuda_aware >
class MpiComm_MPI
{
public:
  using MPI_Comm_t = MPI_Comm;

  /// Request returned by MPI_Isend()/MPI_Irecv() or MPI_Send_init()/MPI_Recv_init(), to complete with MPI_Waitall()
  struct MPI_Request_t
  {
    ::MPI_Request req = MPI_REQUEST_NULL;
    std::function<void()> on_complete; // Called by MPI_Waitall() when communication is finished
    std::function<MPI_Request_t()> on_startall; // Persistent requests only : called by each MPI_Startall()
  };

  enum MPI_Op_t
  {
    MIN,
    MAX,
    SUM,
    LOR,
    LAND,
    NUM_OPS
  };

  /**
   * @brief Tell if MpiComm can accept raw MPI pointers
   *  - GPU pointers are allowed in methods that take raw pointers only if is_gpu_aware() == true
   *  - With raw pointers you need to make your CPU <-> GPU transfers YOURSELF 
   *                (there is no way to know if a raw pointer is CPU or GPU)
   *  - Methods that take a Kokkos::View will take care of the deep_copy if is_gpu_aware() == false
   **/
  static constexpr bool is_gpu_aware()
  {
    return _is_cuda_aware;
  }

private:
  // View is in GPU memory and cannot be given directly to MPI : a copy in host memory is needed
  template <typename Kokkos_View_t>
  static constexpr bool needs_host_copy()
  {
    return !is_gpu_aware() && !Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename Kokkos_View_t::memory_space>::accessible;
  }

  static ::MPI_Op mpi_op(MPI_Op_t op)
  {
    static std::array<::MPI_Op, NUM_OPS> ops{MPI_MIN, MPI_MAX, MPI_SUM, MPI_LOR, MPI_LAND};
    return ops[op];
  }

  

public:
  /// Construct a MpiComm for a given MPI communicator
  MpiComm_MPI(MPI_Comm_t mpi_comm_id)
      : mpi_comm_id(mpi_comm_id)
  {
    ::MPI_Comm_size(mpi_comm_id, &mpi_comm_size);
    ::MPI_Comm_rank(mpi_comm_id, &mpi_comm_rank);
  }

  /// Construct MpiComm from MPI_COMM_WORLD
  MpiComm_MPI() 
  : MpiComm_MPI(MPI_COMM_WORLD) 
  {}

  MPI_Comm_t getId() const { return mpi_comm_id; }

  int MPI_Comm_rank() const { return mpi_comm_rank; }
  int MPI_Comm_size() const { return mpi_comm_size; }

  void MPI_Barrier() const { ::MPI_Barrier(mpi_comm_id); }

  template <typename T>
  void MPI_Allreduce(const T *sendbuf, T *recvbuf, int count, MPI_Op_t op) const
  {
    const void *sendbuf_fixed = (sendbuf == recvbuf) ? MPI_IN_PLACE : sendbuf;
    ::MPI_Allreduce(sendbuf_fixed, recvbuf, count, mpi_type<T>(), mpi_op(op), mpi_comm_id);
  }

  template <typename T>
  void MPI_Scan(const T *sendbuf, T *recvbuf, int count, MPI_Op_t op) const
  {
    const void *sendbuf_fixed = (sendbuf == recvbuf) ? MPI_IN_PLACE : sendbuf;
    ::MPI_Scan(sendbuf_fixed, recvbuf, count, mpi_type<T>(), mpi_op(op), mpi_comm_id);
  }

  template <typename T>
  void MPI_Allgather(const T *sendbuf, T *recvbuf, int count) const
  {
    ::MPI_Allgather(sendbuf, count, mpi_type<T>(),
                    recvbuf, count, mpi_type<T>(), mpi_comm_id);
  }

  template<typename T>
  void MPI_Allgatherv_inplace( T* sendrecvbuf, const int counts[] ) const
  {
    std::vector<int> displs(mpi_comm_size, 0);
    for (int i = 1; i < mpi_comm_size; i++)
      displs[i] = displs[i - 1] + counts[i - 1];

    ::MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                     sendrecvbuf, counts, displs.data(),
                     mpi_type<T>(), mpi_comm_id);
  }

  template <typename T>
  void MPI_Allgatherv_inplace(T *sendrecvbuf, int count) const
  {
    std::vector<int> counts(mpi_comm_size);
    this->MPI_Allgather(&count, counts.data(), 1);
    this->MPI_Allgatherv_inplace( sendrecvbuf, counts.data() );
  }  

  template <typename T>
  void MPI_Bcast(T *buffer, int count, int root) const
  {
    ::MPI_Bcast(buffer, count, mpi_type<T>(), root, mpi_comm_id);
  }

  template <typename T>
  void MPI_Alltoall(const T *sendbuf, int sendcount, T *recvbuf, int recvcount) const
  {
    ::MPI_Alltoall(sendbuf, sendcount, mpi_type<T>(),
                   recvbuf, recvcount, mpi_type<T>(), mpi_comm_id);
  }

  template <typename T>
  void MPI_Alltoallv(const T *sendbuf, const int *sendcounts, T *recvbuf, const int *recvcounts) const
  {
    std::vector<int> senddispls(mpi_comm_size);
    std::vector<int> recvdispls(mpi_comm_size);
    int ssum = 0, rsum = 0;
    for (int i = 0; i < mpi_comm_size; i++)
    {
      senddispls[i] = ssum;
      recvdispls[i] = rsum;
      ssum += sendcounts[i];
      rsum += recvcounts[i];
    }
    ::MPI_Alltoallv(sendbuf, sendcounts, senddispls.data(), mpi_type<T>(),
                    recvbuf, recvcounts, recvdispls.data(), mpi_type<T>(),
                    mpi_comm_id);
  }

  template <typename T>
  void MPI_Send(const T *buffer, int count, int dest, int tag) const
  {
    ::MPI_Send(buffer, count, mpi_type<T>(), dest, tag, mpi_comm_id);
  }

  template <typename T>
  void MPI_Recv(T *buffer, int count, int source, int tag) const
  {
    ::MPI_Recv(buffer, count, mpi_type<T>(), source, tag, mpi_comm_id, MPI_STATUS_IGNORE);
  }


  /**
   * @brief Start sending a contiguous view to rank `dest`
   *  - No need to fence before : waits for already launched kernels that write to `view`
   *  - `view` can be in GPU memory, even if is_gpu_aware() == false
   *  - `view` must not be modified until MPI_Waitall() returns
   *  - unlike MPI, `view` can be deleted : data is kept until the message is sent
   *  - send and recv views must have matching value_type and memory_space
   * @return request to complete with MPI_Waitall()
   **/
  template <typename Kokkos_View_t, typename ExecutionSpace = typename Kokkos_View_t::execution_space >
  MPI_Request_t MPI_Isend(const Kokkos_View_t &view, int dest, int tag, const ExecutionSpace& exec = ExecutionSpace()) const
  {
    if constexpr( needs_host_copy<Kokkos_View_t>() )
    {
      // deep_copy waits for kernels writing to view
      auto view_host = Kokkos::create_mirror_view(Kokkos::view_alloc(Kokkos::HostSpace(), Kokkos::WithoutInitializing),view);
      Kokkos::deep_copy(exec, view_host, view);
      exec.fence("Device2Host -> MPI_Isend");
      MPI_Request_t r = this->MPI_Isend(view_host, dest, tag);
      r.on_complete = [view_host](){}; // Keep view_host allocated until MPI_Waitall
      return r;
    }
    else
    {
      exec.fence("Fence before Isend");
      MPI_Request_t r;
      ::MPI_Isend(view.data(), view.size(), mpi_type<typename Kokkos_View_t::non_const_value_type>(),
                  dest, tag, mpi_comm_id, &r.req);
      r.on_complete = [view](){}; // Keep view allocated until MPI_Waitall
      return r;
    }
  }

  /**
   * @brief Start receiving a message from rank `source` in a contiguous view
   *  - No need to fence before : waits for already launched kernels that use `view`
   *  - `view` can be in GPU memory, even if is_gpu_aware() == false
   *  - `view` must not be accessed until MPI_Waitall() returns
   *  - send and recv views must have matching value_type and memory_space
   * @return request to complete with MPI_Waitall()
   **/
  template <typename Kokkos_View_t, typename ExecutionSpace = typename Kokkos_View_t::execution_space >
  MPI_Request_t MPI_Irecv(const Kokkos_View_t &view, int source, int tag, const ExecutionSpace& exec = ExecutionSpace()) const
  {
    if constexpr( needs_host_copy<Kokkos_View_t>() )
    {
      auto view_host = Kokkos::create_mirror_view(Kokkos::view_alloc(Kokkos::HostSpace(), Kokkos::WithoutInitializing), view);
      MPI_Request_t r = this->MPI_Irecv(view_host, source, tag);
      r.on_complete = [view, view_host, exec](){ 
        Kokkos::deep_copy(exec, view, view_host); 
        exec.fence("Fence After Irecv"); // view_host would be freed before copy ends otherwise
      };
      return r;
    }
    else
    {
      exec.fence("Fence before Irecv");
      MPI_Request_t r;
      ::MPI_Irecv(view.data(), view.size(), mpi_type<typename Kokkos_View_t::value_type>(),
                  source, tag, mpi_comm_id, &r.req);
      r.on_complete = [view](){}; // Keep view allocated until MPI_Waitall
      return r;
    }
  }

  /**
  * @brief Start a non-blocking MPI_Alltoallv on contiguous views
  *  - No need to fence before : waits for already launched kernels that use the views
  *  - views must not be modified/accessed until MPI_Waitall() returns
  * @return request to complete with MPI_Waitall()
  **/
  template <typename Kokkos_View_t, typename ExecutionSpace = typename Kokkos_View_t::execution_space >
  MPI_Request_t MPI_Ialltoallv( const Kokkos_View_t &send_view, std::span<const int> send_counts,
                                const Kokkos_View_t &recv_view, std::span<const int> recv_counts,
                                const ExecutionSpace& exec = ExecutionSpace()) const
  {
    DYABLO_ASSERT_HOST_RELEASE( (int)send_counts.size() == mpi_comm_size && (int)recv_counts.size() == mpi_comm_size,
                                "MPI_Ialltoallv : counts must have one element per rank" );

    // MPI needs counts and displacements until completion : copy them and keep them alive in on_complete
    struct Counts
    {
      std::vector<int> send_counts, send_displs, recv_counts, recv_displs;
    };
    auto counts = std::make_shared<Counts>( Counts{
      .send_counts = std::vector<int>( send_counts.begin(), send_counts.end() ),
      .send_displs = std::vector<int>( mpi_comm_size ),
      .recv_counts = std::vector<int>( recv_counts.begin(), recv_counts.end() ),
      .recv_displs = std::vector<int>( mpi_comm_size )
    });
    int ssum = 0, rsum = 0;
    for (int i = 0; i < mpi_comm_size; i++)
    {
      counts->send_displs[i] = ssum;
      counts->recv_displs[i] = rsum;
      ssum += send_counts[i];
      rsum += recv_counts[i];
    }

    auto mpitype = mpi_type<typename Kokkos_View_t::value_type>();
    MPI_Request_t r;

    if constexpr( needs_host_copy<Kokkos_View_t>() )
    {
      auto send_view_host = Kokkos::create_mirror_view( send_view );
      Kokkos::deep_copy( exec, send_view_host, send_view);
      exec.fence("Fence before Ialltoallv");

      auto recv_view_host = Kokkos::create_mirror_view( recv_view );
      
      ::MPI_Ialltoallv( send_view_host.data(), counts->send_counts.data(), counts->send_displs.data(), mpitype,
                        recv_view_host.data(), counts->recv_counts.data(), counts->recv_displs.data(), mpitype,
                        mpi_comm_id, &r.req);
      r.on_complete = [ counts, send_view_host, recv_view_host, recv_view, exec](){ 
        Kokkos::deep_copy(exec, recv_view, recv_view_host); 
        exec.fence("Fence After Ialltoallv"); // send_view_host, recv_view_host, ... would be freed before copy ends otherwise
      };
    }
    else 
    {
      exec.fence( "Fence before Ialltoallv" );
      ::MPI_Ialltoallv( send_view.data(), counts->send_counts.data(), counts->send_displs.data(), mpitype,
                        recv_view.data(), counts->recv_counts.data(), counts->recv_displs.data(), mpitype,
                        mpi_comm_id, &r.req);
      // Keep counts and views allocated until MPI_Waitall
      r.on_complete = [counts, send_view, recv_view](){};
    } 
    return r;   
  }

  /**
   * @brief Create a persistent request to send a contiguous view to rank `dest`
   *  - Nothing is sent until MPI_Startall(), then same rules as MPI_Isend() until MPI_Waitall()
   *  - The request can be started again after MPI_Waitall()
   *  - `view` is kept allocated as long as the request exists
   **/
  template<typename Kokkos_View_t>
  MPI_Request_t MPI_Send_init(const Kokkos_View_t& view, int dest, int tag) const
  {
    const MpiComm_MPI& mpi_comm = *this;
    auto on_startall = [=]()
    {
      return mpi_comm.MPI_Isend(view, dest, tag);
    };

    return {
      .on_startall=on_startall
    };
  }

  /// Same as MPI_Send_init() to receive from rank `src` : see MPI_Irecv()
  template<typename Kokkos_View_t>
  MPI_Request_t MPI_Recv_init(const Kokkos_View_t& view, int src, int tag) const
  {
    const MpiComm_MPI& mpi_comm = *this;
    auto on_startall = [=]()
    {
      return mpi_comm.MPI_Irecv(view, src, tag);
    };

    return {
      .on_startall=on_startall
    };
  }
  
  /// Start persistent requests created by MPI_Send_init() and MPI_Recv_init(), to complete with MPI_Waitall()
  void MPI_Startall( int count, MPI_Request_t* requests ) const
  {
    for( int i=0; i<count; i++ )
    {
      if( requests[i].on_startall )
      {
        MPI_Request_t started = requests[i].on_startall();
        // Keep on_startall to be able to start the request again
        requests[i].req = started.req;
        requests[i].on_complete = std::move(started.on_complete);
      }
    }
  }

  /**
   * @brief Wait for requests returned by MPI_Isend(), MPI_Irecv() and MPI_Ialltoallv()
   * When it returns, received data is available in the executionspace given for receive
   * and the buffers can be reused in that executionspace
   * This may not fence the executionspace
   * Persistent requests can be started again with MPI_Startall(), they are ignored if they were not started
   **/
  void MPI_Waitall(int count, MPI_Request_t *requests) const
  {
    std::vector<::MPI_Request> mpi_requests(count);
    for (int i = 0; i < count; i++)
      mpi_requests[i] = requests[i].req;

    ::MPI_Waitall(count, mpi_requests.data(), MPI_STATUSES_IGNORE);

    for (int i = 0; i < count; i++)
    {
      if( requests[i].on_complete )
        requests[i].on_complete();
      // Keep on_startall : persistent requests can be started again
      requests[i].req = MPI_REQUEST_NULL;
      requests[i].on_complete = nullptr;
    }
  }
  
private:
  template <typename T>
  static MPI_Datatype mpi_type()
  {
    if constexpr (std::is_same_v<T, double>) return MPI_DOUBLE;
    else if constexpr (std::is_same_v<T, float>) return MPI_FLOAT;
    else if constexpr (std::is_same_v<T, uint64_t>) return MPI_UINT64_T;
    else if constexpr (std::is_same_v<T, uint32_t>) return MPI_UINT32_T;
    else if constexpr (std::is_same_v<T, uint16_t>) return MPI_UINT16_T;
    else if constexpr (std::is_same_v<T, uint8_t>) return MPI_UINT8_T;
    else if constexpr (std::is_same_v<T, int64_t>) return MPI_INT64_T;
    else if constexpr (std::is_same_v<T, int32_t>) return MPI_INT32_T;
    else if constexpr (std::is_same_v<T, int16_t>) return MPI_INT16_T;
    else if constexpr (std::is_same_v<T, int8_t>) return MPI_INT8_T;
    else if constexpr (std::is_same_v<T, char>) return MPI_CHAR;
    else if constexpr (std::is_same_v<T, bool>) return MPI_CXX_BOOL;
    else static_assert(!std::is_same_v<T, T>, "Unknown MPI type");
  }

  MPI_Comm_t mpi_comm_id;
  int mpi_comm_size, mpi_comm_rank;
};

} // namespace dyablo
