#pragma once

#include "utils/misc/Dyablo_assert.h"

#include <any>
#include <algorithm>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <span>
#include <utility>

#include <Kokkos_Core.hpp>

#ifdef DYABLO_USE_MPI
#include "mpi.h"
#endif

namespace dyablo
{

/// \brief Single-process stand-in for an MPI communicator (no MPI library needed).
class MpiComm_single
{
public:
  using MPI_Comm_t = int;
  using MPI_Request_t = int;

  enum MPI_Op_t
  {
    MIN,
    MAX,
    SUM,
    LOR,
    LAND,
    NUM_OPS
  };

  static constexpr bool is_gpu_aware()
  {
    return false;
  }

public:
  MpiComm_single(MPI_Comm_t id = 0)
  : mpi_comm_id(id)
  {
    int mpi_size = 1;
#ifdef DYABLO_USE_MPI
    ::MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif
    DYABLO_ASSERT_HOST_RELEASE(mpi_size == 1, "MpiComm_single doesn't support MPI with multiple ranks!")
  }

  ~MpiComm_single()
  {
    for( auto [tag, pending_messages] : this->pending_messages )
    {
      if( pending_messages.size() > 0 )
        std::cerr << "WARNING : Destructing MpiComm_single with pending messages on tag " << tag << std::endl;
    }
  }


  MPI_Comm_t getId() const { return mpi_comm_id; }

  int MPI_Comm_rank() const { return 0; }
  int MPI_Comm_size() const { return 1; }

  void MPI_Barrier() const {}

  template <typename T>
  void MPI_Allreduce(const T *sendbuf, T *recvbuf, int count, MPI_Op_t) const
  {
    copy(sendbuf, recvbuf, count);
  }

  template <typename T>
  void MPI_Scan(const T *sendbuf, T *recvbuf, int count, MPI_Op_t) const
  {
    copy(sendbuf, recvbuf, count);
  }

  template <typename T>
  void MPI_Allgather(const T *sendbuf, T *recvbuf, int count) const
  {
    copy(sendbuf, recvbuf, count);
  }

  template <typename T>
  void MPI_Allgatherv_inplace(T *, int) const {}

  template <typename T>
  void MPI_Bcast(T *, int, int) const {}

  template <typename T>
  void MPI_Alltoall(const T *sendbuf, int sendcount, T *recvbuf, int) const
  {
    copy(sendbuf, recvbuf, sendcount);
  }

  template <typename T>
  void MPI_Alltoallv(const T *sendbuf, const int *sendcounts, T *recvbuf, const int *) const
  {
    copy(sendbuf, recvbuf, sendcounts[0]);
  }

  template <typename T>
  void MPI_Send(const T *, int, int, int) const
  {
    DYABLO_ASSERT_HOST_RELEASE(false, "MPI_Send can't send to self without deadlock");
  }

  template <typename T>
  void MPI_Recv(T *, int, int, int) const
  {
    DYABLO_ASSERT_HOST_RELEASE(false, "MPI_Recv can't recieve from self without deadlock");
  }

private:
  struct PendingMessage
  {
    enum Side { SEND, RECV } side;
    std::any execution_space;
    std::function<void(void*,size_t)> on_match; // Called when a matching send/recv is posted
  };

  // Mutable to allow MPI_Isend/Irecv to still be const
  mutable std::map< int, std::list<PendingMessage> > pending_messages;

  // If the opposite operation was already posted : copy the buffer and remove it from the pending list.
  // Otherwise : enqueue this operation as pending
  template< typename View_t, typename ExecutionSpace >
  void match_pending_message( PendingMessage::Side side, std::list<PendingMessage>& pm, const View_t& view, const ExecutionSpace& exec ) const
  {
    using T = typename View_t::non_const_value_type;
    using MemorySpace = typename View_t::memory_space;

    static_assert( Kokkos::SpaceAccessibility<ExecutionSpace, MemorySpace>::accessible,
                 "ExecutionSpace must be able to access view" );

    // Find first posted matching send/recv
    auto it = std::find_if( pm.begin(), pm.end(), 
                  [&](const PendingMessage& m){
                    return m.side != side;
                  });
    if( it!=pm.end() )
    {
      PendingMessage& m = *it;
      // const_cast to allow views to const as send
      void* data = const_cast<void*>( static_cast<const void*>(view.data()) );

      // Check if current exec space is the same as the one used for deep copy in on_match()
      const ExecutionSpace* pending_exec = std::any_cast<ExecutionSpace>( &m.execution_space );
      bool same_exec_space = pending_exec && *pending_exec == exec;

      if(!same_exec_space)
        // Global fence : too restrictive, exec space should be the same for best perf anyway
        Kokkos::fence("Fence before deep_copy to different exec space");
      m.on_match( data, view.size()*sizeof(T) );
      if(!same_exec_space)
        Kokkos::fence("Fence after deep_copy to different exec space");
      pm.erase(it); // Also frees all captured views from on_match
    }
    else 
    {
      bool is_send = (side == PendingMessage::SEND);
      auto on_match = [is_send,view,exec]( void* data, size_t size_bytes )
      {
        size_t view_size_bytes = view.size()*sizeof(T);
        size_t send_size_bytes = is_send ? view_size_bytes : size_bytes; 
        size_t recv_size_bytes = is_send ? size_bytes : view_size_bytes; 
        DYABLO_ASSERT_HOST_RELEASE( send_size_bytes <= recv_size_bytes, "MPI overflow : send_size > recv_size")
        
        size_t sendrecv_count = send_size_bytes/sizeof(T);
        const T* send_data = is_send ? view.data() : (const T*)data;
        T* recv_data = is_send ? (T*)data : const_cast<T*>(view.data());
        Kokkos::View<const T*, MemorySpace> send_view( send_data, sendrecv_count );
        Kokkos::View<T*, MemorySpace> recv_view( recv_data, sendrecv_count );
        Kokkos::deep_copy( exec, recv_view, send_view );
      };
      PendingMessage m{ 
        .side=side, 
        .execution_space=exec,
        .on_match=on_match
      };
      pm.push_back(m);
    }    
  }

public:

  /// @copydoc MpiComm_MPI::MPI_Isend
  /// @note Can only send to self (dest == 0)
  template <typename Kokkos_View_t, typename ExecutionSpace = typename Kokkos_View_t::execution_space>
  MPI_Request_t MPI_Isend(const Kokkos_View_t& view, int dest, int tag, const ExecutionSpace& exec = ExecutionSpace()) const
  {
    DYABLO_ASSERT_HOST_RELEASE(dest == 0, "MpiComm_single can only send to rank 0");
    match_pending_message( PendingMessage::SEND, pending_messages[tag], view, exec );
    return 0;
  }

  /// @copydoc MpiComm_MPI::MPI_Irecv
  /// @note Can only receive from self (src == 0)
  template <typename Kokkos_View_t, typename ExecutionSpace = typename Kokkos_View_t::execution_space>
  MPI_Request_t MPI_Irecv(const Kokkos_View_t& view, int src, int tag, const ExecutionSpace& exec = ExecutionSpace()) const
  {
    DYABLO_ASSERT_HOST_RELEASE(src == 0, "MpiComm_single can only receive from rank 0");
    match_pending_message( PendingMessage::RECV, pending_messages[tag], view, exec );
    return 0;
  }

  /// @copydoc MpiComm_MPI::MPI_Ialltoallv
  /// @note With a single rank, this copies send_view into recv_view
  template <typename Send_View_t, typename Recv_View_t, typename ExecutionSpace = typename Send_View_t::execution_space>
  MPI_Request_t MPI_Ialltoallv( const Send_View_t& send_view, std::span<const int> send_counts,
                                const Recv_View_t& recv_view, std::span<const int> recv_counts,
                                const ExecutionSpace& exec = ExecutionSpace()) const
  {
    DYABLO_ASSERT_HOST_RELEASE( send_counts.size() == 1 && recv_counts.size() == 1, "MpiComm_single : counts must have one element (one rank)" );
    DYABLO_ASSERT_HOST_RELEASE( send_counts[0] == recv_counts[0], "MPI_Ialltoallv : send count (" << send_counts[0] << ") != recv count (" << recv_counts[0] << ")" );
    int count = send_counts[0];
    DYABLO_ASSERT_HOST_RELEASE( count == (int)send_view.size() && count == (int)recv_view.size(), "MPI_Ialltoallv : count does not match view" ); 
    if( count > 0 )
    {
       Kokkos::deep_copy( exec, recv_view, send_view );
    }
    return 0;
  }

  /// @copydoc MpiComm_MPI::MPI_Waitall
  void MPI_Waitall(int, MPI_Request_t *) const 
  {}

private:
  template <typename T>
  static void copy(const T *src, T *dst, int count)
  {
    if (src != dst)
      std::copy(src, src + count, dst);
  }

  MPI_Comm_t mpi_comm_id;
};

} // namespace dyablo
