#pragma once

#include "utils/misc/Dyablo_assert.h"

#include <algorithm>
#include <cstring>
#include <list>
#include <map>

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

private:
  MpiComm_single() : MpiComm_single(0) {}

public:
  MpiComm_single(MPI_Comm_t mpi_comm_id) : mpi_comm_id(mpi_comm_id) {}

  static MpiComm_single &world()
  {
    int mpi_size = 1;
#ifdef DYABLO_USE_MPI
    ::MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif
    DYABLO_ASSERT_HOST_RELEASE(mpi_size == 1, "MpiComm_single doesn't support MPI with multiple ranks!")

    static MpiComm_single res;
    return res;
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
    void* data;
    size_t size_bytes;
  };

  // Mutable to allow MPI_Isend/Irecv to still be const
  mutable std::map< int, std::list<PendingMessage> > pending_messages;

  // If the opposite operation was already posted : copy the buffer and remove it from the pending list.
  // Otherwise : enqueue this operation as pending
  void match_pending_message( PendingMessage::Side side, std::list<PendingMessage>& pm, void* data, size_t size_bytes ) const
  {
    // Find first posted matching send/recv
    auto it = std::find_if( pm.begin(), pm.end(), 
                  [&](const PendingMessage& m){
                    return m.side != side;
                  });
    if( it!=pm.end() )
    {
      PendingMessage& m = *it;
      DYABLO_ASSERT_HOST_RELEASE(m.size_bytes == size_bytes, "Message size mismatch");
      void* src = (side == PendingMessage::SEND) ? data : m.data;
      void* dst = (side == PendingMessage::RECV) ? data : m.data;
      if( dst != src )
        std::memcpy( dst, src, size_bytes );

      pm.erase(it);
    }
    else 
    {
      PendingMessage m{ 
        .side=side, 
        .data=data, 
        .size_bytes=size_bytes
      };
      pm.push_back(m);
    }    
  }

public:

  template <typename Kokkos_View_t>
  MPI_Request_t MPI_Isend(const Kokkos_View_t& view, int dest, int tag) const
  {
    DYABLO_ASSERT_HOST_RELEASE(dest == 0, "MpiComm_single can only send to rank 0");
    
    using T = typename Kokkos_View_t::value_type;
    size_t size_bytes = view.size() * sizeof( T );
    // Support views containing const types for send
    void* data = const_cast<void*>( static_cast<const void*>( view.data() ) );
    match_pending_message( PendingMessage::SEND, pending_messages[tag], data, size_bytes );
    return 0;
  }

  template <typename Kokkos_View_t>
  MPI_Request_t MPI_Irecv(const Kokkos_View_t& view, int src, int tag) const
  {
    DYABLO_ASSERT_HOST_RELEASE(src == 0, "MpiComm_single can only receive from rank 0");
    
    using T = typename Kokkos_View_t::value_type;
    size_t size_bytes = view.size() * sizeof( T );
    match_pending_message( PendingMessage::RECV, pending_messages[tag], view.data(), size_bytes );
    return 0;
  }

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
