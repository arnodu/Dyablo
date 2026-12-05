#pragma once

#include <mpi.h>

#include <array>
#include <cstdint>
#include <vector>

#include "utils/misc/Dyablo_assert.h"

namespace dyablo
{

/// \brief Object representation of an MPI communicator, backed by a real MPI library.
class MpiComm_MPI
{
public:
  using MPI_Comm_t = MPI_Comm;
  using MPI_Request_t = ::MPI_Request;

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
  static ::MPI_Op mpi_op(MPI_Op_t op)
  {
    static std::array<::MPI_Op, NUM_OPS> ops{MPI_MIN, MPI_MAX, MPI_SUM, MPI_LOR, MPI_LAND};
    return ops[op];
  }

  /// Construct MpiComm from MPI_COMM_WORLD
  MpiComm_MPI() : MpiComm_MPI(MPI_COMM_WORLD) {}

public:
  /// Construct a MpiComm for a given MPI communicator
  MpiComm_MPI(MPI_Comm_t mpi_comm_id)
      : mpi_comm_id(mpi_comm_id)
  {
    ::MPI_Comm_size(mpi_comm_id, &mpi_comm_size);
    ::MPI_Comm_rank(mpi_comm_id, &mpi_comm_rank);
  }

  /// Get an object representing MPI_COMM_WORLD
  static MpiComm_MPI &world()
  {
    static MpiComm_MPI res;
    return res;
  }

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

  template <typename T>
  void MPI_Allgatherv_inplace(T *sendrecvbuf, int count) const
  {
    std::vector<int> counts(mpi_comm_size);
    this->MPI_Allgather(&count, counts.data(), 1);
    std::vector<int> displs(mpi_comm_size, 0);
    for (int i = 1; i < mpi_comm_size; i++)
      displs[i] = displs[i - 1] + counts[i - 1];

    ::MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                     sendrecvbuf, counts.data(), displs.data(),
                     mpi_type<T>(), mpi_comm_id);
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


  template <typename Kokkos_View_t>
  MPI_Request_t MPI_Isend(const Kokkos_View_t &view, int dest, int tag) const
  {
    MPI_Request_t r = MPI_REQUEST_NULL;
    ::MPI_Isend(view.data(), view.size(), mpi_type<typename Kokkos_View_t::value_type>(),
                dest, tag, mpi_comm_id, &r);
    return r;
  }

  template <typename Kokkos_View_t>
  MPI_Request_t MPI_Irecv(const Kokkos_View_t &view, int source, int tag) const
  {
    MPI_Request_t r = MPI_REQUEST_NULL;
    ::MPI_Irecv(view.data(), view.size(), mpi_type<typename Kokkos_View_t::value_type>(),
                source, tag, mpi_comm_id, &r);
    return r;
  }

  void MPI_Waitall(int count, MPI_Request_t *requests) const
  {
    ::MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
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
