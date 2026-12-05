#include "gtest/gtest.h"

#include "utils/mpi/GlobalMpiSession.h"

#include <type_traits>
#include <vector>
#include <Kokkos_Core.hpp>

using namespace dyablo;

// Fixture to test all available communicators
template <typename Comm>
class Test_MpiComm : public ::testing::Test
{
protected:
  void SetUp() override
  {
    // Skip test with multiple ranks with MpiComm_single because its not compatible
    if constexpr (std::is_same_v<Comm, MpiComm_single>)
    {
      int world_size = 1;
#ifdef DYABLO_USE_MPI
      ::MPI_Comm_size(MPI_COMM_WORLD, &world_size);
#endif
      if (world_size > 1)
        GTEST_SKIP() << "MpiComm_single only supports 1 rank";
    }
    comm = &Comm::world();
  }

  const Comm *comm = nullptr;
};

// Test all available implementations of MpiComm
#ifdef DYABLO_USE_MPI
using Implementations = ::testing::Types<MpiComm_single, MpiComm_MPI>;
#else
using Implementations = ::testing::Types<MpiComm_single>;
#endif
TYPED_TEST_SUITE(Test_MpiComm, Implementations);

TYPED_TEST(Test_MpiComm, Collectives)
{
  using Op = typename TypeParam::MPI_Op_t;
  const auto &comm = *this->comm;
  const int rank = comm.MPI_Comm_rank();
  const int nproc = comm.MPI_Comm_size();

  ASSERT_GE(rank, 0);
  ASSERT_LT(rank, nproc);

  comm.MPI_Barrier();

  // Bcast
  {
    double v[2] = {0., 0.};
    if (rank == 0)
      v[0] = 3., v[1] = 4.;
    comm.MPI_Bcast(v, 2, 0);
    EXPECT_EQ(3., v[0]);
    EXPECT_EQ(4., v[1]);
  }

  // Allreduce
  {
    double r = rank + 1;
    double sum, min, max;
    comm.MPI_Allreduce(&r, &sum, 1, Op::SUM);
    comm.MPI_Allreduce(&r, &min, 1, Op::MIN);
    comm.MPI_Allreduce(&r, &max, 1, Op::MAX);
    EXPECT_EQ(nproc * (nproc + 1) / 2, sum);
    EXPECT_EQ(1., min);
    EXPECT_EQ(nproc, max);

    // In place
    comm.MPI_Allreduce(&r, &r, 1, Op::SUM);
    EXPECT_EQ(nproc * (nproc + 1) / 2, r);
  }

  // Scan (inclusive prefix sum)
  {
    double r = rank + 1;
    double scan;
    comm.MPI_Scan(&r, &scan, 1, Op::SUM);
    EXPECT_EQ((rank + 1) * (rank + 2) / 2, scan);
  }

  // Allgather
  {
    const int n = 3;
    std::vector<double> send(n), recv(n * nproc);
    for (int i = 0; i < n; i++)
      send[i] = rank * n + i;
    comm.MPI_Allgather(send.data(), recv.data(), n);
    for (int i = 0; i < n * nproc; i++)
      EXPECT_EQ(i, recv[i]);
  }

  // Allgatherv_inplace : rank r contributes r+1 values
  {
    int begin = 0, total = 0;
    for (int r = 0; r < nproc; r++)
    {
      if (r < rank)
        begin += r + 1;
      total += r + 1;
    }
    std::vector<double> buff(total);
    for (int i = 0; i < rank + 1; i++)
      buff[begin + i] = begin + i;
    comm.MPI_Allgatherv_inplace(buff.data(), rank + 1);
    for (int i = 0; i < total; i++)
      EXPECT_EQ(i, buff[i]);
  }

  // Alltoallv : rank r sends r+1 copies of the value r*nproc+dest to each dest
  {
    std::vector<int> sendcounts(nproc, rank + 1), recvcounts(nproc);
    int send_total = (rank + 1) * nproc, recv_total = 0;
    for (int r = 0; r < nproc; r++)
    {
      recvcounts[r] = r + 1;
      recv_total += r + 1;
    }
    std::vector<double> send(send_total), recv(recv_total, -1.);
    for (int dest = 0; dest < nproc; dest++)
      for (int i = 0; i < rank + 1; i++)
        send[dest * (rank + 1) + i] = rank * nproc + dest;
    comm.MPI_Alltoallv(send.data(), sendcounts.data(), recv.data(), recvcounts.data());
    int k = 0;
    for (int src = 0; src < nproc; src++)
      for (int i = 0; i < src + 1; i++)
        EXPECT_EQ(src * nproc + rank, recv[k++]);
  }
}

TYPED_TEST(Test_MpiComm, Alltoall)
{
  const auto &comm = *this->comm;
  const int rank = comm.MPI_Comm_rank();
  const int nproc = comm.MPI_Comm_size();

  const int n = 2;
  std::vector<double> send(n * nproc), recv(n * nproc, -1.);
  for (int dest = 0; dest < nproc; dest++)
    for (int i = 0; i < n; i++)
      send[dest * n + i] = rank * 100 + dest * 10 + i;

  comm.MPI_Alltoall(send.data(), n, recv.data(), n);

  for (int src = 0; src < nproc; src++)
    for (int i = 0; i < n; i++)
      EXPECT_EQ(src * 100 + rank * 10 + i, recv[src * n + i]);
}


template <typename T, typename Comm>
void test_send_recv(const Comm &comm)
{
  const int rank = comm.MPI_Comm_rank();
  const int n = 4;
  std::vector<T> buff(n);
  if (rank == 0)
  {
    for (int i = 0; i < n; i++)
      buff[i] = i + 1;
    comm.MPI_Send(buff.data(), n, 1, 0);
  }
  else if (rank == 1)
  {
    comm.MPI_Recv(buff.data(), n, 0, 0);
    for (int i = 0; i < n; i++)
      EXPECT_EQ(static_cast<T>(i + 1), buff[i]);
  }
}

TYPED_TEST(Test_MpiComm, SendRecv)
{
  const auto &comm = *this->comm;
  if (comm.MPI_Comm_size() < 2)
    GTEST_SKIP() << "Needs at least 2 ranks";
  test_send_recv<double>(comm);
  test_send_recv<int>(comm);
}

TYPED_TEST(Test_MpiComm, IsendIrecv_host_tags)
{
  const auto &comm = *this->comm;
  const int rank = comm.MPI_Comm_rank();
  const int nproc = comm.MPI_Comm_size();
  const int next = (rank + 1) % nproc;
  const int prev = (rank + nproc - 1) % nproc;

  const int n = 3;
  Kokkos::View<double *, Kokkos::HostSpace> send0("send0", n), send1("send1", n);
  Kokkos::View<double *, Kokkos::HostSpace> recv0("recv0", n), recv1("recv1", n);
  for (int i = 0; i < n; i++)
  {
    send0(i) = 100 * rank + i;        // tag 0
    send1(i) = 100 * rank + 10 + i;   // tag 1
    recv0(i) = recv1(i) = -1.;
  }

  typename TypeParam::MPI_Request_t requests[4];
  // tag 0 : send posted first, tag 1 : recv posted first
  requests[0] = comm.MPI_Isend(send0, next, 0);
  requests[1] = comm.MPI_Irecv(recv1, prev, 1);
  requests[2] = comm.MPI_Irecv(recv0, prev, 0);
  requests[3] = comm.MPI_Isend(send1, next, 1);
  comm.MPI_Waitall(4, requests);

  for (int i = 0; i < n; i++)
  {
    EXPECT_EQ(100 * prev + i, recv0(i));
    EXPECT_EQ(100 * prev + 10 + i, recv1(i));
  }
}
