#include "gtest/gtest.h"

#include "utils/mpi/MpiComm.h"

#include <memory>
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
    comm = std::make_unique<Comm>();
  }

  // New communicator for each test
  std::unique_ptr<const Comm> comm;
};

// Test all available implementations of MpiComm
using Implementations = ::testing::Types<
  MpiComm_single
#ifdef DYABLO_USE_MPI
  ,MpiComm_MPI<false>
  #ifdef MPI_IS_CUDA_AWARE
    ,MpiComm_MPI<true>
    #ifdef DYABLO_USE_NCCL
      ,MpiComm_NCCL
    #endif //DYABLO_USE_KOKKOS_COMM
  #endif //MPI_IS_CUDA_AWARE
#endif //DYABLO_USE_MPI
>;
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

template <typename View_t, typename Comm>
void test_IAlltoallv_view(const Comm &comm)
{
  using Exec = typename View_t::execution_space;
  using Request_t = typename Comm::MPI_Request_t;

  int N = 100000;

  const int rank = comm.MPI_Comm_rank();
  const int nproc = comm.MPI_Comm_size();

  auto val = KOKKOS_LAMBDA(int src, int dst, int i)
  {
    return 1000 * src + 100 * dst + 10 * i;
  };

  std::vector<int> sendcounts(nproc, N*(rank + 1)), recvcounts(nproc);
  int send_total = N * (rank + 1) * nproc, recv_total = 0;
  for (int r = 0; r < nproc; r++)
  {
    recvcounts[r] = N * (r + 1);
    recv_total += N * (r + 1);
  }
  View_t send1("send1", send_total), recv1("recv1", recv_total);
  View_t send2("send2", send_total), recv2("recv2", recv_total);
  
  // Two independent instances, to check that each Ialltoallv waits for its own kernels
  auto [exec1, exec2] = Kokkos::Experimental::partition_space(Exec(), 1, 1);
  Kokkos::deep_copy( exec1, recv1, -1 );  
  Kokkos::deep_copy( exec2, recv2, -2 );  
  Kokkos::parallel_for( "init_send1", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>( exec1, {0,0}, {N*(rank+1), nproc}),
    KOKKOS_LAMBDA( int i, int dest )
  {
    send1(dest * N * (rank + 1) + i) = val( rank, dest, i )+1;
  });
  Kokkos::parallel_for( "init_send2", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>( exec2, {0,0}, {N*(rank+1), nproc}),
    KOKKOS_LAMBDA( int i, int dest )
  {
    send2(dest * N * (rank + 1) + i) = val( rank, dest, i )+2;
  });

  Request_t req[2];
  req[0] = comm.MPI_Ialltoallv(send1, sendcounts, recv1, recvcounts, exec1);
  req[1] = comm.MPI_Ialltoallv(send2, sendcounts, recv2, recvcounts, exec2);

  comm.MPI_Waitall(2, req);

  // Send buffers can be reused after MPI_Waitall : overwriting them must not change recv
  Kokkos::deep_copy( exec1, send1, -11 );
  Kokkos::deep_copy( exec2, send2, -12 );

  using ErrCount_t = Kokkos::View<int, typename View_t::memory_space>;
  ErrCount_t err_count1("err_count1");
  Kokkos::parallel_reduce( "check1", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>( exec1, {0,0}, {N*nproc, nproc}),
    KOKKOS_LAMBDA( int i, int src, int& err_count )
  {
    if( i < N*(src + 1) )
    {
      int src_begin = (N*src*(src+1)) / 2;
      if( recv1(src_begin + i) != val(src, rank, i )+1 )
        err_count++;
    }

  }, err_count1);
  ErrCount_t err_count2("err_count2");
  Kokkos::parallel_reduce( "check2", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>( exec2, {0,0}, {N*nproc, nproc}),
    KOKKOS_LAMBDA( int i, int src, int& err_count )
  {
    if( i < N*(src + 1) )
    {
      int src_begin = (N*src*(src+1)) / 2;
      if( recv2(src_begin + i) != val(src, rank, i )+2 )
        err_count++;
    }

  }, err_count2);

  auto err_count1_host = Kokkos::create_mirror_view(err_count1);
  Kokkos::deep_copy(exec1, err_count1_host, err_count1);
  auto err_count2_host = Kokkos::create_mirror_view(err_count2);
  Kokkos::deep_copy(exec2, err_count2_host, err_count2);
  exec1.fence();
  exec2.fence();

  EXPECT_EQ(0, err_count1_host());
  EXPECT_EQ(0, err_count2_host());
}

TYPED_TEST(Test_MpiComm, IAlltoallv_view_host)
{
  const auto &comm = *this->comm;
  using View_double_host = Kokkos::View<double*, Kokkos::DefaultHostExecutionSpace>;
  test_IAlltoallv_view<View_double_host>(comm);
}

TYPED_TEST(Test_MpiComm, IAlltoallv_view_device)
{
  const auto &comm = *this->comm;
  using View_double_device = Kokkos::View<double*, Kokkos::DefaultExecutionSpace>;
  test_IAlltoallv_view<View_double_device>(comm);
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

// Complicated test to check everything fences correctly
// To shuffle isend/irecv to avoid hiding fences: 
// - irecv then isend on tag 0 every 2 iterations
// - isend then irecv on tag 1 every 3 iterations
// To modify data at the worst time :
// - Fill send buffers right before isend
// - Write in recv buffers right before irecv
// - Delay kernels with a slow kernel to ensure they are not faster than MPI calls
template <typename View_t, typename View_e, typename Comm>
void test_isend_irecv_tags_once(const Comm &comm, 
                          View_t& send0, View_t& send1, 
                          View_t& recv0, View_t& recv1, 
                          View_t& delay_data,
                          int shift, View_e& err_count)
{
  using ExecutionSpace = typename View_t::execution_space;
  int n = send0.size(); 

  const int rank = comm.MPI_Comm_rank();
  const int nproc = comm.MPI_Comm_size();
  const int next = (rank + 1) % nproc;
  const int prev = (rank + nproc - 1) % nproc;

  bool comm_0 = (shift%2 == 0);
  bool comm_1 = (shift%3 == 0);

  auto delay = [&]()
  {
    Kokkos::parallel_for( "delay",
    Kokkos::RangePolicy<ExecutionSpace>(0, delay_data.size()),
    KOKKOS_LAMBDA( int i )
    {
      for(int k=0; k<50; k++)
        delay_data(i) += Kokkos::log(Kokkos::sqrt(delay_data(i)));
    });
  };
  
  using Req = typename Comm::MPI_Request_t;
  std::vector<Req> requests;
  // tag 0 : send posted first, tag 1 : recv posted first
  // Each buffer is written by its own kernel just before its Isend/Irecv :
  delay();
  Kokkos::parallel_for( "fill_send0",
    Kokkos::RangePolicy<ExecutionSpace>(0, n),
    KOKKOS_LAMBDA( int i )
  {
    send0(i) = shift + 100 * rank + i;
  });
  if( comm_0 )
    requests.push_back(comm.MPI_Isend(send0, next, 0));
  
  delay();
  Kokkos::parallel_for( "reset_recv1",
    Kokkos::RangePolicy<ExecutionSpace>(0, n),
    KOKKOS_LAMBDA( int i )
  {
    recv1(i) = -1;
  });
  if( comm_1 )
    requests.push_back(comm.MPI_Irecv(recv1, prev, 1));
  
  delay();
  Kokkos::parallel_for( "reset_recv0",
    Kokkos::RangePolicy<ExecutionSpace>(0, n),
    KOKKOS_LAMBDA( int i )
  {
    recv0(i) = -1;
  });
  if( comm_0 )
    requests.push_back(comm.MPI_Irecv(recv0, prev, 0));
  
  delay();
  Kokkos::parallel_for( "fill_send1",
    Kokkos::RangePolicy<ExecutionSpace>(0, n),
    KOKKOS_LAMBDA( int i )
  {
    send1(i) = shift + 100 * rank + 10 + i;
  });
  if( comm_1 )
    requests.push_back(comm.MPI_Isend(send1, next, 1));
  
  
  comm.MPI_Waitall(requests.size(), requests.data());
  Kokkos::parallel_reduce( "check",
    Kokkos::RangePolicy<ExecutionSpace>(0, n),
    KOKKOS_LAMBDA( int i, int& err_count )
  {
    auto check = [&](const double& expected, const double& actual)
    {
      if( actual != expected )
      {
        //Kokkos::printf("recv0(%d) = %f != %f\n", i, actual, expected);
        err_count ++;
      }
    };
    if(comm_0)
      check(shift + 100 * prev + i, recv0(i));
    if(comm_1)
      check(shift + 100 * prev + 10 + i, recv1(i));
  }, err_count);

}

template <typename ExecutionSpace, typename Comm>
void test_isend_irecv_tags(const Comm &comm, int n, int nrep, int ndelay)
{
  Kokkos::View<double *, ExecutionSpace> send0("send0", n), send1("send1", n);
  Kokkos::View<double *, ExecutionSpace> recv0("recv0", n), recv1("recv1", n);
  Kokkos::View<double *, ExecutionSpace> delay("delay", ndelay);
  
  Kokkos::View<int*, ExecutionSpace> err_count("err_count", nrep);

  for( int r=0; r<nrep; r++ )
  {
    auto e_r = Kokkos::subview( err_count, r );
    test_isend_irecv_tags_once(comm, send0, send1, recv0, recv1, delay, r, e_r);
  }

  auto err_count_host = Kokkos::create_mirror_view(err_count);
  Kokkos::deep_copy(err_count_host, err_count);

  for( int r=0; r<nrep; r++ )
    EXPECT_EQ(0, err_count_host(r));

}


TYPED_TEST(Test_MpiComm, IsendIrecv_host)
{
  test_isend_irecv_tags<Kokkos::DefaultHostExecutionSpace>( *this->comm, 100, 5, 500 );
}

// Device buffers are passed directly to MPI
TYPED_TEST(Test_MpiComm, IsendIrecv_device_small)
{
  if( std::is_same_v<Kokkos::HostSpace, Kokkos::DefaultMemorySpace> )
    GTEST_SKIP() << "No device";
  test_isend_irecv_tags<Kokkos::DefaultExecutionSpace>( *this->comm, 100, 5, 500 );
}

TYPED_TEST(Test_MpiComm, IsendIrecv_device_slowkernels)
{
  if( std::is_same_v<Kokkos::HostSpace, Kokkos::DefaultMemorySpace> )
    GTEST_SKIP() << "No device";
  test_isend_irecv_tags<Kokkos::DefaultExecutionSpace>( *this->comm, 100'000, 20, 100'000 );
}

// View passed to MPI_Isend is deleted before the message is received
template <typename ExecutionSpace, typename Comm>
void test_isend_deleted_view(const Comm &comm)
{
  using View_t = Kokkos::View<double *, ExecutionSpace>;
  const int n = 1'000'000; // Big message : MPI must not copy it to an internal buffer in MPI_Isend
  const int rank = comm.MPI_Comm_rank();
  const int nproc = comm.MPI_Comm_size();
  const int next = (rank + 1) % nproc;
  const int prev = (rank + nproc - 1) % nproc;

  std::vector<typename Comm::MPI_Request_t> requests;
  {
    View_t send("send", n);
    Kokkos::deep_copy(send, rank);
    requests.push_back(comm.MPI_Isend(send, next, 0));
  }
  // Overwrites the content of `send` if it was deallocated
  View_t other("other", n);
  Kokkos::deep_copy(other, -1);

  View_t recv("recv", n);
  requests.push_back(comm.MPI_Irecv(recv, prev, 0));
  comm.MPI_Waitall(requests.size(), requests.data());

  int err_count = 0;
  Kokkos::parallel_reduce( "check",
    Kokkos::RangePolicy<ExecutionSpace>(0, n),
    KOKKOS_LAMBDA( int i, int& err_count )
  {
    if( recv(i) != prev )
      err_count++;
  }, err_count);
  EXPECT_EQ(0, err_count);
}

TYPED_TEST(Test_MpiComm, Isend_deleted_view_host)
{
  test_isend_deleted_view<Kokkos::DefaultHostExecutionSpace>( *this->comm );
}

TYPED_TEST(Test_MpiComm, Isend_deleted_view_device)
{
  if( std::is_same_v<Kokkos::HostSpace, Kokkos::DefaultMemorySpace> )
    GTEST_SKIP() << "No device";
  test_isend_deleted_view<Kokkos::DefaultExecutionSpace>( *this->comm );
}

// The same persistent requests are started multiple times, with different data each time
template <typename ExecutionSpace, typename Comm>
void test_persistent_requests(const Comm &comm)
{
  const int n = 1000;
  const int rank = comm.MPI_Comm_rank();
  const int nproc = comm.MPI_Comm_size();
  const int next = (rank + 1) % nproc;
  const int prev = (rank + nproc - 1) % nproc;

  Kokkos::View<double *, ExecutionSpace> send("send", n), recv("recv", n);
  std::vector<typename Comm::MPI_Request_t> requests;
  requests.push_back(comm.MPI_Recv_init(recv, prev, 0));
  requests.push_back(comm.MPI_Send_init(send, next, 0));

  // Requests that are not started are ignored
  comm.MPI_Waitall(requests.size(), requests.data());

  for( int r=0; r<4; r++ )
  {
    Kokkos::parallel_for( "fill",
      Kokkos::RangePolicy<ExecutionSpace>(0, n),
      KOKKOS_LAMBDA( int i )
    {
      send(i) = 1e6 * r + 1e4 * rank + i;
      recv(i) = -1;
    });

    comm.MPI_Startall(requests.size(), requests.data());
    comm.MPI_Waitall(requests.size(), requests.data());

    int err_count = 0;
    Kokkos::parallel_reduce( "check",
      Kokkos::RangePolicy<ExecutionSpace>(0, n),
      KOKKOS_LAMBDA( int i, int& err_count )
    {
      if( recv(i) != 1e6 * r + 1e4 * prev + i )
        err_count++;
    }, err_count);
    EXPECT_EQ(0, err_count) << "Wrong data received after start number " << r;
  }
}

TYPED_TEST(Test_MpiComm, Persistent_host)
{
  if constexpr( std::is_same_v<TypeParam, MpiComm_single> )
    GTEST_SKIP() << "No persistent requests in MpiComm_single";
  else
    test_persistent_requests<Kokkos::DefaultHostExecutionSpace>( *this->comm );
}

TYPED_TEST(Test_MpiComm, Persistent_device)
{
  if( std::is_same_v<Kokkos::HostSpace, Kokkos::DefaultMemorySpace> )
    GTEST_SKIP() << "No device";
  if constexpr( std::is_same_v<TypeParam, MpiComm_single> )
    GTEST_SKIP() << "No persistent requests in MpiComm_single";
  else
    test_persistent_requests<Kokkos::DefaultExecutionSpace>( *this->comm );
}
