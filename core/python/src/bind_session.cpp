#include "bindings.h"

#include <iostream>
#include <memory>

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <Kokkos_Core.hpp>

#include "DyabloSession.hpp"
#include "utils/mpi/GlobalMpiSession.h"

namespace dyablo::python {

namespace {

/**
 * Owns the DyabloSession (MPI + Kokkos initialization) for the python process.
 * The python-side context manager dyablo.Session wraps this class.
 **/
class PySession
{
private:
  // MPI and Kokkos may keep pointers to argv : storage must live as long as the session
  std::vector<std::string> args;
  std::vector<char*> argv_ptrs;
  int argc;
  // Command line after MPI/Kokkos removed their arguments
  std::vector<std::string> remaining_args;
  std::unique_ptr<DyabloSession> session;

  /// MPI and Kokkos cannot be re-initialized after finalization : only one session per process
  static bool& session_created()
  {
    static bool res = false;
    return res;
  }

public:
  PySession( const std::vector<std::string>& argv )
    : args(argv)
  {
    if( session_created() )
      throw std::runtime_error("Only one dyablo.Session can be created per process (MPI and Kokkos cannot be initialized twice)");
    session_created() = true;

    for( std::string& a : args )
      argv_ptrs.push_back( a.data() );
    argv_ptrs.push_back( nullptr ); // argv[argc] == NULL
    argc = static_cast<int>(args.size());

    // Kokkos::initialize() removes the arguments it recognizes by shifting argv_ptrs and decrementing argc
    session = std::make_unique<DyabloSession>( argc, argv_ptrs.data() );

    for( int i=0; i<argc; i++ )
      remaining_args.push_back( argv_ptrs[i] );

    // C++ output is buffered separately from python's sys.stdout
    std::cout.flush();
  }

  const std::vector<std::string>& argv() const
  {
    return remaining_args;
  }

  bool is_active() const
  {
    return session != nullptr;
  }

  void check_active() const
  {
    if( !is_active() )
      throw std::runtime_error("dyablo.Session is not active (already finalized)");
  }

  /// Finalize Kokkos and MPI. Every object holding Kokkos memory must be freed before this
  void finalize()
  {
    std::cout.flush();
    session.reset();
  }
};

} // namespace

void bind_session(nb::module_& m)
{
  nb::class_<MpiComm>(m, "MpiComm", "MPI communicator")
    .def("MPI_Comm_rank", &MpiComm::MPI_Comm_rank)
    .def("MPI_Comm_size", &MpiComm::MPI_Comm_size)
    .def("MPI_Barrier", &MpiComm::MPI_Barrier);

  nb::class_<PySession>(m, "_Session",
      "Initializes MPI and Kokkos (C++ DyabloSession). Use the context manager dyablo.Session instead.")
    .def(nb::init<const std::vector<std::string>&>(), nb::arg("argv"))
    .def_prop_ro("argv", &PySession::argv,
      "Command line after MPI/Kokkos removed their arguments")
    .def_prop_ro("is_active", &PySession::is_active)
    .def("get_comm_world", [](const PySession& s) -> MpiComm&
      {
        s.check_active();
        return GlobalMpiSession::get_comm_world();
      }, nb::rv_policy::reference,
      "MPI_COMM_WORLD (GlobalMpiSession::get_comm_world())")
    .def("finalize", &PySession::finalize,
      "Finalize Kokkos and MPI");

  m.def("_initialization_status", []()
  {
    int mpi_initialized = 0;
    #ifdef DYABLO_USE_MPI
    MPI_Initialized(&mpi_initialized);
    #endif
    nb::dict res;
    res["mpi"] = (bool)mpi_initialized;
    res["kokkos"] = Kokkos::is_initialized();
    return res;
  }, "Internal : report whether MPI and Kokkos are initialized");
}

} // namespace dyablo::python
