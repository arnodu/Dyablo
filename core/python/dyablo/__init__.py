"""
Dyablo python interface

Usage (see core/python/examples/dyablo_hydro.py) :

    import sys
    import dyablo

    def main(session):
        configMap = dyablo.ConfigMap.broadcast_parameters(session.argv[1])
        dy = dyablo.Context(dyablo.Context.parse_parameters(configMap))
        ...

    if __name__ == "__main__":
        with dyablo.Session(sys.argv) as session:
            sys.exit(main(session))

Importing this package does not initialize MPI nor Kokkos : this is done by dyablo.Session.
Every Dyablo object (Context, UserData, plugins, ...) must be freed before the Session is closed
(keep them local to a function called inside the `with` block, never at module level).
"""

import gc
import sys
import traceback

from ._dyablo import *  # noqa: F401,F403
from . import _dyablo


class Session:
  """
  Initializes MPI and Kokkos (like DyabloSession in C++), finalizes them when the `with` block exits.
  Only one Session can be created per process.

  session.argv contains the command line after MPI and Kokkos removed the arguments they recognize.
  The list given to the constructor (e.g. sys.argv) is not modified.
  """

  def __init__(self, argv):
    # C++ writes to std::cout with std::endl (flushed at each line) : make python's
    # stdout line-buffered too so that both outputs are interleaved line by line
    if hasattr(sys.stdout, "reconfigure"):
      sys.stdout.reconfigure(line_buffering=True)
    self._session = _dyablo._Session([str(a) for a in argv])

  @property
  def argv(self):
    """ Command line after MPI and Kokkos removed their arguments """
    return list(self._session.argv)

  def get_comm_world(self):
    """ MPI_COMM_WORLD communicator (GlobalMpiSession::get_comm_world()) """
    return self._session.get_comm_world()

  def close(self):
    """ Finalize Kokkos and MPI. Called automatically at the end of the `with` block """
    if self._session.is_active:
      # Free unreachable Dyablo objects (reference cycles) while Kokkos is still initialized
      gc.collect()
      self._session.finalize()

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc_value, tb):
    if tb is not None:
      # The traceback keeps the frames (and their local Dyablo objects) alive :
      # release the locals so that Kokkos memory is freed before finalization
      traceback.clear_frames(tb)
    self.close()
    return False
