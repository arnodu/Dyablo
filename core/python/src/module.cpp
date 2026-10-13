#include "bindings.h"

/**
 * dyablo._dyablo : compiled part of the `dyablo` python package
 * NOTE : importing this module must not initialize MPI or Kokkos (see dyablo.Session)
 **/
NB_MODULE(_dyablo, m)
{
  using namespace dyablo::python;

  m.doc() = "Dyablo python bindings";

  bind_session(m);
  bind_config(m);
  bind_context(m);
  bind_factories(m);
  bind_main_utils(m);
}
