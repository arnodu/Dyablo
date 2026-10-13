#include "bindings.h"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "main/Main_utils.h"

namespace dyablo::python {

void bind_main_utils(nb::module_& m)
{
  // Owned by Context (get_ghost_comm()) : never constructed nor kept in python
  nb::class_<GhostCommunicator>(m, "GhostCommunicator", 
      "Ghost exchange for the current mesh, from Context.get_ghost_comm()")
    .def("getNumGhosts", &GhostCommunicator::getNumGhosts);

  m.def("communicate_ghosts", 
    [](const GhostCommunicator& ghost_comm, const UserData& U, const std::vector<std::string>& exchange_vars)
    {
      communicate_ghosts( ghost_comm, U, exchange_vars );
    }, nb::arg("ghost_comm"), nb::arg("U"), nb::arg("exchange_vars"),
    "Exchange ghost cells of the fields `exchange_vars`");

  nb::class_<AMR_cycle>(m, "AMR_cycle", "Mark cells, adapt mesh and remap UserData")
    .def(nb::init<DyabloContext&, const std::string&, const std::string&, ConfigMap&>(),
      nb::arg("dy"), nb::arg("refine_condition_id"), nb::arg("mapUserData_id"), nb::arg("configMap"),
      // AMR_cycle stores a DyabloContext& : new object (1) keeps dy (2) alive
      nb::keep_alive<1, 2>())
    .def("adapt", &AMR_cycle::adapt, nb::arg("U"), nb::arg("scalar_data"));
}

} // namespace dyablo::python
