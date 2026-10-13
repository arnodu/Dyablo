#include "bindings.h"

#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include "main/Main_utils.h"

#include "amr/MapUserData.h"
#include "compute_dt/Compute_dt.h"
#include "gravity/GravitySolver.h"
#include "hyperbolic/HyperbolicUpdate.h"
#include "init/InitialConditions.h"
#include "io/IOManager.h"
#include "parabolic/ParabolicUpdate.h"
#include "particles/ParticleUpdate.h"
#include "refine_condition/RefineCondition.h"
#include "source_terms/SourceUpdate.h"

namespace dyablo::python {

namespace {

/**
 * Bind a RegisteringFactory as a python class with static methods :
 *  - make_instance(id, dy, configMap, extra...) -> Base_t or None (for id "none")
 *  - get_available_ids() -> list[str]
 * Extra... are additional constructor arguments of the factory after (ConfigMap&, ForeachCell&, Timers&),
 * extra_arg_names are their names in python
 *
 * Returned plugins are owned by python. Their actual (unbound) type is seen as Base_t in python,
 * calls are dispatched through C++ virtual functions.
 **/
template< typename Factory_t, typename Base_t, typename... Extra, typename... Names >
void bind_factory( nb::module_& m, const char* name, Names... extra_arg_names )
{
  static_assert( sizeof...(Extra) == sizeof...(Names), "Give one name per extra argument" );

  nb::class_<Factory_t>(m, name)
    .def_static("make_instance",
      [](const std::string& id, DyabloContext& dy, ConfigMap& configMap, Extra... extra) -> std::unique_ptr<Base_t>
      {
        return make_instance<Factory_t>(id, dy, configMap, extra...);
      },
      // Plugins keep references to dy.foreach_cell and dy.timers :
      // returned object (0) keeps dy (argument 2) alive
      nb::arg("id"), nb::arg("dy"), nb::arg("configMap"), nb::arg(extra_arg_names)...,
      nb::keep_alive<0, 2>(),
      "Create the plugin registered as `id`. Returns None for id 'none'")
    .def_static("get_available_ids", &Factory_t::get_available_ids,
      "List the ids registered in this factory");
}

} // namespace

void bind_factories(nb::module_& m)
{
  // Plugin base classes : bound once, without trampolines (plugins cannot be implemented in python)
  nb::class_<InitialConditions>(m, "InitialConditions")
    .def("init", &InitialConditions::init, nb::arg("U"));
  nb::class_<HyperbolicUpdate>(m, "HyperbolicUpdate")
    .def("update", &HyperbolicUpdate::update, nb::arg("U"), nb::arg("scalar_data"));
  nb::class_<ParabolicUpdate>(m, "ParabolicUpdate")
    .def("update", &ParabolicUpdate::update, nb::arg("U"), nb::arg("scalar_data"));
  nb::class_<SourceUpdate>(m, "SourceUpdate")
    .def("update", &SourceUpdate::update, nb::arg("U"), nb::arg("scalar_data"));
  nb::class_<GravitySolver>(m, "GravitySolver")
    .def("update_gravity_field", &GravitySolver::update_gravity_field, nb::arg("U"), nb::arg("scalar_data"));
  nb::class_<ParticleUpdate>(m, "ParticleUpdate")
    .def("update", &ParticleUpdate::update, nb::arg("U"), nb::arg("scalar_data"));
  nb::class_<Compute_dt>(m, "Compute_dt")
    .def("compute_dt", &Compute_dt::compute_dt, nb::arg("U"), nb::arg("scalar_data"));
  nb::class_<RefineCondition>(m, "RefineCondition")
    .def("mark_cells", &RefineCondition::mark_cells, nb::arg("U"), nb::arg("scalar_data"));
  nb::class_<MapUserData>(m, "MapUserData")
    .def("save_old_mesh", &MapUserData::save_old_mesh, nb::arg("U"))
    .def("remap", &MapUserData::remap, nb::arg("U"));
  nb::class_<IOManager>(m, "IOManager")
    .def("save_snapshot", &IOManager::save_snapshot, nb::arg("U"), nb::arg("scalar_data"));

  nb::enum_<ParabolicTermType>(m, "ParabolicTermType")
    .value("PARABOLIC_VISCOSITY", PARABOLIC_VISCOSITY)
    .value("PARABOLIC_THERMAL_CONDUCTION", PARABOLIC_THERMAL_CONDUCTION)
    .export_values();

  bind_factory<InitialConditionsFactory, InitialConditions>(m, "InitialConditionsFactory");
  bind_factory<HyperbolicUpdateFactory, HyperbolicUpdate>(m, "HyperbolicUpdateFactory");
  bind_factory<ParabolicUpdateFactory, ParabolicUpdate, ParabolicTermType>(m, "ParabolicUpdateFactory", "term_type");
  bind_factory<SourceUpdateFactory, SourceUpdate>(m, "SourceUpdateFactory");
  bind_factory<GravitySolverFactory, GravitySolver>(m, "GravitySolverFactory");
  bind_factory<ParticleUpdateFactory, ParticleUpdate>(m, "ParticleUpdateFactory");
  bind_factory<Compute_dtFactory, Compute_dt>(m, "Compute_dtFactory");
  bind_factory<RefineConditionFactory, RefineCondition>(m, "RefineConditionFactory");
  bind_factory<MapUserDataFactory, MapUserData>(m, "MapUserDataFactory");
  bind_factory<IOManagerFactory, IOManager>(m, "IOManagerFactory");
}

} // namespace dyablo::python
