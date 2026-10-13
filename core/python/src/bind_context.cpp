#include "bindings.h"

#include <set>
#include <sstream>

#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "main/Main_utils.h"

namespace dyablo::python {

namespace {

using CellArray_shape = UserData::FieldView_t::Shape_t;

//////////////////////////////
// ScalarSimulationData
//////////////////////////////

/// Python type to use for a value in ScalarSimulationData (int -> int, float -> real_t)
enum class ScalarType
{
  Int,
  Real
};

ScalarType get_scalar_type_from_type( nb::handle type )
{
  if( type.is( (PyObject*)&PyLong_Type ) )
    return ScalarType::Int;
  if( type.is( (PyObject*)&PyFloat_Type ) )
    return ScalarType::Real;
  throw nb::type_error( ("ScalarSimulationData : unsupported type=" + nb::cast<std::string>(nb::repr(type))
                        + " (supported : int, float)").c_str() );
}

ScalarType get_scalar_type_from_value( const std::string& name, nb::handle value )
{
  // bool is a subclass of int : reject it explicitly
  if( PyBool_Check(value.ptr()) )
    throw nb::type_error( ("ScalarSimulationData : `" + name + "` cannot be a bool (use int or float)").c_str() );
  if( PyLong_Check(value.ptr()) )
    return ScalarType::Int;
  if( PyFloat_Check(value.ptr()) )
    return ScalarType::Real;
  throw nb::type_error( ("ScalarSimulationData : unsupported type for `" + name + "` : "
                        + nb::cast<std::string>(nb::repr(value.type())) + " (supported : int, float)").c_str() );
}

int to_int( const std::string& name, nb::handle value )
{
  if( PyBool_Check(value.ptr()) || !PyIndex_Check(value.ptr()) )
    throw nb::type_error( ("ScalarSimulationData : `" + name + "` is an int, cannot set value of type "
                          + nb::cast<std::string>(nb::repr(value.type()))).c_str() );
  return nb::cast<int>( nb::steal( PyNumber_Index(value.ptr()) ) );
}

real_t to_real( const std::string& name, nb::handle value )
{
  if( PyBool_Check(value.ptr()) )
    throw nb::type_error( ("ScalarSimulationData : `" + name + "` is a float, cannot set a bool").c_str() );
  return nb::cast<real_t>( value );
}

/**
 * Set a value in ScalarSimulationData :
 *  - if `type` is given (not None), the value is converted to this type
 *    (and the variable is removed from the other type)
 *  - else if `name` already exists, its type is kept and value is converted
 *  - else type is deduced from python value (int -> int, float -> real_t)
 **/
void sd_set( ScalarSimulationData& sd, const std::string& name, nb::handle value, nb::handle type )
{
  ScalarType t;
  if( !type.is_none() )
    t = get_scalar_type_from_type(type);
  else if( sd.contains<int>(name) )
    t = ScalarType::Int;
  else if( sd.contains<real_t>(name) )
    t = ScalarType::Real;
  else
    t = get_scalar_type_from_value(name, value);

  // Each name lives in exactly one of the typed maps
  if( t == ScalarType::Int )
  {
    int v = to_int(name, value);
    sd.erase<real_t>(name);
    sd.set<int>(name, v);
  }
  else
  {
    real_t v = to_real(name, value);
    sd.erase<int>(name);
    sd.set<real_t>(name, v);
  }
}

nb::object sd_get( const ScalarSimulationData& sd, const std::string& name, nb::handle type )
{
  ScalarType t = get_scalar_type_from_type(type);
  if( t == ScalarType::Int && sd.contains<int>(name) )
    return nb::cast( sd.get<int>(name) );
  if( t == ScalarType::Real && sd.contains<real_t>(name) )
    return nb::cast( sd.get<real_t>(name) );

  if( sd.contains<int>(name) || sd.contains<real_t>(name) )
  {
    const char* actual = sd.contains<int>(name) ? "int" : "float";
    throw nb::type_error( ("ScalarSimulationData : `" + name + "` has type " + actual
                          + ", not " + nb::cast<std::string>(nb::repr(type))).c_str() );
  }
  throw nb::key_error( ("ScalarSimulationData : `" + name + "` not found").c_str() );
}

std::string sd_str( ScalarSimulationData& sd )
{
  std::ostringstream o;
  sd.print(o);
  std::string res = o.str();
  // Remove trailing newline (print() ends with std::endl)
  if( !res.empty() && res.back() == '\n' )
    res.pop_back();
  return res;
}

std::string sd_repr( ScalarSimulationData& sd )
{
  std::ostringstream o;
  o << "ScalarSimulationData({";
  bool first = true;
  sd.foreach_var_t<int>( [&](const std::string& name, int v)
  {
    o << (first?"":", ") << "'" << name << "': " << v;
    first = false;
  });
  sd.foreach_var_t<real_t>( [&](const std::string& name, real_t v)
  {
    o << (first?"":", ") << "'" << name << "': " << nb::cast<std::string>(nb::repr(nb::float_(v)));
    first = false;
  });
  o << "})";
  return o.str();
}

} // namespace

void bind_context(nb::module_& m)
{
  //////////////////////////////
  // Timers
  //////////////////////////////
  nb::class_<Timers::Timer>(m, "Timer", "Timer from Timers.get(name). Can be used as a context manager")
    .def("start", &Timers::Timer::start)
    .def("stop", &Timers::Timer::stop)
    .def("__enter__", [](Timers::Timer& t) -> Timers::Timer&
      {
        t.start();
        return t;
      }, nb::rv_policy::reference)
    .def("__exit__", [](Timers::Timer& t, nb::args)
      {
        t.stop();
      });

  nb::class_<Timers>(m, "Timers")
    .def("get", &Timers::get, nb::arg("name"),
      nb::keep_alive<0, 1>(), // Timer points to data owned by Timers
      "Get timer associated to name (created if needed)")
    .def("print", &Timers::print);

  //////////////////////////////
  // UserData
  //////////////////////////////
  nb::class_<CellArray_shape>(m, "CellArray_shape", "Shape of the field arrays in UserData")
    .def_ro("bx", &CellArray_shape::bx)
    .def_ro("by", &CellArray_shape::by)
    .def_ro("bz", &CellArray_shape::bz)
    .def_ro("nbFields", &CellArray_shape::nbFields)
    .def_ro("nbOcts", &CellArray_shape::nbOcts)
    .def_ro("nbGhosts", &CellArray_shape::nbGhosts)
    .def("__repr__", [](const CellArray_shape& s)
      {
        std::ostringstream o;
        o << "CellArray_shape(bx=" << s.bx << ", by=" << s.by << ", bz=" << s.bz
          << ", nbFields=" << s.nbFields << ", nbOcts=" << s.nbOcts << ", nbGhosts=" << s.nbGhosts << ")";
        return o.str();
      });

  nb::class_<UserData>(m, "UserData", "Simulation fields and particles")
    .def("getShape", &UserData::getShape)
    .def("new_fields", [](UserData& U, const std::vector<std::string>& names)
      {
        U.new_fields( std::set<std::string>(names.begin(), names.end()) );
      }, nb::arg("names"))
    .def("has_field", &UserData::has_field, nb::arg("name"))
    .def("getEnabledFields", &UserData::getEnabledFields)
    .def("move_field", &UserData::move_field, nb::arg("dest"), nb::arg("src"))
    .def("delete_field", &UserData::delete_field, nb::arg("name"))
    .def("distributeAllParticles", &UserData::distributeAllParticles);

  //////////////////////////////
  // AMRmesh
  //////////////////////////////
  nb::class_<AMRmesh>(m, "AMRmesh")
    .def("getNumOctants", &AMRmesh::getNumOctants)
    .def("getNumGhosts", &AMRmesh::getNumGhosts)
    .def("getEpoch", &AMRmesh::getEpoch)
    .def("loadBalance_userdata", &AMRmesh::loadBalance_userdata, nb::arg("compact_levels"), nb::arg("U"));

  //////////////////////////////
  // DyabloContext
  //////////////////////////////
  nb::class_<DyabloContext_Params>(m, "ContextParams",
    "Opaque parameters for Context(), from Context.parse_parameters(configMap)");

  // DyabloContext is not copyable (owns mesh, data and ghost communicators)
  // Members are returned with reference_internal : they keep the Context alive
  nb::class_<DyabloContext>(m, "Context", nb::is_weak_referenceable(), 
    "Owns Timers, AMRmesh, ForeachCell and UserData (C++ DyabloContext)")
    .def_static("parse_parameters", &DyabloContext::parse_parameters, nb::arg("configMap"))
    .def(nb::init<const DyabloContext::Params&>(), nb::arg("params"))
    .def_prop_ro("timers", [](DyabloContext& ctx) -> Timers& { return ctx.timers; },
      nb::rv_policy::reference_internal)
    .def_prop_ro("amr_mesh", [](DyabloContext& ctx) -> AMRmesh& { return ctx.amr_mesh; },
      nb::rv_policy::reference_internal)
    .def_prop_ro("user_data", [](DyabloContext& ctx) -> UserData& { return ctx.user_data; },
      nb::rv_policy::reference_internal)
    .def("get_ghost_comm", &DyabloContext::get_ghost_comm,
      nb::arg("nb_ghosts"), nb::arg("intermediates") = false,
      nb::rv_policy::reference_internal,
      "Get a GhostCommunicator for the current mesh (cached until the mesh changes).\n"
      "Do not keep it across mesh changes (adapt, load balancing) : call get_ghost_comm() again.")
    .def("clear_ghost_comm", &DyabloContext::clear_ghost_comm);

  //////////////////////////////
  // ScalarSimulationData
  //////////////////////////////
  nb::class_<ScalarSimulationData>(m, "ScalarSimulationData",
    "Named scalar values (int or float), C++ MultiTypeMap<int, real_t>")
    .def(nb::init<>())
    .def("__init__", [](ScalarSimulationData* sd, nb::dict values)
      {
        new (sd) ScalarSimulationData();
        for( auto [k, v] : values )
          sd_set( *sd, nb::cast<std::string>(k), v, nb::none() );
      }, nb::arg("values"),
      "Python int values are stored as int, python float as real_t")
    .def("get", &sd_get, nb::arg("name"), nb::kw_only(), nb::arg("type"),
      "Get value with type `type` (int or float). Raises KeyError if absent, TypeError if it has the other type")
    .def("set", &sd_set, nb::arg("name"), nb::arg("value"), nb::kw_only(), nb::arg("type") = nb::none(),
      "Set value. An existing variable keeps its type, a new one gets the type of `value` (unless `type` is given)")
    .def("__contains__", [](const ScalarSimulationData& sd, const std::string& name)
      {
        return sd.contains<int>(name) || sd.contains<real_t>(name);
      })
    .def("__str__", &sd_str)
    .def("__repr__", &sd_repr);
}

} // namespace dyablo::python
