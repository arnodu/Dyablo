#include "bindings.h"

#include <sstream>

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "utils/config/ConfigMap.h"
#include "real_type.h"

namespace dyablo::python {

namespace {

/// Value types supported in ConfigMap.getValue( ..., type=T )
enum class ValueType
{
  Bool,
  Int,
  Real,
  String,
  StringList
};

/**
 * Convert the python `type=` argument of getValue to a ValueType :
 * int, float (real_t), bool, str, list[str]
 **/
ValueType get_value_type( nb::handle type )
{
  // Check bool before int : bool is a subclass of int (but here we compare types exactly)
  if( type.is( (PyObject*)&PyBool_Type ) )
    return ValueType::Bool;
  if( type.is( (PyObject*)&PyLong_Type ) )
    return ValueType::Int;
  if( type.is( (PyObject*)&PyFloat_Type ) )
    return ValueType::Real;
  if( type.is( (PyObject*)&PyUnicode_Type ) )
    return ValueType::String;

  // list[str] is a types.GenericAlias
  nb::module_ typing = nb::module_::import_("typing");
  nb::object origin = typing.attr("get_origin")(type);
  if( origin.is( (PyObject*)&PyList_Type ) )
  {
    nb::tuple args = nb::cast<nb::tuple>( typing.attr("get_args")(type) );
    if( args.size() == 1 && args[0].is( (PyObject*)&PyUnicode_Type ) )
      return ValueType::StringList;
  }

  throw nb::type_error( ("ConfigMap.getValue : unsupported type=" + nb::cast<std::string>(nb::repr(type))
                        + " (supported : int, float, bool, str, list[str])").c_str() );
}

template< typename T >
nb::object getValue_t( ConfigMap& configMap, const std::string& section, const std::string& name, nb::handle default_value )
{
  if( default_value.is_none() )
    return nb::cast( configMap.getValue<T>(section, name) );
  else
    return nb::cast( configMap.getValue<T>(section, name, nb::cast<T>(default_value)) );
}

/**
 * getValue(section, name, default, type=T) -> ConfigMap::getValue<T>(section, name, default)
 * getValue(section, name, type=T) -> ConfigMap::getValue<T>(section, name)
 **/
nb::object getValue( ConfigMap& configMap, const std::string& section, const std::string& name, nb::handle default_value, nb::handle type )
{
  switch( get_value_type(type) )
  {
    case ValueType::Bool       : return getValue_t<bool>(configMap, section, name, default_value);
    case ValueType::Int        : return getValue_t<int>(configMap, section, name, default_value);
    case ValueType::Real       : return getValue_t<real_t>(configMap, section, name, default_value);
    case ValueType::String     : return getValue_t<std::string>(configMap, section, name, default_value);
    case ValueType::StringList : return getValue_t<std::vector<std::string>>(configMap, section, name, default_value);
  }
  throw std::logic_error("unreachable");
}

} // namespace

void bind_config(nb::module_& m)
{
  // ConfigMap cannot be copied : it is moved to python and then always passed by reference
  nb::class_<ConfigMap>(m, "ConfigMap", "Parameters read from a .ini file")
    .def(nb::init<const std::string&>(), nb::arg("ini_content"),
      "Parse a ConfigMap from the content of a .ini file (not collective)")
    .def_static("broadcast_parameters", &ConfigMap::broadcast_parameters, nb::arg("filename"),
      "Read .ini file on rank 0 and broadcast it (MPI collective)")
    .def("getValue", &getValue,
      nb::arg("section"), nb::arg("name"), nb::arg("default") = nb::none(), nb::kw_only(), nb::arg("type"),
      "Read value [section] name=... and convert it to `type` (int, float, bool, str or list[str]).\n"
      "When `default` is given and the value is absent, the default is used and registered in the ConfigMap (written to last.ini).")
    .def("hasValue", &ConfigMap::hasValue, nb::arg("section"), nb::arg("name"))
    .def("lock", &ConfigMap::lock)
    .def("output", [](ConfigMap& configMap, nb::handle file)
      {
        std::ostringstream o;
        configMap.output(o);
        file.attr("write")( o.str() );
      }, nb::arg("file"),
      "Write the ConfigMap in .ini format (with Default/Unused annotations) to a python file object");
}

} // namespace dyablo::python
