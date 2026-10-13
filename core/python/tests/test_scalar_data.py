import pytest

import dyablo


def test_types_from_python_values():
  sd = dyablo.ScalarSimulationData({"iter": 0, "time": 0.0, "dt": 1.0})
  assert sd.get("iter", type=int) == 0
  assert isinstance(sd.get("iter", type=int), int)
  assert sd.get("time", type=float) == 0.0
  assert isinstance(sd.get("time", type=float), float)
  assert "iter" in sd and "dt" in sd and "missing" not in sd


@pytest.mark.parametrize("value", [True, "1", None, [1], 1j])
def test_rejects_unsupported_values(value):
  with pytest.raises(TypeError):
    dyablo.ScalarSimulationData({"x": value})


def test_set_keeps_int_type():
  sd = dyablo.ScalarSimulationData({"iter": 0})
  sd.set("iter", 5)
  assert sd.get("iter", type=int) == 5
  with pytest.raises(TypeError):
    sd.set("iter", 1.5)  # no silent truncation
  with pytest.raises(TypeError):
    sd.get("iter", type=float)


def test_set_keeps_real_type():
  sd = dyablo.ScalarSimulationData({"time": 0.0})
  sd.set("time", 3)  # python int converted to real_t
  assert sd.get("time", type=float) == 3.0
  assert isinstance(sd.get("time", type=float), float)
  with pytest.raises(TypeError):
    sd.get("time", type=int)


def test_set_new_key_and_forced_type():
  sd = dyablo.ScalarSimulationData()
  sd.set("n", 2)
  sd.set("x", 2.5)
  assert sd.get("n", type=int) == 2
  assert sd.get("x", type=float) == 2.5
  # Forcing a type moves the variable to the other map
  sd.set("n", 2, type=float)
  assert sd.get("n", type=float) == 2.0
  with pytest.raises(TypeError):
    sd.get("n", type=int)
  assert str(sd) == "scalar_data : n=2 x=2.5 "


def test_get_errors():
  sd = dyablo.ScalarSimulationData({"iter": 0})
  with pytest.raises(KeyError):
    sd.get("missing", type=int)
  with pytest.raises(TypeError):
    sd.get("iter", type=str)
  with pytest.raises(TypeError):
    sd.get("iter")  # type is required


def test_str_matches_cpp_print():
  sd = dyablo.ScalarSimulationData({"iter": 10, "time": 0.0134998, "dt": 0.00130354})
  # MultiTypeMap::print() : int map then real_t map, each sorted by name, default ostream format
  assert str(sd) == "scalar_data : iter=10 dt=0.00130354 time=0.0134998 "
  sd.set("time", 1.0/3.0)
  sd.set("dt", 1e-10)
  assert str(sd) == "scalar_data : iter=10 dt=1e-10 time=0.333333 "


def test_repr_roundtrip():
  sd = dyablo.ScalarSimulationData({"iter": 3, "time": 0.1})
  assert repr(sd) == "ScalarSimulationData({'iter': 3, 'time': 0.1})"
  assert str(eval(repr(sd), {"ScalarSimulationData": dyablo.ScalarSimulationData})) == str(sd)
