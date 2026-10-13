import io
import os
import tempfile

import pytest

import dyablo

INI = """
[run]
nstepmax=12
tEnd=0.25
enable_output=false
initial_conditions=sod,blast
name=my_run
"""


@pytest.fixture
def cm(session):
  return dyablo.ConfigMap(INI)


def test_getValue_present(cm):
  assert cm.getValue("run", "nstepmax", type=int) == 12
  assert cm.getValue("run", "tEnd", type=float) == 0.25
  assert cm.getValue("run", "enable_output", type=bool) is False
  assert cm.getValue("run", "name", type=str) == "my_run"
  assert cm.getValue("run", "initial_conditions", type=list[str]) == ["sod", "blast"]


def test_getValue_present_ignores_default(cm):
  assert cm.getValue("run", "nstepmax", 1000, type=int) == 12


def test_getValue_default(cm):
  assert cm.getValue("run", "nlog", 10, type=int) == 10
  assert cm.getValue("run", "tStart", 0, type=float) == 0.0  # int default for float
  assert cm.getValue("run", "use_tEnd", True, type=bool) is True
  assert cm.getValue("hydro", "update", "HydroUpdate_hancock", type=str) == "HydroUpdate_hancock"
  assert cm.getValue("dt", "dt_kernel", ["Compute_dt_hydro"], type=list[str]) == ["Compute_dt_hydro"]
  assert cm.hasValue("run", "nlog")
  assert cm.hasValue("dt", "dt_kernel")


def test_getValue_case_insensitive(cm):
  assert cm.getValue("RUN", "tend", type=float) == 0.25
  assert cm.hasValue("Run", "NStepMax")


def test_getValue_missing_without_default(cm):
  assert not cm.hasValue("run", "missing")
  with pytest.raises(RuntimeError):
    cm.getValue("run", "missing", type=int)


def test_getValue_parse_error(cm):
  with pytest.raises(RuntimeError):
    cm.getValue("run", "name", type=int)


@pytest.mark.parametrize("t", [complex, list, list[int], dict, None])
def test_getValue_unsupported_type(cm, t):
  with pytest.raises(TypeError):
    cm.getValue("run", "nstepmax", type=t)


def test_getValue_requires_type(cm):
  with pytest.raises(TypeError):
    cm.getValue("run", "nstepmax")


def test_output_contains_defaults(cm):
  cm.getValue("mesh", "ndim", 3, type=int)  # result discarded : default still registered
  cm.getValue("run", "nstepmax", type=int)
  cm.lock()
  f = io.StringIO()
  cm.output(f)
  lines = f.getvalue().splitlines()
  assert "[mesh]" in lines
  ndim_line = next(l for l in lines if l.startswith("ndim"))
  assert "3" in ndim_line and "; Default" in ndim_line
  nstepmax_line = next(l for l in lines if l.startswith("nstepmax"))
  assert "Default" not in nstepmax_line and "Unused" not in nstepmax_line
  name_line = next(l for l in lines if l.startswith("name"))
  assert "; Unused" in name_line


def test_broadcast_parameters(session):
  # MPI collective : only rank 0 reads the file
  # (tempfile instead of pytest's tmp_path : no race between MPI processes)
  with tempfile.TemporaryDirectory() as d:
    ini_file = os.path.join(d, "test.ini")
    with open(ini_file, "w") as f:
      f.write(INI)
    cm = dyablo.ConfigMap.broadcast_parameters(ini_file)
  assert cm.getValue("run", "nstepmax", type=int) == 12
