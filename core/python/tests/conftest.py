import sys

import pytest

import dyablo

# Only one dyablo.Session is allowed per process : it is shared by all tests
SESSION_ARGV = ["dyablo_pytest", "--kokkos-num-threads=2", "file.ini"]

# Small 2D Sod configuration
TEST_INI = """
[run]
initial_conditions=sod

[amr]
level_min=3
level_max=4
bx=4
by=4
markers_kernel=RefineCondition_pseudo_gradient
epsilon_refine=0.01
epsilon_coarsen=0.005

[mesh]
ndim=2
xmin=0.0
xmax=1.0
ymin=0.0
ymax=1.0
boundary_type_xmin=reflecting
boundary_type_xmax=reflecting
boundary_type_ymin=periodic
boundary_type_ymax=periodic

[hydro]
gamma0=1.666
riemann=hllc
update=HydroUpdate_hancock

[output]
outputPrefix=pytest
"""


@pytest.fixture(scope="session")
def session():
  argv = list(SESSION_ARGV)
  sys_argv_before = list(sys.argv)
  with dyablo.Session(argv) as s:
    s.test_input_argv = argv
    s.test_input_argv_before = list(SESSION_ARGV)
    s.test_sys_argv_before = sys_argv_before
    yield s


@pytest.fixture
def configMap(session):
  return dyablo.ConfigMap(TEST_INI)


@pytest.fixture
def dy(configMap):
  # Function scope : freed at the end of each test, before the session is closed
  return dyablo.Context(dyablo.Context.parse_parameters(configMap))
