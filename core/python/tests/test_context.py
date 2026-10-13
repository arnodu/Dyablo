import gc
import weakref

import pytest

import dyablo

FACTORIES = [
  "InitialConditionsFactory",
  "HyperbolicUpdateFactory",
  "ParabolicUpdateFactory",
  "SourceUpdateFactory",
  "GravitySolverFactory",
  "ParticleUpdateFactory",
  "Compute_dtFactory",
  "RefineConditionFactory",
  "MapUserDataFactory",
  "IOManagerFactory",
]


def make_instance(factory_name, id, dy, cm):
  factory = getattr(dyablo, factory_name)
  if factory_name == "ParabolicUpdateFactory":
    return factory.make_instance(id, dy, cm, dyablo.ParabolicTermType.PARABOLIC_VISCOSITY)
  return factory.make_instance(id, dy, cm)


@pytest.mark.parametrize("factory_name", FACTORIES)
def test_available_ids(factory_name):
  # Empty list would mean the module has its own private factory registry
  ids = getattr(dyablo, factory_name).get_available_ids()
  assert len(ids) > 0
  assert all(isinstance(i, str) for i in ids)


def test_expected_ids_registered():
  assert "HydroUpdate_hancock" in dyablo.HyperbolicUpdateFactory.get_available_ids()
  assert "sod" in dyablo.InitialConditionsFactory.get_available_ids()
  assert "Compute_dt_hydro" in dyablo.Compute_dtFactory.get_available_ids()


@pytest.mark.parametrize("factory_name", FACTORIES)
def test_make_instance_none(factory_name, dy, configMap):
  assert make_instance(factory_name, "none", dy, configMap) is None


@pytest.mark.parametrize("factory_name", FACTORIES)
def test_make_instance_unknown(factory_name, dy, configMap):
  with pytest.raises(RuntimeError):
    make_instance(factory_name, "NotARegisteredId", dy, configMap)


def test_make_instance_base_types(dy, configMap):
  assert isinstance(dyablo.HyperbolicUpdateFactory.make_instance("HydroUpdate_hancock", dy, configMap), dyablo.HyperbolicUpdate)
  assert isinstance(dyablo.Compute_dtFactory.make_instance("Compute_dt_hydro", dy, configMap), dyablo.Compute_dt)
  assert isinstance(dyablo.InitialConditionsFactory.make_instance("sod", dy, configMap), dyablo.InitialConditions)


@pytest.mark.parametrize("make_dependent", [
  lambda dy, cm: dyablo.InitialConditionsFactory.make_instance("sod", dy, cm),
  lambda dy, cm: dyablo.AMR_cycle(dy, "RefineCondition_pseudo_gradient", "MapUserData_mean", cm),
  lambda dy, cm: dy.user_data,
  lambda dy, cm: dy.amr_mesh,
  lambda dy, cm: dy.timers,
], ids=["plugin", "AMR_cycle", "user_data", "amr_mesh", "timers"])
def test_dependent_objects_keep_context_alive(configMap, make_dependent):
  dy = dyablo.Context(dyablo.Context.parse_parameters(configMap))
  dy_ref = weakref.ref(dy)
  obj = make_dependent(dy, configMap)
  del dy
  gc.collect()
  assert dy_ref() is not None
  del obj
  gc.collect()
  assert dy_ref() is None


def test_timers(dy):
  timers = dy.timers
  t = timers.get("pytest_timer")
  t.start()
  t.stop()
  with timers.get("pytest_timer_ctx") as t2:
    assert isinstance(t2, dyablo.Timer)


def test_user_data_fields(dy, configMap):
  U = dy.user_data
  dyablo.InitialConditionsFactory.make_instance("sod", dy, configMap).init(U)
  fields = U.getEnabledFields()
  assert {"rho", "e_tot", "rho_vx", "rho_vy"} <= fields

  shape = U.getShape()
  assert (shape.bx, shape.by, shape.bz) == (4, 4, 1)
  assert shape.nbOcts == dy.amr_mesh.getNumOctants()
  assert shape.nbFields == len(fields)

  U.new_fields(["tmp_a", "tmp_b"])
  assert U.has_field("tmp_a") and U.has_field("tmp_b")
  U.move_field("tmp_c", "tmp_a")
  assert U.has_field("tmp_c") and not U.has_field("tmp_a")
  U.delete_field("tmp_b")
  U.delete_field("tmp_c")
  assert U.getEnabledFields() == fields


def test_hydro_steps(session, dy, configMap):
  """ A few iterations of the hydro loop from dyablo_hydro.py with every mesh operation """
  U = dy.user_data
  dyablo.InitialConditionsFactory.make_instance("sod", dy, configMap).init(U)
  scalar_data = dyablo.ScalarSimulationData({"iter": 0, "time": 0.0, "dt": 1.0})
  updater = dyablo.HyperbolicUpdateFactory.make_instance("HydroUpdate_hancock", dy, configMap)
  compute_dt = dyablo.Compute_dtFactory.make_instance("Compute_dt_hydro", dy, configMap)
  amr_cycle = dyablo.AMR_cycle(dy, "RefineCondition_pseudo_gradient", "MapUserData_mean", configMap)

  hydro_fields = ["rho", "e_tot", "rho_vx", "rho_vy", "rho_vz"]
  for _ in range(3):
    compute_dt.compute_dt(U, scalar_data)
    dt = scalar_data.get("dt", type=float)
    assert 0 < dt < 1.0

    ghost_comm = dy.get_ghost_comm(min(U.getShape().bx, 4))
    dyablo.communicate_ghosts(ghost_comm, U, hydro_fields)
    U.new_fields([f + "_next" for f in hydro_fields])
    updater.update(U, scalar_data)
    for f in hydro_fields:
      U.move_field(f, f + "_next")

    scalar_data.set("iter", scalar_data.get("iter", type=int) + 1)
    scalar_data.set("time", scalar_data.get("time", type=float) + dt)

    epoch = dy.amr_mesh.getEpoch()
    amr_cycle.adapt(U, scalar_data)
    dy.amr_mesh.loadBalance_userdata(2, U)
    U.distributeAllParticles()
    assert dy.amr_mesh.getEpoch() != epoch

  assert scalar_data.get("iter", type=int) == 3
  assert U.getShape().nbOcts == dy.amr_mesh.getNumOctants()
  nb_octs = dy.amr_mesh.getNumOctants()
  comm = session.get_comm_world()
  assert nb_octs > 0 or comm.MPI_Comm_size() > 1
