# Dyablo Python interface: specification for implementation

This document specifies the Python bindings for Dyablo. Read it together with the repository code. The target Python script already exists and must run **unchanged** once the bindings exist:

- **Target script:** `core/python/examples/dyablo_hydro.py`. It is a Python port of the C++ hydro time loop.
- **C++ reference:** `core/src/main/DyabloMain_hydro.cpp`, run with `build/dyablo/bin/dyablo --main=hydro <file>.ini`.
- **Shared C++ helpers:** `core/src/main/Main_utils.h` (`DyabloContext`, `AMR_cycle`, `Interval_trigger`, `communicate_ghosts`).

The Python script must behave exactly like the C++ hydro main (see §8, Acceptance test).

---

## 1. Goal and scope

Let users write a Dyablo main loop in Python that stays close to the C++ code. Python adds a few conveniences such as context managers, but no new abstractions.

**In scope now:**
- Python bindings for the C++ objects that `dyablo_hydro.py` uses (§4).
- Build integration (§6).
- Tests (§8).

**Out of scope now, but the design must not rule them out:**
- Exposing field arrays to Python.
- Initial conditions written in Python.
- JIT-compiled plugins.
- Signal handling (Ctrl+C).
- Code units.

See §9 for each.

---

## 2. Decisions already made

| Topic | Decision | Reason |
|---|---|---|
| Binding library | **nanobind** | Every object goes from C++ to Python (factories return `std::unique_ptr<Base>`); nanobind handles that. Its `nb::ndarray` (DLPack, including CUDA device memory) suits future field export. It has built-in stub generation, reports leaked objects at Python exit, and produces smaller binaries. |
| How Python and C++ are combined | **Extension module.** Users run `mpirun -np N python3 script.py input.ini`. Do not embed Python inside the `dyablo` executable. | nanobind does not provide interpreter embedding. |
| Source location | **Inside the `core/` CMake project**, under `core/python/`, enabled by `DYABLO_ENABLE_PYTHON` | See §6.1. A separate superbuild subproject is ruled out. |
| Python-side helpers | `IterationHandler` and `Interval_trigger` are **implemented in Python** inside `dyablo_hydro.py`. Do not bind them. | They were checked to produce identical results to the C++ versions (§7). |
| Factory call order | `Factory.make_instance(id, dy, configMap)`, with `configMap` last | User's choice. A matching C++ overload taking `DyabloContext` may be added later (§5.4). |
| Package name | `dyablo` (lowercase): `import dyablo`, compiled submodule `dyablo._dyablo` | User's choice; Python convention. |
| Session | `with dyablo.Session(sys.argv) as session:` returns a session object with `.argv` and `.get_comm_world()` | Mirrors `DyabloSession` and `GlobalMpiSession::get_comm_world()` in C++. |
| Everything inside `main(session)` | Already done in the script | Dyablo objects must be freed before Kokkos is finalized (§5.2). |
| pybind11 | **Not used** | pybind11 would only be needed if C++ had to *own* Python subclasses of plugins (`py::smart_holder`), or to embed the interpreter. Neither is planned. |

---

## 3. Current state of the repository (relevant facts)

- **Libraries.** Dyablo is built as shared libraries (`BUILD_SHARED_LIBS ON`) in `build/dyablo/src/`:
  - `libdyablo_core.so`: mesh, `UserData`, MPI;
  - `libdyablo_plugins.so`: all plugins and initial conditions;
  - `libdyablo_main.so`: the C++ mains.
- **Plugin factories** are `RegisteringFactory<Base, ConfigMap&, ForeachCell&, Timers&>` (`core/src/utils/misc/RegisteringFactory.h`).
  - Implementations register through `FACTORY_REGISTER` when `libdyablo_plugins.so` is loaded.
  - The registry is a function-local static, `RegisteringFactory<...>::get_constructs()::res`. Each library that uses a factory gets its own weak copy, and the dynamic linker merges them into one (see §5.1).
  - The id `"none"` returns a null pointer.
- **`DyabloContext`** (`Main_utils.h`) owns, in this order, `timers`, `amr_mesh`, `foreach_cell`, `foreach_particle` and `user_data`, plus a ghost communicator cache:
  - `get_ghost_comm(nb_ghosts, intermediates=false)` returns a `GhostCommunicator&` from the cache.
  - The cache is cleared automatically whenever `amr_mesh.getEpoch()` changes, which happens on every `adapt()` and `loadBalance`. `clear_ghost_comm()` also exists.
  - Python must still not hold a `GhostCommunicator` across mesh changes. Always call `dy.get_ghost_comm(...)` right before use, as the script does.
- **`AMR_cycle`** (`Main_utils.h`) stores a `DyabloContext&`. Its constructor is `AMR_cycle(DyabloContext&, refine_condition_id, mapUserData_id, ConfigMap&)`.
- **`dyablo --main=<name>`** selects a `DyabloMain` implementation (`legacy` by default, or `hydro`).
- **`DyabloSession(int& argc, char* argv[])`** (`core/src/DyabloSession.cpp`):
  - Calls `MPI_Init(&argc, &argv)` through `GlobalMpiSession`, then `Kokkos::initialize(argc, argv)`. With `PSM2_CUDA` set, Kokkos is initialized first.
  - Its destructor calls `Kokkos::finalize()`.
  - Only one session may exist per process; a second one triggers an assertion.
- **`Kokkos::initialize` aborts** if Kokkos was already initialized or finalized (`external/kokkos/core/src/impl/Kokkos_Core.cpp:1011`). Kokkos is version 5.1.0, from the `external/kokkos` submodule.
- **`real_t`** is `double` unless `DYABLO_USE_DOUBLE=OFF`. The script uses `real_t = float` (a Python float is a C double).
- **Field storage:** all fields of a `UserData` live in **one** `Kokkos::View<real_t***, Kokkos::LayoutLeft>`, with extents (cell in block, field slot, octants + ghosts) (`core/src/foreach_cell/AMRBlockForeachCell_CellArray.h:979`). A field name maps to a slot index. `new_fields` may reallocate the view, and `move_field` remaps slots.
- **Local environment:** Python 3.14 (headers in `/usr/include/python3.14`), NumPy 2.x. nanobind is not installed; it will be a git submodule. The default compiler is clang (`/usr/bin/clang++`).

---

## 4. Python API required by `dyablo_hydro.py`

The bindings must provide exactly these names. The C++ target of each call is given, so the bindings stay thin.

### 4.1 `dyablo.Session`

```python
with dyablo.Session(sys.argv) as session:
  session.argv              # list[str]: command line after MPI/Kokkos removed their arguments
  session.get_comm_world()  # -> MpiComm, i.e. GlobalMpiSession::get_comm_world()
```

**Argument handling.**
- Build a `char**` from the Python list. The session object must keep the `std::vector<std::string>` and `std::vector<char*>` alive for its whole lifetime, because some MPI implementations keep pointers to them.
- `Kokkos::initialize` removes the arguments it recognizes **from that C array** by shifting it and decrementing `argc`. These are `--kokkos-num-threads`, `--kokkos-device-id`, `--kokkos-disable-warnings`, `--kokkos-print-configuration`, `--kokkos-tune-internals`, `--kokkos-map-device-id-by` and `--kokkos-help`. Other `--kokkos-*` arguments only produce a warning and are kept.
- `session.argv` is the first `argc` entries after initialization.
- **`sys.argv` is not modified.** The comment in the script documents this.

### 4.2 `MpiComm`

`MPI_Comm_rank()` and `MPI_Comm_size()` (`core/src/utils/mpi/MpiComm.h`). Return the object as a reference to the global communicator; `get_comm_world()` returns `MpiComm&`.

### 4.3 `dyablo.ConfigMap`

| Python | C++ |
|---|---|
| `ConfigMap.broadcast_parameters(path)` (static) | `ConfigMap::broadcast_parameters(std::string filename)`. MPI collective: rank 0 reads the file and broadcasts it. |
| `getValue(section, name, default, type=T)` | `getValue<T>(section, name, default)` |
| `getValue(section, name, type=T)` | `getValue<T>(section, name)`. The value must exist. |
| `hasValue(section, name)` | `hasValue` |
| `lock()` | `lock()` |
| `output(file)` | `output(std::ostream&)`: write into a `std::ostringstream`, then call `file.write(s)` on the Python file object |

- **`type=` dispatch**, the types the script uses:
  - `int` → `getValue<int>`;
  - `float` → `getValue<real_t>`;
  - `bool` → `getValue<bool>`;
  - `str` → `getValue<std::string>`;
  - `list[str]` → `getValue<std::vector<std::string>>`.

  Python's `list[str]` is a `types.GenericAlias`; compare it with `typing.get_origin` / `get_args`. Check `bool` before `int`, because `bool` is a subclass of `int`. Raise `TypeError` for any other type.
- **Defaults are written to `last.ini`**, because `getValue` records the values it reads. Calls such as `configMap.getValue("mesh", "ndim", 3, type=int)`, whose result is discarded, must still register the default.
- **ConfigMap cannot be copied** (its copy constructor is protected). Return it by move, and pass it by reference everywhere.

### 4.4 `dyablo.Context`

| Python | C++ |
|---|---|
| `Context.parse_parameters(configMap)` (static) | `static DyabloContext::Params DyabloContext::parse_parameters(ConfigMap&)`, **already in C++** (`Main_utils.h`). It returns `DyabloContext_Params{ AMRmesh::parse_parameters(cm), ForeachCell::parse_parameters(cm), ForeachParticle::parse_parameters(cm) }`, and `DyabloMain_hydro.cpp` uses it as `DyabloContext ctx(DyabloContext::parse_parameters(configMap))`. Bind it directly. `DyabloContext_Params` only needs to exist as an opaque Python type passed from `parse_parameters` to `Context(params)`; its fields don't need to be exposed. |
| `Context(params)` | `DyabloContext(const Params&)` |
| `dy.user_data`, `dy.timers`, `dy.amr_mesh` | Public members. Return them as **`rv_policy::reference_internal`**, which keeps `dy` alive while they are used. |
| `dy.get_ghost_comm(nb_ghosts)` | `get_ghost_comm(int, bool intermediates=false)`, returning `GhostCommunicator&` with `reference_internal` |

`DyabloContext` holds a `std::map` of move-only `GhostCommunicator`s and cannot be copied. Bind it as non-copyable.

### 4.5 `Timers`

`timers.get(name)` returns a `Timers::Timer` (`Timers_Timer`, a pimpl object returned by value) with `start()` and `stop()` (`core/src/utils/monitoring/Timers.h`). Nice to have, without changing the script: make `Timer` a context manager (`with timers.get("outputs"): ...`).

### 4.6 `dyablo.ScalarSimulationData`

The C++ type is `MultiTypeMap<int, real_t>` (`core/src/ScalarSimulationData.h`, `core/src/utils/misc/MultiTypeMap.h`). Each key lives in exactly one of the two typed maps.

| Python | Behaviour |
|---|---|
| `ScalarSimulationData({"iter": 0, "time": 0.0, "dt": 1.0})` | A Python `int` goes into the `int` map, a Python `float` into the `real_t` map. Reject `bool` and other types. |
| `get(name, type=int\|float)` | `get<int>` / `get<real_t>`. Raise `KeyError` or `TypeError` if the key is missing or has the other type. |
| `set(name, value)` | **If the key already exists, keep its type and convert the value** (`int` stays `int`, `real_t` stays `real_t`). Only a *new* key gets its type from the Python value. Optional: `set(name, value, type=...)` to force the type. |
| `str(sd)` / `print(sd)` | **Must reproduce `MultiTypeMap::print()` exactly, without the trailing newline:** `"scalar_data : "`, then `name=value ` for the `int` map, then for the `real_t` map, each sorted by name, formatted with default `std::ostream` formatting (for example `scalar_data : iter=10 dt=0.00130354 time=0.0134998 `). Recommended: change `print()` to `print(std::ostream& o = std::cout)` and build `__str__` from an `std::ostringstream`. |

Why `set` must keep the type: C++ kernels call `get<real_t>("time")` and `get<int>("iter")`. If `{"time": 0}` stored `time` as an `int`, those calls would fail. The script's `IterationHandler.next_iter` relies on this when it does `set("iter", ...)` and `set("time", ...)`.

`MultiTypeMap.h` uses `std::cout` without including `<iostream>`. It currently compiles only because other headers include it first. Add `#include <iostream>`, because binding files may include `main/Main_utils.h` first.

### 4.7 Factories and plugin base classes

These factories are used by the script, or by `AMR_cycle` internally:

| Python name | C++ factory | Base class method used by the script |
|---|---|---|
| `dyablo.InitialConditionsFactory` | `InitialConditionsFactory` (`init/InitialConditions.h`) | `init(U)` |
| `dyablo.HyperbolicUpdateFactory` | `HyperbolicUpdateFactory` (`hyperbolic/HyperbolicUpdate.h`) | `update(U, scalar_data)` |
| `dyablo.IOManagerFactory` | `IOManagerFactory` (`io/IOManager.h`) | `save_snapshot(U, scalar_data)` |
| `dyablo.Compute_dtFactory` | `Compute_dtFactory` (`compute_dt/Compute_dt.h`) | `compute_dt(U, scalar_data)` |

`RefineConditionFactory` and `MapUserDataFactory` are used inside `AMR_cycle`, so they don't need Python bindings yet. Binding them the same way costs nothing.

- `make_instance(id, dy, configMap)` calls `XFactory::make_instance(id, configMap, dy.foreach_cell, dy.timers)` and returns the `std::unique_ptr<Base>`, so Python owns the object. `"none"` returns `None`; the script relies on that through `if io_manager:` and `assert godunov_updater`.
- Also bind `get_available_ids()`, which returns `list[str]`.
- Write **one generic template**, e.g. `bind_factory<Factory_t, Base_t>(m, "HyperbolicUpdateFactory", "HyperbolicUpdate")`, and apply it to every family. `ParabolicUpdateFactory` takes one extra constructor argument (`PARABOLIC_VISCOSITY` / `PARABOLIC_THERMAL_CONDUCTION`). Because `configMap` comes last, extra arguments go **after** it: `make_instance(id, dy, configMap, extra...)`.
- Bind each base class once (`nb::class_<HyperbolicUpdate>`), without trampolines. The returned objects are concrete C++ plugins whose real type nanobind doesn't know. nanobind falls back to the base-class binding, and calls dispatch through the virtual functions.
- **Never pass ownership of a Python-created object into a C++ `std::unique_ptr`.** nanobind refuses it with a `TypeError` unless the object was created by `new` in C++.
- **Keep `dy` alive** while the plugins are in use. Plugins keep references to `dy.foreach_cell` and `dy.timers`. Use `nb::keep_alive<0, 2>()`: the returned object (0) keeps argument 2 (`dy`) alive. Argument numbering in a static function starts at 1.

### 4.8 `dyablo.AMR_cycle`

`AMR_cycle(dy, refine_condition_id, mapUserData_id, configMap)` with `nb::keep_alive<1, 2>()`: the new object (1) keeps `dy` (2) alive, because it stores `DyabloContext&`. Its method is `adapt(U, scalar_data)`.

### 4.9 `UserData`, `AMRmesh`, shapes, ghosts

| Python | C++ |
|---|---|
| `U.getShape()` → object with `.bx`, `.by`, `.bz`, `.nbFields`, `.nbOcts`, `.nbGhosts` (read-only) | `UserData::getShape()` → `CellArray_shape` (`AMRBlockForeachCell_CellArray.h:834`) |
| `U.new_fields(list[str])` | `new_fields(const std::set<std::string>&)`. Convert the list to a set. |
| `U.move_field(dest, src)` | `move_field` |
| `U.distributeAllParticles()` | `distributeAllParticles` |
| Also useful: `has_field`, `delete_field`, `getEnabledFields` | same names |
| `dy.amr_mesh.getNumOctants()`, `getNumGhosts()` | same names |
| `dy.amr_mesh.loadBalance_userdata(levels, U)` | `loadBalance_userdata(int, UserData&)` |
| `dyablo.communicate_ghosts(ghost_comm, U, list[str])` | Free function template `communicate_ghosts(const GhostComm_t&, const UserData&, std::vector<std::string>)` in `Main_utils.h`, instantiated for `GhostCommunicator` |

---

## 5. Binding rules and pitfalls

### 5.1 Factory registry and symbol visibility (**required**)

Be careful about the visibility of the factory registry. The module could gets its own **private, empty** copy of the factory registry if not careful. `make_instance` would fail with `Factory : 'X' not found` and no plugins would be listed.

Probably no C++ restructuring of the registry is needed: `libdyablo_plugins.so` already provides a single store.

### 5.2 Kokkos and MPI lifetime

- **`import dyablo` must not initialize MPI or Kokkos.** Initialization happens only in `Session`. This keeps stub generation, pytest collection and plain imports working.
- **Only one `Session` per process.** Kokkos aborts on a second initialize.
- **Every Dyablo object holding Kokkos memory** (`Context`, `UserData`, plugins, ghost communicators) must be freed before `Session.__exit__` finalizes Kokkos:
  - Keep them local to `main()`, as the script does. Never at module level: module globals are destroyed after the `with` block has exited.
  - The `clear_frames` handling in §4.1 covers the exception path.
- If a C++ call throws (for example `DYABLO_ASSERT_HOST_RELEASE`, which throws `std::runtime_error`), nanobind turns it into a Python `RuntimeError`. `Kokkos::abort` and failed device-side asserts still kill the process.

### 5.3 CUDA builds

Binding files include Kokkos headers through `UserData.h`, `ForeachCell.h` and `Main_utils.h`. In CUDA builds they are therefore compiled with Kokkos's `nvcc_wrapper` (or clang-cuda) and the same GPU architecture flags. **Build a minimal module in `build_nvcc/` early**, to find any nanobind/nvcc incompatibility before writing all the bindings.

### 5.4 Planned C++ helper (optional now)

The user may later add a C++ factory helper using the same argument order as Python. Put it in `Main_utils.h`, not in `RegisteringFactory`, which is generic and must not depend on `DyabloContext`:

```cpp
template< typename Factory_t, typename... Extra >
auto make_instance( const std::string& id, DyabloContext& ctx, ConfigMap& configMap, Extra&&... extra )
{
  return Factory_t::make_instance( id, configMap, ctx.foreach_cell, ctx.timers, std::forward<Extra>(extra)... );
}
```

If you add it, the Python `make_instance` bindings should call it.

---

## 6. Build integration

### 6.1 Why the bindings go inside `core/`

1. **Compile definitions are set per directory, not per target.** `core/CMakeLists.txt` uses `add_compile_options(-DDYABLO_USE_DOUBLE)`, `-DDYABLO_USE_MPI`, `-DMPI_IS_CUDA_AWARE`, `-DDYABLO_USE_HDF5` and `-DCUDA`. These are not passed to other projects that link `dyablo_core`. A separate project would compile the bindings with `real_t = float` and different MPI-dependent class layouts: it would link fine and misbehave at runtime.
2. **Core exports no CMake package and has no install step** (the superbuild uses `INSTALL_COMMAND ""`), and Kokkos is pulled in through `FetchContent` with `EXCLUDE_FROM_ALL`.
3. **CUDA builds and the future JIT need the same compiler, flags and Kokkos configuration.** A single build tree guarantees that.

### 6.2 Files

```
external/nanobind                 # new git submodule, pinned release tag supporting Python 3.14
                                  # (clone recursively: nanobind has its own robin_map submodule)
core/python/
  CMakeLists.txt
  src/
    module.cpp                    # NB_MODULE(_dyablo, m) { bind_session(m); bind_config(m); ... }
    bind_session.cpp              # PySession, MpiComm
    bind_config.cpp               # ConfigMap
    bind_context.cpp              # DyabloContext (+Params), UserData, shape, AMRmesh, Timers, ScalarSimulationData
    bind_factories.cpp            # generic bind_factory<>() applied to every plugin family + base classes
    bind_main_utils.cpp           # AMR_cycle, GhostCommunicator, communicate_ghosts
  dyablo/__init__.py              # `from ._dyablo import *` + Python-side Session context manager
  examples/dyablo_hydro.py        # the target script (already moved here from core/src/main/)
  tests/                          # pytest
```

Splitting the binding sources into several files lets them compile in parallel; each one includes heavy Kokkos and `ForeachCell` headers.

The package is named `dyablo` (lowercase, as Python convention recommends). The script does `import dyablo` and uses `dyablo.<Name>` everywhere. The compiled part is the private submodule `dyablo._dyablo`, re-exported by `dyablo/__init__.py`.

### 6.3 Superbuild (top-level `CMakeLists.txt`)

The superbuild forwards no variables by default,add forwarding for the option to enable the bindings that you will add to `core/CMakeLists.txt`. Add the option and forward the interpreter, so that a venv or conda Python chosen at the top level is the one the module is built for:

### 6.4 `core/CMakeLists.txt`

Add `option (DYABLO_ENABLE_PYTHON "Build Python bindings" OFF)`. After `add_subdirectory(src)`, add `if (DYABLO_ENABLE_PYTHON) add_subdirectory(python) endif()`.

### 6.5 `core/python/CMakeLists.txt`

Compile all the nanobind modules, be careful about pitfalls described in 5. Add Optional .pyi stubs for IDE autocompletion, make it an option since it could mess with CUDA builds.

Notes:
- `dyablo_core` exposes `core/src` as a public include directory, so `#include "main/Main_utils.h"` works.
- `dyablo_plugins` must stay a dependency: the factory `init()` functions call `load_dyablo_plugins_lib()`, defined in `libdyablo_plugins.so`.
- No install step is needed. CMake sets the build-tree library search path (RPATH) to `build/dyablo/src`.

**Running:**
```bash
PYTHONPATH=build/dyablo/python mpirun -np 2 python3 core/python/examples/dyablo_hydro.py test_blast_2D_block.ini
```

---

## 8. Tests and acceptance

### 8.1 Milestones

1. **Build setup only:** submodule, CMake changes, `module.cpp` with an empty `NB_MODULE`, and `dyablo/__init__.py`. Must build with OpenMP (`build/`) and in a CUDA build (`build_nvcc/`), and `import dyablo` must work.
2. **Bindings, in the order the script uses them:** Session/MpiComm, ConfigMap, Context (+Params, UserData, AMRmesh, Timers), ScalarSimulationData, factories and base classes, AMR_cycle, ghost communicator and `communicate_ghosts`.
3. **Tests and CI** (below).

### 8.2 Unit tests (pytest, `core/python/tests/`)

Register them with ctest when `DYABLO_ENABLE_UNIT_TESTING` is on:
- `add_test(NAME python_bindings COMMAND ${Python_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/tests)`, with `set_tests_properties(... ENVIRONMENT PYTHONPATH=${DYABLO_PYTHON_BUILD_DIR})`;
- a `_MPI` variant through `${MPIEXEC_EXECUTABLE} -np 2`, like `dyablo_add_test` in `core/unit_test/CMakeLists.txt`.

Use **one session-wide pytest fixture** for `dyablo.Session`, since only one session is allowed per process. Minimum tests:
- `import dyablo` has no side effects: MPI and Kokkos are not initialized.
- `HyperbolicUpdateFactory.get_available_ids()` is non-empty, which guards §5.1. Same for the other factories.
- `make_instance("none", dy, cm)` returns `None`; an unknown id raises an exception.
- `Session([... , "--kokkos-num-threads=2", "file.ini"]).argv` no longer contains the Kokkos argument, and `sys.argv` is unchanged.
- `ConfigMap.getValue` with each type in §4.3. Defaults appear in `output()`.
- `ScalarSimulationData`:
  - `set` on an existing `int` key keeps it an `int`, and on a `real_t` key keeps it a `real_t`;
  - `get` with the wrong type raises;
  - `str()` matches the C++ `print()` format.

### 8.3 Acceptance test (identical output to the C++ hydro main)

Use `build/dyablo/bin/test_blast_2D_block.ini`, changed so the mesh changes often:
- under `[run]`: `nstepmax=60`, `enable_output=false`, `enable_checkpoint=false`;
- under `[amr]`: `cycle_frequency=1`, `load_balancing_frequency=5`.

Run both versions in separate directories:

```bash
OMP_NUM_THREADS=2 mpirun -np 2 build/dyablo/bin/dyablo --main=hydro test.ini > cpp.log
OMP_NUM_THREADS=2 PYTHONPATH=build/dyablo/python mpirun -np 2 python3 core/python/examples/dyablo_hydro.py test.ini > py.log
diff <(grep '^scalar_data' cpp.log) <(grep '^scalar_data' py.log)    # must be empty
```

This works only if `str(ScalarSimulationData)` matches `MultiTypeMap::print()` (§4.6). Also compare the generated `last.ini` files; they should list the same keys.

Also add a validated physics case: Sod 2D run with the Python main, checked with `build/dyablo/bin/validate_sod.py test_sod_2D_main.xmf 1e-2 sod.png`, as `.gitlab-ci/run_and_verify_all.sh` does for the C++ main.

### 8.4 CI

- Add `-DDYABLO_ENABLE_PYTHON=ON` to `.gitlab-ci/build-openmp.sh`, and later to the CUDA build.
- Check that the Docker image (`.gitlab-ci/Dockerfile`) has `python3-dev` and `python3-pytest`. It already installs `python3-pybind11`, which is not needed.

---

## 9. Future work: constraints the current design must respect

- **Field arrays in Python.**
  - Export a field as an `nb::ndarray` slice of the shared view, without copying (possibly through DLPack: NumPy on OpenMP builds, CuPy/PyTorch on CUDA builds)
  - Arrays must be **short-lived**: give them out inside a `with U.arrays([...]) as a:` block and invalidate them on exit. `new_fields`, `adapt`, `loadBalance` and `backup_and_realloc` reallocate the view, and `move_field` remaps slots.
  - `Kokkos::fence()` before handing arrays to Python, and synchronize again before C++ reads them; Kokkos and CuPy use different CUDA streams.
  - Exchange ghosts after Python writes.
- **Initial conditions in Python.** Exemple of a use case:
`AnalyticalFormula::value()` runs per cell inside a `KOKKOS_LAMBDA`. Python can't run on the GPU, and calling it per cell on CPU threads would serialize on the GIL or deadlock. Instead, call Python **once per fill on whole arrays**:
  - a C++ kernel writes cell centers and sizes into temporary views;
  - those are exported to Python, the user's function (written with an `xp` = NumPy or CuPy namespace) returns the field arrays, and C++ copies them into `U`;
  - the level-by-level refinement loop of `InitialConditions_analytical` stays unchanged.
- **JIT-compiled plugins.** Plan: generate `.cpp` files with template specializations, compile them with the original CMake configuration, then `dlopen` them.
  - They need **no binding code**: they are returned through the factories as an already-bound base class.
  - Never `dlclose` a JIT library; object vtables live in it.
  - Compile on one rank, add a barrier, then load on every rank.
- **pykokkos: avoid.** It brings its own Kokkos and calls `Kokkos::initialize()` without arguments at `import pykokkos`, plus `finalize` at Python exit. Both clash with `DyabloSession`. It also requires contiguous arrays (`from_array`), while a Dyablo field is a strided slice.
- **Signal handling (Ctrl+C):** still a `#TODO` in the script. The C++ version uses `InterruptHandler(SIGINT)` plus an `MPI_Allreduce(LOR)` of the "interrupted" flag every step (`DyabloMain_hydro.cpp`).
- **Code units:** still a `#TODO` in the script. If added later, put the `[units]` parsing into a `Main_utils.h` helper shared by both C++ mains and Python.
This will require to map the C++ Units that have compile-time uniformity verification to python objects. Dyablo already uses LLNL units that already have a python binding, this is what will probably be used in python.

