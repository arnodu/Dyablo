#####################################################################
# Python bindings for Dyablo (nanobind extension module)
#
# Builds the `dyablo` python package in ${DYABLO_PYTHON_BUILD_DIR} :
#   dyablo/__init__.py   (copied from core/python/dyablo)
#   dyablo/_dyablo.*.so  (compiled bindings)
#   dyablo/_dyablo.pyi   (optional stubs, DYABLO_PYTHON_STUBS)
#
# Usage :
#   PYTHONPATH=build/dyablo/python mpirun -np 2 python3 core/python/examples/dyablo_hydro.py input.ini
#
# Bindings are compiled inside the Dyablo project on purpose : they need the same
# compile definitions (DYABLO_USE_DOUBLE, DYABLO_USE_MPI, ...), compiler and Kokkos
# configuration as dyablo_core/dyablo_plugins.
#####################################################################

find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
message(STATUS "Dyablo python bindings built for ${Python_EXECUTABLE} (${Python_VERSION})")

FetchContent_Declare( nanobind_external
  SOURCE_DIR ${PROJECT_SOURCE_DIR}/../external/nanobind
  EXCLUDE_FROM_ALL
)
FetchContent_MakeAvailable(nanobind_external)

set(DYABLO_PYTHON_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR} CACHE INTERNAL "Directory to add to PYTHONPATH to import dyablo")
set(DYABLO_PYTHON_PACKAGE_DIR ${DYABLO_PYTHON_BUILD_DIR}/dyablo)

nanobind_add_module( _dyablo
  NOMINSIZE
  src/module.cpp
  src/bind_session.cpp
  src/bind_config.cpp
  src/bind_context.cpp
  src/bind_factories.cpp
  src/bind_main_utils.cpp
)
target_link_libraries( _dyablo PRIVATE
  dyablo_core
  # Factory init() functions call load_dyablo_plugins_lib() from libdyablo_plugins.so,
  # which also registers all the plugins (FACTORY_REGISTER) when loaded.
  # LINK_ONLY : don't inherit HDF5 compile definitions (they conflict with Python.h)
  $<LINK_ONLY:dyablo_plugins>
)
set_target_properties( _dyablo PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${DYABLO_PYTHON_PACKAGE_DIR}
  # nanobind_add_module() sets hidden visibility. Function-local statics in Dyablo
  # headers (factory registries in RegisteringFactory::get_constructs(), MpiComm::world(), ...)
  # must have default visibility, otherwise the module gets its own private (empty) copy
  # instead of sharing the one used by libdyablo_core/libdyablo_plugins.
  CXX_VISIBILITY_PRESET default
  VISIBILITY_INLINES_HIDDEN OFF
)

# Pure python part of the package
configure_file( dyablo/__init__.py ${DYABLO_PYTHON_PACKAGE_DIR}/__init__.py COPYONLY )

#####################################################################
# Stubs (.pyi) for IDE autocompletion
#####################################################################
# Stub generation imports the module at build time : disabled by default on GPU builds
if (Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL)
  set(DYABLO_PYTHON_STUBS_DEFAULT OFF)
else()
  set(DYABLO_PYTHON_STUBS_DEFAULT ON)
endif()
option(DYABLO_PYTHON_STUBS "Generate .pyi stubs for the dyablo python module" ${DYABLO_PYTHON_STUBS_DEFAULT})

if (DYABLO_PYTHON_STUBS)
  nanobind_add_stub( _dyablo_stub
    MODULE dyablo._dyablo
    OUTPUT ${DYABLO_PYTHON_PACKAGE_DIR}/_dyablo.pyi
    MARKER_FILE ${DYABLO_PYTHON_PACKAGE_DIR}/py.typed
    PYTHON_PATH ${DYABLO_PYTHON_BUILD_DIR}
    DEPENDS _dyablo ${DYABLO_PYTHON_PACKAGE_DIR}/__init__.py
  )
endif()

#####################################################################
# Tests (pytest)
#####################################################################
if (DYABLO_ENABLE_UNIT_TESTING)
  execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import pytest"
    RESULT_VARIABLE DYABLO_PYTEST_NOT_FOUND
    OUTPUT_QUIET ERROR_QUIET
  )
  if (DYABLO_PYTEST_NOT_FOUND)
    message(WARNING "pytest not found for ${Python_EXECUTABLE} : python binding tests are not registered in ctest")
  else()
    enable_testing()
    add_test(
      NAME python_bindings
      COMMAND ${Python_EXECUTABLE} -m pytest -p no:cacheprovider ${CMAKE_CURRENT_SOURCE_DIR}/tests
        --junitxml=${PROJECT_BINARY_DIR}/unit_test/gtest_reports/python_bindings.xml
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
    set_tests_properties(python_bindings PROPERTIES
      ENVIRONMENT "PYTHONPATH=${DYABLO_PYTHON_BUILD_DIR};OMP_NUM_THREADS=2"
    )
    if (DYABLO_USE_MPI)
      add_test(
        NAME python_bindings_MPI
        COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${Python_EXECUTABLE} -m pytest -p no:cacheprovider ${CMAKE_CURRENT_SOURCE_DIR}/tests
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
      )
      set_tests_properties(python_bindings_MPI PROPERTIES
        ENVIRONMENT "PYTHONPATH=${DYABLO_PYTHON_BUILD_DIR};OMP_NUM_THREADS=2"
      )
    endif()
  endif()
endif()
