import os
import subprocess
import sys

import pytest

import dyablo


def test_import_has_no_side_effects():
  # Checked in a fresh interpreter : this process already opened the shared Session
  code = "import dyablo; s = dyablo._dyablo._initialization_status(); print(s['mpi'], s['kokkos'])"
  res = subprocess.run([sys.executable, "-c", code], env=os.environ, capture_output=True, text=True, check=True)
  assert res.stdout.split() == ["False", "False"]


def test_session_initializes_mpi_and_kokkos(session):
  status = dyablo._dyablo._initialization_status()
  assert status["kokkos"]


def test_session_argv(session):
  # Kokkos removed the argument it recognized
  assert session.argv == ["dyablo_pytest", "file.ini"]
  # Input list and sys.argv are not modified
  assert session.test_input_argv == session.test_input_argv_before
  assert sys.argv == session.test_sys_argv_before


def test_only_one_session(session):
  with pytest.raises(RuntimeError):
    dyablo.Session(["dyablo_pytest"])


def test_comm_world(session):
  comm = session.get_comm_world()
  size = comm.MPI_Comm_size()
  rank = comm.MPI_Comm_rank()
  assert size >= 1
  assert 0 <= rank < size
  comm.MPI_Barrier()
