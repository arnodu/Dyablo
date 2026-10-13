import Dyablo

import sys

real_t = float

# Initializes MPI and Kokkos, and removes Kokkos arguments from sys.argv (like DyabloSession(argc, argv) in C++)
mpi_session = Dyablo.DyabloSession(sys.argv)

if len(sys.argv) < 2:
  print( "Error : no input file" )
  print( "Usage:" )
  print( "  ./dyablo [--kokkos-***=*] input_file.ini" )
  sys.exit(1)

#####################################
# read parameter file and initialize a ConfigMap object

input_file = sys.argv[1]
configMap = Dyablo.ConfigMap.broadcast_parameters( input_file )

#####################################
# Initialize Simulation

dy_params = Dyablo.Context.parse_parameters(configMap)
dy = Dyablo.Context( dy_params )
U = dy.user_data
timers = dy.timers

timers.get("Init").start()

timers.get("initial_conditions").start()
initial_conditions_ids = configMap.getValue("run", "initial_conditions", type=list[str])
for init_name in initial_conditions_ids:
  initial_condition = Dyablo.InitialConditionsFactory.make_instance(dy, init_name)
  initial_condition.init(U)
timers.get("initial_conditions").stop()

# Set default value for ndim
configMap.getValue("mesh", "ndim", 3, type=int)
m_iter_start = configMap.getValue("run", "iter_start", 0, type=int)
t0 = configMap.getValue("run", "tStart", 0, type=real_t)

# Set Starting values for ScalarData
m_scalar_data = Dyablo.ScalarSimulationData ({
  "iter":m_iter_start,
  "time":t0,
  "dt":real_t(1.0)
})

godunov_updater_id = configMap.getValue("hydro", "update", "HydroUpdate_hancock", type=str)
godunov_updater = Dyablo.HyperbolicUpdateFactory.make_instance(dy, godunov_updater_id)
assert godunov_updater, "Hydro Update not set"

iomanager_id = configMap.getValue("output", "backend", "IOManager_hdf5", type=str)
m_enable_output = configMap.getValue("run", "enable_output", True, type=bool)
if m_enable_output:
  io_manager = Dyablo.IOManagerFactory.make_instance(dy, iomanager_id)
else:
  io_manager = None

iomanager_checkpoint_id = configMap.getValue("output", "checkpoint", "IOManager_checkpoint", type=str)
m_enable_checkpoint = configMap.getValue("run", "enable_checkpoint", True, type=bool)
if m_enable_checkpoint:
  io_manager_checkpoint = Dyablo.IOManagerFactory.make_instance(dy, iomanager_checkpoint_id)
else:
  io_manager_checkpoint = None

compute_dt = []
compute_dt_ids = configMap.getValue("dt", "dt_kernel", ["Compute_dt_hydro"], type=list[str])
assert len(compute_dt_ids) > 0, "dt_kernel should not be empty !"
for compute_dt_id in compute_dt_ids:
  compute_dt.append( Dyablo.Compute_dtFactory.make_instance(dy, compute_dt_id) )

refine_condition_id = configMap.getValue("amr", "markers_kernel", "RefineCondition_second_derivative_error", type=str)
mapUserData_id = configMap.getValue("amr", "remap", "MapUserData_mean", type=str)
amr_cycle = Dyablo.AMR_cycle( dy, refine_condition_id, mapUserData_id, configMap )

mpi_comm = dy.get_mpi_comm()
rank = mpi_comm.MPI_Comm_rank()
if rank==0:
  print( "##########################" )
  print( "Godunov updater    : " , godunov_updater_id )
  print( "IO Manager         : " , iomanager_id )
  print( "Initial conditions : " , " ".join( f"`{name}`" for name in initial_conditions_ids ) )
  print( "Refine condition   : " , refine_condition_id )
  print( "Compute dt         : " , " ".join( f"`{name}`" for name in compute_dt_ids ) )
  print( "##########################" )

m_nlog = configMap.getValue("run", "nlog", 10, type=int)
m_loadbalance_coherent_levels = configMap.getValue("amr", "loadbalance_coherent_levels", 3, type=int)
m_iteration_handler = Dyablo.IterationHandler(configMap, m_scalar_data)

# Write last.ini : don't modify ConfigMap after this point
configMap.lock()
with open( "last.ini", "w" ) as last_ini_f:
  configMap.output(last_ini_f)

timers.get("Init").stop()

# End Initialize
#####################################

#####################################
# Timeloop

#TODO signal handler
finished = False
while not finished :
  timers.get("TimeLoop").start()
  #####################################
  # Timeloop Step

  # Write output files
  timers.get("outputs").start()
  if io_manager and m_iteration_handler.output_trigger(m_scalar_data):
    if rank==0:
      print( "Output : ", m_scalar_data )
    io_manager.save_snapshot(U, m_scalar_data)
  timers.get("outputs").stop()

  # Write checkpoint
  timers.get("checkpoint").start()
  if io_manager_checkpoint and m_iteration_handler.checkpoint_trigger(m_scalar_data):
    if rank==0:
      print( "Checkpoint : ", m_scalar_data )
    io_manager_checkpoint.save_snapshot(U, m_scalar_data)
  timers.get("checkpoint").stop()

  # Compute new dt
  timers.get("dt").start()
  # Getting the smallest timestep according to all the given kernels
  dt = sys.float_info.max
  for dt_kernel in compute_dt:
    dt_kernel.compute_dt( U, m_scalar_data )
    loc_dt = m_scalar_data.get("dt", type=real_t)
    dt = min(dt, loc_dt)

  m_scalar_data.set("dt", dt)

  # correct dt if end of simulation
  m_iteration_handler.correct_dt_end(m_scalar_data)
  timers.get("dt").stop()

  # Log Iteration
  if m_scalar_data.get("iter", type=int) % m_nlog == 0:
    if rank == 0:
      print( m_scalar_data )

    nbOcts = dy.amr_mesh.getNumOctants()
    nbGhosts = dy.amr_mesh.getNumGhosts()
    print( f"Mesh - rank {rank} octs : {nbOcts} ({nbGhosts})" )

  if "oneneighbor" in godunov_updater_id:
    hydro_ghost_count = 2 # Could be 1 but other kernels may need 2
  elif "hancock" in godunov_updater_id:
    hydro_ghost_count = 4
  else:
    hydro_ghost_count = 2
  ghost_count = min( U.getShape().bx, U.getShape().by, hydro_ghost_count )

  def communicate_ghosts( exchange_vars ):
    Dyablo.communicate_ghosts( dy.get_ghost_comm(ghost_count), U, exchange_vars )

  timers.get("MPI ghosts").start()
  communicate_ghosts( ["rho","e_tot","rho_vx","rho_vy","rho_vz"] )
  timers.get("MPI ghosts").stop()

  U.new_fields(["rho_next", "e_tot_next", "rho_vx_next", "rho_vy_next", "rho_vz_next"])
  godunov_updater.update( U, m_scalar_data )
  U.move_field( "rho", "rho_next" )
  U.move_field( "e_tot", "e_tot_next" )
  U.move_field( "rho_vx", "rho_vx_next" )
  U.move_field( "rho_vy", "rho_vy_next" )
  U.move_field( "rho_vz", "rho_vz_next" )

  m_iteration_handler.next_iter(m_scalar_data)

  # AMR Cycle
  if m_iteration_handler.amr_cycle_trigger(m_scalar_data):
    amr_cycle.adapt(U, m_scalar_data)

  # Load Balancing
  if m_iteration_handler.loadbalance_trigger(m_scalar_data):
    timers.get("AMR: load-balance").start()
    dy.amr_mesh.loadBalance_userdata(m_loadbalance_coherent_levels, U)
    U.distributeAllParticles()
    timers.get("AMR: load-balance").stop()

  # End Timeloop Step
  #####################################
  timers.get("TimeLoop").stop()

  finished = m_iteration_handler.stop_criterion( m_scalar_data )

# End Timeloop
#####################################
