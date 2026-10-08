#include "main/DyabloMain_base.h"

#include "DyabloSession.hpp"
#include "misc/Dyablo_assert.h"
#include "misc/RegisteringFactory.h"

#include "utils/config/ConfigMap.h"
#include "utils/monitoring/Timers.h"
#include "ScalarSimulationData.h"
#include "amr/AMRmesh.h"
#include "foreach_cell/ForeachCell.h"

#include "compute_dt/Compute_dt.h"
#include "refine_condition/RefineCondition.h"
#include "init/InitialConditions.h"
#include "io/IOManager.h"
#include "hyperbolic/HyperbolicUpdate.h"
#include "amr/MapUserData.h"
#include "user_data/UserData.h"
#include "user_data/FieldAccessor.h"
#include "mpi/GhostCommunicator.h"
#include "utils/misc/InterruptHandler.h"
#include "main/Main_utils.h"

namespace dyablo {

class DyabloMain_hydro 
 : public DyabloMain
{
public:
    DyabloMain_hydro(){};
    ~DyabloMain_hydro(){};
    int main( int argc, char* argv[] );
};

/***
 * Contains information to determine is specific operations must be executed or not at each timestep
 * ( output, checkpoint, end, ... )
 ***/
class IterationHandler
{
public:
  Interval_trigger<int> output_frequency, checkpoint_frequency;
  std::string output_slice_var;
  Interval_trigger<real_t> output_timeslice, checkpoint_timeslice;
  Interval_trigger<int> loadbalance_frequency, amr_frequency;

  bool output_first_iter = true;

  int iter_end; // max iteration count (negative => ignored)
  real_t t_end; // End value for selected scalar_data variable t_end_var
  bool use_t_end; // enable/disable termination when end value is attaigned (default on t_end is positive, but can be overriden )
  real_t t_end_epsilon = 0;

  IterationHandler(ConfigMap& configMap, const ScalarSimulationData& scalar_data )
  : output_frequency     ( "iter", configMap.getValue<int>("run", "output_frequency",       -1), scalar_data ),
    checkpoint_frequency    ( "iter", configMap.getValue<int>("run", "checkpoint_frequency",   -1), scalar_data ),
    loadbalance_frequency( "iter", configMap.getValue<int>("amr", "load_balancing_frequency",1000), scalar_data ),
    amr_frequency        ( "iter", configMap.getValue<int>("amr", "cycle_frequency",         1), scalar_data),
    iter_end             ( configMap.getValue<int>("run", "nstepmax",                1000) ),
    t_end                ( configMap.getValue<real_t>("run", "tEnd", 0.0) ),
    use_t_end            ( configMap.getValue<bool>("run", "use_tEnd", t_end > 0) )
  {
    // Translate output/checkpoint_expslice into 
    if( configMap.hasValue("run", "output_expslice") || configMap.hasValue("run", "checkpoint_expslice")  )
    {
      real_t output_expslice = configMap.getValue<real_t>("run", "output_expslice", -1);
      real_t checkpoint_expslice = configMap.getValue<real_t>("run", "checkpoint_expslice", -1);
      if( output_expslice > 0 || checkpoint_expslice > 0)
      {
        std::string slice_var = configMap.getValue<std::string>("run", "output_slice_var", "aexp");
        if( slice_var != "aexp" )
          std::cout << "WARNING : run/checkpoint_expslice is set but run/output_slice_var != aexp. output/checkpoint_expslice ignored" << std::endl;
        else
        {
          real_t output_timeslice = configMap.getValue<real_t>("run", "output_timeslice", output_expslice);
          if( output_timeslice != output_expslice )
            std::cout << "WARNING : output_expslice ("<<output_expslice<<") is set but run/output_timeslice was already set to a different value. Using run/output_timeslice = " << output_timeslice << std::endl;
        
          real_t checkpoint_timeslice = configMap.getValue<real_t>("run", "checkpoint_timeslice", checkpoint_expslice);
          if( checkpoint_timeslice != checkpoint_expslice )
            std::cout << "WARNING : checkpoint_expslice ("<<checkpoint_expslice<<") is set but run/checkpoint_timeslice was already set to a different value. Using run/checkpoint_timeslice = " << checkpoint_timeslice << std::endl;
        }
      }
    }
    this->output_slice_var = configMap.getValue<std::string>("run", "output_slice_var", "time");
    this->output_timeslice     = Interval_trigger(output_slice_var, configMap.getValue<real_t>("run", "output_timeslice", -1), scalar_data);
    this->checkpoint_timeslice = Interval_trigger(output_slice_var, configMap.getValue<real_t>("run", "checkpoint_timeslice", -1), scalar_data);
  }

  /// return true if end of simulation
  bool stop_criterion( const ScalarSimulationData& scalar_data )
  {
    int iter = scalar_data.get<int>("iter");
    real_t time = scalar_data.get<real_t>("time");

    bool stop_iter = iter_end > 0 && iter >= iter_end;
    bool stop_time = use_t_end    && time >= t_end - t_end_epsilon;

    return stop_iter || stop_time;
  }

  /// return true if snapshot output should be executed at this timestep
  bool output_trigger( const ScalarSimulationData& scalar_data )
  {
    // Always output first iteration
    bool first_iter = output_first_iter;
    output_first_iter = false;
    // Output at fixed frequency set by 'm_output_frequency'
    bool frequency_trigger = output_frequency.trigger( scalar_data );
    bool timeslice_trigger = output_timeslice.trigger( scalar_data );

    return first_iter || frequency_trigger || timeslice_trigger;
  }

  /// return true if checkpoint output should be executed at this timestep
  bool checkpoint_trigger( const ScalarSimulationData& scalar_data )
  {
    // Output at fixed frequency set by 'm_output_frequency'
    bool frequency_trigger = checkpoint_frequency.trigger( scalar_data );
    bool timeslice_trigger = checkpoint_timeslice.trigger( scalar_data );

    return frequency_trigger || timeslice_trigger;
  }

  /// return true if amr cycle should be executed at this timestep
  bool amr_cycle_trigger( const ScalarSimulationData& scalar_data )
  {
    return amr_frequency.trigger(scalar_data);
  }

  /// return true if loadbalancing should be executed at this timestep
  bool loadbalance_trigger( const ScalarSimulationData& scalar_data )
  {
    return loadbalance_frequency.trigger(scalar_data);
  }

  /// Correct dt value to avoid overshooting t_end
  void correct_dt_end( ScalarSimulationData& scalar_data )
  {
    if( use_t_end )
    {
      real_t time = scalar_data.get<real_t>("time");
      if (use_t_end && time + scalar_data.get<real_t>("dt") > t_end)
          scalar_data.get<real_t>("dt") = t_end - time;
    }
  }

  /// Apply defore going to next iteration
  void next_iter( ScalarSimulationData& scalar_data )
  {
    scalar_data.get<int>("iter")++;
    scalar_data.get<real_t>("time")+=scalar_data.get<real_t>("dt");
  }
};


int DyabloMain_hydro::main(int argc, char *argv[])
{
  using namespace dyablo;
  DyabloSession mpi_session(argc, argv);

  if( argc < 2 )
  {
    std::cout << "Error : no input file" << std::endl;
    std::cout << "Usage:" << std::endl;
    std::cout << "  ./dyablo [--kokkos-***=*] input_file.ini" << std::endl;
    return EXIT_FAILURE;
  }

  /*
   * read parameter file and initialize a ConfigMap object
   */
  std::string input_file = std::string(argv[1]);
  ConfigMap configMap = ConfigMap::broadcast_parameters(input_file);
  if( configMap.hasValue("units","time") )
  { // Set code units
    auto unit_time = configMap.getValue<Units::Time>("units", "time");
    auto unit_length = configMap.getValue<Units::Length>("units", "length");
    Units::Mass unit_mass = Units::kg();
    DYABLO_ASSERT_HOST_RELEASE( !(configMap.hasValue("units","mass") && configMap.hasValue("units","density")), "Parsing units in .ini : cannot set code density and mass et the same time" );
    if( configMap.hasValue("units","density") )
    {
      auto unit_density = configMap.getValue<Units::Density>("units", "density");
      unit_mass = unit_density * unit_length.pow<3>();
    }
    else
    {
      unit_mass = configMap.getValue<Units::Mass>("units", "mass");
    }
    
    Units::code_units_init( Units::UnitSystem(
        unit_time,
        unit_length,
        unit_mass
      ));
  }

  /////////////////////////////////////////
  // Initialize Simulation
  

  DyabloContext ctx( DyabloContext::Params
  {
    .amr_params = AMRmesh::parse_parameters(configMap),
    .foreach_cell_params = ForeachCell::parse_parameters(configMap),
    .foreach_particle_params = ForeachParticle::parse_parameters(configMap),
  });

  Timers& timers = ctx.timers;
  timers.get("Init").start();
  
  std::shared_ptr<AMRmesh> m_amr_mesh(&ctx.amr_mesh);  
  ForeachCell& m_foreach_cell = ctx.foreach_cell;
  UserData& U = ctx.user_data;
  
  timers.get("initial_conditions").start();
  std::vector<std::string> initial_conditions_ids = configMap.getValue<std::vector<std::string>>("run", "initial_conditions");
  for( std::string init_name : initial_conditions_ids )
  {
    std::unique_ptr<InitialConditions> initial_conditions =
      InitialConditionsFactory::make_instance(init_name, 
        configMap,
        m_foreach_cell,
        timers);
    initial_conditions->init( U );
  } 
  timers.get("initial_conditions").stop();

  // Set default value for ndim
  configMap.getValue<int>("mesh", "ndim", 3);
  int m_iter_start = configMap.getValue<int>("run", "iter_start", 0);
  
  // Set Starting values for ScalarData
  ScalarSimulationData m_scalar_data;
  m_scalar_data.set("iter", m_iter_start);
  {
    real_t t0 = configMap.getValue<real_t>("run", "tStart", 0);
    m_scalar_data.set("time", t0);
  }

  std::string godunov_updater_id = configMap.getValue<std::string>("hydro", "update", "HydroUpdate_hancock");
  auto godunov_updater = HyperbolicUpdateFactory::make_instance( godunov_updater_id,
      configMap,
      m_foreach_cell,
      timers
    );
  DYABLO_ASSERT_HOST_RELEASE(godunov_updater, "Hydro Update not set");

  std::string mapUserData_id = configMap.getValue<std::string>("amr", "remap", "MapUserData_mean");
  auto mapUserData = MapUserDataFactory::make_instance( mapUserData_id,
      configMap,
      m_foreach_cell,
      timers
    );

  std::unique_ptr<dyablo::IOManager> io_manager;
  std::string iomanager_id = configMap.getValue<std::string>("output", "backend", "IOManager_hdf5");
  bool m_enable_output = configMap.getValue<bool>("run", "enable_output", true);
  if( m_enable_output )
  {
    io_manager = IOManagerFactory::make_instance( iomanager_id,
      configMap,
      m_foreach_cell,
      timers
    );
  }

  std::unique_ptr<dyablo::IOManager> io_manager_checkpoint;
  std::string iomanager_checkpoint_id = configMap.getValue<std::string>("output", "checkpoint", "IOManager_checkpoint");
  bool m_enable_checkpoint = configMap.getValue<bool>("run", "enable_checkpoint", true);
  if( m_enable_checkpoint )
  {
    io_manager_checkpoint = IOManagerFactory::make_instance( iomanager_checkpoint_id,
      configMap,
      m_foreach_cell,
      timers
    );
  }

  std::vector<std::unique_ptr<Compute_dt>> compute_dt;
  std::vector<std::string> compute_dt_ids = configMap.getValue<std::vector<std::string>>("dt", "dt_kernel", {"Compute_dt_hydro"});
  DYABLO_ASSERT_HOST_RELEASE(compute_dt_ids.size() > 0, "dt_kernel should not be empty !");
  for (auto compute_dt_id: compute_dt_ids) {
    compute_dt.push_back(Compute_dtFactory::make_instance( compute_dt_id,
      configMap,
      m_foreach_cell, 
      timers
    ));
  }
  m_scalar_data.set<real_t>("dt", 1.0); // Setting initial value for dt

  std::string refine_condition_id = configMap.getValue<std::string>("amr", "markers_kernel", "RefineCondition_second_derivative_error");
  auto refine_condition = RefineConditionFactory::make_instance( refine_condition_id,
    configMap,
    m_foreach_cell,
    timers
  );

  MpiComm m_communicator = GlobalMpiSession::get_comm_world();
  int rank = m_communicator.MPI_Comm_rank();
  if (rank==0) {
    std::cout << "##########################" << "\n";
    std::cout << "Godunov updater    : " << godunov_updater_id << std::endl;
    std::cout << "IO Manager         : " << iomanager_id << std::endl;
    std::cout << "Initial conditions : " ;
      for( const std::string& id : initial_conditions_ids )
        std::cout << "`" << id << "` ";
    std::cout << std::endl;
    std::cout << "Refine condition   : " << refine_condition_id << std::endl;
    std::cout << "Compute dt         : "; 
      for( const std::string& id : compute_dt_ids )
        std::cout << "`" << id << "` ";
      std::cout << std::endl;
    std::cout << "##########################" << std::endl;
  }

  int m_nlog = configMap.getValue<int>("run", "nlog", 10);
  int m_loadbalance_coherent_levels = configMap.getValue<int>("amr", "loadbalance_coherent_levels", 3);
  std::unique_ptr<IterationHandler> m_iteration_handler = std::make_unique<IterationHandler>(configMap, m_scalar_data);


  // Write last.ini : don't modify ConfigMap after this point
  configMap.lock();
  std::ofstream out_ini("last.ini" );
  configMap.output( out_ini );

  timers.get("Init").stop();
  // End Init
  /////////////////////////////////////////

  /////////////////////////////////////////
  // Timeloop
  
  // Stop simulation when recieving SIGINT 
  // NOTE : mpirun catches SIGINT and forwards SIGTERM to child process
  // NOTE : scancel sends SIGTERM by default, you can use 'scancel -s INT'
  InterruptHandler interrupt_handler(SIGINT);
  bool finished = false;
  while( !finished )
  {
    timers.get("TimeLoop").start();
    /////////////////////////////////////////
    // TimeLoop Step
    {
      // Write output files
      {
        timers.get("outputs").start();
        if( m_enable_output && m_iteration_handler->output_trigger(m_scalar_data) )
        {
          int rank = m_communicator.MPI_Comm_rank();
          if( rank == 0 )
          {
            std::cout << "Output: "; 
            m_scalar_data.print();
          }
          io_manager->save_snapshot(U, m_scalar_data);
        }
        timers.get("outputs").stop();
      }

      // Write checkpoint
      {
        timers.get("checkpoint").start();
        if( m_enable_checkpoint && m_iteration_handler->checkpoint_trigger(m_scalar_data) )
        {
          int rank = m_communicator.MPI_Comm_rank();
          if( rank == 0 )
          {
            std::cout << "Checkpoint: "; 
            m_scalar_data.print();
          }
          io_manager_checkpoint->save_snapshot(U, m_scalar_data);
        }
        timers.get("checkpoint").stop();
      }

      // Compute new dt
      {
        timers.get("dt").start();
        // Getting the smallest timestep according to all the given kernels
        real_t dt = std::numeric_limits<real_t>::max();
        for (auto &dt_kernel: compute_dt) {
          dt_kernel->compute_dt( U, m_scalar_data );
          const real_t loc_dt = m_scalar_data.get<real_t>("dt");
          dt = std::min(dt, loc_dt);
        }

        m_scalar_data.set("dt", dt);

        // correct dt if end of simulation
        m_iteration_handler->correct_dt_end(m_scalar_data);     
        
        timers.get("dt").stop();
      }

      // Log iteration    
      { // Todo make a logger
        int rank = m_communicator.MPI_Comm_rank();
        if( m_scalar_data.get<int>("iter") % m_nlog == 0 )
        {
          if( rank == 0 )
            m_scalar_data.print();

          uint32_t nbOcts = m_amr_mesh->getNumOctants();
          uint32_t nbGhosts = m_amr_mesh->getNumGhosts();
          std::cout << "Mesh - rank " << rank << " octs : " << nbOcts << " (" << nbGhosts << ")" << std::endl;
        }
      }

      int ghost_count;
      {
        int hydro_ghost_count;      
        if( godunov_updater_id.find("oneneighbor") != std::string::npos )
          hydro_ghost_count = 2; // Could be 1 but other kernels may need 2
        else if( godunov_updater_id.find("hancock") != std::string::npos )
          hydro_ghost_count = 4;
        else
          hydro_ghost_count = 2;

        ghost_count = std::min( {U.getShape().bx, U.getShape().by, (uint32_t)hydro_ghost_count} );
      }
      GhostCommunicator ghost_comm(*m_amr_mesh, U.getShape(), ghost_count, false, m_communicator);
      auto communicate_ghosts = [&](std::vector< std::string > exchange_vars)
      {
        std::vector<UserData::FieldAccessor::FieldInfo> field_info;
        int nvars = exchange_vars.size();
        for(int i=0; i<nvars; i++)
          field_info.push_back( {exchange_vars[i],i} );
        auto Uexchange = U.getAccessor(field_info);
        ghost_comm.exchange_ghosts( Uexchange );
      };

      timers.get("MPI ghosts").start();
      communicate_ghosts( {"rho","e_tot","rho_vx","rho_vy","rho_vz"} );
      timers.get("MPI ghosts").stop();

      U.new_fields({"rho_next", "e_tot_next", "rho_vx_next", "rho_vy_next", "rho_vz_next"});    
      godunov_updater->update( U, m_scalar_data );
      U.move_field( "rho", "rho_next" ); 
      U.move_field( "e_tot", "e_tot_next" ); 
      U.move_field( "rho_vx", "rho_vx_next" ); 
      U.move_field( "rho_vy", "rho_vy_next" ); 
      U.move_field( "rho_vz", "rho_vz_next" );

      m_iteration_handler->next_iter(m_scalar_data);

      // AMR cycle
      {
        if( m_iteration_handler->amr_cycle_trigger(m_scalar_data) )
        {
          timers.get("AMR").start();

          timers.get("MPI ghosts").start();
          std::vector<std::string> all_fields;
          for (auto field : U.getEnabledFields())
            all_fields.push_back(field);
          communicate_ghosts( all_fields );
          timers.get("MPI ghosts").stop();

          timers.get("AMR: Mark cells").start();
          refine_condition->mark_cells( U, m_scalar_data );
          timers.get("AMR: Mark cells").stop();

          // Backup old mesh
          mapUserData->save_old_mesh(U);

          timers.get("AMR: adapt").start();
          // 1. adapt mesh with mapper enabled
          m_amr_mesh->adapt();
          // Verify that adapt() doesn't need another iteration (expensive : only debug)
          timers.get("AMR: adapt").stop();

          // Resize and fill U with copied/interpolated/extrapolated data
          timers.get("AMR: remap userdata").start();
          mapUserData->remap(U);
          
          timers.get("AMR: remap userdata").stop();

          U.distributeAllParticles();

          timers.get("AMR").stop();
        }
      }

      //Load Balancing
      {
        if( m_iteration_handler->loadbalance_trigger(m_scalar_data)  )
        {
          timers.get("AMR: load-balance").start();

          m_amr_mesh->loadBalance_userdata(m_loadbalance_coherent_levels, U);
          U.distributeAllParticles();

          timers.get("AMR: load-balance").stop();
        }
      } 
    }
    // End TimeLoop Step
    /////////////////////////////////////////  
    timers.get("TimeLoop").stop();
    int any_interrupted;
    int interrupted = interrupt_handler.interrupted();
    m_communicator.MPI_Allreduce(&interrupted, &any_interrupted, 1, MpiComm::MPI_Op_t::LOR);
    finished = m_iteration_handler->stop_criterion( m_scalar_data ) || any_interrupted;
  }

  // End TimeLoop
  ///////////////////////////////////////// 

  return EXIT_SUCCESS;

} // end main

} //namespace dyablo 

FACTORY_REGISTER(dyablo::DyabloMainFactory, dyablo::DyabloMain_hydro, "legacy");