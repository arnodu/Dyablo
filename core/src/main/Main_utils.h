#pragma once

#include <string>

#include "ScalarSimulationData.h"

namespace dyablo{

/***
 * Triggers when variable <var> has increased more than <interval> since last trigger
 * (last trigger is rounded to a multiple of <interval> to avoid drifting)
 ***/ 
template< typename T >
struct Interval_trigger
{
private:
  std::string var;
  bool enabled = false;
  T interval;
  T last_trigger;

public:
  Interval_trigger() = default;
  Interval_trigger(const Interval_trigger&) = default;
  Interval_trigger& operator=(const Interval_trigger&) = default;
    
  Interval_trigger( const std::string& var, T interval, const ScalarSimulationData& scalar_data  )
    : var(var),
      enabled( interval > 0 ),
      interval(interval),
      last_trigger( std::floor(scalar_data.get<T>(var)/interval) * interval )
  {}

  bool trigger( const ScalarSimulationData& scalar_data )
  {
    if( !enabled )
      return false;

    T val = scalar_data.get<T>(var);
    if( val - last_trigger >= interval )
    {
      last_trigger = std::floor(val/interval) * interval;
      return true;
    }
    else 
      return false;
  }
};

} //namespace dyablo


#include "utils/monitoring/Timers.h"
#include "amr/AMRmesh.h"
#include "foreach_cell/ForeachCell.h"
#include "user_data/UserData.h"
#include "mpi/GhostCommunicator.h"
#include "DyabloSession.hpp"

namespace dyablo{

struct DyabloContext_Params
{
  AMRmesh::Parameters amr_params;
  ForeachCell::Params foreach_cell_params;
  ForeachParticle::Params foreach_particle_params;
};

class DyabloContext
{
public:
  Timers timers;
  AMRmesh amr_mesh;
  ForeachCell foreach_cell;
  ForeachParticle foreach_particle;
  UserData user_data;
  std::map<std::tuple<int, bool>, GhostCommunicator> ghost_comms;
  int ghost_comms_epoch = -1; // amr_mesh epoch when ghost_comms were created

public:
  using Params = DyabloContext_Params;

  static Params parse_parameters(ConfigMap& configMap)
  {
    return DyabloContext_Params
    {
      .amr_params = AMRmesh::parse_parameters(configMap),
      .foreach_cell_params = ForeachCell::parse_parameters(configMap),
      .foreach_particle_params = ForeachParticle::parse_parameters(configMap),
    };
  }

  DyabloContext( const Params& p )
    : amr_mesh( p.amr_params ),
      foreach_cell( amr_mesh, p.foreach_cell_params ),
      foreach_particle( amr_mesh, p.foreach_particle_params ),
      user_data( foreach_cell, foreach_particle )
  {}

  GhostCommunicator& get_ghost_comm(int nb_ghosts, bool intermediates = false)
  {
    // GhostCommunicators are built from the current mesh : discard them when mesh has changed
    if( ghost_comms_epoch != amr_mesh.getEpoch() )
    {
      clear_ghost_comm();
    }

    auto key = std::make_tuple(nb_ghosts, intermediates);
    if( !ghost_comms.contains( key ) )
    {
      MpiComm& mpi_comm = GlobalMpiSession::get_comm_world();
      ghost_comms.insert( std::make_pair(key, GhostCommunicator(amr_mesh, user_data.getShape(), nb_ghosts, intermediates, mpi_comm)));
    }
    return ghost_comms.at(key);
  }

  void clear_ghost_comm()
  {
    ghost_comms.clear();
    ghost_comms_epoch = amr_mesh.getEpoch();
  }
};

/**
 * Create a plugin from Factory_t with the same argument order as the Python bindings :
 * Factory_t::make_instance( id, configMap, ctx.foreach_cell, ctx.timers, extra... )
 **/
template< typename Factory_t, typename... Extra >
auto make_instance( const std::string& id, DyabloContext& ctx, ConfigMap& configMap, Extra&&... extra )
{
  return Factory_t::make_instance( id, configMap, ctx.foreach_cell, ctx.timers, std::forward<Extra>(extra)... );
}

} //namespace dyablo


#include "user_data/UserData.h"
#include "user_data/FieldAccessor.h"

namespace dyablo{

template<typename GhostComm_t>
void communicate_ghosts( const GhostComm_t& ghost_comm, const UserData& U, std::vector< std::string > exchange_vars)
{
  std::vector<UserData::FieldAccessor::FieldInfo> field_info;
  int nvars = (int)exchange_vars.size();
  for(int i=0; i<nvars; i++)
    field_info.push_back( {exchange_vars[i],i} );
  auto Uexchange = U.getAccessor(field_info);
  ghost_comm.exchange_ghosts( Uexchange );
};

} //namespace dyablo

#include "refine_condition/RefineCondition.h"
#include "amr/MapUserData.h"

namespace dyablo{

class AMR_cycle
{
private:
  DyabloContext& ctx;
  std::unique_ptr<RefineCondition> refine_condition; 
  std::unique_ptr<MapUserData> mapUserData;

public:
  AMR_cycle( DyabloContext& ctx, std::unique_ptr<RefineCondition>&& refine_condition, std::unique_ptr<MapUserData>&& mapUserData )
    : ctx(ctx),
      refine_condition(std::move(refine_condition)),
      mapUserData(std::move(mapUserData))
  { }

  AMR_cycle( DyabloContext& ctx, const std::string& refine_condition_id, const std::string& mapUserData_id, ConfigMap& configMap )
  : AMR_cycle( ctx,
      RefineConditionFactory::make_instance(refine_condition_id,configMap,ctx.foreach_cell,ctx.timers),
      MapUserDataFactory::make_instance(mapUserData_id,configMap,ctx.foreach_cell,ctx.timers) 
    )
  {}

  void adapt(UserData& U, ScalarSimulationData& scalar_data)
  {
    Timers& timers = ctx.timers;

    timers.get("AMR").start();

    timers.get("MPI ghosts").start();
    std::vector<std::string> all_fields;
    for (auto field : U.getEnabledFields())
      all_fields.push_back(field);
    communicate_ghosts( ctx.get_ghost_comm(2), U, all_fields );
    timers.get("MPI ghosts").stop();

    timers.get("AMR: Mark cells").start();
    refine_condition->mark_cells( U, scalar_data );
    timers.get("AMR: Mark cells").stop();

    // Backup old mesh
    mapUserData->save_old_mesh(U);

    ctx.clear_ghost_comm();

    timers.get("AMR: adapt").start();
    // 1. adapt mesh with mapper enabled
    ctx.amr_mesh.adapt();
    // Verify that adapt() doesn't need another iteration (expensive : only debug)
    timers.get("AMR: adapt").stop();

    // Resize and fill U with copied/interpolated/extrapolated data
    timers.get("AMR: remap userdata").start();
    mapUserData->remap(U);
    
    timers.get("AMR: remap userdata").stop();

    U.distributeAllParticles();

    timers.get("AMR").stop();
  }
};

} //namespace dyablo
