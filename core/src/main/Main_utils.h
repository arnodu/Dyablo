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

public:
  using Params = DyabloContext_Params;
  DyabloContext( const Params& p )
    : amr_mesh( p.amr_params ),
      foreach_cell( amr_mesh, p.foreach_cell_params ),
      foreach_particle( amr_mesh, p.foreach_particle_params ),
      user_data( foreach_cell, foreach_particle )
  {}
};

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
