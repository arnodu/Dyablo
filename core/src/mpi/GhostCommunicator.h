#pragma once

#include "amr/AMRmesh.h"

#include "GhostCommunicator_partial_blocks.h"

namespace dyablo {

template< typename Impl >
/***
 * Interface to implement for a GhostCommunicator
 ***/
class GhostCommunicator_impl : public Impl
{
public:
  /**
   * @param mesh AMR mesh to determline neighborhood
   * @param shape shape of the blocks in the arrays
   * @param ghost_count number for ghosts needed for stencil operations (this is a minimum, actual comms can recieve more ghosts)
   * @param mpi_comm you know what it is
   **/
  GhostCommunicator_impl( const AMRmesh& mesh, 
                          const ForeachCell::CellArray_global_ghosted::Shape_t& shape, 
                          int ghost_count,
                          bool intermediates = false, 
                          const MpiComm& mpi_comm = GlobalMpiSession::get_comm_world() )
  : Impl(mesh, shape, ghost_count, intermediates, mpi_comm)
  {}

  /// Number of ghost blocks (possibly partial blocks) for this mesh 
  uint32_t getNumGhosts() const
  {
    return Impl::getNumGhosts();
  }

  bool has_intermediates() const
  {
    return Impl::has_intermediates();
  }

  /**
   * Human readable name of the implementation and of the parameters that select the exchanged cells
   * (e.g. "GhostCommunicator_partial_blocks(intermediates=0, block=8x8x8, ghost_count=2)").
   * Communicators built from the same AMRmesh with the same unique_name() exchange the same cells.
   **/
  std::string unique_name() const
  {
    return Impl::unique_name();
  }

  using OctSubset = typename Impl::OctSubset;
  using Request_t = typename Impl::Request_t;

  /***
   * Send ghosts cells for the selected Fields in the accessor
   * Ghosts from other fields in UserData WILL NOT be modified
   * Cells at a distance greater than ghost_count from the local domain have undefined value
   * (they may be exchanged or not depending on the backend)
   * Pack/Unpack kernels are launched on DefaultExecutionSpace()
   * 
   * Request_t is used for non-blocking communications,
   * if ignored wait() is called right away
   * Between exchange_ghosts() and request.wait() :
   * - Don't launch kernels using ghosts
   * - Don't launch kernels modifying local cells
   * - Don't allocate/deallocate fields
   * (Launch dependant kernels on DefaultExecutionSpace())
   * All processes must start their communications (exchange_ghosts(), reduce_ghosts(), ...) in the same order.
   * They can be waited for in any order.
   ***/
  Request_t exchange_ghosts( const UserData::FieldAccessor& U ) const
  {
    return Impl::exchange_ghosts(U);
  }

  /***
   * Send ghosts cells for all fields in the CellArray
   * Cells at a distance greater than ghost_count from the local domain have undefined value
   * (they may be exchanged or not depending on the backend)
   * Non-blocking : same rules as exchange_ghosts( const UserData::FieldAccessor& )
   ***/
  Request_t exchange_ghosts( const ForeachCell::CellArray_global_ghosted& U ) const
  {
    return Impl::exchange_ghosts(U);
  }

  Request_t exchange_ghosts_subset( const UserData::FieldAccessor& U, const OctSubset& subset ) const
  {
    return Impl::exchange_ghosts_subset(U, subset);
  }


  /***
   * Reduce ghosts cells for the selected Fields in the accessor
   * BE SURE TO SET ALL YOUR GHOSTS TO ZERO TO AVOID ISSUES
   * 
   * Other fields from UserData WILL NOT be modified
   * Ghost Cells un neighboring blocks at a distance greater than ghost_count from 
   * the local domain may or may not be exchanged depending on the backend, be sure to set them to zero
   *
   * Non-blocking : same rules as exchange_ghosts regarding Request_t
   ***/
  Request_t reduce_ghosts( UserData::FieldAccessor& U ) const
  {
    return Impl::reduce_ghosts(U);
  }

  /// Non-blocking : same rules as reduce_ghosts( UserData::FieldAccessor& )
  Request_t reduce_ghosts( ForeachCell::CellArray_global_ghosted& U ) const
  {
    return Impl::reduce_ghosts(U);
  }

};

using GhostCommunicator = GhostCommunicator_partial_blocks;

}// namespace dyablo
