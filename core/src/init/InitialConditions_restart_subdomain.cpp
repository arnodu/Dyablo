/**
 * Load a grid-aligned subdomain of a restart file (see core/bin/crop_restart.py to generate the .ini).
 *
 * The mesh of the current run defines the subdomain :
 *  - [restart] subdomain_level is the source level L at which the subdomain is aligned, [amr] coarse_oct_resolution_*
 *    the subdomain size in octants at level L and [restart] subdomain_origin_* its origin (same units)
 *  - source level L becomes [amr] level_min : every level is shifted by L - level_min. No interpolation,
 *    every new octant is a source octant
 *  - when [restart] slice_z_index is set, a 2D mesh is created from the plane of cells with index
 *    `slice_z_index` at source level `slice_level` (default : source level_max) of a 3D restart
 * Only the parts of the restart file inside the subdomain are kept in memory.
 * Field reads are tuned with [restart] read_batch_MB (read buffer size) and read_max_gap_KB (unneeded data
 * read between two needed blocks to save an HDF5 call : ~128KB suits SSDs, larger blocks make it less useful).
 **/

#include "InitialConditions_base.h"

#include <hdf5.h>

#include <algorithm>
#include <numeric>

#include "foreach_cell/ForeachCell.h"
#include "particles/ForeachParticle.h"
#include "user_data/UserData.h"
#include "user_data/FieldAccessor.h"
#include "user_data/ParticleAccessor.h"

namespace dyablo{

namespace{

template<typename T>
hid_t hdf5_native_type()
{
  static_assert( !std::is_same_v<T,T>, "hdf5_native_type not defined for this type" );
  return 0;
}
template<> [[maybe_unused]] hid_t hdf5_native_type<double>()    { return H5T_NATIVE_DOUBLE; }
template<> [[maybe_unused]] hid_t hdf5_native_type<float>()     { return H5T_NATIVE_FLOAT; }
template<> [[maybe_unused]] hid_t hdf5_native_type<uint32_t>()  { return H5T_NATIVE_UINT32; }

/// Rows [first, first+count) of a dataset
struct Row_range
{
  uint64_t first, count;
};

/// Read rows (first dimension) of datasets in a restart file, with independent I/O
class Restart_h5
{
public:
  Restart_h5( const Restart_h5& ) = delete;
  Restart_h5( const std::string& filename, const MpiComm& comm )
  {
    hid_t plist = H5Pcreate(H5P_FILE_ACCESS);
#ifdef DYABLO_USE_MPI
    H5Pset_fapl_mpio(plist, comm.getId(), MPI_INFO_NULL);
#endif
    file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, plist);
    H5Pclose(plist);
    DYABLO_ASSERT_HOST_RELEASE( file >= 0, "Could not open restart file '" << filename << "'" );
  }
  ~Restart_h5()
  {
    H5Fclose(file);
  }

  /// Names of the elements in group `path` (empty if the group does not exist)
  std::vector<std::string> list_group( const std::string& path ) const
  {
    std::vector<std::string> res;
    if( H5Lexists(file, path.c_str(), H5P_DEFAULT) <= 0 )
      return res;
    hid_t group = H5Gopen(file, path.c_str(), H5P_DEFAULT);
    H5Literate(group, H5_INDEX_NAME, H5_ITER_NATIVE, nullptr,
      [](hid_t, const char* name, const H5L_info_t*, void* data)
    {
      static_cast<std::vector<std::string>*>(data)->push_back(name);
      return 0;
    }, &res);
    H5Gclose(group);
    return res;
  }

  std::vector<hsize_t> dims( const std::string& path ) const
  {
    hid_t dataset = H5Dopen2(file, path.c_str(), H5P_DEFAULT);
    DYABLO_ASSERT_HOST_RELEASE( dataset >= 0, "Could not open dataset '" << path << "' in restart file" );
    hid_t filespace = H5Dget_space(dataset);
    std::vector<hsize_t> res( H5Sget_simple_extent_ndims(filespace) );
    H5Sget_simple_extent_dims(filespace, res.data(), nullptr);
    H5Sclose(filespace);
    H5Dclose(dataset);
    return res;
  }

  /// Read rows [first, first+count) of dataset `path` into `buffer` (row-major)
  template< typename T >
  void read_rows( const std::string& path, uint64_t first, uint64_t count, T* buffer ) const
  {
    Row_range range{first, count};
    read_ranges( path, &range, count > 0, buffer );
  }

  /// Read the rows of `ranges[0..range_count)` of dataset `path` one after the other into `buffer` (row-major)
  template< typename T >
  void read_ranges( const std::string& path, const Row_range* ranges, size_t range_count, T* buffer ) const
  {
    if( range_count == 0 )
      return;
    hid_t dataset = H5Dopen2(file, path.c_str(), H5P_DEFAULT);
    DYABLO_ASSERT_HOST_RELEASE( dataset >= 0, "Could not open dataset '" << path << "' in restart file" );
    hid_t filespace = H5Dget_space(dataset);
    std::vector<hsize_t> dims( H5Sget_simple_extent_ndims(filespace) );
    H5Sget_simple_extent_dims(filespace, dims.data(), nullptr);
    hsize_t row_size = 1;
    for( size_t i=1; i<dims.size(); i++ )
      row_size *= dims[i];

    // One simple hyperslab per H5Dread : combining them with H5S_SELECT_OR is quadratic in the number of ranges
    std::vector<hsize_t> start(dims.size(), 0);
    std::vector<hsize_t> block = dims;
    for( size_t i=0; i<range_count; i++ )
    {
      start[0] = ranges[i].first;
      block[0] = ranges[i].count;
      H5Sselect_hyperslab(filespace, H5S_SELECT_SET, start.data(), nullptr, block.data(), nullptr);
      hsize_t elt_count = ranges[i].count*row_size;
      hid_t memspace = H5Screate_simple(1, &elt_count, nullptr);
      herr_t err = H5Dread(dataset, hdf5_native_type<T>(), memspace, filespace, H5P_DEFAULT, buffer);
      DYABLO_ASSERT_HOST_RELEASE( err >= 0, "Error while reading dataset '" << path << "' in restart file" );
      H5Sclose(memspace);
      buffer += elt_count;
    }
    H5Sclose(filespace);
    H5Dclose(dataset);
  }

private:
  hid_t file;
};

/// [begin, end) of the rows of an array of `count` rows that rank `rank` scans
std::pair<uint64_t, uint64_t> rank_range( uint64_t count, const MpiComm& comm )
{
  uint64_t rank = comm.MPI_Comm_rank();
  uint64_t size = comm.MPI_Comm_size();
  return { (count*rank)/size, (count*(rank+1))/size };
}

/// Gather the local values of every rank into one vector (in rank order) on every rank
template< typename T >
std::vector<T> allgather( const std::vector<T>& local, const MpiComm& comm )
{
  int size = comm.MPI_Comm_size();
  uint64_t local_count = local.size();
  std::vector<uint64_t> counts(size);
  comm.MPI_Allgather( &local_count, counts.data(), 1 );
  uint64_t total = std::accumulate(counts.begin(), counts.end(), (uint64_t)0);
  DYABLO_ASSERT_HOST_RELEASE( total < (uint64_t)std::numeric_limits<int>::max(), "restart_subdomain : too many octants in subdomain" );
  uint64_t offset = std::accumulate(counts.begin(), counts.begin()+comm.MPI_Comm_rank(), (uint64_t)0);
  std::vector<T> res(total);
  std::copy( local.begin(), local.end(), res.begin()+offset );
  comm.MPI_Allgatherv_inplace( res.data(), (int)local_count );
  return res;
}

uint64_t allreduce_sum( uint64_t local, const MpiComm& comm )
{
  uint64_t res;
  comm.MPI_Allreduce( &local, &res, 1, MpiComm::MPI_Op_t::SUM );
  return res;
}

} // namespace

class InitialConditions_restart_subdomain : public InitialConditions
{
public:
  InitialConditions_restart_subdomain(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  : foreach_cell(foreach_cell),
    foreach_particle(foreach_cell.get_amr_mesh(), configMap),
    filename( configMap.getValue<std::string>("restart", "filename", "restart.h5") ),
    origin{
      configMap.getValue<uint32_t>("restart", "subdomain_origin_x", 0),
      configMap.getValue<uint32_t>("restart", "subdomain_origin_y", 0),
      configMap.getValue<uint32_t>("restart", "subdomain_origin_z", 0) },
    subdomain_level( configMap.getValue<uint32_t>("restart", "subdomain_level", foreach_cell.get_amr_mesh().get_level_min()) ),
    is_slice( configMap.hasValue("restart", "slice_z_index") ),
    slice_z_index( configMap.getValue<uint32_t>("restart", "slice_z_index", 0) ),
    slice_level( configMap.getValue<uint32_t>("restart", "slice_level",
      foreach_cell.get_amr_mesh().get_level_max() + subdomain_level - foreach_cell.get_amr_mesh().get_level_min()) ),
    batch_bytes( (uint64_t)configMap.getValue<uint32_t>("restart", "read_batch_MB", 256)*1024*1024 ),
    max_gap_bytes( (uint64_t)configMap.getValue<uint32_t>("restart", "read_max_gap_KB", 128)*1024 ),
    domain_min{
      configMap.getValue<real_t>("mesh", "xmin", 0),
      configMap.getValue<real_t>("mesh", "ymin", 0),
      configMap.getValue<real_t>("mesh", "zmin", 0) },
    domain_max{
      configMap.getValue<real_t>("mesh", "xmax", 1),
      configMap.getValue<real_t>("mesh", "ymax", 1),
      configMap.getValue<real_t>("mesh", "zmax", 1) }
  {
    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    DYABLO_ASSERT_HOST_RELEASE( !is_slice || pmesh.getDim() == 2, "restart_subdomain : slice_z_index requires [mesh] ndim=2" );
    DYABLO_ASSERT_HOST_RELEASE( subdomain_level >= (uint32_t)pmesh.get_level_min(), "restart_subdomain : [restart] subdomain_level must be >= [amr] level_min" );
    DYABLO_ASSERT_HOST_RELEASE( !is_slice || slice_level >= subdomain_level, "restart_subdomain : slice_level must be >= subdomain_level" );
    if( pmesh.getDim() == 2 )
      origin[IZ] = 0;
  }

  void init( UserData& U ) override
  {
    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    const MpiComm& comm = pmesh.getMpiComm();
    bool is_rank0 = comm.MPI_Comm_rank() == 0;

    Restart_h5 file( filename, comm );

    std::vector<std::string> fields = file.list_group("fields");
    uint32_t bx = U.getShape().bx;
    uint32_t by = U.getShape().by;
    uint32_t bz = U.getShape().bz;
    uint32_t bz_src = bz;
    for( const std::string& field : fields )
    {
      std::vector<hsize_t> dims = file.dims("fields/"+field);
      DYABLO_ASSERT_HOST_RELEASE( dims.size() == 3 && dims[1] == 1, "restart_subdomain : unexpected layout for fields/" << field );
      if( is_slice )
      {
        DYABLO_ASSERT_HOST_RELEASE( bz == 1, "restart_subdomain : slice requires [amr] bz=1" );
        DYABLO_ASSERT_HOST_RELEASE( dims[2] % (bx*by) == 0, "restart_subdomain : block size of fields/" << field << " (" << dims[2] << " cells) does not match bx=" << bx << ", by=" << by );
        bz_src = dims[2]/(bx*by);
      }
      else
        DYABLO_ASSERT_HOST_RELEASE( dims[2] == bx*by*bz, "restart_subdomain : block size of fields/" << field << " (" << dims[2] << " cells) does not match bx*by*bz=" << bx*by*bz );
    }
    DYABLO_ASSERT_HOST_RELEASE( !is_slice || !fields.empty(), "restart_subdomain : cannot slice a restart file without fields" );

    // Octants of the new mesh mapped to the source octants (index in file and layer of the block in slice mode)
    Kokkos::View<uint64_t*> src_index;
    Kokkos::View<uint32_t*> src_layer;
    {
      Subdomain_octree subdomain = scan_octree( file, bz_src );
      if( is_rank0 )
        std::cout << "restart_subdomain : " << subdomain.file_index.extent(0) << " octants in subdomain" << std::endl;
      build_mesh( subdomain );
      map_octants( subdomain, src_index, src_layer );
    }

    U.reshape();
    read_fields( file, fields, U, src_index, src_layer, bz_src );
    read_particles( file, U );
  }

// public because KOKKOS_LAMBDA cannot be used in private methods with CUDA
  /// Octants of the source mesh inside the subdomain, in new mesh coordinates, duplicated on every rank
  struct Subdomain_octree
  {
    LightOctree_hashmap lmesh;
    Kokkos::View<uint64_t*> file_index;
    Kokkos::View<uint32_t*> layer;
  };

  /// Read "Octree" by batch and keep only the octants in the subdomain
  Subdomain_octree scan_octree( const Restart_h5& file, uint32_t bz_src )
  {
    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    const MpiComm& comm = pmesh.getMpiComm();
    uint32_t ndim = pmesh.getDim();
    uint32_t level_min = pmesh.get_level_min();
    uint32_t level_max = pmesh.get_level_max();
    uint32_t L = subdomain_level;                  // source level of [amr] level_min
    uint32_t level_shift = subdomain_level - level_min;
    Kokkos::Array<uint32_t,3> size = pmesh.get_coarse_grid_size();

    std::vector<hsize_t> dims = file.dims("Octree");
    DYABLO_ASSERT_HOST_RELEASE( dims.size() == 2 && dims[1] == 4, "restart_subdomain : unexpected layout for Octree" );
    uint64_t nbOcts_src = dims[0];

    // Kept octants : {x, y, z, level, layer} in new mesh coordinates
    std::vector<uint32_t> kept;
    std::vector<uint64_t> kept_file_index;
    uint64_t nb_too_coarse = 0, nb_too_fine = 0, nb_3d = 0;

    auto [begin, end] = rank_range(nbOcts_src, comm);
    constexpr uint64_t batch_size = 1 << 22;
    std::vector<uint32_t> batch( batch_size*4 );
    for( uint64_t batch_begin = begin; batch_begin < end; batch_begin += batch_size )
    {
      uint64_t count = std::min( batch_size, end-batch_begin );
      file.read_rows( "Octree", batch_begin, count, batch.data() );
      for( uint64_t i=0; i<count; i++ )
      {
        const uint32_t* c = &batch[4*i];
        uint32_t level = c[3];

        // z test in slice mode : octant contains cell slice_z_index at slice_level
        bool in_slice = true;
        bool finer_than_slice = false;
        uint32_t layer = 0;
        if( is_slice )
        {
          if( level > slice_level )
          {
            uint32_t shift = level-slice_level;
            in_slice = ( (c[IZ]*bz_src) >> shift ) <= slice_z_index && slice_z_index <= ( ((c[IZ]+1)*bz_src-1) >> shift );
            finer_than_slice = true;
          }
          else
          {
            uint32_t cell_z = slice_z_index >> (slice_level-level);
            in_slice = ( cell_z/bz_src == c[IZ] );
            layer = cell_z%bz_src;
          }
        }
        if( ndim == 2 && !is_slice && c[IZ] != 0 )
          nb_3d++;

        uint32_t ndim_box = is_slice ? 2 : 3;
        if( level >= L )
        {
          bool inside = in_slice;
          for( uint32_t d=0; d<ndim_box; d++ )
          {
            uint32_t c_L = c[d] >> (level-L);
            inside = inside && c_L >= origin[d] && c_L < origin[d]+size[d];
          }
          if( inside )
          {
            if( level > level_max + level_shift || finer_than_slice )
              nb_too_fine++;
            kept.insert( kept.end(), {
              c[IX] - (origin[IX] << (level-L)),
              c[IY] - (origin[IY] << (level-L)),
              is_slice ? 0 : c[IZ] - (origin[IZ] << (level-L)),
              level - level_shift,
              layer } );
            kept_file_index.push_back( batch_begin+i );
          }
        }
        else
        {
          bool overlaps = in_slice;
          for( uint32_t d=0; d<ndim_box; d++ )
          {
            uint32_t first_L = c[d] << (L-level);
            uint32_t end_L = (c[d]+1) << (L-level);
            overlaps = overlaps && first_L < origin[d]+size[d] && end_L > origin[d];
          }
          if( overlaps )
            nb_too_coarse++;
        }
      }
    }

    DYABLO_ASSERT_HOST_RELEASE( allreduce_sum(nb_3d, comm) == 0,
      "restart_subdomain : source is 3D and [mesh] ndim=2 : set [restart] slice_z_index to extract a slice" );
    DYABLO_ASSERT_HOST_RELEASE( allreduce_sum(nb_too_coarse, comm) == 0,
      "restart_subdomain : source octants coarser than [restart] subdomain_level=" << L << " overlap the subdomain : choose a lower subdomain_level or another subdomain" );
    DYABLO_ASSERT_HOST_RELEASE( allreduce_sum(nb_too_fine, comm) == 0,
      "restart_subdomain : source octants finer than source level " << level_max + level_shift << " ([amr] level_max=" << level_max
      << " + " << level_shift << ") or than [restart] slice_level=" << slice_level << " in the subdomain" );

    kept = allgather( kept, comm );
    kept_file_index = allgather( kept_file_index, comm );
    uint32_t nbOcts = kept_file_index.size();

    LightOctree_storage<> storage( ndim, nbOcts, 0, 0, 0, level_min, size );
    Kokkos::View<uint64_t*> file_index( "restart_subdomain::file_index", nbOcts );
    Kokkos::View<uint32_t*> layer( "restart_subdomain::layer", nbOcts );
    {
      auto oct_data_host = Kokkos::create_mirror_view( storage.getLocalSubview() );
      auto file_index_host = Kokkos::create_mirror_view( file_index );
      auto layer_host = Kokkos::create_mirror_view( layer );
      for( uint32_t i=0; i<nbOcts; i++ )
      {
        for( int j=0; j<4; j++ )
          oct_data_host(i, j) = kept[5*i+j];
        layer_host(i) = kept[5*i+4];
        file_index_host(i) = kept_file_index[i];
      }
      Kokkos::deep_copy( storage.getLocalSubview(), oct_data_host );
      Kokkos::deep_copy( file_index, file_index_host );
      Kokkos::deep_copy( layer, layer_host );
    }
    return Subdomain_octree{
      LightOctree_hashmap( std::move(storage), level_min, level_max, {false, false, false} ),
      file_index,
      layer };
  }

  /// Refine the mesh until it matches the subdomain octree, then load balance
  void build_mesh( const Subdomain_octree& subdomain )
  {
    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    const MpiComm& comm = pmesh.getMpiComm();
    const LightOctree_hashmap& sub_lmesh = subdomain.lmesh;

    for( int level=pmesh.get_level_min(); level<pmesh.get_level_max(); level++ )
    {
      const LightOctree& lmesh = pmesh.getLightOctree();
      uint32_t nbOcts = lmesh.getNumOctants();
      Kokkos::View<int*> markers( "restart_subdomain::markers", nbOcts );
      uint64_t nb_not_found = 0;
      Kokkos::parallel_reduce( "restart_subdomain::mark_octs", nbOcts,
        KOKKOS_LAMBDA( uint32_t iOct, uint64_t& nb_not_found_local )
      {
        LightOctree::OctantIndex iOct_sub = sub_lmesh.getiOctFromPos( lmesh.getCenter({iOct, false}) );
        if( LightOctree::neighbor_not_found(iOct_sub) )
          nb_not_found_local++;
        else
          markers(iOct) = ( (int)sub_lmesh.getLevel(iOct_sub) > level ) ? 1 : 0;
      }, nb_not_found );
      DYABLO_ASSERT_HOST_RELEASE( allreduce_sum(nb_not_found, comm) == 0,
        "restart_subdomain : the subdomain is not entirely inside the source domain" );

      pmesh.setMarkers( markers );
      pmesh.adapt();
    }

    pmesh.loadBalance();
  }

  /// Find the source octant of every local octant, fail if levels differ
  void map_octants( const Subdomain_octree& subdomain, Kokkos::View<uint64_t*>& src_index, Kokkos::View<uint32_t*>& src_layer )
  {
    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    const LightOctree& lmesh = pmesh.getLightOctree();
    const LightOctree_hashmap& sub_lmesh = subdomain.lmesh;
    auto file_index = subdomain.file_index;
    auto layer = subdomain.layer;
    uint32_t nbOcts = lmesh.getNumOctants();

    src_index = Kokkos::View<uint64_t*>( "restart_subdomain::src_index", nbOcts );
    src_layer = Kokkos::View<uint32_t*>( "restart_subdomain::src_layer", nbOcts );
    auto src_index_ = src_index;
    auto src_layer_ = src_layer;
    uint64_t nb_mismatch = 0;
    Kokkos::parallel_reduce( "restart_subdomain::map_octants", nbOcts,
      KOKKOS_LAMBDA( uint32_t iOct, uint64_t& nb_mismatch_local )
    {
      LightOctree::OctantIndex iOct_sub = sub_lmesh.getiOctFromPos( lmesh.getCenter({iOct, false}) );
      if( LightOctree::neighbor_not_found(iOct_sub) || sub_lmesh.getLevel(iOct_sub) != lmesh.getLevel({iOct, false}) )
      {
        nb_mismatch_local++;
        return;
      }
      src_index_(iOct) = file_index(iOct_sub.iOct);
      src_layer_(iOct) = layer(iOct_sub.iOct);
    }, nb_mismatch );
    DYABLO_ASSERT_HOST_RELEASE( allreduce_sum(nb_mismatch, pmesh.getMpiComm()) == 0,
      "restart_subdomain : mesh does not match the source mesh (2:1 balance across a new periodic boundary?)" );
  }

  void read_fields( const Restart_h5& file, const std::vector<std::string>& fields, UserData& U,
                    const Kokkos::View<uint64_t*>& src_index, const Kokkos::View<uint32_t*>& src_layer, uint32_t bz_src )
  {
    uint32_t nbOcts = src_index.extent(0);
    uint32_t bx = U.getShape().bx;
    uint32_t by = U.getShape().by;
    uint32_t nbCells = bx*by*U.getShape().bz;
    uint32_t nbCells_src = bx*by*bz_src;
    bool is_slice = this->is_slice;

    // Read octants in file order : sorted[i] is the local octant read at position i
    std::vector<uint64_t> sorted_index(nbOcts);
    Kokkos::View<uint32_t*> sorted( "restart_subdomain::sorted", nbOcts );
    {
      auto src_index_host = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), src_index );
      auto sorted_host = Kokkos::create_mirror_view( sorted );
      std::iota( sorted_host.data(), sorted_host.data()+nbOcts, 0 );
      std::sort( sorted_host.data(), sorted_host.data()+nbOcts,
        [&](uint32_t a, uint32_t b){ return src_index_host(a) < src_index_host(b); } );
      for( uint32_t i=0; i<nbOcts; i++ )
        sorted_index[i] = src_index_host(sorted_host(i));
      Kokkos::deep_copy( sorted, sorted_host );
    }

    // Group rows (one octant block of one field) into ranges : needed rows separated by at most max_gap_bytes
    // are read as one range (rows in between are read and dropped) to limit the number of HDF5 calls.
    // Batches are consecutive ranges that fit in the read buffer.
    uint64_t row_bytes = (uint64_t)nbCells_src*sizeof(real_t);
    uint64_t max_gap_rows = max_gap_bytes/row_bytes;
    uint64_t batch_rows_max = std::max( (uint64_t)1, batch_bytes/row_bytes );
    struct Batch
    {
      size_t range_begin, range_end;  // ranges read in this batch
      uint32_t oct_begin, oct_end;    // octants of `sorted` in this batch
      uint64_t rows;                  // rows read in this batch
    };
    std::vector<Row_range> ranges;
    std::vector<Batch> batches;
    Kokkos::View<uint32_t*> buffer_row( "restart_subdomain::buffer_row", nbOcts ); // row in batch buffer of sorted[i]
    uint64_t buffer_rows = 1;
    {
      auto buffer_row_host = Kokkos::create_mirror_view( buffer_row );
      for( uint32_t i=0; i<nbOcts; i++ )
      {
        uint64_t row = sorted_index[i];
        bool extend = false;
        if( !batches.empty() )
        {
          Row_range& range = ranges.back();
          uint64_t range_end = range.first + range.count;
          uint64_t added_rows = row + 1 - range_end;
          extend = ( row - range_end <= max_gap_rows ) && ( batches.back().rows + added_rows <= batch_rows_max );
          if( extend )
          {
            range.count += added_rows;
            batches.back().rows += added_rows;
          }
        }
        if( !extend )
        {
          if( batches.empty() || batches.back().rows + 1 > batch_rows_max )
            batches.push_back( {ranges.size(), ranges.size(), i, i, 0} );
          ranges.push_back( {row, 1} );
          batches.back().range_end = ranges.size();
          batches.back().rows += 1;
        }
        batches.back().oct_end = i+1;
        buffer_row_host(i) = batches.back().rows - 1;
        buffer_rows = std::max( buffer_rows, batches.back().rows );
      }
      Kokkos::deep_copy( buffer_row, buffer_row_host );
    }
    Kokkos::View<real_t**, Kokkos::LayoutRight> buffer( "restart_subdomain::buffer", buffer_rows, nbCells_src );
    auto buffer_host = Kokkos::create_mirror_view( buffer );

    for( const std::string& field : fields )
    {
      U.new_fields({field});
      enum VarIndex_single { Ifield };
      UserData::FieldAccessor Ufield = U.getAccessor({{field, Ifield}});
      auto shape = Ufield.getShape();
      shape.nbGhosts = 0;
      ForeachCell::CellArray_global field_view( field + "_read", shape );
      auto field_U = field_view._U;

      for( const Batch& batch : batches )
      {
        file.read_ranges( "fields/"+field, ranges.data()+batch.range_begin, batch.range_end-batch.range_begin, buffer_host.data() );
        auto batch_rows = std::make_pair( (uint64_t)0, batch.rows );
        Kokkos::deep_copy( Kokkos::subview(buffer, batch_rows, Kokkos::ALL()), Kokkos::subview(buffer_host, batch_rows, Kokkos::ALL()) );
        uint32_t oct_begin = batch.oct_begin;
        Kokkos::parallel_for( "restart_subdomain::copy_batch", (batch.oct_end-oct_begin)*nbCells,
          KOKKOS_LAMBDA( uint32_t index )
        {
          uint32_t i = oct_begin + index/nbCells;
          uint32_t iOct = sorted(i);
          uint32_t iCell = index%nbCells;
          uint32_t iCell_src = is_slice ? iCell + bx*by*src_layer(iOct) : iCell;
          field_U(iCell, 0, iOct) = buffer(buffer_row(i), iCell_src);
        });
      }

      foreach_cell.foreach_cell( "restart_subdomain::copy_field", U.getShape(),
        KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
      {
        Ufield.at( iCell, Ifield ) = field_view.at(iCell, 0);
      });
    }
  }

  /// Keep particles inside the subdomain, drop all particles in slice mode
  void read_particles( const Restart_h5& file, UserData& U )
  {
    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    const MpiComm& comm = pmesh.getMpiComm();
    uint32_t ndim = pmesh.getDim();

    std::vector<std::string> particle_arrays = file.list_group("particles");
    if( is_slice )
    {
      if( !particle_arrays.empty() && comm.MPI_Comm_rank() == 0 )
        std::cout << "WARNING : restart_subdomain : particles are not loaded in slice mode" << std::endl;
      return;
    }

    constexpr uint64_t batch_size = 1 << 22;
    std::vector<real_t> batch( batch_size );
    for( const std::string& array : particle_arrays )
    {
      std::string path = "particles/"+array;
      std::vector<hsize_t> dims = file.dims(path+"/pos/x");
      DYABLO_ASSERT_HOST_RELEASE( dims.size() == 1, "restart_subdomain : hdf5 field " << path << "/pos/x is not a 1D array" );
      auto [begin, end] = rank_range(dims[0], comm);

      // Select particles inside the subdomain
      std::vector<uint64_t> kept;
      std::vector<real_t> kept_pos[3];
      {
        std::vector<real_t> pos[3];
        const char* names[3] = {"/pos/x", "/pos/y", "/pos/z"};
        for( uint64_t batch_begin = begin; batch_begin < end; batch_begin += batch_size )
        {
          uint64_t count = std::min( batch_size, end-batch_begin );
          for( int d=0; d<3; d++ )
          {
            pos[d].resize(count);
            file.read_rows( path+names[d], batch_begin, count, pos[d].data() );
          }
          for( uint64_t i=0; i<count; i++ )
          {
            bool inside = true;
            for( uint32_t d=0; d<ndim; d++ )
              inside = inside && pos[d][i] >= domain_min[d] && pos[d][i] < domain_max[d];
            if( inside )
            {
              kept.push_back( batch_begin+i );
              for( int d=0; d<3; d++ )
                kept_pos[d].push_back( pos[d][i] );
            }
          }
        }
      }
      uint32_t nbParticles = kept.size();

      U.new_ParticleArray( array, nbParticles );
      const auto& P_pos = U.getParticleArray( array );
      {
        auto pos_host = Kokkos::create_mirror_view( P_pos.particle_position );
        for( uint32_t i=0; i<nbParticles; i++ )
          for( int d=0; d<3; d++ )
            pos_host(i, d) = kept_pos[d][i];
        Kokkos::deep_copy( P_pos.particle_position, pos_host );
      }

      ParticleData file_data( P_pos, 1 );
      auto data_host = Kokkos::create_mirror_view( file_data.particle_data );
      for( const std::string& attr : file.list_group(path+"/attributes") )
      {
        uint32_t iKept = 0;
        for( uint64_t batch_begin = begin; batch_begin < end && iKept < nbParticles; batch_begin += batch_size )
        {
          uint64_t count = std::min( batch_size, end-batch_begin );
          file.read_rows( path+"/attributes/"+attr, batch_begin, count, batch.data() );
          for( ; iKept < nbParticles && kept[iKept] < batch_begin+count; iKept++ )
            data_host(iKept, 0) = batch[kept[iKept]-batch_begin];
        }
        Kokkos::deep_copy( file_data.particle_data, data_host );

        U.new_ParticleAttribute( array, attr );
        enum VarIndex_attr{ Iattr };
        UserData::ParticleAccessor Pwrite = U.getParticleAccessor( array, {{attr, Iattr}} );
        foreach_particle.foreach_particle( "restart_subdomain::copy_attribute", file_data,
          KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart )
        {
          Pwrite.at( iPart, Iattr ) = file_data.at_ivar(iPart, 0);
        });
      }
    }

    U.distributeAllParticles();
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  std::string filename;
  Kokkos::Array<uint32_t,3> origin;
  uint32_t subdomain_level;
  bool is_slice;
  uint32_t slice_z_index;
  uint32_t slice_level;
  uint64_t batch_bytes;    //! Size of the read buffer for fields
  uint64_t max_gap_bytes;  //! Unneeded data read to merge two ranges into one read
  Kokkos::Array<real_t,3> domain_min, domain_max;
};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, dyablo::InitialConditions_restart_subdomain, "restart_subdomain");
