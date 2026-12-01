#include "IOManager_base.h"

#include <hdf5.h>
#include <hdf5_hl.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>

#include "user_data/FieldAccessor.h"
#include "utils/io/HDF5ViewWriter.h"

namespace dyablo {

/**
 * Write fields averaged on a uniform cartesian grid inside a box. Output cells are the cells of the octants of one AMR level :
 * each output cell is the volume average of the AMR cells it contains, or the value of the AMR cell that contains it.
 *
 * Parameters in section [output_cartesian] :
 *  - level : AMR level of the output cells, or
 *  - nx (or ny, nz) : minimum number of output cells along this axis of the box : the coarsest level that reaches it is used
 *  - xmin, xmax, ymin, ymax, zmin, zmax : box (default : whole domain), enlarged to whole output cells.
 *    A flat box gives a slice one output cell thick
 *  - write_variables : comma-separated fields (default : [output] write_variables)
 *  - output_real_type : float or double (default : float)
 *  - max_Mcells : maximum number of output cells, in millions (default : 1024)
 *  - write_images : when the output is 2D, also write <file>_<field>.bmp for each field (default : true).
 *    One pixel per cell, y axis up, viridis colormap from the min to the max of the field
 *
 * Output : <outputDir>/<outputPrefix>_cartesian_iter<iter>.h5, one dataset per field with dimensions (z, y, x)
 * where axes with a single cell are dropped, coordinates x, y, z of cell centers attached as dimension scales
 * (the file is readable as netCDF-4) and attributes time, iter, level.
 **/
class IOManager_cartesian : public IOManager
{
public:
  using pos_t = Kokkos::Array<real_t, 3>;
  using idx3_t = Kokkos::Array<uint64_t, 3>;

  IOManager_cartesian( ConfigMap& configMap,
                       ForeachCell& foreach_cell,
                       Timers& timers )
  : foreach_cell(foreach_cell),
    timers(timers),
    output_dir( configMap.getValue<std::string>("output", "outputDir", ".") ),
    filename_prefix( configMap.getValue<std::string>("output", "outputPrefix", "output") )
  {
    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    bool is_rank0 = pmesh.getMpiComm().MPI_Comm_rank() == 0;
    ndim = pmesh.getDim();
    level_min = pmesh.get_level_min();
    Kokkos::Array<uint32_t,3> coarse = pmesh.get_coarse_grid_size();
    block = foreach_cell.blockSize();
    const char* axis_names[3] = {"x", "y", "z"};
    pos_t domain_min, domain_max;
    for( int d=0; d<3; d++ )
    {
      domain_min[d] = configMap.getValue<real_t>("mesh", std::string(axis_names[d])+"min", 0);
      domain_max[d] = configMap.getValue<real_t>("mesh", std::string(axis_names[d])+"max", 1);
    }

    {
      std::string vars = configMap.getValue<std::string>("output_cartesian", "write_variables",
                           configMap.getValue<std::string>("output", "write_variables", "rho") );
      std::stringstream sstream(vars);
      std::string var;
      while( std::getline(sstream, var, ',') )
        fields.push_back(var);
    }
    {
      std::string real_type = configMap.getValue<std::string>("output_cartesian", "output_real_type", "float");
      DYABLO_ASSERT_HOST_RELEASE( real_type == "float" || real_type == "double",
        "output_cartesian/output_real_type should be float or double, got `" << real_type << "`" );
      output_double = ( real_type == "double" );
      write_images = configMap.getValue<bool>("output_cartesian", "write_images", true);
    }

    pos_t box_min, box_max;
    for( int d=0; d<ndim; d++ )
    {
      box_min[d] = configMap.getValue<real_t>("output_cartesian", std::string(axis_names[d])+"min", domain_min[d]);
      box_max[d] = configMap.getValue<real_t>("output_cartesian", std::string(axis_names[d])+"max", domain_max[d]);
      DYABLO_ASSERT_HOST_RELEASE( domain_min[d] <= box_min[d] && box_min[d] <= box_max[d] && box_max[d] <= domain_max[d],
        "output_cartesian : " << axis_names[d] << "min and " << axis_names[d] << "max should be ordered and inside the domain" );
    }

    // Number of cells of octants at `level` along `d` in the whole domain
    auto cell_count = [&]( int level, int d ) -> uint64_t
    {
      return (d < ndim) ? ( (uint64_t)coarse[d]*block[d] ) << (level-level_min) : 1;
    };

    // Output level : given directly or the coarsest level with at least n cells along an axis of the box
    int n_axis = -1;
    uint64_t n_requested = 0;
    {
      int nb_options = configMap.hasValue("output_cartesian", "level");
      for( int d=0; d<ndim; d++ )
        if( configMap.hasValue("output_cartesian", std::string("n")+axis_names[d]) )
        {
          nb_options++;
          n_axis = d;
        }
      DYABLO_ASSERT_HOST_RELEASE( nb_options == 1, "output_cartesian : set exactly one of level, nx, ny" << ((ndim==3)?", nz":"") );
    }
    if( n_axis < 0 )
    {
      level = configMap.getValue<int>("output_cartesian", "level");
      DYABLO_ASSERT_HOST_RELEASE( level >= level_min, "output_cartesian/level should be >= [amr] level_min=" << level_min );
    }
    else
    {
      n_requested = configMap.getValue<uint32_t>("output_cartesian", std::string("n")+axis_names[n_axis]);
      real_t box_fraction = (box_max[n_axis]-box_min[n_axis]) / (domain_max[n_axis]-domain_min[n_axis]);
      DYABLO_ASSERT_HOST_RELEASE( n_requested > 0 && box_fraction > 0,
        "output_cartesian : n" << axis_names[n_axis] << " needs n" << axis_names[n_axis] << " > 0 and a box that is not flat along " << axis_names[n_axis] );
      level = level_min;
      while( cell_count(level, n_axis)*box_fraction < n_requested*(1-1e-9) && level - level_min < 32 )
        level++;
    }
    DYABLO_ASSERT_HOST_RELEASE( level - level_min < 32, "output_cartesian : output level too fine" );

    // Box enlarged to whole output cells, at least one cell along each axis
    for( int d=0; d<3; d++ )
    {
      uint64_t N = cell_count(level, d);
      cell_size[d] = (domain_max[d]-domain_min[d]) / N;
      if( d >= ndim )
      {
        first[d] = 0;
        count[d] = 1;
      }
      else
      {
        constexpr real_t eps = 1e-6;
        real_t lo = std::floor( (box_min[d]-domain_min[d])/cell_size[d] + eps );
        real_t hi = std::ceil( (box_max[d]-domain_min[d])/cell_size[d] - eps );
        first[d] = std::min( (uint64_t)std::max( lo, (real_t)0 ), N-1 );
        uint64_t end = std::min( std::max( (uint64_t)std::max( hi, (real_t)0 ), first[d]+1 ), N );
        count[d] = end - first[d];
      }
      origin[d] = domain_min[d] + first[d]*cell_size[d];
    }

    uint64_t nb_cells = count[IX]*count[IY]*count[IZ];
    uint64_t max_cells = (uint64_t)configMap.getValue<uint32_t>("output_cartesian", "max_Mcells", 1024)*1000000;
    DYABLO_ASSERT_HOST_RELEASE( nb_cells <= max_cells, "output_cartesian : " << nb_cells << " output cells (level " << level
      << ", " << count[IX] << "x" << count[IY] << "x" << count[IZ] << ") is more than max_Mcells=" << max_cells/1000000 << " million" );

    if( is_rank0 )
    {
      if( n_axis >= 0 && count[n_axis] != n_requested )
        std::cout << "WARNING : output_cartesian : n" << axis_names[n_axis] << "=" << n_requested << " realigned to the AMR grid : n"
                  << axis_names[n_axis] << "=" << count[n_axis] << " (level " << level << ")" << std::endl;
      std::cout << "IOManager_cartesian : level " << level << ", " << count[IX] << "x" << count[IY] << "x" << count[IZ] << " cells, box";
      for( int d=0; d<ndim; d++ )
        std::cout << " " << axis_names[d] << "=[" << origin[d] << ", " << origin[d] + count[d]*cell_size[d] << "]";
      std::cout << std::endl;
    }

    // Dataset axes (slowest first), axes with one cell are dropped
    for( int d=2; d>=0; d-- )
      if( count[d] > 1 )
        out_axes.push_back(d);
    if( out_axes.empty() )
      out_axes.push_back(IX);
  }

  void save_snapshot( const UserData& U, ScalarSimulationData& scalar_data ) override
  {
    timers.get("IOManager_cartesian").start();

    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    const MpiComm& comm = pmesh.getMpiComm();
    int mpi_size = comm.MPI_Comm_size();
    int mpi_rank = comm.MPI_Comm_rank();

    Contributions contribs = compute_contributions( U );

    // Each rank writes planes [plane_first[rank], plane_first[rank+1]) of the slowest dataset axis
    int slab_axis = out_axes[0];
    uint64_t plane_stride = (slab_axis == IX) ? 1 : (slab_axis == IY) ? count[IX] : count[IX]*count[IY];
    std::vector<uint64_t> plane_first( mpi_size+1 );
    for( int r=0; r<=mpi_size; r++ )
      plane_first[r] = (count[slab_axis]*r)/mpi_size;
    uint64_t slab_size = (plane_first[mpi_rank+1]-plane_first[mpi_rank])*plane_stride;

    // Send output cell indices once, then only values for each field
    std::vector<int> send_counts( mpi_size, 0 ), recv_counts( mpi_size );
    {
      int r = 0;
      for( uint64_t index : contribs.slot_index )
      {
        uint64_t plane = index/plane_stride;
        while( plane_first[r+1] <= plane )
          r++;
        send_counts[r]++;
      }
    }
    comm.MPI_Alltoall( send_counts.data(), 1, recv_counts.data(), 1 );
    uint64_t nb_recv = std::accumulate( recv_counts.begin(), recv_counts.end(), (uint64_t)0 );
    DYABLO_ASSERT_HOST_RELEASE( contribs.slot_index.size() < (uint64_t)std::numeric_limits<int>::max()
                             && nb_recv < (uint64_t)std::numeric_limits<int>::max(), "IOManager_cartesian : too many output cells per rank" );
    std::vector<uint64_t> recv_pos( nb_recv );
    comm.MPI_Alltoallv( contribs.slot_index.data(), send_counts.data(), recv_pos.data(), recv_counts.data() );
    for( uint64_t& pos : recv_pos )
      pos -= plane_first[mpi_rank]*plane_stride;

    // File, coordinates and attributes
    std::string filename;
    {
      std::ostringstream ss;
      ss << output_dir << "/" << filename_prefix << "_cartesian_iter";
      ss.width(7);
      ss.fill('0');
      ss << scalar_data.get<int>("iter") << ".h5";
      filename = ss.str();
      std::error_code ec;
      std::filesystem::create_directories( output_dir, ec );
    }
    hid_t file;
    {
      hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
#ifdef DYABLO_USE_MPI
      H5Pset_fapl_mpio(fapl, comm.getId(), MPI_INFO_NULL);
#endif
      file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
      H5Pclose(fapl);
      DYABLO_ASSERT_HOST_RELEASE( file >= 0, "IOManager_cartesian : could not create " << filename );
    }
    write_attribute( file, "time", (double)scalar_data.get<real_t>("time") );
    write_attribute( file, "iter", scalar_data.get<int>("iter") );
    write_attribute( file, "level", level );

    hid_t coords[3];
    const char* axis_names[3] = {"x", "y", "z"};
    for( int d=0; d<3; d++ )
    {
      hsize_t n = count[d];
      hid_t space = H5Screate_simple(1, &n, nullptr);
      coords[d] = H5Dcreate2(file, axis_names[d], H5T_NATIVE_DOUBLE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
      if( mpi_rank == 0 )
      {
        std::vector<double> centers( count[d] );
        for( uint64_t i=0; i<count[d]; i++ )
          centers[i] = origin[d] + (i+0.5)*cell_size[d];
        H5Dwrite(coords[d], H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, centers.data());
      }
      H5Sclose(space);
      write_attribute( coords[d], "cell_size", (double)cell_size[d] );
      H5DSset_scale(coords[d], axis_names[d]);
    }

    // Fields
    Kokkos::View<real_t*> slot_values( "IOManager_cartesian::slot_values", contribs.slot_index.size() );
    auto slot_values_host = Kokkos::create_mirror_view( slot_values );
    std::vector<real_t> recv_values( nb_recv );
    std::vector<real_t> slab( slab_size );
    for( const std::string& field : fields )
    {
      enum VarIndex_cartesian { IF };
      UserData::FieldAccessor Uin = U.getAccessor( {{field, IF}} );
      Kokkos::deep_copy( slot_values, 0 );
      auto offsets = contribs.offsets;
      auto slot = contribs.slot;
      auto weight = contribs.weight;
      uint32_t bx = block[IX], by = block[IY];
      uint32_t nbCellsPerOct = block[IX]*block[IY]*block[IZ];
      foreach_cell.foreach_cell( "IOManager_cartesian::average", U.getShape(),
        KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
      {
        uint64_t c = (uint64_t)iCell.iOct().iOct*nbCellsPerOct + iCell.i() + bx*( iCell.j() + by*iCell.k() );
        real_t value = Uin.at( iCell, IF );
        for( uint64_t i=offsets(c); i<offsets(c+1); i++ )
          Kokkos::atomic_add( &slot_values(slot(i)), weight(i)*value );
      });
      Kokkos::deep_copy( slot_values_host, slot_values );
      comm.MPI_Alltoallv( slot_values_host.data(), send_counts.data(), recv_values.data(), recv_counts.data() );
      std::fill( slab.begin(), slab.end(), 0 );
      for( uint64_t i=0; i<nb_recv; i++ )
        slab[recv_pos[i]] += recv_values[i];

      write_field( file, field, coords, slab, plane_first[mpi_rank], plane_first[mpi_rank+1] );
    }

    for( int d=0; d<3; d++ )
      H5Dclose(coords[d]);
    H5Fclose(file);

    if( write_images && out_axes.size() == 2 && mpi_rank == 0 )
      write_bmp_images( filename );

    timers.get("IOManager_cartesian").stop();
  }

  /// Contributions of local AMR cells to output cells, grouped by output cell ("slot")
  struct Contributions
  {
    Kokkos::View<uint64_t*> offsets;     // contributions of local cell c : [offsets(c), offsets(c+1))
    Kokkos::View<uint32_t*> slot;        // output cell of each contribution, index in slot_index
    Kokkos::View<real_t*> weight;        // volume fraction of the output cell covered by the AMR cell
    std::vector<uint64_t> slot_index;    // index of each slot in the output box (x fastest), sorted
  };

  /// Range of output cells (relative to the box) covered by an AMR cell and the volume fraction of each, false if outside the box
  struct Grid
  {
    int ndim, level;
    Kokkos::Array<uint32_t,3> block;
    idx3_t first, count;

    KOKKOS_INLINE_FUNCTION
    bool cell_range( const Kokkos::Array<uint32_t,3>& oct_coords, int oct_level, const Kokkos::Array<uint32_t,3>& ijk,
                     idx3_t& qmin, idx3_t& qmax, real_t& weight ) const
    {
      weight = 1;
      for( int d=0; d<3; d++ )
      {
        uint64_t lo = 0, hi = 1;
        if( d < ndim )
        {
          uint64_t cell = (uint64_t)oct_coords[d]*block[d] + ijk[d]; // Cell index at oct_level
          if( oct_level >= level )
          {
            int shift = oct_level-level;
            lo = cell >> shift;
            hi = lo+1;
            weight /= (real_t)((uint64_t)1 << shift);
          }
          else
          {
            int shift = level-oct_level;
            lo = cell << shift;
            hi = (cell+1) << shift;
          }
        }
        lo = (lo > first[d]) ? lo : first[d];
        hi = (hi < first[d]+count[d]) ? hi : first[d]+count[d];
        if( lo >= hi )
          return false;
        qmin[d] = lo - first[d];
        qmax[d] = hi - first[d];
      }
      return true;
    }
  };

  Contributions compute_contributions( const UserData& U )
  {
    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    const LightOctree& lmesh = pmesh.getLightOctree();
    Grid grid{ ndim, level, block, first, count };
    uint32_t bx = block[IX], by = block[IY];
    uint32_t nbCellsPerOct = block[IX]*block[IY]*block[IZ];
    uint64_t nbCells = (uint64_t)lmesh.getNumOctants()*nbCellsPerOct;
    idx3_t box = count;

    // Count contributions of each cell
    Kokkos::View<uint64_t*> offsets( "IOManager_cartesian::offsets", nbCells+1 );
    foreach_cell.foreach_cell( "IOManager_cartesian::count", U.getShape(),
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      uint64_t c = (uint64_t)iCell.iOct().iOct*nbCellsPerOct + iCell.i() + bx*( iCell.j() + by*iCell.k() );
      idx3_t qmin, qmax;
      real_t w;
      bool inside = grid.cell_range( lmesh.get_logical_coords(iCell.iOct()), lmesh.getLevel(iCell.iOct()),
                                     {iCell.i(), iCell.j(), iCell.k()}, qmin, qmax, w );
      offsets(c+1) = inside ? (qmax[IX]-qmin[IX])*(qmax[IY]-qmin[IY])*(qmax[IZ]-qmin[IZ]) : 0;
    });
    uint64_t nb_contribs = 0;
    Kokkos::parallel_scan( "IOManager_cartesian::offsets", nbCells+1,
      KOKKOS_LAMBDA( uint64_t c, uint64_t& sum, bool final )
    {
      sum += offsets(c);
      if( final )
        offsets(c) = sum;
    }, nb_contribs );
    DYABLO_ASSERT_HOST_RELEASE( nb_contribs < std::numeric_limits<uint32_t>::max(), "IOManager_cartesian : too many output cells per rank" );

    // Output cell and weight of each contribution
    Kokkos::View<uint64_t*> index( "IOManager_cartesian::index", nb_contribs );
    Kokkos::View<real_t*> weight( "IOManager_cartesian::weight", nb_contribs );
    foreach_cell.foreach_cell( "IOManager_cartesian::fill", U.getShape(),
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      uint64_t c = (uint64_t)iCell.iOct().iOct*nbCellsPerOct + iCell.i() + bx*( iCell.j() + by*iCell.k() );
      idx3_t qmin, qmax;
      real_t w;
      if( !grid.cell_range( lmesh.get_logical_coords(iCell.iOct()), lmesh.getLevel(iCell.iOct()),
                            {iCell.i(), iCell.j(), iCell.k()}, qmin, qmax, w ) )
        return;
      uint64_t i = offsets(c);
      for( uint64_t qz=qmin[IZ]; qz<qmax[IZ]; qz++ )
      for( uint64_t qy=qmin[IY]; qy<qmax[IY]; qy++ )
      for( uint64_t qx=qmin[IX]; qx<qmax[IX]; qx++ )
      {
        index(i) = (qz*box[IY] + qy)*box[IX] + qx;
        weight(i) = w;
        i++;
      }
    });

    // Group contributions to the same output cell into one slot
    Contributions res{ offsets, Kokkos::View<uint32_t*>("IOManager_cartesian::slot", nb_contribs), weight, {} };
    {
      auto index_host = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), index );
      auto slot_host = Kokkos::create_mirror_view( res.slot );
      std::vector<uint32_t> order( nb_contribs );
      std::iota( order.begin(), order.end(), 0 );
      std::sort( order.begin(), order.end(), [&](uint32_t a, uint32_t b){ return index_host(a) < index_host(b); } );
      for( uint32_t i : order )
      {
        if( res.slot_index.empty() || res.slot_index.back() != index_host(i) )
          res.slot_index.push_back( index_host(i) );
        slot_host(i) = res.slot_index.size()-1;
      }
      Kokkos::deep_copy( res.slot, slot_host );
    }
    return res;
  }

private:
  /// Read back the 2D datasets of `h5_filename` and write one image per field next to it (serial, on one rank)
  void write_bmp_images( const std::string& h5_filename ) const
  {
    uint32_t height = count[out_axes[0]];
    uint32_t width = count[out_axes[1]];
    if( (uint64_t)width*height*3 > std::numeric_limits<int32_t>::max() )
    {
      std::cout << "WARNING : IOManager_cartesian : " << width << "x" << height << " is too large for a bmp image, no image written" << std::endl;
      return;
    }
    std::string base = h5_filename.substr( 0, h5_filename.size()-3 ); // Without ".h5"
    std::vector<double> values( (uint64_t)width*height );
    hid_t file = H5Fopen(h5_filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    for( const std::string& field : fields )
    {
      hid_t dataset = H5Dopen2(file, field.c_str(), H5P_DEFAULT);
      H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
      H5Dclose(dataset);
      write_bmp( base + "_" + field + ".bmp", width, height, values );
    }
    H5Fclose(file);
  }

  /// 24-bit bmp, first row of `values` at the bottom, viridis colormap from min to max
  static void write_bmp( const std::string& filename, uint32_t width, uint32_t height, const std::vector<double>& values )
  {
    double vmin = std::numeric_limits<double>::max(), vmax = std::numeric_limits<double>::lowest();
    for( double v : values )
      if( std::isfinite(v) )
      {
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
      }

    uint32_t row_size = (3*width + 3) & ~3u; // Rows are padded to 4 bytes
    uint32_t data_size = row_size*height;
    uint8_t header[54] = {};
    auto put = [&]( int offset, uint32_t value, int bytes )
    {
      for( int i=0; i<bytes; i++ )
        header[offset+i] = (value >> (8*i)) & 0xff;
    };
    header[0] = 'B'; header[1] = 'M';
    put(2, 54+data_size, 4);   // File size
    put(10, 54, 4);            // Offset of pixel data
    put(14, 40, 4);            // BITMAPINFOHEADER size
    put(18, width, 4);
    put(22, height, 4);        // Positive height : bottom-up rows
    put(26, 1, 2);             // Planes
    put(28, 24, 2);            // Bits per pixel
    put(34, data_size, 4);
    // Resolution (pixels per meter) such that the longest side is displayed at 15cm by viewers that use it
    uint32_t pixels_per_meter = std::max( 1u, (uint32_t)std::lround( std::max(width, height) / 0.15 ) );
    put(38, pixels_per_meter, 4);
    put(42, pixels_per_meter, 4);

    std::ofstream out( filename, std::ios::binary );
    out.write( reinterpret_cast<const char*>(header), sizeof(header) );
    std::vector<uint8_t> row( row_size, 0 );
    for( uint32_t j=0; j<height; j++ )
    {
      for( uint32_t i=0; i<width; i++ )
      {
        double v = values[(uint64_t)j*width + i];
        uint8_t rgb[3] = {0, 0, 0}; // NaN and inf are black
        if( std::isfinite(v) )
        {
          double t = (vmax > vmin) ? (v-vmin)/(vmax-vmin) : 0.5;
          viridis( t, rgb );
        }
        row[3*i]   = rgb[2]; // bmp pixels are BGR
        row[3*i+1] = rgb[1];
        row[3*i+2] = rgb[0];
      }
      out.write( reinterpret_cast<const char*>(row.data()), row_size );
    }
  }

  /// Polynomial fit of the viridis colormap, t in [0,1]
  static void viridis( double t, uint8_t rgb[3] )
  {
    constexpr double c[7][3] = {
      { 0.2777273272234177,  0.005407344544966578, 0.3340998053353061 },
      { 0.1050930431085774,  1.404613529898575,    1.384590162594685  },
      {-0.3308618287255563,  0.214847559468213,    0.09509516302823659},
      {-4.634230498983486,  -5.799100973351585,  -19.33244095627987   },
      { 6.228269936347081,  14.17993336680509,    56.69055260068105   },
      { 4.776384997670288, -13.74514537774601,   -65.35303263337234   },
      {-5.435455855934631,   4.645852612178535,   26.3124352495832    } };
    t = std::clamp( t, 0.0, 1.0 );
    for( int k=0; k<3; k++ )
    {
      double x = c[6][k];
      for( int p=5; p>=0; p-- )
        x = c[p][k] + t*x;
      rgb[k] = (uint8_t)std::lround( 255*std::clamp(x, 0.0, 1.0) );
    }
  }

  template< typename T >
  static void write_attribute( hid_t location, const char* name, const T& value )
  {
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attr = H5Acreate2(location, name, hdf5_type_id<T>(), space, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(attr, hdf5_type_id<T>(), &value);
    H5Aclose(attr);
    H5Sclose(space);
  }

  /// Collective write of planes [plane_begin, plane_end) of the slowest axis, held by this rank in `slab`
  void write_field( hid_t file, const std::string& name, const hid_t coords[3],
                    const std::vector<real_t>& slab, uint64_t plane_begin, uint64_t plane_end )
  {
    int rank = out_axes.size();
    std::vector<hsize_t> dims( rank ), start( rank, 0 ), local( rank );
    for( int i=0; i<rank; i++ )
      dims[i] = local[i] = count[out_axes[i]];
    start[0] = plane_begin;
    local[0] = plane_end - plane_begin;

    hid_t filespace = H5Screate_simple(rank, dims.data(), nullptr);
    hid_t memspace = H5Screate_simple(rank, local.data(), nullptr);
    if( local[0] > 0 )
      H5Sselect_hyperslab(filespace, H5S_SELECT_SET, start.data(), nullptr, local.data(), nullptr);
    else
    {
      H5Sselect_none(filespace);
      H5Sselect_none(memspace);
    }
    hid_t file_type = output_double ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT;
    hid_t dataset = H5Dcreate2(file, name.c_str(), file_type, filespace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    DYABLO_ASSERT_HOST_RELEASE( dataset >= 0, "IOManager_cartesian : could not create dataset " << name );
    hid_t xfer = H5Pcreate(H5P_DATASET_XFER);
#ifdef DYABLO_USE_MPI
    H5Pset_dxpl_mpio(xfer, H5FD_MPIO_COLLECTIVE);
#endif
    H5Dwrite(dataset, hdf5_type_id<real_t>(), memspace, filespace, xfer, slab.data());
    H5Pclose(xfer);
    for( int i=0; i<rank; i++ )
      H5DSattach_scale(dataset, coords[out_axes[i]], i);
    H5Dclose(dataset);
    H5Sclose(memspace);
    H5Sclose(filespace);
  }

  ForeachCell& foreach_cell;
  Timers& timers;
  std::string output_dir, filename_prefix;
  std::vector<std::string> fields;
  bool output_double;
  bool write_images;
  int ndim, level_min, level;
  Kokkos::Array<uint32_t,3> block;
  idx3_t first, count;   // Output box in cells at `level` in the whole domain
  pos_t origin, cell_size;
  std::vector<int> out_axes; // Dataset axes, slowest first
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::IOManagerFactory, dyablo::IOManager_cartesian, "IOManager_cartesian" );
