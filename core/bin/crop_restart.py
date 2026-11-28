#!/usr/bin/env python3
"""
Generate the .ini of a run that loads a grid-aligned subdomain of a restart file
(initial_conditions = restart_subdomain).

Examples:
  # 3D sub-box
  crop_restart.py restart_run_1000.ini -o crop.ini --x 0.25 0.75 --y 0 0.5 --z 0.5 1
  # 2D slice of a 3D restart, at z=0.43, cropped in x
  crop_restart.py restart_run_1000.ini -o slice.ini --x 0.25 0.75 --slice-z 0.43

Axes that are not given keep the full source extent. Bounds must lie on the source octant grid
at some level L (the smallest such level is chosen, or use --level). The cropped run starts at
level_min = ceil(log2(largest size in octants at L)), as AMRmesh requires : every level is shifted
down by L - level_min (level_max included).
"""

import argparse
import configparser
import math
import sys

AXES = "xyz"


def fail(msg):
    sys.exit("crop_restart.py: error: " + msg)


def read_ini(filename):
    ini = configparser.ConfigParser(inline_comment_prefixes=(";", "#"), interpolation=None, strict=False)
    with open(filename) as f:
        ini.read_file(f)
    return ini


def get(ini, section, name, default=None, type_=str):
    if ini.has_option(section, name):
        return type_(ini.get(section, name).strip())
    if default is None:
        fail(f"[{section}] {name} not found in source .ini")
    return default


def source_geometry(ini):
    """Same defaults as AMRmesh::parse_parameters() and AMRBlockForeachCell"""
    ndim = get(ini, "mesh", "ndim", 3, int)
    if ini.has_option("amr", "level_min"):
        level_min = get(ini, "amr", "level_min", type_=int)
        width = 1 << level_min
        coarse = [get(ini, "amr", f"coarse_oct_resolution_{a}", width if (a != "z" or ndim == 3) else 1, int) for a in AXES]
    else:
        coarse = [get(ini, "amr", f"coarse_oct_resolution_{a}", 1 if a == "z" else None, int) for a in AXES]
        level_min = get(ini, "amr", "level_min", math.ceil(math.log2(max(coarse))), int)
    level_max = get(ini, "amr", "level_max", level_min + 3, int)
    block = [get(ini, "amr", f"b{a}", 1 if a == "z" else None, int) for a in AXES]
    lo = [get(ini, "mesh", f"{a}min", 0.0, float) for a in AXES]
    hi = [get(ini, "mesh", f"{a}max", 1.0, float) for a in AXES]
    periodic = [any(get(ini, "mesh", f"boundary_type_{a}{s}", "absorbing").lower() == "periodic" for s in ("min", "max"))
                for a in AXES]
    return dict(ndim=ndim, level_min=level_min, level_max=level_max, coarse=coarse, block=block,
                lo=lo, hi=hi, periodic=periodic)


def octant_count(geo, d, level):
    return geo["coarse"][d] << (level - geo["level_min"])


def align(geo, d, bounds, level, tol=1e-6):
    """Return (origin, size) in octants at `level` if bounds are aligned, else None"""
    n = octant_count(geo, d, level)
    dx = (geo["hi"][d] - geo["lo"][d]) / n
    a, b = ((v - geo["lo"][d]) / dx for v in bounds)
    ia, ib = round(a), round(b)
    if abs(a - ia) > tol or abs(b - ib) > tol:
        return None
    if not (0 <= ia < ib <= n):
        fail(f"{AXES[d]} bounds {bounds} are outside the source domain [{geo['lo'][d]}, {geo['hi'][d]}]")
    return ia, ib - ia


def nearest_aligned(geo, d, bounds, level):
    n = octant_count(geo, d, level)
    dx = (geo["hi"][d] - geo["lo"][d]) / n
    a = math.floor((bounds[0] - geo["lo"][d]) / dx + 1e-6)
    b = math.ceil((bounds[1] - geo["lo"][d]) / dx - 1e-6)
    return geo["lo"][d] + a * dx, geo["lo"][d] + b * dx


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source_ini", help=".ini written next to the restart file (restart_<prefix>_<iter>.ini)")
    parser.add_argument("-o", "--output", required=True, help="cropped .ini to write")
    for a in AXES:
        parser.add_argument(f"--{a}", nargs=2, type=float, metavar=(f"{a.upper()}MIN", f"{a.upper()}MAX"),
                            help=f"subdomain bounds along {a} (default: full source extent)")
    parser.add_argument("--slice-z", type=float, metavar="Z", help="extract the 2D plane of cells containing z=Z")
    parser.add_argument("--level", type=int, help="level at which the bounds are aligned (default: smallest possible)")
    parser.add_argument("--restart", help="restart .h5 file (default: [restart] filename of the source .ini)")
    args = parser.parse_args()

    ini = read_ini(args.source_ini)
    geo = source_geometry(ini)
    ndim = geo["ndim"]
    is_slice = args.slice_z is not None

    if is_slice and ndim != 3:
        fail("--slice-z requires a 3D source")
    if is_slice and args.z is not None:
        fail("--z and --slice-z are exclusive")
    if ndim == 2 and args.z is not None:
        fail("--z given for a 2D source")

    cropped_axes = [0, 1] if (ndim == 2 or is_slice) else [0, 1, 2]
    bounds = {}
    for d in cropped_axes:
        b = getattr(args, AXES[d])
        bounds[d] = tuple(b) if b is not None else (geo["lo"][d], geo["hi"][d])
        if bounds[d][0] >= bounds[d][1]:
            fail(f"empty {AXES[d]} bounds {bounds[d]}")

    # Choose level L at which every bound is aligned
    levels = [args.level] if args.level is not None else range(geo["level_min"], geo["level_max"] + 1)
    L, box = None, None
    for level in levels:
        if not (geo["level_min"] <= level <= geo["level_max"]):
            fail(f"--level must be in [{geo['level_min']}, {geo['level_max']}]")
        box = {d: align(geo, d, bounds[d], level) for d in cropped_axes}
        if all(v is not None for v in box.values()):
            L = level
            break
    if L is None:
        level = levels[-1]
        msg = "\n".join(f"  {AXES[d]}: {bounds[d]} -> {nearest_aligned(geo, d, bounds[d], level)}" for d in cropped_axes)
        fail(f"bounds are not aligned on the source octant grid at level {level}, nearest aligned bounds:\n{msg}")

    origin = [0, 0, 0]
    size = [1, 1, 1]
    new_lo = list(geo["lo"])
    new_hi = list(geo["hi"])
    for d in cropped_axes:
        origin[d], size[d] = box[d]
        dx = (geo["hi"][d] - geo["lo"][d]) / octant_count(geo, d, L)
        new_lo[d] = geo["lo"][d] + origin[d] * dx
        new_hi[d] = geo["lo"][d] + (origin[d] + size[d]) * dx

    # Write cropped .ini
    for section in ("run", "mesh", "amr", "restart"):
        if not ini.has_section(section):
            ini.add_section(section)
    ini.set("run", "initial_conditions", "restart_subdomain")
    if args.restart is not None:
        ini.set("restart", "filename", args.restart)
    elif not ini.has_option("restart", "filename"):
        fail("[restart] filename not found in source .ini, use --restart")
    for opt in ("slice_z_index", "slice_level"):
        ini.remove_option("restart", opt)

    # AMRmesh requires the coarse grid to be more than half of 2^level_min in at least one axis
    new_level_min = (max(size[d] for d in cropped_axes) - 1).bit_length()
    level_shift = L - new_level_min
    ini.set("restart", "subdomain_level", str(L))
    ini.set("amr", "level_min", str(new_level_min))
    ini.set("amr", "level_max", str(geo["level_max"] - level_shift))
    for d in range(3):
        ini.set("restart", f"subdomain_origin_{AXES[d]}", str(origin[d]))
        ini.set("amr", f"coarse_oct_resolution_{AXES[d]}", str(size[d]))
    for d in cropped_axes:
        ini.set("mesh", f"{AXES[d]}min", repr(new_lo[d]))
        ini.set("mesh", f"{AXES[d]}max", repr(new_hi[d]))
        full = origin[d] == 0 and size[d] == octant_count(geo, d, L)
        if geo["periodic"][d] and not full:
            print(f"WARNING: {AXES[d]} was periodic in the source, set to absorbing in the cropped domain")
            for s in ("min", "max"):
                ini.set("mesh", f"boundary_type_{AXES[d]}{s}", "absorbing")

    if is_slice:
        nz = octant_count(geo, 2, geo["level_max"]) * geo["block"][2]
        dz = (geo["hi"][2] - geo["lo"][2]) / nz
        iz = math.floor((args.slice_z - geo["lo"][2]) / dz)
        if not (0 <= iz < nz):
            fail(f"--slice-z {args.slice_z} is outside the source domain [{geo['lo'][2]}, {geo['hi'][2]}]")
        ini.set("mesh", "ndim", "2")
        ini.set("amr", "bz", "1")
        ini.set("amr", "coarse_oct_resolution_z", "1")
        ini.set("restart", "slice_z_index", str(iz))
        ini.set("restart", "slice_level", str(geo["level_max"]))
        print(f"Slice: cell {iz} at level {geo['level_max']}, z = {geo['lo'][2] + (iz + 0.5) * dz!r}")

    with open(args.output, "w") as f:
        ini.write(f)

    print(f"Subdomain aligned at level {L}: origin {origin[:len(cropped_axes)]}, "
          f"size {size[:len(cropped_axes)]} octants")
    print(f"Levels shifted by -{level_shift}: level_min {new_level_min}, level_max {geo['level_max'] - level_shift} "
          f"(source level_max {geo['level_max']})")
    for d in cropped_axes:
        print(f"  {AXES[d]}: [{new_lo[d]!r}, {new_hi[d]!r}]")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
