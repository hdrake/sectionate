import warnings
import numpy as np
import xarray as xr
import dask

from .gridutils import (
    corner_offset, coord_dict, get_facedim,
)
from .section import distance_on_unit_sphere


def uvindices_from_qindices(grid, i_c, j_c, f_c=None):
    """
    Find the `grid` indices of the velocity points defined by the consecutive indices of
    N vorticity points -- at most N-1 of them, one per step between distinct corners (a seam
    crossing written with both spellings of one corner gives none; see "q") --
    automatically reading the vorticity corner position from `grid` metadata ('outer',
    'right', or 'left'; see `gridutils.corner_offset`).

    PARAMETERS:
    -----------
    grid: xgcm.Grid
        Grid object describing ocean model grid and containing data variables
    i_c: array of int
        vorticity point indices along "X" dimension
    j_c: array of int
        vorticity point indices along "Y" dimension
    f_c: array of int or None
        Tile (face) indices of the vorticity points. Required on a multi-tile grid
        (`face_connections`); may be None on a single-tile grid.

    RETURNS:
    --------
    uvindices : dict
        Dictionary containing:
          - "var" : "U" if corresponding to "X"-direction velocity (usually nominally zonal), "V" otherwise
          - "i" : "X"-dimension index of appropriate "U" or "V" velocity
          - "j" : "Y"-dimension index of appropriate "U" or "V" velocity
          - "Yinc" : True if the step runs in the positive "j"-index direction
          - "Xinc" : True if the step runs in the positive "i"-index direction
            (both in the index frame of the face that stores the velocity, which on a
            rotated tile is not the frame of the corner the step starts from)
          - "face" : tile (face) index of the velocity point (only when `f_c` is given)
          - "Lsign" : +1 if the velocity's positive direction points left of the section's
            direction of travel, else -1 (consistent across rotated tile seams)
          - "q" : for each velocity face, the index into `i_c`/`j_c` of the corner it starts
            at (a seam crossing written with both spellings of a corner gives no face)
    """
    from .topology import corner_topology

    i_c = np.asarray(i_c, dtype=np.int64)
    j_c = np.asarray(j_c, dtype=np.int64)
    topology = corner_topology(grid)
    t = topology.t

    # Which physical corner each given index denotes. Everything below is decided
    # from these, so it does not matter which of a corner's spellings the caller
    # used, nor whether a seam crossing was written with both of them or one.
    nodes = topology.nodes_at(i_c, j_c, f_c)
    faces = np.zeros_like(i_c) if f_c is None else np.asarray(f_c, dtype=np.int64)

    handed = topology.face_handedness
    var, vi, vj, vface, lsign, qq, xinc, yinc = [], [], [], [], [], [], [], []

    for k in range(nodes.size - 1):
        a, b = int(nodes[k]), int(nodes[k + 1])
        if a == b:
            # Two spellings of one corner. The step spans no cell, so it is not a
            # velocity face -- this is how a seam crossing is written, and dropping
            # it here is what stops the crossing being counted twice.
            continue
        stored = topology.edge_velocities(a, b)
        if not stored:
            raise ValueError(
                f"The section steps from corner (face={faces[k]}, j={j_c[k]}, "
                f"i={i_c[k]}) to (face={faces[k+1]}, j={j_c[k+1]}, i={i_c[k+1]}), "
                "which is not one step across a velocity face. Either the two "
                "corners are not neighbours on this grid, or the face between them "
                "is stored on none of its arrays. A section must step from each "
                "corner to an adjacent one."
            )
        # Read the face in the spelling the section was actually written in. Where a
        # fold stores one edge twice, the two copies sit in mirrored frames and carry
        # opposite signs, so a section that runs out and back along such a row only
        # cancels if each traversal is read in its own frame. Falling back to the
        # section's face, and then to any storage, covers a crossing written in the
        # frame it is leaving.
        want = (
            (int(faces[k]), int(j_c[k]) + t, int(i_c[k]) + t),
            (int(faces[k + 1]), int(j_c[k + 1]) + t, int(i_c[k + 1]) + t),
        )
        pick = next(
            (s for s in stored if s.slots == want),
            next((s for s in stored if s.face == faces[k]), stored[0]),
        )
        v, f, jv, iv, step = pick.var, pick.face, pick.j, pick.i, pick.step

        if v == "U":
            # `+x` velocity: it points left of travel when travel runs in `-y`.
            s = -1 if step[0] > 0 else 1
        else:
            # `+y` velocity: it points left of travel when travel runs in `+x`.
            s = 1 if step[1] > 0 else -1

        var.append(v)
        vi.append(int(iv))
        vj.append(int(jv))
        vface.append(int(f))
        lsign.append(int(s) * int(handed[f]))
        xinc.append(bool(step[1] > 0))
        yinc.append(bool(step[0] > 0))
        qq.append(k)

    uvindices = {
        "var": np.array(var, dtype="<U2"),
        "i": np.array(vi, dtype=np.int64),
        "j": np.array(vj, dtype=np.int64),
        "Yinc": np.array(yinc, dtype=bool),
        "Xinc": np.array(xinc, dtype=bool),
        "Lsign": np.array(lsign, dtype=np.int64),
        "q": np.array(qq, dtype=np.int64),
    }
    if f_c is not None:
        uvindices["face"] = np.array(vface, dtype=np.int64)
    return uvindices


def uvcoords_from_uvindices(grid, uvindices):
    """
    Find the (lons,lats) coordinates of the N-1 velocity points defined by `uvindices` (returned by `uvindices_from_qindices`).
    Assumes the names of longitude and latitude coordinates in `grid` contain the sub-strings "lon" and "lat", respectively,
    but otherwise finds the names using `grid` metadata.

    PARAMETERS:
    -----------
    grid: xgcm.Grid
        Grid object describing ocean model grid and containing data variables
    uvindices : dict
        Dictionary returned by `sectionate.transports.uvindices_from_qindices`, containing:
          - "var" : "U" if corresponding to "X"-direction velocity (usually nominally zonal), "V" otherwise
          - "i" : "X"-dimension index of appropriate "U" or "V" velocity
          - "j" : "Y"-dimension index of appropriate "U" or "V" velocity
          - "Yinc" : True if the step runs in the positive "j"-index direction
          - "Xinc" : True if the step runs in the positive "i"-index direction
            (both in the index frame of the face that stores the velocity, which on a
            rotated tile is not the frame of the corner the step starts from)

    RETURNS:
    --------
    lons : np.ndarray(float)
    lats : np.ndarray(float)
    """
    lons, lats = np.zeros(len(uvindices["var"])), np.zeros(len(uvindices["var"]))

    ds = grid._ds
    coords = coord_dict(grid)
    geo_coords = [c for c in list(ds.coords) if ("lon" in c) or ("lat" in c)]
    center_names = {f"geo{d}_center":c for d,c in
              {d:c for d in ["lon", "lat"] for c in geo_coords
               if ((coords["X"]["center"] in ds[c].coords) and
                   (coords["Y"]["center"] in ds[c].coords))
               if d in c}.items()}
    u_names = {f"geo{d}_u":c for d,c in
              {d:c for d in ["lon", "lat"] for c in geo_coords
               if ((coords["X"]["corner"] in ds[c].coords) and 
                   (coords["Y"]["center"] in ds[c].coords))
               if d in c}.items()}
    v_names = {f"geo{d}_v":c for d,c in
              {d:c for d in ["lon", "lat"] for c in geo_coords
               if ((coords["X"]["center"] in ds[c].coords) and
                   (coords["Y"]["corner"] in ds[c].coords))
               if d in c}.items()}
    corner_names = {f"geo{d}_corner":c for d,c in
              {d:c for d in ["lon", "lat"] for c in geo_coords
               if ((coords["X"]["corner"] in ds[c].coords) and
                   (coords["Y"]["corner"] in ds[c].coords))
               if d in c}.items()}

    facedim = get_facedim(grid)
    faces = uvindices.get("face")

    for p in range(len(uvindices["var"])):
        var, i, j = uvindices["var"][p], uvindices["i"][p], uvindices["j"][p]
        # On multi-tile grids, also select the velocity point's face.
        fsel = {facedim: int(faces[p])} if (facedim is not None and faces is not None) else {}
        if var == "U":
            if (f"geolon_u" in u_names) and (f"geolat_u" in u_names):
                lon = ds[u_names[f"geolon_u"]].isel({
                    coords["X"]["corner"]:i,
                    coords["Y"]["center"]:j,
                    **fsel
                }).values
                lat = ds[u_names[f"geolat_u"]].isel({
                    coords["X"]["corner"]:i,
                    coords["Y"]["center"]:j,
                    **fsel
                }).values
            elif (f"geolon_corner" in corner_names) and (f"geolat_center" in center_names):
                lon = ds[corner_names[f"geolon_corner"]].isel({
                    coords["X"]["corner"]:i,
                    coords["Y"]["corner"]:j,
                    **fsel
                }).values
                lat = ds[center_names[f"geolat_center"]].isel({
                    coords["X"]["center"]:wrap_idx(i, grid, "X"),
                    coords["Y"]["center"]:wrap_idx(j, grid, "Y"),
                    **fsel
                }).values
            else:
                raise ValueError("Cannot locate grid coordinates necessary to\
                identify U-velociy faces.")
        elif var == "V":
            if (f"geolon_v" in v_names) and (f"geolat_v" in v_names):
                lon = ds[v_names[f"geolon_v"]].isel({
                    coords["X"]["center"]:wrap_idx(i, grid, "X"),
                    coords["Y"]["corner"]:j,
                    **fsel
                }).values
                lat = ds[v_names[f"geolat_v"]].isel({
                    coords["X"]["center"]:wrap_idx(i, grid, "X"),
                    coords["Y"]["corner"]:j,
                    **fsel
                }).values
            elif (f"geolon_center" in center_names) and (f"geolat_corner" in corner_names):
                lon = ds[center_names[f"geolon_center"]].isel({
                    coords["X"]["center"]:wrap_idx(i, grid, "X"),
                    coords["Y"]["center"]:wrap_idx(j, grid, "Y"),
                    **fsel
                }).values
                lat = ds[corner_names[f"geolat_corner"]].isel({
                    coords["X"]["corner"]:i,
                    coords["Y"]["corner"]:j,
                    **fsel
                }).values
            else:
                raise ValueError("Cannot locate grid coordinates necessary to\
                identify V-velociy faces.")
        lons[p] = lon
        lats[p] = lat
    return lons, lats
    
def uvcoords_from_qindices(grid, i_c, j_c, f_c=None):
    """
    Directly finds coordinates of velocity points from vorticity point indices, wrapping other functions.

    PARAMETERS:
    -----------
    grid: xgcm.Grid
        Grid object describing ocean model grid and containing data variables
    i_c: array of int
        vorticity point indices along "X" dimension
    j_c: array of int
        vorticity point indices along "Y" dimension
    f_c: array of int or None
        Tile (face) indices of the vorticity points; required on a multi-tile grid. Pass
        what `grid_section` returned.

    RETURNS:
    --------
    lons : np.ndarray(float)
    lats : np.ndarray(float)
    """
    return uvcoords_from_uvindices(
        grid,
        uvindices_from_qindices(grid, i_c, j_c, f_c=f_c),
    )

# xgcm positions at which a vertical *interface* (cell-edge) coordinate can sit,
# as opposed to the "center" position where the paired layer coordinate sits.
_INTERFACE_POSITIONS = ("outer", "inner", "left", "right")


def _interface_coords(grid, da):
    """Interface (cell-edge) coordinates matching the vertical dimensions `da` carries.

    A transport's layer (cell-center) coordinate needs no help: it is one of the
    transport's own dimensions, so it rides along from `utr`/`vtr` into the section.
    Its interface coordinate cannot -- it is one point longer, and so is a dimension of
    nothing on the section. The grid knows it, though: an axis that registers one of
    `da`'s dimensions at its "center" position names the matching interface coordinate
    at one of its interface positions.

    Keyed off the data's own dimensions rather than off an axis called "Z", so a
    vertical axis under any name is found, and a grid that declares only its horizontal
    axes (as most grids handed to sectionate do, since sections are only ever traced
    horizontally) simply contributes nothing.

    Only names present in `grid._ds` are returned: xgcm requires an axis' positions to
    name *dimensions*, but a dimension need not carry coordinate values.
    """
    coords = {}
    for axis in grid.axes.values():
        positions = axis.coords
        if positions.get("center") not in da.dims:
            continue
        name = next(
            (positions[pos] for pos in _INTERFACE_POSITIONS
             if positions.get(pos) in grid._ds),
            None
        )
        if name is not None:
            coords[name] = grid._ds[name]
    return coords


def convergent_transport(
    grid,
    i_c,
    j_c,
    f_c=None,
    utr="umo",
    vtr="vmo",
    outname="conv_mass_transport",
    sect_coord="sect",
    geometry="spherical",
    positive_in=True,
    cell_widths={"U":"dyCu", "V":"dxCv"},
    ):
    """
    Lazily calculates extensive transports normal to a section, with the sign convention of positive into the spherical polygon
    defined by the section, unless overridden by changing the "positive_in=True" keyword argument. Supports curvlinear geometries
    and complicated grid topologies, as long as the grid is *locally* orthogonal.
    Lazily broadcasts the calculation in all dimensions except ("X", "Y").

    PARAMETERS:
    -----------
    grid: xgcm.Grid
        Grid object describing ocean model grid and containing data variables. Must include variables "utr" and "vtr" (see kwargs).
    i_c: array of int
        Vorticity point indices along "X" dimension.
    j_c: array of int
        Vorticity point indices along "Y" dimension.
    f_c: array-like or None
        Vorticity point face (tile) indices; required on multi-tile grids (those with
        `face_connections`). Pass what `grid_section` returned.
    utr: str
        Name of "X"-direction tracer transport
    vtr: str
        Name of "Y"-direction tracer transport
    outname : str
        Name of output xr.DataArray variable. Default: "conv_mass_transport".
    sect_coord: str
        Name of the dimension describing along-section data in the output. Default: "sect".
    geometry : str
        Geometry to use to check orientation of the section. Supported geometries are ["cartesian", "spherical"].
        Default: "spherical". With "cartesian" the loop's orientation, and the side a
        `positive_in` point is on, are decided in the plane of the grid's X/Y coordinates.
        The grid's corner coordinates are still read as longitude/latitude in degrees to
        measure each tile's handedness, so a plane grid with coordinates in metres is not
        yet supported (it raises when the topology is built).
    positive_in : bool, (lon, lat) tuple, or xr.DataArray of type bool
        Which way is positive for a *closed* section. A closed loop on the sphere splits it into
        two sides, and by default **inside is the side of the loop that does not contain the
        North Pole**: the region a local box draws around, or everything south of a ring that
        encircles the globe (as for an overturning streamfunction). A loop that passes through
        the North Pole has no such side, and its inside is the smaller one.
        If True, positive transport is into that inside; if False, out of it.
        If a (lon, lat) point, inside is instead the side containing that point, e.g.
        `positive_in=(0, 90)` to count transport into the Arctic as positive.
        Both rules hold for any loop that does not cross itself, however re-entrant. A loop
        that crosses itself (a figure eight) has no single inside, and this is not detected:
        the result is the convergence into one lobe minus that into the other, and the point
        only picks which lobe counts as positive.
        If a boolean xr.DataArray cell mask, inside is where the mask is True. The mask must be
        True on one side of every face of the section and False on the other; otherwise a
        ValueError is raised (see `is_mask_inside`).
        For *open* sections (that do not end on the corner they started from) there is no enclosing
        polygon, so "inwards"/"outwards" is undefined. In that case the sign instead follows the
        left-of-transect convention: `positive_in=True` makes positive transport point to the LEFT
        of the section as it is traversed from the first to the last waypoint, and `positive_in=False`
        flips it to the right. A UserWarning is raised so the orientation can be verified.
    cell_widths : dict
        Values of "U" and "V" items in `cell_widths` correspond to the names of the coordinates describing the width of
        velocity cells. If they are both present in `grid._ds`, accumulate distance along the section and add it to the
        returned xr.DataArray.

    RETURNS:
    --------
    dsout : xr.Dataset
        Contains the calculated normal transport and the coordinates of the contributing velocity points (`lon`, `lat`),
        as well as some useful metadata, such as whether each point corresponds to a "U" or "V" velocity and whether
        the sign of the transport had to be flipped to make it point inwards.

        Vertical coordinates are not named anywhere in the call: the layer (cell-center)
        coordinate is inherited from `utr`/`vtr`, being one of their dimensions, and the
        matching interface (cell-edge) coordinate is read off whichever axis of `grid`
        registers that layer dimension at its "center" position. Declare the vertical
        axis on the `xgcm.Grid` (e.g. `coords={..., "Z": {"center": "z_l", "outer":
        "z_i"}}`) if the interface coordinate is wanted downstream.
    """

    # On a multi-tile grid the contributing velocity face varies along the section
    # (`uvindices["face"]`); it is selected pointwise in every `.isel` below.
    facedim = get_facedim(grid) if f_c is not None else None

    uvindices = uvindices_from_qindices(grid, i_c, j_c, f_c=f_c)
    uvcoords = uvcoords_from_qindices(grid, i_c, j_c, f_c=f_c)

    sect = xr.Dataset()
    sect = sect.assign_coords({
        sect_coord: xr.DataArray(
            np.arange(uvindices["i"].size),
            dims=(sect_coord,)
        )
    })
    sect["i"] = xr.DataArray(uvindices["i"], dims=sect_coord)
    sect["j"] = xr.DataArray(uvindices["j"], dims=sect_coord)
    if facedim is not None:
        sect["face"] = xr.DataArray(uvindices["face"], dims=sect_coord)
    fsel = {facedim: sect["face"]} if facedim is not None else {}
    sect["var"] = xr.DataArray(uvindices["var"], dims=sect_coord)
    sect["Umask"] = xr.DataArray(uvindices["var"]=="U", dims=sect_coord)
    sect["Vmask"] = xr.DataArray(uvindices["var"]=="V", dims=sect_coord)

    # Per-edge sign: +1 if the velocity's positive direction points left of the
    # section's direction of travel. Both are read in the frame the velocity is
    # stored in, so a rotated or reversed seam needs no special case, and an edge
    # whose two corners happen to coincide still gets a definite answer.
    sect["Lsign"] = xr.DataArray(uvindices["Lsign"], dims=sect_coord)

    if geometry not in ("spherical", "cartesian"):
        raise ValueError('`geometry` must be "spherical" or "cartesian".')
    mask_types = (np.ndarray, dask.array.Array, xr.DataArray)
    # As the caller asked, for the output's metadata (a mask is recorded as "mask").
    positive_in_requested = "mask" if isinstance(positive_in, mask_types) else str(positive_in)
    inside_point = None
    if isinstance(positive_in, (tuple, list)) or (
        isinstance(positive_in, np.ndarray) and positive_in.ndim == 1 and positive_in.dtype != bool
    ):
        if len(positive_in) != 2:
            raise ValueError("`positive_in` given as a point must be (lon, lat), in degrees.")
        inside_point, positive_in = tuple(float(x) for x in positive_in), True
    elif not isinstance(positive_in, (bool, np.bool_) + mask_types):
        raise TypeError(
            "`positive_in` must be True or False, a (lon, lat) point inside the region, or a "
            f"boolean cell mask; got {positive_in!r}."
        )
    if isinstance(positive_in, mask_types):
        positive_in = is_mask_inside(positive_in, grid, sect)

    else:
        if (geometry == "cartesian") and (grid.axes["X"].padding == "periodic"):
            raise ValueError("Periodic cartesian domains are not yet supported!")
        # Closed means the section ends on the corner it started from, as the grid's
        # topology says, not as its stored coordinates happen to put it: two distinct
        # corners can share a position (a tripolar cap's singular meridian), and a seam
        # corner has several index spellings.
        from .topology import corner_topology
        topology = corner_topology(grid)
        nodes = topology.nodes_at(i_c, j_c, f_c)
        section_is_open = nodes[0] != nodes[-1]
        lons_q = topology.node_lon[nodes]
        lats_q = topology.node_lat[nodes]
        if section_is_open and inside_point is not None:
            raise ValueError(
                "`positive_in` was given as a point inside the region, but this section is open "
                "(it does not end on the corner it started from), so it has no inside. Pass "
                "`positive_in=True` or `False` to choose the left- or right-of-transect sign."
            )
        if section_is_open:
            # An open section encloses no polygon, so the inward/outward meaning of
            # `positive_in` is undefined. Fall back to the left-of-transect convention:
            # `positive_in=True` keeps the per-edge `Lsign` (positive transport to the LEFT
            # of travel, from the first waypoint to the last) and `positive_in=False` flips
            # it to the right. No polygon-orientation correction is applied.
            warnings.warn(
                "This section is open (it does not end on the corner it started from), so it does "
                "not enclose a polygon and the inward/outward sense of `positive_in` is undefined. "
                "Sectionate applies the left-of-transect convention instead: with `positive_in=True` "
                "positive transport points to the LEFT of the section as it is traversed from the "
                "first to the last waypoint (set `positive_in=False` to flip to right-of-transect). "
                "Verify the sign matches your expectations, e.g. by plotting the section's normal vectors."
            )
        else:
            # Closed section encloses a polygon: orient so `positive_in` means "into" it.
            if inside_point is not None:
                # Inside is the side holding the given point: it is on the left of travel
                # exactly when the point is.
                if geometry == "cartesian":
                    counterclockwise = _planar_left_side_contains(lons_q, lats_q, *inside_point)
                else:
                    counterclockwise = _left_side_contains(lons_q, lats_q, *inside_point)
            else:
                # Inside is the side of the loop without the North Pole.
                counterclockwise = is_section_counterclockwise(
                    lons_q, lats_q, geometry=geometry
                )
            positive_in = positive_in ^ (not(counterclockwise))
    orient_fact = 1 if positive_in else -1

    coords = coord_dict(grid)
    usel = {
        coords["X"]["corner"]: sect["i"],
        coords["Y"]["center"]: wrap_idx(sect["j"], grid, "Y"),
        **fsel
    }
    vsel = {
        coords["X"]["center"]: wrap_idx(sect["i"], grid, "X"),
        coords["Y"]["corner"]: sect["j"],
        **fsel
    }
    
    u = grid._ds[utr]
    v = grid._ds[vtr]
    
    conv_umo_masked = u.isel(usel).fillna(0.)*sect["Umask"]
    conv_vmo_masked = v.isel(vsel).fillna(0.)*sect["Vmask"]
    conv_transport = xr.DataArray(
        (conv_umo_masked + conv_vmo_masked)*sect["Lsign"]*orient_fact,
    )
    dsout = xr.Dataset({outname: conv_transport})
    
    if ((cell_widths["U"] in grid._ds.coords) and
        (cell_widths["V"] in grid._ds.coords)):
        
        dsout = dsout.assign_coords({
            "dl": xr.DataArray(
                (
                    (grid._ds[cell_widths["U"]].isel(usel).fillna(0.)
                     *sect["Umask"])+
                    (grid._ds[cell_widths["V"]].isel(vsel).fillna(0.)
                     *sect["Vmask"])
                ),
                dims=(sect_coord,),
                attrs={"units":"m"}
            )
        })

    dsout = dsout.assign_coords({
        "sign": orient_fact*sect["Lsign"],
        "dir": xr.DataArray(
            np.array(["U" if u else "V" for u in sect["Umask"]]),
            coords=(dsout[sect_coord],),
            dims=(sect_coord,)
        ),
        "lon": xr.DataArray(
            uvcoords[0],
            coords=(dsout[sect_coord],),
            dims=(sect_coord,)
        ),
        "lat": xr.DataArray(
            uvcoords[1],
            coords=(dsout[sect_coord],),
            dims=(sect_coord,)
        ),
    })
    dsout[outname].attrs = {**dsout[outname].attrs, **{
        "orient_fact":orient_fact,
        "positive_in":positive_in_requested,
    }}

    # The layer (cell-center) coordinate arrived with `utr`/`vtr`; its interface
    # coordinate is a point longer and has to come from the grid (`_interface_coords`).
    dsout = dsout.assign_coords(_interface_coords(grid, dsout[outname]))

    return dsout

def is_section_counterclockwise(lons_c, lats_c, geometry="spherical"):
    """
    Whether the closed loop through the consecutive points (lons_c, lats_c) runs
    counterclockwise around its inside, i.e. with its inside on the left of travel. This is
    only meaningful if the section is closed, (lons_c[-1], lats_c[-1]) == (lons_c[0], lats_c[0]).

    If the section is *open* (its first and last points are more than 10 m apart), it is closed here with a
    great-circle segment from the last waypoint back to the first so that an orientation can still be
    computed, and a UserWarning is raised. Because that closure is arbitrary, the inward/outward sense is
    undefined for open sections; callers should instead rely on the left-of-transect convention (positive
    transport to the left of travel from the first to the last waypoint).

    For `geometry="spherical"`, the loop is a chain of great-circle arcs, and it bounds two regions,
    so "inside" needs a choice. Here inside is the side of the loop that does *not* contain the
    North Pole (a local box's interior, or everything south of a ring that encircles the globe).
    That is decided robustly, at any size and at any latitude, by `_left_side_contains`. A loop that
    passes through the North Pole has no such side; its inside is then the smaller of its two sides.

    For `geometry="cartesian"`, (lons_c, lats_c) are plane coordinates and the sign of the
    polygon's signed area decides.

    PARAMETERS:
    -----------
    lons_c : np.ndarray(float), longitude of corner points, in degrees
    lats_c : np.ndarray(float), latitude of corner points, in degrees
    geometry : str
        Geometry to use to check orientation of the section. Supported geometries are ["cartesian", "spherical"].
        Default: "spherical".

    RETURNS:
    --------
    counterclockwise : bool
    """
    if distance_on_unit_sphere(lons_c[0], lats_c[0], lons_c[-1], lats_c[-1]) > 10.:
        warnings.warn(
            "`is_section_counterclockwise` was called on an open section; it is closed here with "
            "a great-circle segment from the last waypoint back to the first so that an orientation "
            "can still be returned, but that orientation is arbitrary for an open section. For "
            "transports, do not rely on this: `convergent_transport` instead uses the well-defined "
            "left-of-transect convention (positive transport to the LEFT of travel, from the first "
            "waypoint to the last)."
        )
        lons_c = np.append(lons_c, lons_c[0])
        lats_c = np.append(lats_c, lats_c[0])
    
    if geometry == "spherical":
        if _distance_to_loop(lons_c, lats_c, 0., 90.) < _ON_LOOP_TOLERANCE:
            # The loop passes through the North Pole, so it has no side "without" it. Then
            # inside is the smaller of the two sides: such a loop is a cell or a small
            # region at the pole, never one that encircles the globe.
            return _area_on_left(lons_c, lats_c) < 2. * np.pi
        return not _left_side_contains(lons_c, lats_c, 0., 90.)
    elif geometry == "cartesian":
        return _planar_signed_area(lons_c, lats_c) < 0.
    else:
        raise ValueError("""Only "spherical" and "cartesian" geometries are currently supported.""")


# A point closer than this to a loop (in radians on the unit sphere; about 1 mm on the
# Earth) is treated as lying on it, so which side it is on is undefined.
_ON_LOOP_TOLERANCE = 1.e-3 / 6.371e6


def _planar_signed_area(X, Y):
    """Twice the signed area of the closed polygon (X, Y) in the plane, negative if counterclockwise
    (shoelace formula)."""
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    return np.sum((X[1:] - X[:-1]) * (Y[1:] + Y[:-1]))


def _closed_loop(lons, lats):
    """Unit vectors of the loop's points, with the first repeated at the end if it is not already."""
    p = _unit_vectors(lons, lats)
    return p if np.allclose(p[0], p[-1], rtol=0., atol=1.e-15) else np.vstack([p, p[:1]])


def _planar_left_side_contains(X, Y, x, y):
    """Whether the point (x, y) is on the left of the closed polygon (X, Y) in the plane:
    True if the polygon winds counterclockwise around the point, or, when the point is
    outside it, if the polygon runs clockwise, so that its left is the unbounded side."""
    X, Y = np.asarray(X, dtype=float) - x, np.asarray(Y, dtype=float) - y
    angles = np.arctan2(Y, X)
    winding = int(np.round(np.sum(np.angle(np.exp(1j * np.diff(angles)))) / (2 * np.pi)))
    if winding == 0:
        return _planar_signed_area(X, Y) > 0.
    return winding > 0


def _unit_vectors(lons, lats):
    lon, lat = np.deg2rad(np.asarray(lons, dtype=float)), np.deg2rad(np.asarray(lats, dtype=float))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _fan_area(apex, p):
    """
    Sum of the signed areas of the spherical triangles (apex, p[k], p[k+1]) over the closed
    loop p (unit vectors, first point repeated at the end, see `_closed_loop`), each triangle positive when the
    loop runs counterclockwise around it (Van Oosterom & Strackee, 1983).

    Why this tells which side of the loop the apex's antipode is on. Picture standing at
    the apex and adding up the signed area swept out by the arc from the apex (a "spoke")
    to a point going once round the loop. If the far point (the apex's antipode) is outside
    the loop, the sweeps add up to the area on the loop's left: a positive number. If the
    far point is inside, the spokes also sweep once round it, which takes away one whole
    sphere, so the total is that area minus 4*pi: a negative number.

    The same argument, more formally. Adjacent triangles share a spoke, traversed in
    opposite directions, so the spokes cancel and the triangles together make a surface
    whose boundary is the loop. The region L on the loop's left is another such surface,
    and two surfaces with the same boundary cover every point of the sphere the same
    number of times, up to a whole number m of spheres: sum = area(L) + 4*pi*m. Check at
    the antipode of the apex: no triangle reaches it (each lies within a hemisphere
    around the apex), so the fan covers it 0 times, while L covers it once if it is in L
    and 0 times if not. Hence m = -1 or m = 0, and as 0 < area(L) < 4*pi:

        sum > 0  exactly when the antipode of the apex is NOT on the loop's left.

    Example: a 1 degree box at the equator, fanned from the North Pole, sums to about
    +3e-4 (its area in steradians), so the South Pole is not on its left.

    In floating point the two cases are separated by min(area(L), 4*pi - area(L)), the
    smaller of the loop's two sides, not by a small difference of large numbers, so the
    answer is robust for any loop that encloses more than rounding error. The argument
    needs the loop to be simple (not crossing itself; a self-crossing loop has no single
    inside) and no arc to pass through the antipode of the apex.
    """
    b, c = p[:-1], p[1:]
    return _triangle_areas(apex, b, c).sum()


def _triangle_areas(apex, b, c):
    """Signed areas of the spherical triangles (apex, b[k], c[k]) (Van Oosterom & Strackee)."""
    numer = np.cross(b, c) @ apex
    denom = 1. + b @ apex + c @ apex + np.einsum("ij,ij->i", b, c)
    return 2. * np.arctan2(numer, denom)


def _distance_to_loop(lons, lats, lon, lat):
    """Angular distance (radians) from the point (lon, lat) to the closed loop of great-circle
    arcs through (lons, lats)."""
    p = _closed_loop(lons, lats)
    x = _unit_vectors(lon, lat)
    b, c = p[:-1], p[1:]
    to_vertex = np.arccos(np.clip(p @ x, -1., 1.)).min()
    n = np.cross(b, c)
    norm = np.linalg.norm(n, axis=-1)
    ok = norm > 0.
    n = n[ok] / norm[ok, None]
    # Foot of the perpendicular from x onto each arc's great circle, kept if it lies on the arc.
    foot = x - (n @ x)[:, None] * n
    on_arc = (
        (np.einsum("ij,ij->i", np.cross(b[ok], foot), n) >= 0.)
        & (np.einsum("ij,ij->i", np.cross(foot, c[ok]), n) >= 0.)
        & (np.linalg.norm(foot, axis=-1) > 0.)
    )
    to_arc = np.arcsin(np.clip(np.abs(n[on_arc] @ x), 0., 1.))
    return float(min(to_vertex, to_arc.min(initial=np.inf)))


def _left_side_contains(lons, lats, ref_lon, ref_lat):
    """
    Whether the point (ref_lon, ref_lat) is on the left of the closed loop (lons, lats), as
    the loop is travelled along great-circle arcs. See `_fan_area`, fanned from the
    point's antipode. Raises if the point lies on the loop, where it is on neither side.
    """
    if _distance_to_loop(lons, lats, ref_lon, ref_lat) < _ON_LOOP_TOLERANCE:
        raise ValueError(
            f"The closed section passes through ({ref_lon}, {ref_lat}), the point used to decide "
            "which side of it is inside. Pass `positive_in` as a cell mask, or a point that is "
            "not on the section."
        )
    x = _unit_vectors(ref_lon, ref_lat)
    p = _closed_loop(lons, lats)
    b, c = p[:-1], p[1:]
    # A triangle fanned from -x onto an arc near x is close to a hemisphere, and the formula in
    # `_fan_area` loses precision there. For those arcs use the identity
    #     E(-x, b, c) = E(x, b, c) - 2 * (angle at x from b to c),
    # since the two triangles together make the lune between the great circles x-b and x-c.
    # Each form is used only where it is well conditioned; in exact arithmetic they are equal.
    near = (b @ x + c @ x) > 0.
    far_part = _triangle_areas(-x, b[~near], c[~near]).sum()
    tb = b[near] - (b[near] @ x)[:, None] * x
    tc = c[near] - (c[near] @ x)[:, None] * x
    angle_at_x = np.arctan2(np.cross(tb, tc) @ x, np.einsum("ij,ij->i", tb, tc))
    near_part = (_triangle_areas(x, b[near], c[near]) - 2. * angle_at_x).sum()
    return far_part + near_part < 0.


def _area_on_left(lons, lats):
    """
    Area, on the unit sphere, of the region on the left of the closed loop (lons, lats),
    between 0 and 4*pi. Fans from a point on the loop (see `_fan_area`), whose antipode
    must not be on the loop.
    """
    p = _closed_loop(lons, lats)
    anti_lon, anti_lat = np.asarray(lons[0], dtype=float) + 180., -np.asarray(lats[0], dtype=float)
    # The fan loses precision for arcs within a few cm of the apex's antipode; 1 m is ample.
    if _distance_to_loop(lons, lats, anti_lon, anti_lat) < 1. / 6.371e6:
        raise ValueError(
            "The closed section passes through two antipodal points, so which of its sides is "
            "smaller cannot be decided this way. Pass `positive_in` as a cell mask."
        )
    total = _fan_area(p[0], p)
    return total if total > 0. else total + 4. * np.pi


def is_mask_inside(mask, grid, sect):
    """
    Decide from a tracer-cell `mask` which side of the section is "inside".

    Every velocity face of the section separates two tracer cells: one on the side the stored
    velocity's positive direction points to, and one on the other. A mask describes the region
    the section encloses only if it takes the same value on the first side of every face and the
    opposite value on the second. That common value is returned.

    A cell is read only where it lies in the face's own tile (wrapping a periodic single-tile
    axis): across a tile seam, a fold or the edge of a bounded grid only the cell on the face's
    own side is checked.

    PARAMETERS:
    -----------
    mask : xr.DataArray, np.ndarray or dask.array.Array of bool
        On the grid's tracer cells. A bare array must be ordered ([face,] Y, X).
    grid : xgcm.Grid
    sect : xr.Dataset
        The section's velocity faces, as built in `convergent_transport` (variables "var",
        "i", "j", "Lsign", and "face" on a multi-tile grid).

    RETURNS:
    --------
    positive_in : bool

    RAISES:
    -------
    ValueError
        If the mask does not take one value on every face's first side and the other value on
        every face's second side.
    """
    offset = corner_offset(grid)
    coords = coord_dict(grid)
    facedim = get_facedim(grid)
    xc, yc = coords["X"]["center"], coords["Y"]["center"]
    nx, ny = grid._ds[xc].size, grid._ds[yc].size
    dims = (facedim, yc, xc) if facedim is not None else (yc, xc)
    if isinstance(mask, xr.DataArray):
        mask = mask.transpose(*dims)
    mask = np.asarray(mask).astype(bool)
    shape = tuple(grid._ds[d].size for d in dims)
    if mask.shape != shape:
        raise ValueError(
            f"`positive_in` mask has shape {mask.shape}; expected {shape} on the tracer cells {dims}."
        )
    if facedim is None:
        mask = mask[None]
        face = np.zeros(sect["i"].size, dtype=int)
    else:
        face = np.asarray(sect["face"]).astype(int)

    var = np.asarray(sect["var"])
    i = np.asarray(sect["i"]).astype(int)
    j = np.asarray(sect["j"]).astype(int)
    lsign = np.asarray(sect["Lsign"])
    is_u = var == "U"
    # Index, along the face's own axis, of the cell on the side the velocity's positive direction
    # points to, and of the other cell.
    k = np.where(is_u, i, j) + offset
    k_in = k - (lsign == -1)
    k_out = k - (lsign == 1)
    single_tile = facedim is None
    x_periodic = single_tile and grid.axes["X"].padding == "periodic"
    y_periodic = single_tile and grid.axes["Y"].padding == "periodic"

    def values(kk):
        n = np.where(is_u, nx, ny)
        periodic = np.where(is_u, x_periodic, y_periodic)
        kk = np.where(periodic, np.mod(kk, n), kk)
        valid = (0 <= kk) & (kk < n)
        kk = np.where(valid, kk, 0)
        # The index across the face's own axis names a cell directly; it can name the repeated
        # periodic column of a symmetric grid, which is the first column.
        ii = np.where(is_u, kk, np.mod(i, nx) if x_periodic else i)
        jj = np.where(is_u, np.mod(j, ny) if y_periodic else j, kk)
        valid &= (0 <= ii) & (ii < nx) & (0 <= jj) & (jj < ny)
        ii, jj = np.where(valid, ii, 0), np.where(valid, jj, 0)
        return mask[face, jj, ii], valid

    m_in, valid_in = values(k_in)
    m_out, valid_out = values(k_out)
    if not (valid_in.any() or valid_out.any()):
        raise ValueError(
            "The section has no face with a tracer cell on either side to read the mask at."
        )
    # The value the mask should take on the side each velocity points to, read off each face.
    votes = np.concatenate([m_in[valid_in], ~m_out[valid_out]])
    positive_in = bool(votes[0])
    n_bad = int((votes != positive_in).sum())
    if n_bad:
        raise ValueError(
            f"The `positive_in` mask does not match the section: on {n_bad} of {votes.size} face "
            f"sides it is not {positive_in} inside and {not positive_in} outside, as it is next to "
            "the first face. Pass the mask of the region the section encloses, or a bool."
        )
    return positive_in

def wrap_idx(idx, grid, axis):
    coords = coord_dict(grid)
    if grid.axes[axis].padding == "periodic":
        idx = np.mod(idx, grid._ds[coords[axis]["center"]].size)
    else:
        idx = np.minimum(idx, grid._ds[coords[axis]["center"]].size-1)
    return idx