import warnings
import numpy as np
import xarray as xr
import dask

from .gridutils import (
    corner_offset, coord_dict, get_geo_corners, get_facedim,
)
from .section import distance_on_unit_sphere


def uvindices_from_qindices(grid, i_c, j_c, f_c=None):
    """
    Find the `grid` indices of the N-1 velocity points defined by the consecutive indices of
    N vorticity points, automatically reading the vorticity corner position from `grid`
    metadata ('outer', 'right', or 'left'; see `gridutils.corner_offset`).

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
          - "Yinc" : True if point was passed through while going in positive "j"-index direction
          - "Xinc" : True if point was passed through while going in positive "i"-index direction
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
          - "Yinc" : True if point was passed through while going in positive "j"-index direction
          - "Xinc" : True if point was passed through while going in positive "i"-index direction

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
    i_c: int
        vorticity point indices along "X" dimension
    j_c: int
        vorticity point indices along "Y" dimension
    f_c: int or None
        Face indices of the vorticity points for multi-tile grids; None for single-tile grids.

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
    i_c: int
        Vorticity point indices along "X" dimension.
    j_c: int
        Vorticity point indices along "Y" dimension.
    f_c: array-like or None
        Vorticity point face (tile) indices, required on multi-tile grids (those with
        `face_connections`) and returned by `grid_section` for them; leave as None for
        single-tile grids.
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
        Default: "spherical".
    positive_in : bool, (lon, lat) tuple, or xr.DataArray of type bool
        Which way is positive for a *closed* section. A closed loop on the sphere splits it into
        two sides, and by default **inside is the side of the loop that does not contain the
        North Pole**: the region a local box draws around, or everything south of a ring that
        encircles the globe (as for an overturning streamfunction). A loop that passes through
        the North Pole has no such side, and its inside is the smaller one.
        If True, positive transport is into that inside; if False, out of it.
        If a (lon, lat) point, inside is instead the side containing that point, e.g.
        `positive_in=(0, 90)` to count transport into the Arctic as positive.
        If a boolean xr.DataArray cell mask, inside is where the mask is True.
        For *open* sections (whose first and last waypoints are far apart) there is no enclosing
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
    dsout : xr.DataArray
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

    mask_types = (np.ndarray, dask.array.Array, xr.DataArray)
    inside_point = None
    if isinstance(positive_in, tuple):
        if len(positive_in) != 2:
            raise ValueError("`positive_in` given as a point must be (lon, lat), in degrees.")
        inside_point, positive_in = positive_in, True
    if isinstance(positive_in, mask_types):
        positive_in = is_mask_inside(positive_in, grid, sect)

    else:
        if (geometry == "cartesian") and (grid.axes["X"].padding == "periodic"):
            raise ValueError("Periodic cartesian domains are not yet supported!")
        coords = coord_dict(grid)
        geo_corners = get_geo_corners(grid)
        # corner-grid selection is over all N corners ("pt"); the face varies per corner.
        corner_fsel = (
            {facedim: xr.DataArray(np.asarray(f_c), dims=("pt",))}
            if facedim is not None else {}
        )
        idx = {
            coords["X"]["corner"]:xr.DataArray(i_c, dims=("pt",)),
            coords["Y"]["corner"]:xr.DataArray(j_c, dims=("pt",)),
            **corner_fsel
        }
        lons_q = geo_corners["X"].isel(idx).values
        lats_q = geo_corners["Y"].isel(idx).values
        section_is_open = (
            distance_on_unit_sphere(lons_q[0], lats_q[0], lons_q[-1], lats_q[-1]) > 10.
        )
        if section_is_open and inside_point is not None:
            raise ValueError(
                "`positive_in` was given as a point inside the region, but this section is open "
                "(its first and last waypoints are far apart), so it has no inside. Pass "
                "`positive_in=True` or `False` to choose the left- or right-of-transect sign."
            )
        if section_is_open:
            # An open section encloses no polygon, so the inward/outward meaning of
            # `positive_in` is undefined. Fall back to the left-of-transect convention:
            # `positive_in=True` keeps the per-edge `Lsign` (positive transport to the LEFT
            # of travel, from the first waypoint to the last) and `positive_in=False` flips
            # it to the right. No polygon-orientation correction is applied.
            warnings.warn(
                "This section is open (its first and last waypoints are far apart), so it does "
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
        "positive_in":positive_in,
    }}

    # The layer (cell-center) coordinate arrived with `utr`/`vtr`; its interface
    # coordinate is a point longer and has to come from the grid (`_interface_coords`).
    dsout = dsout.assign_coords(_interface_coords(grid, dsout[outname]))

    return dsout

def is_section_counterclockwise(lons_c, lats_c, geometry="spherical"):
    """
    Check if the polygon defined by the consecutive (lons_c, lats_c) is `counterclockwise` (with respect to a given
    `geometry`). Under the hood, it does this by checking whether the signed area (or determinant) of the polygon
    is negative (counterclockwise) or positive (clockwise). This is only a meaningful calculation if the section
    is closed, i.e. (lons_c[-1], lats_c[-1]) == (lons_c[0], lats_c[0]), and therefore defines a polygon.

    If the section is *open* (its first and last waypoints are far apart), it is closed here with a
    great-circle segment from the last waypoint back to the first so that an orientation can still be
    computed, and a UserWarning is raised. Because that closure is arbitrary, the inward/outward sense is
    undefined for open sections; callers should instead rely on the left-of-transect convention (positive
    transport to the left of travel from the first to the last waypoint).

    For the case `geometry="spherical"`, a closed loop on the sphere bounds two regions, so "counterclockwise"
    needs a choice of inside. Here inside is the side of the loop that does *not* contain the North Pole
    (a local box's interior, or everything south of a ring that encircles the globe). It is decided by a
    stereographic projection centred on the South Pole, which sends the North Pole to infinity, so the
    projected loop bounds exactly that side. A loop that passes through the North Pole has no such side; its
    inside is then the smaller of the two regions, from the loop's signed spherical area.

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
        lats_c = np.asarray(lats_c, dtype=float)
        if np.any(lats_c > 90. - 1.e-6):
            # The loop passes through the North Pole, so it has no side "without" it. Then
            # inside is the smaller of the two sides: such a loop is a cell or a small
            # region at the pole, never one that encircles the globe.
            return _signed_area_on_left(lons_c, lats_c) > 0.
        return not _left_side_contains(lons_c, lats_c, 0., 90.)
    elif geometry == "cartesian":
        return _planar_signed_area(lons_c, lats_c) < 0.
    else:
        raise ValueError("""Only "spherical" and "cartesian" geometries are currently supported.""")


def _planar_signed_area(X, Y):
    """Twice the signed area of the closed polygon (X, Y) in the plane, negative if counterclockwise
    (shoelace formula)."""
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    return np.sum((X[1:] - X[:-1]) * (Y[1:] + Y[:-1]))


def _unit_vectors(lons, lats):
    lon, lat = np.deg2rad(np.asarray(lons, dtype=float)), np.deg2rad(np.asarray(lats, dtype=float))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _left_side_contains(lons, lats, ref_lon, ref_lat):
    """
    Whether the point (ref_lon, ref_lat) is on the left of the closed loop (lons, lats), as
    the loop is travelled.

    The loop is rotated so that the reference point becomes the North Pole, then
    projected stereographically from that pole, which sends the reference point to
    infinity: in the plane the loop bounds the side *without* it, and the sign of that
    bounded area says which way round the loop runs.
    """
    p = _unit_vectors(lons, lats)
    ref = _unit_vectors(ref_lon, ref_lat)
    if ref[2] < 1. - 1.e-15:
        # A right-handed basis (e1, e2, ref), so the rotation keeps the loop's orientation.
        e1 = np.cross([0., 0., 1.], ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ref, e1)
        p = np.stack([p @ e1, p @ e2, p @ ref], axis=-1)
    if np.any(p[:, 2] > 1. - 1.e-12):
        raise ValueError(
            f"The closed section passes through ({ref_lon}, {ref_lat}), the point used to decide "
            "which side of it is inside. Pass `positive_in` as a cell mask instead."
        )
    lons_r = np.rad2deg(np.arctan2(p[:, 1], p[:, 0]))
    lats_r = np.rad2deg(np.arcsin(np.clip(p[:, 2], -1., 1.)))
    X, Y = stereographic_projection(lons_r, lats_r)
    bounded_side_on_left = _planar_signed_area(X, Y) < 0.
    return not bounded_side_on_left


def _signed_area_on_left(lons, lats):
    """
    Signed area, on the unit sphere, of the closed loop's smaller side: positive when that
    side is on the left of travel. Sums the signed solid angles of the triangles that fan
    out from the first vertex (Van Oosterom & Strackee, 1983), so it is exact at the poles.
    """
    p = _unit_vectors(lons, lats)
    a = p[0]
    total = 0.
    for b, c in zip(p[1:-1], p[2:]):
        numer = np.dot(a, np.cross(b, c))
        denom = 1. + np.dot(a, b) + np.dot(b, c) + np.dot(c, a)
        total += 2. * np.arctan2(numer, denom)
    return total


def stereographic_projection(lons, lats):
    """
    Projects longitudes and latitudes onto the South-Polar stereographic plane.

    PARAMETERS:
    -----------
    lons : np.ndarray(float), in degrees
    lats : np.ndarray(float), in degrees

    RETURNS:
    --------
    X : np.ndarray(float)
    Y : np.ndarray(float)
    """
    lats = np.clip(lats, -90. +1.e-3, 90. -1.e-3)
    varphi = np.deg2rad(-lats+90.)
    theta = np.deg2rad(lons)
    
    R = np.sin(varphi)/(1. - np.clip(np.cos(varphi), -1. +1.e-14, 1. -1.e-14))
    Theta = -theta
    
    X, Y = R*np.cos(Theta), R*np.sin(Theta)
    
    return X, Y

def is_mask_inside(mask, grid, sect, idx=0):
    """
    Find the `(i,j)` indices of the `grid` tracer-cell point "inside" of the velocity face at index `idx`,
    and evaluate the value of the `mask` there.

    PARAMETERS:
    -----------
    mask : xr.DataArray
    grid : xgcm.Grid
    sect : dict
        Dictionary of uvindices (see `sectionate.transports.uvindices_from_qindices`).

    RETURNS:
    --------
    positive_in : bool
    """
    offset = corner_offset(grid)
    coords = coord_dict(grid)
    facedim = get_facedim(grid)
    fsel = {facedim: int(sect["face"][idx])} if (facedim is not None and "face" in sect) else {}
    # Pick the neighbouring tracer cell on the side the stored velocity's positive direction
    # points to, using `Lsign` (+1 if that direction is left of travel). It is read in the frame
    # the velocity is stored in, so it is right on 'left' (MITgcm/ECCO) grids and across rotated
    # multi-tile seams too.
    if sect["var"][idx]=="U":
        i = (
            sect["i"][idx]
            - (1 if sect["Lsign"][idx].values==-1. else 0)
            + offset
        )
        j = sect["j"][idx]
        if 0<=i<=grid._ds[coords["X"]["center"]].size-1:
            positive_in = mask.isel({
                coords["X"]["center"]: i,
                coords["Y"]["center"]: j,
                **fsel
            }).values
        elif i==-1:
            positive_in = not(mask.isel({
                coords["X"]["center"]: i+1,
                coords["Y"]["center"]: j,
                **fsel
            })).values
        elif i==grid._ds[coords["X"]["center"]].size:
            positive_in = not(mask.isel({
                coords["X"]["center"]: i-1,
                coords["Y"]["center"]: j,
                **fsel
            })).values
    elif sect["var"][idx]=="V":
        i = sect["i"][idx]
        j = (
            sect["j"][idx]
            - (1 if sect["Lsign"][idx].values==-1. else 0)
            + offset
        )
        if 0<=j<=grid._ds[coords["Y"]["center"]].size-1:
            positive_in = mask.isel({
                coords["X"]["center"]: i,
                coords["Y"]["center"]: j,
                **fsel
            }).values
        elif j==-1:
            positive_in = not(mask.isel({
                coords["X"]["center"]: i,
                coords["Y"]["center"]: j+1,
                **fsel
            })).values
        elif j==grid._ds[coords["Y"]["center"]].size:
            positive_in = not(mask.isel({
                coords["X"]["center"]: i,
                coords["Y"]["center"]: j-1,
                **fsel
            })).values
    return positive_in


def wrap_idx(idx, grid, axis):
    coords = coord_dict(grid)
    if grid.axes[axis].padding == "periodic":
        idx = np.mod(idx, grid._ds[coords[axis]["center"]].size)
    else:
        idx = np.minimum(idx, grid._ds[coords[axis]["center"]].size-1)
    return idx