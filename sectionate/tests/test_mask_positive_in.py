"""`convergent_transport(..., positive_in=mask)`: the mask must agree with the section on every face.

The transport through a closed section into a region equals the sum of the flux divergence over the cells
inside it (the discrete divergence theorem). That gives an answer independent of the section code, which
the transport must match whatever face the section starts on and whichever way it winds. A mask that does
not describe the region the section encloses must raise rather than silently pick a sign.
"""
import numpy as np
import pytest
import xarray as xr
import xgcm

from sectionate.section import grid_section
from sectionate.transports import convergent_transport

DLON = 5.


POSITIONS = ["outer", "right", "left"]


def latlon_grid(pos):
    """Global 5-degree grid with random u and v (one per face), with its corners at xgcm
    position `pos`: 'outer' (symmetric, MOM6), 'right' (non-symmetric MOM6) or 'left'
    (MITgcm). Each cell's u is stored on its east face for 'outer'/'right' and on its
    west face for 'left'; likewise v on its north/south face."""
    nx, ny = 72, 30
    start, n = {"outer": (0, 1), "right": (1, 0), "left": (0, 0)}[pos]
    xq = (start + np.arange(nx + n))*DLON
    yq = -75. + (start + np.arange(ny + n))*DLON
    xh, yh = np.arange(nx)*DLON + DLON/2, -75. + np.arange(ny)*DLON + DLON/2
    rng = np.random.default_rng(42)
    u = rng.standard_normal((ny, xq.size))
    v = rng.standard_normal((yq.size, nx))
    if pos == "outer":
        u[:, -1] = u[:, 0]                       # the repeated periodic column is the same face
    lon_c, lat_c = np.meshgrid(xq, yq)
    lon, lat = np.meshgrid(xh, yh)
    ds = xr.Dataset({"u": (("yh", "xq"), u), "v": (("yq", "xh"), v)}, coords={
        "xq": xq, "yq": yq, "xh": xh, "yh": yh,
        "geolon_c": (("yq", "xq"), lon_c), "geolat_c": (("yq", "xq"), lat_c),
        "geolon": (("yh", "xh"), lon), "geolat": (("yh", "xh"), lat),
    })
    return xgcm.Grid(ds, coords={"X": {"center": "xh", pos: "xq"}, "Y": {"center": "yh", pos: "yq"}},
                     padding={"X": "periodic", "Y": "extend"}, autoparse_metadata=False)


def cell_inflow(grid):
    """Each cell's (inflow - outflow), from the stored faces in each cell's own frame:
    u on the west face minus u on the east face, plus v south minus v north. Faces off
    the domain's south/north edge carry zero."""
    ds = grid._ds
    u, v = ds.u.values, ds.v.values
    pos = next(p for p in POSITIONS if p in grid.axes["X"].coords)
    if pos == "right":                           # prepend the face on each cell's west/south side
        u = np.concatenate([u[:, -1:], u], axis=1)               # periodic in X
        v = np.concatenate([np.zeros_like(v[:1]), v], axis=0)
    elif pos == "left":                          # append the face on each cell's east/north side
        u = np.concatenate([u, u[:, :1]], axis=1)
        v = np.concatenate([v, np.zeros_like(v[:1])], axis=0)
    return u[:, :-1] - u[:, 1:] + v[:-1, :] - v[1:, :]


def box_divergence(grid, lon0, lon1, lat0, lat1):
    """Independent answer: sum over the box's cells of (inflow - outflow), and the box's cell mask."""
    ds = grid._ds
    lon = (ds.geolon - lon0) % 360.                              # the box may straddle the periodic seam
    inside = ((lon < (lon1 - lon0) % 360.) & (ds.geolat > lat0) & (ds.geolat < lat1)).values
    return cell_inflow(grid)[inside].sum(), xr.DataArray(inside, dims=("yh", "xh"))


def point_in_polygon(x, y, X, Y):
    """Even-odd ray-casting test of points (x, y) against the closed polygon (X, Y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    inside = np.zeros(x.shape, dtype=bool)
    for k in range(len(X) - 1):
        crosses = (Y[k] > y) != (Y[k + 1] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = X[k] + (y - Y[k])*(X[k + 1] - X[k])/(Y[k + 1] - Y[k])
        inside ^= crosses & (x < xi)
    return inside


def faces_by_geometry(grid, lons_c, lats_c):
    """
    The velocity faces a traced section crosses, found from its corner coordinates alone
    (no sectionate index or sign logic), on a `latlon_grid`.

    Returns one dict per step between distinct corners with the face's midpoint
    (`lon`, `lat`), its kind (`var`, "U" on a meridional edge and "V" on a zonal one),
    the (row, column) it is stored at in `grid._ds.u`/`v` (None for a face on a wall the
    staggering does not store), the two tracer cells it separates (a cell off the
    domain is None), and `left`: +1 if the stored velocity's positive direction (east
    for U, north for V) points to the left of travel, else -1.
    """
    ds = grid._ds
    xq0, yq0, nx, ny = float(ds.xq[0]), float(ds.yq[0]), ds.xh.size, ds.yh.size
    X = np.rad2deg(np.unwrap(np.deg2rad(np.asarray(lons_c, float))))
    Y = np.asarray(lats_c, float)
    faces = []
    for k in range(len(X) - 1):
        dx, dy = X[k + 1] - X[k], Y[k + 1] - Y[k]
        if dx == 0 and dy == 0:
            continue
        assert np.isclose(abs(dx) + abs(dy), DLON), "a step is not one grid edge"
        mlon, mlat = (X[k] + dx/2) % 360., Y[k] + dy/2
        col_h = int(round((mlon - DLON/2)/DLON)) % nx
        row_h = int(round((mlat - float(ds.yh[0]))/DLON))   # (only meaningful on a U face)
        if dy == 0:                              # zonal edge: a V face; left of travel is +y iff dx > 0
            var, left = "V", (1 if dx > 0 else -1)
            row = int(round((mlat - yq0)/DLON))
            stored = (row, col_h) if 0 <= row < ds.yq.size else None
            south = int(round((mlat - DLON/2 - float(ds.yh[0]))/DLON))
            cells = [(r, col_h) if 0 <= r < ny else None for r in (south, south + 1)]
        else:                                    # meridional edge: a U face; left is +x iff dy < 0
            var, left = "U", (1 if dy < 0 else -1)
            col = int(round((mlon - xq0)/DLON)) % nx
            stored = (row_h, col)
            west = (int(round(mlon/DLON)) - 1) % nx
            cells = [(row_h, west), (row_h, (west + 1) % nx)]
        faces.append(dict(var=var, lon=mlon, lat=mlat, stored=stored, cells=cells, left=left))
    return faces


BOX = (10., 50., -20., 30.)
lo0, lo1, la0, la1 = BOX
# The same box traced from different corners and in both senses, so the first face is a U face
# for some and a V face for others.
TRACES = {
    "SW ccw (first face V)": ([lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0]),
    "SW cw (first face U)":  ([lo0, lo0, lo1, lo1, lo0], [la0, la1, la1, la0, la0]),
    "NW ccw (first face U)": ([lo0, lo0, lo1, lo1, lo0], [la1, la0, la0, la1, la1]),
    "NE cw (first face V)":  ([lo1, lo0, lo0, lo1, lo1], [la1, la1, la0, la0, la1]),
}


SEAM_BOX = (340., 20., -10., 25.)


@pytest.mark.parametrize("pos", POSITIONS)
@pytest.mark.parametrize("trace", list(TRACES), ids=list(TRACES))
@pytest.mark.parametrize("box", [BOX, SEAM_BOX], ids=["box", "box across the periodic seam"])
def test_mask_and_default_match_divergence_theorem(pos, trace, box):
    grid = latlon_grid(pos)
    want, inside = box_divergence(grid, *box)
    lons, lats = TRACES[trace]
    lons = [{lo0: box[0], lo1: box[1]}[x] for x in lons]
    lats = [{la0: box[2], la1: box[3]}[y] for y in lats]
    i, j, f, *_ = grid_section(grid, lons, lats)
    for positive_in in (True, inside):
        got = float(convergent_transport(grid, i, j, f_c=f, utr="u", vtr="v",
                                         positive_in=positive_in)["conv_mass_transport"].sum())
        assert got == pytest.approx(want, abs=1e-12)
    out = float(convergent_transport(grid, i, j, f_c=f, utr="u", vtr="v",
                                     positive_in=~inside)["conv_mass_transport"].sum())
    assert out == pytest.approx(-want, abs=1e-12)


@pytest.mark.parametrize("pos", POSITIONS)
@pytest.mark.parametrize("bad", ["all False", "all True", "shifted one row", "shifted one column"])
def test_mask_that_does_not_match_the_section_raises(pos, bad):
    grid = latlon_grid(pos)
    _, inside = box_divergence(grid, *BOX)
    mask = {
        "all False": inside & False,
        "all True": inside | True,
        "shifted one row": inside.roll(yh=1),
        "shifted one column": inside.roll(xh=1),
    }[bad]
    i, j, f, *_ = grid_section(grid, *TRACES["SW ccw (first face V)"])
    with pytest.raises(ValueError, match="does not match the section"):
        convergent_transport(grid, i, j, f_c=f, utr="u", vtr="v", positive_in=mask)


# A great-circle pentagon whose sides run obliquely to the grid, and one straddling the
# periodic seam: the traced boundary is a long staircase with U and V faces interleaved.
PENTAGONS = {
    "pentagon": ([200., 260., 280., 240., 190., 200.], [-40., -35., 10., 45., 5., -40.]),
    "pentagon across the seam": ([330., 30., 40., 0., 320., 330.], [-40., -30., 15., 50., 10., -40.]),
}


@pytest.mark.parametrize("pos", POSITIONS)
@pytest.mark.parametrize("name", list(PENTAGONS))
@pytest.mark.parametrize("reverse", [False, True], ids=["ccw", "cw"])
def test_oblique_polygon_matches_divergence_theorem(pos, name, reverse):
    """
    Transport into an oblique polygon equals the summed (inflow - outflow) of the cells
    it encloses. Which cells those are is decided independently of sectionate's sign
    logic: a cell is inside if its centre is inside the traced corner staircase by
    even-odd ray casting in the (unwrapped longitude, latitude) plane -- exact here, as
    every staircase edge runs along a grid line and no centre lies on one.
    """
    grid = latlon_grid(pos)
    lons, lats = PENTAGONS[name]
    if reverse:
        lons, lats = lons[::-1], lats[::-1]
    i, j, f, lons_c, lats_c = grid_section(grid, lons, lats)
    X = np.rad2deg(np.unwrap(np.deg2rad(lons_c)))
    Y = np.asarray(lats_c)
    assert np.isclose(X[0], X[-1]) and Y[0] == Y[-1]       # closed, not winding round the globe
    ds = grid._ds
    lon, lat = ds.geolon.values, ds.geolat.values
    inside = np.zeros(lon.shape, dtype=bool)
    for shift in (-360., 0., 360.):
        inside |= point_in_polygon(lon + shift, lat, X, Y)
    assert inside.sum() > 100                             # a substantial, oblique region
    want = cell_inflow(grid)[inside].sum()

    mask = xr.DataArray(inside, dims=("yh", "xh"))
    for positive_in, sign in ((True, 1.), (False, -1.), (mask, 1.), (~mask, -1.)):
        got = float(convergent_transport(grid, i, j, f_c=f, utr="u", vtr="v",
                                         positive_in=positive_in)["conv_mass_transport"].sum())
        assert got == pytest.approx(sign*want, abs=1e-12)
