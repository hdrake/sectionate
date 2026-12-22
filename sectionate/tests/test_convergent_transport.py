import numpy as np
import xarray as xr
import xgcm
import pytest

# define simple xgcm grid
def initialize_minimal_outer_grid():
    xh = np.array([0.5])
    yh = np.array([0.5])
    xq = np.array([0., 1.])
    yq = np.array([0., 1.])

    lon, lat = np.meshgrid(xh, yh)
    lon_c, lat_c = np.meshgrid(xq, yq)
    ds = xr.Dataset({}, coords={
        "xh":xr.DataArray(xh, dims=("xh",)),
        "yh":xr.DataArray(yh, dims=("yh",)),
        "xq":xr.DataArray(xq, dims=("xq",)),
        "yq":xr.DataArray(yq, dims=("yq",)),
        "geolon":xr.DataArray(lon, dims=("yh", "xh")),
        "geolat":xr.DataArray(lat, dims=("yh", "xh")),
        "geolon_c":xr.DataArray(lon_c, dims=("yq", "xq",)),
        "geolat_c":xr.DataArray(lat_c, dims=("yq", "xq",))
    })
    coords = {
        'X': {'outer': 'xq', 'center': 'xh'},
        'Y': {'outer': 'yq', 'center': 'yh'}
    }
    boundary = {
        'X': "extend", # Specifying None causes this to default to `periodic` for some reason
        'Y': "extend"  # Specifying None causes this to default to `periodic` for some reason
    }
    grid = xgcm.Grid(ds, coords=coords, padding=boundary, autoparse_metadata=False)
    return grid

def test_convergent_transport():
    from sectionate.section import grid_section
    from sectionate.transports import convergent_transport
    grid = initialize_minimal_outer_grid()
    grid._ds['u'] = xr.DataArray(np.array([[1., -np.sqrt(2.)]]), dims=("yh","xq",))
    grid._ds['v'] = xr.DataArray(np.array([[0], [np.pi]]), dims=("yq","xh",))
    
    # closed path around the whole square domain
    lonseg = np.array([0, 1, 1, 0, 0])
    latseg = np.array([0, 0, 1, 1, 0])
    i, j, _f, lons, lats = grid_section(grid, lonseg, latseg)

    conv = convergent_transport(
        grid,
        i,
        j,
        utr="u",
        vtr="v",
        geometry="cartesian"
    )['conv_mass_transport'].sum().values
    
    assert np.isclose(1. + 0. + np.sqrt(2.) - np.pi, conv, rtol=1.e-14)
    
    
def initialize_minimal_spherical_grid():
    xq = np.array([0., 120., 240., 360.])
    yq = np.array([-80, 0., 80.])
    xh = np.array([60., 180., 300.])
    yh = np.array([-40., 40.])

    lon, lat = np.meshgrid(xh, yh)
    lon_c, lat_c = np.meshgrid(xq, yq)
    ds = xr.Dataset({}, coords={
        "xh":xr.DataArray(xh, dims=("xh",)),
        "yh":xr.DataArray(yh, dims=("yh",)),
        "xq":xr.DataArray(xq, dims=("xq",)),
        "yq":xr.DataArray(yq, dims=("yq",)),
        "geolon":xr.DataArray(lon, dims=("yh", "xh")),
        "geolat":xr.DataArray(lat, dims=("yh", "xh")),
        "geolon_c":xr.DataArray(lon_c, dims=("yq", "xq",)),
        "geolat_c":xr.DataArray(lat_c, dims=("yq", "xq",))
    })
    coords = {
        'X': {'outer': 'xq', 'center': 'xh'},
        'Y': {'outer': 'yq', 'center': 'yh'}
    }
    boundary = {
        'X': "periodic",
        'Y': "extend"
    }
    grid = xgcm.Grid(ds, coords=coords, padding=boundary, autoparse_metadata=False)
    return grid
    
def initialize_minimal_cartesian_grid():
    # 3 x 2 cells; corners at x=0..3, y=0..2.
    xq = np.array([0., 1., 2., 3.])
    yq = np.array([0., 1., 2.])
    xh = np.array([0.5, 1.5, 2.5])
    yh = np.array([0.5, 1.5])

    lon, lat = np.meshgrid(xh, yh)
    lon_c, lat_c = np.meshgrid(xq, yq)
    ds = xr.Dataset({}, coords={
        "xh":xr.DataArray(xh, dims=("xh",)),
        "yh":xr.DataArray(yh, dims=("yh",)),
        "xq":xr.DataArray(xq, dims=("xq",)),
        "yq":xr.DataArray(yq, dims=("yq",)),
        "geolon":xr.DataArray(lon, dims=("yh", "xh")),
        "geolat":xr.DataArray(lat, dims=("yh", "xh")),
        "geolon_c":xr.DataArray(lon_c, dims=("yq", "xq",)),
        "geolat_c":xr.DataArray(lat_c, dims=("yq", "xq",))
    })
    coords = {
        'X': {'outer': 'xq', 'center': 'xh'},
        'Y': {'outer': 'yq', 'center': 'yh'}
    }
    grid = xgcm.Grid(ds, coords=coords, padding={"X":"extend", "Y":"extend"},
                     autoparse_metadata=False)
    return grid


def test_open_section_left_of_transect():
    """An open section has no interior, so `positive_in` follows the left-of-transect
    convention: positive transport points to the LEFT of travel (first waypoint -> last)."""
    import warnings
    from sectionate.section import grid_section
    from sectionate.transports import convergent_transport
    grid = initialize_minimal_cartesian_grid()
    # Purely northward flow (v = +1); no zonal flow.
    grid._ds['u'] = xr.DataArray(np.zeros((2, 4)), dims=("yh", "xq"))
    grid._ds['v'] = xr.DataArray(np.ones((3, 3)), dims=("yq", "xh"))

    # Open, eastward (west -> east) zonal section along the interior corner row y=1.
    i, j, _f, lons, lats = grid_section(grid, [0., 3.], [1., 1.])

    def total(i_c, j_c, positive_in=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # open-section UserWarning is expected here
            return convergent_transport(
                grid, i_c, j_c, utr="u", vtr="v",
                geometry="cartesian", positive_in=positive_in,
            )["conv_mass_transport"].sum().values

    # Heading east, "left" is north, so the northward flow is positive (3 unit V-faces).
    assert np.isclose(total(i, j), 3.)
    # positive_in=False flips to right-of-transect (south is positive) -> negative.
    assert np.isclose(total(i, j, positive_in=False), -3.)
    # Reversing the waypoint order (heading west) puts north on the right -> negative.
    assert np.isclose(total(i[::-1], j[::-1]), -3.)

    # The open-section orientation warning must be raised.
    with pytest.warns(UserWarning, match="left-of-transect"):
        convergent_transport(
            grid, i, j, utr="u", vtr="v", geometry="cartesian",
        )


def test_convergent_transport_convention():
    from sectionate.section import grid_section
    from sectionate.transports import convergent_transport
    grid = initialize_minimal_spherical_grid()
    u = np.zeros((grid._ds.yh.size, grid._ds.xq.size))
    v = np.ones((grid._ds.yq.size, grid._ds.xh.size))
    grid._ds['u'] = xr.DataArray(u, dims=("yh", "xq"))
    grid._ds['v'] = xr.DataArray(v, dims=("yq", "xh"))

    lonseg = np.array([0., -120., -240., -360.])
    latseg = np.array([0., 0., 0., 0.])
    
    i, j, _f, lons, lats = grid_section(grid, lonseg, latseg)
    conv = convergent_transport(
        grid,
        i,
        j,
        utr="u",
        vtr="v",
    )['conv_mass_transport'].sum().values
    
    conv_rev = convergent_transport(
        grid,
        i[::-1],
        j[::-1],
        utr="u",
        vtr="v",
    )['conv_mass_transport'].sum().values
    
    assert np.equal(-3., conv) and np.equal(-3, conv_rev)



# ---------------------------------------------------------------------------
# Vertical coordinates on the output: the layer coordinate comes along with the
# transports, the interface coordinate comes from the grid.
# ---------------------------------------------------------------------------

def initialize_minimal_vertical_grid(
    layer="z_l", interface="z_i", register_z=True, axis="Z"
):
    """The minimal 1x1-cell 'outer' grid of `initialize_minimal_outer_grid`, plus a
    single-layer vertical coordinate named (`layer`, `interface`) that the transports
    "u"/"v" are resolved over. `register_z` selects whether the grid declares that
    vertical axis or (as most grids handed to sectionate do, since sections are only
    ever traced horizontally) only its horizontal ones; `axis` names it."""
    xh, yh = np.array([0.5]), np.array([0.5])
    xq, yq = np.array([0., 1.]), np.array([0., 1.])

    lon, lat = np.meshgrid(xh, yh)
    lon_c, lat_c = np.meshgrid(xq, yq)
    ds = xr.Dataset({}, coords={
        "xh": xr.DataArray(xh, dims=("xh",)),
        "yh": xr.DataArray(yh, dims=("yh",)),
        "xq": xr.DataArray(xq, dims=("xq",)),
        "yq": xr.DataArray(yq, dims=("yq",)),
        layer: xr.DataArray(np.array([0.5]), dims=(layer,)),
        interface: xr.DataArray(np.array([0., 1.]), dims=(interface,)),
        "geolon": xr.DataArray(lon, dims=("yh", "xh")),
        "geolat": xr.DataArray(lat, dims=("yh", "xh")),
        "geolon_c": xr.DataArray(lon_c, dims=("yq", "xq",)),
        "geolat_c": xr.DataArray(lat_c, dims=("yq", "xq",)),
    })
    ds["u"] = xr.DataArray(np.array([[[1., -np.sqrt(2.)]]]), dims=(layer, "yh", "xq"))
    ds["v"] = xr.DataArray(np.array([[[0.], [np.pi]]]), dims=(layer, "yq", "xh"))
    coords = {
        'X': {'outer': 'xq', 'center': 'xh'},
        'Y': {'outer': 'yq', 'center': 'yh'},
    }
    if register_z:
        coords[axis] = {'center': layer, 'outer': interface}
    return xgcm.Grid(ds, coords=coords, padding={'X': "extend", 'Y': "extend"},
                     autoparse_metadata=False)


# The closed path of vorticity points around the single cell of the minimal grid,
# i.e. what `grid_section` returns for the square [0,1]x[0,1] (see
# `test_convergent_transport`); hardcoded so these tests exercise only how
# `convergent_transport` labels its output vertically.
MINIMAL_LOOP_I = np.array([0, 1, 1, 0, 0])
MINIMAL_LOOP_J = np.array([0, 0, 1, 1, 0])

# The transport around that cell, independent of how it is resolved vertically.
MINIMAL_LOOP_TRANSPORT = 1. + 0. + np.sqrt(2.) - np.pi


def transport_around_minimal_cell(grid):
    from sectionate.transports import convergent_transport
    return convergent_transport(
        grid,
        MINIMAL_LOOP_I,
        MINIMAL_LOOP_J,
        utr="u",
        vtr="v",
        geometry="cartesian",
    )


def test_layer_coordinate_comes_from_the_transports():
    """The layer (cell-center) coordinate is a dimension of `utr`/`vtr` themselves, so it
    reaches the output without being named. A grid declaring only its horizontal axes --
    the usual case -- has no interface coordinate to add."""
    grid = initialize_minimal_vertical_grid("sigma2_l", "sigma2_i", register_z=False)
    dsout = transport_around_minimal_cell(grid)

    assert "sigma2_l" in dsout.coords
    np.testing.assert_array_equal(dsout["sigma2_l"].values, np.array([0.5]))
    assert "sigma2_i" not in dsout.coords
    assert np.isclose(
        dsout['conv_mass_transport'].sum().values, MINIMAL_LOOP_TRANSPORT, rtol=1.e-14
    )


def test_interface_coordinate_comes_from_the_grid():
    """The interface coordinate is one point longer than the layer coordinate, so it is a
    dimension of nothing on the section and cannot ride along. A grid that registers its
    vertical axis names it, and it is attached from there."""
    grid = initialize_minimal_vertical_grid("sigma2_l", "sigma2_i", register_z=True)
    dsout = transport_around_minimal_cell(grid)

    assert "sigma2_l" in dsout.coords and "sigma2_i" in dsout.coords
    np.testing.assert_array_equal(dsout["sigma2_i"].values, np.array([0., 1.]))
    # Only the vertical axis contributes: the horizontal ones are indexed away along the
    # section, so no "xq"/"yq" dimension is dragged back onto the output.
    assert set(dsout.sizes) == {"sect", "sigma2_l", "sigma2_i"}
    assert np.isclose(
        dsout['conv_mass_transport'].sum().values, MINIMAL_LOOP_TRANSPORT, rtol=1.e-14
    )


@pytest.mark.parametrize("layer,interface", [
    ("z_l", "z_i"),             # the canonical MOM6 depth coordinate
    ("lam_l", "lam_i"),         # a stem containing an "l" ...
    ("level_l", "level_i"),     # ... and one containing two
    ("MyCenters", "MyEdges"),   # no shared stem and no suffix convention at all
])
def test_vertical_coordinate_names_need_no_convention(layer, interface):
    """The pair is matched through the grid axis that registers it, so it works whatever
    the names spell. Matching them by rewriting every "l" of the layer name into an "i"
    rejected any stem that itself contained an "l"."""
    grid = initialize_minimal_vertical_grid(layer, interface, register_z=True)
    dsout = transport_around_minimal_cell(grid)
    assert layer in dsout.coords and interface in dsout.coords


def test_vertical_axis_need_not_be_named_Z():
    """The axis is found through the dimension the transports carry, not by looking up an
    axis called "Z", so a differently named vertical axis works the same way."""
    grid = initialize_minimal_vertical_grid(
        "sigma2_l", "sigma2_i", register_z=True, axis="sigma2"
    )
    dsout = transport_around_minimal_cell(grid)
    assert "sigma2_l" in dsout.coords and "sigma2_i" in dsout.coords


def test_interface_dimension_without_coordinate_values_attaches_nothing():
    """An axis position may name a bare dimension carrying no coordinate values; there is
    then nothing to attach, and the layer coordinate still arrives with the transports."""
    grid = initialize_minimal_vertical_grid("z_l", "z_i", register_z=True)
    grid._ds = grid._ds.drop_vars("z_i")  # keep the dim, drop its values
    dsout = transport_around_minimal_cell(grid)
    assert "z_l" in dsout.coords
    assert "z_i" not in dsout.coords


def test_two_dimensional_transports_get_no_vertical_coordinates():
    """Transports with no vertical dimension pick up no vertical coordinate -- and, unlike
    the old `layer="z_l"` default, trigger no lookup of a name the grid never heard of."""
    from sectionate.transports import convergent_transport
    grid = initialize_minimal_outer_grid()
    grid._ds['u'] = xr.DataArray(np.array([[1., -np.sqrt(2.)]]), dims=("yh", "xq",))
    grid._ds['v'] = xr.DataArray(np.array([[0], [np.pi]]), dims=("yq", "xh",))
    dsout = transport_around_minimal_cell(grid)
    assert set(dsout.sizes) == {"sect"}
    assert np.isclose(
        dsout['conv_mass_transport'].sum().values, MINIMAL_LOOP_TRANSPORT, rtol=1.e-14
    )


@pytest.mark.parametrize("kwarg", ["layer", "interface"])
def test_layer_and_interface_keywords_are_gone(kwarg):
    """Both were removed: the layer coordinate comes from the data and the interface
    coordinate from the grid, so there is nothing left for a caller to name."""
    from sectionate.transports import convergent_transport
    grid = initialize_minimal_vertical_grid("z_l", "z_i", register_z=True)
    with pytest.raises(TypeError, match=kwarg):
        convergent_transport(
            grid, MINIMAL_LOOP_I, MINIMAL_LOOP_J, utr="u", vtr="v",
            geometry="cartesian", **{kwarg: "z_l"},
        )


def test_0_3_positional_call_gets_a_clear_error():
    """0.4 put `f_c` after `j_c`, so a 0.3 call that passed `utr`/`vtr` (or
    `extract_tracer`'s `sect_coord`) positionally now hands a string to `f_c`: it must
    say what changed, not fail deep inside with an int-conversion error."""
    from sectionate.transports import convergent_transport
    from sectionate.tracers import extract_tracer
    grid = initialize_minimal_vertical_grid("z_l", "z_i", register_z=True)
    with pytest.raises(TypeError, match="pass the remaining arguments by keyword"):
        convergent_transport(grid, MINIMAL_LOOP_I, MINIMAL_LOOP_J, "u", "v")
    with pytest.raises(TypeError, match="pass the remaining arguments by keyword"):
        extract_tracer("u", grid, MINIMAL_LOOP_I, MINIMAL_LOOP_J, "sect")


# ---------------------------------------------------------------------------
# Random fields on a global 5-degree grid, checked face by face against answers read
# off the section's corner coordinates alone (`faces_by_geometry`), in every corner
# staggering.
# ---------------------------------------------------------------------------

from test_mask_positive_in import (
    POSITIONS, latlon_grid, cell_inflow, faces_by_geometry,
)

# Closed boxes: a plain one, one across the periodic seam, and one on the south wall
# of the domain (whose southern faces 'right' staggering does not store).
LOOPS = {
    "box": ([10., 50., 50., 10., 10.], [-20., -20., 30., 30., -20.]),
    "seam box": ([340., 20., 20., 340., 340.], [-10., -10., 25., 25., -10.]),
    "wall box": ([100., 140., 140., 100., 100.], [-75., -75., -40., -40., -75.]),
}


def _stored_values(faces, u, v):
    """The stored velocity at each face; zero on a wall the staggering does not store."""
    return np.array([
        0. if f["stored"] is None else (u if f["var"] == "U" else v)[f["stored"]]
        for f in faces
    ])


def _transport(grid, i, j, f, **kw):
    import warnings
    from sectionate.transports import convergent_transport
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # open-section orientation warning
        return convergent_transport(grid, i, j, f_c=f, utr="u", vtr="v", **kw)


def _with_land(pos, frac=0.25, seed=7):
    """A `latlon_grid(pos)` with about `frac` of its u and v set to NaN, and the same
    grid with zeros there instead."""
    land, filled = latlon_grid(pos), latlon_grid(pos)
    rng = np.random.default_rng(seed)
    u, v = land._ds.u.values.copy(), land._ds.v.values.copy()
    u[rng.random(u.shape) < frac] = np.nan
    v[rng.random(v.shape) < frac] = np.nan
    if pos == "outer":
        u[:, -1] = u[:, 0]                       # the periodic column is one face
    land._ds["u"], land._ds["v"] = (("yh", "xq"), u), (("yq", "xh"), v)
    filled._ds["u"], filled._ds["v"] = (("yh", "xq"), np.nan_to_num(u)), (("yq", "xh"), np.nan_to_num(v))
    return land, filled


@pytest.mark.parametrize("pos", POSITIONS)
@pytest.mark.parametrize("loop", list(LOOPS))
def test_land_faces_carry_no_transport(pos, loop):
    """NaN (land) velocities on the section count as zero: the transport equals that
    through the zero-filled field face by face, and the closed-loop total is the zero-
    filled divergence theorem's -- not NaN, and not anything else a fill could give."""
    from sectionate.section import grid_section
    land, filled = _with_land(pos)
    lons, lats = LOOPS[loop]
    i, j, f, lons_c, lats_c = grid_section(land, lons, lats)
    faces = faces_by_geometry(land, lons_c, lats_c)
    raw = _stored_values(faces, land._ds.u.values, land._ds.v.values)
    assert 0.1 < np.isnan(raw).mean() < 0.4                      # land really is on the section

    got = _transport(land, i, j, f)["conv_mass_transport"].values
    want = _transport(filled, i, j, f)["conv_mass_transport"].values
    assert not np.isnan(got).any()
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-14)
    # ...and that face-by-face answer is the independent one: each face's stored value,
    # zero on land, signed by whether its positive direction points into the loop
    # (left of travel, for these counterclockwise loops).
    left = np.array([fc["left"] for fc in faces])
    np.testing.assert_allclose(got, left*np.nan_to_num(raw), rtol=0, atol=1e-14)


@pytest.mark.parametrize("pos", POSITIONS)
@pytest.mark.parametrize("loop", list(LOOPS))
def test_tracer_on_faces_is_the_mean_of_the_cells_either_side(pos, loop):
    """The tracer at each face is the mean of the two cells it separates -- found here
    from the face's midpoint, half a cell either side -- ignoring a NaN (land) cell, and
    the one cell there is on a wall. NaN only where both cells are."""
    from sectionate.section import grid_section
    from sectionate.tracers import extract_tracer
    grid = latlon_grid(pos)
    rng = np.random.default_rng(9)
    T = rng.standard_normal(grid._ds.geolon.shape)
    T[rng.random(T.shape) < 0.25] = np.nan
    grid._ds["T"] = (("yh", "xh"), T)
    lons, lats = LOOPS[loop]
    i, j, f, lons_c, lats_c = grid_section(grid, lons, lats)
    faces = faces_by_geometry(grid, lons_c, lats_c)
    want = []
    for fc in faces:
        vals = np.array([T[c] for c in fc["cells"] if c is not None])
        want.append(np.nan if np.isnan(vals).all() else np.nanmean(vals))
    want = np.array(want)
    # Not vacuous: some faces average two cells, some take one beside land.
    one_side = [np.isnan([T[c] for c in fc["cells"] if c is not None]).sum() == 1 for fc in faces]
    assert sum(one_side) >= 3
    got = extract_tracer("T", grid, i, j, f_c=f).values
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-14)


@pytest.mark.parametrize("pos", POSITIONS)
@pytest.mark.parametrize("reverse", [False, True], ids=["ccw", "cw"])
def test_output_coordinates_describe_each_face(pos, reverse):
    """Per-face output coordinates, against the face's own geometry: `lon`/`lat` its
    midpoint, `dir` its kind, `dl` its width (random, so a U/V mix-up shows), and `sign`
    +1 exactly where the stored velocity's positive direction points into the loop --
    flipping with `positive_in`."""
    from sectionate.section import grid_section
    grid = latlon_grid(pos)
    rng = np.random.default_rng(3)
    ds = grid._ds
    dyCu = rng.uniform(1e5, 2e5, (ds.yh.size, ds.xq.size))
    dxCv = rng.uniform(3e5, 4e5, (ds.yq.size, ds.xh.size))
    if pos == "outer":
        dyCu[:, -1] = dyCu[:, 0]
    grid._ds = ds.assign_coords(dyCu=(("yh", "xq"), dyCu), dxCv=(("yq", "xh"), dxCv))
    lons, lats = LOOPS["seam box"]
    if reverse:
        lons, lats = lons[::-1], lats[::-1]
    i, j, f, lons_c, lats_c = grid_section(grid, lons, lats)
    faces = faces_by_geometry(grid, lons_c, lats_c)
    out = _transport(grid, i, j, f)
    neg = _transport(grid, i, j, f, positive_in=False)

    assert list(out["dir"].values) == [fc["var"] for fc in faces]
    assert {"U", "V"} == set(out["dir"].values)
    np.testing.assert_allclose(out["lon"].values % 360., [fc["lon"] for fc in faces], atol=1e-12)
    np.testing.assert_allclose(out["lat"].values, [fc["lat"] for fc in faces], atol=1e-12)
    np.testing.assert_allclose(
        out["dl"].values,
        [(dyCu if fc["var"] == "U" else dxCv)[fc["stored"]] for fc in faces], rtol=1e-14)
    inward = np.array([fc["left"] for fc in faces])*(-1 if reverse else 1)
    np.testing.assert_array_equal(out["sign"].values, inward)
    np.testing.assert_array_equal(neg["sign"].values, -inward)


def test_velocity_point_coordinates_are_read_when_the_grid_has_them():
    """A grid that carries geolon_u/geolat_u/geolon_v/geolat_v has `lon`/`lat` read from
    them rather than pieced together from corner and centre coordinates. They are
    tagged here (offset from the true midpoints by a known amount per kind) so the
    branch that read them is visible."""
    from sectionate.section import grid_section
    grid = latlon_grid("outer")
    ds = grid._ds
    lon_u, lat_u = np.meshgrid(ds.xq.values, ds.yh.values)
    lon_v, lat_v = np.meshgrid(ds.xh.values, ds.yq.values)
    grid._ds = ds.assign_coords(
        geolon_u=(("yh", "xq"), lon_u + 0.01), geolat_u=(("yh", "xq"), lat_u + 0.02),
        geolon_v=(("yq", "xh"), lon_v + 0.03), geolat_v=(("yq", "xh"), lat_v + 0.04))
    i, j, f, lons_c, lats_c = grid_section(grid, *LOOPS["box"])
    faces = faces_by_geometry(grid, lons_c, lats_c)
    out = _transport(grid, i, j, f)
    is_u = np.array([fc["var"] == "U" for fc in faces])
    np.testing.assert_allclose(out["lon"].values, [fc["lon"] for fc in faces]
                               + np.where(is_u, 0.01, 0.03), atol=1e-12)
    np.testing.assert_allclose(out["lat"].values, [fc["lat"] for fc in faces]
                               + np.where(is_u, 0.02, 0.04), atol=1e-12)


@pytest.mark.parametrize("pos", POSITIONS)
@pytest.mark.parametrize("waypoints", [
    ([20., 75.], [-30., 40.]),                   # oblique, north-eastward
    ([330., 15., 40.], [50., -10., 20.]),        # two legs, across the periodic seam
], ids=["oblique", "two legs across the seam"])
def test_open_section_left_of_transect_random_field(pos, waypoints):
    """An open, oblique section through a random field: each face carries its stored
    velocity, signed +1 where that velocity points left of travel (read off the corner
    coordinates), and everything flips with `positive_in=False` or with the direction
    of travel."""
    from sectionate.section import grid_section
    grid = latlon_grid(pos)
    i, j, f, lons_c, lats_c = grid_section(grid, *waypoints)
    faces = faces_by_geometry(grid, lons_c, lats_c)
    assert {"U", "V"} == {fc["var"] for fc in faces}
    want = np.array([fc["left"] for fc in faces])*_stored_values(
        faces, grid._ds.u.values, grid._ds.v.values)

    got = _transport(grid, i, j, f)["conv_mass_transport"].values
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-14)
    right = _transport(grid, i, j, f, positive_in=False)["conv_mass_transport"].values
    np.testing.assert_allclose(right, -want, rtol=0, atol=1e-14)
    back = _transport(grid, i[::-1], j[::-1], f[::-1])["conv_mass_transport"].values
    np.testing.assert_allclose(back, -want[::-1], rtol=0, atol=1e-14)


@pytest.mark.parametrize("pos", POSITIONS)
@pytest.mark.parametrize("westward", [True, False], ids=["westward", "eastward"])
def test_ring_round_the_globe_random_field(pos, westward):
    """A closed zig-zag ring round the globe: its inside is the side without the North
    Pole, whichever way it runs. The transport into it equals the summed (inflow -
    outflow) of the cells south of the ring -- found by ray casting against the ring
    closed through the south pole -- less what enters them through the domain's south
    wall."""
    from sectionate.section import grid_section
    from test_mask_positive_in import point_in_polygon
    grid = latlon_grid(pos)
    lons = np.array([0., 90., 180., 270., 360.])
    lats = np.array([0., 20., 0., -20., 0.])
    if westward:
        lons, lats = -lons, lats[::-1]
    i, j, f, lons_c, lats_c = grid_section(grid, lons, lats)
    X = np.rad2deg(np.unwrap(np.deg2rad(lons_c)))
    assert np.isclose(abs(X[-1] - X[0]), 360.)                    # round the globe once
    X, Y = np.r_[X, X[-1], X[0], X[0]], np.r_[lats_c, -90., -90., lats_c[0]]
    ds = grid._ds
    lon, lat = ds.geolon.values, ds.geolat.values
    south = np.zeros(lon.shape, dtype=bool)
    for shift in (-720., -360., 0., 360.):
        south |= point_in_polygon(lon + shift, lat, X, Y)
    assert south[0].all() and not south[-1].any()
    wall = 0. if pos == "right" else ds.v.values[0].sum()       # 'right' stores no south wall
    want = cell_inflow(grid)[south].sum() - wall
    got = float(_transport(grid, i, j, f)["conv_mass_transport"].sum())
    assert got == pytest.approx(want, abs=1e-12)
