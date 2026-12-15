import numpy as np
import xarray as xr
import xgcm
import pytest

from sectionate.gridutils import get_geo_corners
from sectionate.topology import corner_topology


# define simple lat-lon grid
lon, lat = np.meshgrid(np.arange(360), np.arange(-80, 81))
ds = xr.Dataset()
ds["lon"] = xr.DataArray(lon, dims=("y", "x"))
ds["lat"] = xr.DataArray(lat, dims=("y", "x"))


def _latlon_grid(vertical_axis=False):
    """The lat-lon grid above (X-periodic, Y clipped), optionally also registering a
    vertical axis -- as every real model grid does, and as sections never traverse."""
    ny, nx = lat.shape
    ds = xr.Dataset(coords={
        "xq": np.arange(nx), "yq": np.arange(ny),
        "xh": np.arange(nx) + 0.5, "yh": np.arange(ny) + 0.5,
        "geolon_c": (("yq", "xq"), lon.astype(float)),
        "geolat_c": (("yq", "xq"), lat.astype(float)),
        # 'right' staggering: corner (j, i) is the north-east corner of cell (j, i).
        "geolon": (("yh", "xh"), lon - 0.5),
        "geolat": (("yh", "xh"), lat - 0.5),
    })
    coords = {"X": {"center": "xh", "right": "xq"}, "Y": {"center": "yh", "right": "yq"}}
    if vertical_axis:
        ds = ds.assign_coords({"z_l": ("z_l", np.array([5., 15.])),
                               "z_i": ("z_i", np.array([0., 10., 20.]))})
        coords["Z"] = {"center": "z_l", "outer": "z_i"}
    return xgcm.Grid(ds, coords=coords, padding={"X": "periodic", "Y": "extend"},
                     autoparse_metadata=False)


def test_vertical_axis_does_not_affect_horizontal_topology():
    """Horizontal connectivity must not depend on whether the grid also registers a
    vertical axis. Resolving the topology pads tracer cells, and xgcm's `pad` raises
    on an axis the array has no dimension for, so padding over *every* axis of the
    grid made an otherwise ordinary grid untraceable."""
    plain = corner_topology(_latlon_grid())
    with_z = corner_topology(_latlon_grid(vertical_axis=True))
    np.testing.assert_array_equal(plain.node_id, with_z.node_id)
    np.testing.assert_array_equal(plain.node_native, with_z.node_native)



def test_grid_section_on_grid_with_vertical_axis():
    """End-to-end: a section traced on a grid registering X, Y and Z is identical to
    the same section traced on the horizontal-only view of that grid."""
    from sectionate.section import grid_section
    lons, lats = [10., 40.], [-10., 20.]
    plain = grid_section(_latlon_grid(), lons, lats)
    with_z = grid_section(_latlon_grid(vertical_axis=True), lons, lats)
    for a, b in zip(plain, with_z):
        np.testing.assert_array_equal(a, b)


def test_horizontal_fields_on_grid_with_vertical_axis():
    """MOM6-community/sectionate#52 and hdrake/regionate#24: a horizontal (2D) field on a
    grid that also registers a vertical axis -- a sea-surface height, a depth mask, a
    vertically integrated transport -- gives the same transports and tracer section as
    on the horizontal-only grid, as do 3D fields."""
    from sectionate.section import grid_section
    from sectionate.transports import convergent_transport
    from sectionate.tracers import extract_tracer
    rng = np.random.default_rng(52)
    ny, nx = lat.shape
    fields = {
        "u2": (("yh", "xq"), rng.random((ny, nx))), "v2": (("yq", "xh"), rng.random((ny, nx))),
        "T2": (("yh", "xh"), rng.random((ny, nx))),
        "u3": (("z_l", "yh", "xq"), rng.random((2, ny, nx))),
        "v3": (("z_l", "yq", "xh"), rng.random((2, ny, nx))),
        "T3": (("z_l", "yh", "xh"), rng.random((2, ny, nx))),
    }
    plain, with_z = _latlon_grid(), _latlon_grid(vertical_axis=True)
    with_z._ds = with_z._ds.assign(fields)
    plain._ds = plain._ds.assign({k: v for k, v in fields.items() if k.endswith("2")})
    lons, lats = [10., 40., 40., 10.], [-10., -10., 20., -10.]
    i_c, j_c, f_c, _, _ = grid_section(with_z, lons, lats)

    def outputs(grid, d):
        conv = convergent_transport(grid, i_c, j_c, f_c=f_c, utr=f"u{d}", vtr=f"v{d}")
        tracer = extract_tracer(f"T{d}", grid, i_c, j_c, f_c=f_c)
        return conv["conv_mass_transport"].values, tracer.values

    for a, b in zip(outputs(plain, 2), outputs(with_z, 2)):
        np.testing.assert_array_equal(a, b)
    conv3, tracer3 = outputs(with_z, 3)
    assert conv3.shape[0] == 2 and tracer3.shape[0] == 2
    # Each layer of the 3D result is the 2D result for that layer's fields.
    for k in range(2):
        layer = _latlon_grid()
        layer._ds = layer._ds.assign({
            f"{n}2": (fields[f"{n}3"][0][1:], fields[f"{n}3"][1][k]) for n in "uvT"})
        conv2, tracer2 = outputs(layer, 2)
        np.testing.assert_array_equal(conv3[k], conv2)
        np.testing.assert_array_equal(tracer3[k], tracer2)


def test_open_or_closed_is_decided_by_corner_not_by_stored_coordinates():
    """Found in review: on a 'right' grid the corner row j_c = -1 is real but not stored, and
    reading its coordinates with a plain `isel(-1)` wrapped to the last row, so this open
    meridional section looked closed and got no warning."""
    from sectionate.transports import convergent_transport
    grid = _latlon_grid()
    ny, nx = lat.shape
    grid._ds["u"] = (("yh", "xq"), np.ones((ny, nx)))
    grid._ds["v"] = (("yq", "xh"), np.ones((ny, nx)))
    j_c = np.arange(-1, ny)
    i_c = np.full_like(j_c, 1)
    with pytest.warns(UserWarning, match="section is open"):
        convergent_transport(grid, i_c, j_c, utr="u", vtr="v")


def test_distance_on_unit_sphere():
    from sectionate.section import distance_on_unit_sphere

    # test of few points with unit radius
    d = distance_on_unit_sphere(0, 0, 1.e-20, 0, R=1.)
    assert np.isclose(d, 0., atol=1.e-14)
    d = distance_on_unit_sphere(0, 0, 360, 0, R=1.)
    assert np.isclose(d, 0., atol=1.e-14)
    d = distance_on_unit_sphere(0, 45, 0, -45, R=1.)
    assert np.isclose(d, np.pi/2, atol=1.e-14)
    d = distance_on_unit_sphere(0, 0, 180, 0, R=1.)
    assert np.isclose(d, np.pi, atol=1.e-14)
    d = distance_on_unit_sphere(180, 0, 90, 0, R=1.)
    assert np.isclose(d, np.pi/2, atol=1.e-14)
    d = distance_on_unit_sphere(180, 45, 180, 0, R=1.)
    assert np.isclose(d, np.pi/4, atol=1.e-14)


def _xyz(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], -1)


@pytest.mark.parametrize("method", [None, "vincenty", "haversine", "law of cosines"])
def test_distance_on_unit_sphere_random_pairs(method):
    """Random pairs against the arc from the 3D chord between the two unit vectors,
    2 arcsin(|p - q| / 2) -- a formula none of the methods uses."""
    from sectionate.section import distance_on_unit_sphere
    rng = np.random.default_rng(0)
    lon1, lon2 = rng.uniform(-360., 360., (2, 2000))
    lat1, lat2 = np.rad2deg(np.arcsin(rng.uniform(-1., 1., (2, 2000))))
    want = 2*np.arcsin(np.linalg.norm(_xyz(lon1, lat1) - _xyz(lon2, lat2), axis=-1)/2)
    kw = {} if method is None else {"method": method}
    # arccos loses precision near 0 and pi; the others are good to round-off
    tol = 1e-7 if method == "law of cosines" else 1e-12
    np.testing.assert_allclose(distance_on_unit_sphere(lon1, lat1, lon2, lat2, R=1., **kw),
                               want, rtol=0, atol=tol)
    np.testing.assert_allclose(distance_on_unit_sphere(lon1, lat1, lon2, lat2, R=6.371e6, **kw),
                               6.371e6*want, rtol=0, atol=6.371e6*tol)


def test_spherical_angle():
    """Known angles, then random triangles against the difference of the initial
    bearings of A->B and A->C (computed independently, from the tangent plane at A)."""
    from sectionate.section import spherical_angle
    assert np.isclose(spherical_angle(0., 0., 10., 0., 0., 10.), np.pi/2)     # east vs north
    assert np.isclose(spherical_angle(0., 90., 0., 0., 90., 0.), np.pi/2)     # octant, at the pole
    assert np.isclose(spherical_angle(0., 90., 0., 0., 45., 0.), np.pi/4)     # meridians 45 apart
    assert np.isclose(spherical_angle(0., 90., 0., 0., 180., 10.), np.pi)     # opposite meridians
    assert np.isclose(spherical_angle(10., 0., 20., 0., 0., 0.), np.pi)       # straight on, both ways
    assert spherical_angle(10., 0., 20., 0., 30., 0.) == pytest.approx(0., abs=1e-6)  # same way (law of cosines: ~1e-8)
    assert spherical_angle(5., 5., 5., 5., 30., 0.) == 0.                     # degenerate arc

    rng = np.random.default_rng(1)
    for _ in range(500):
        lonA, lonB, lonC = rng.uniform(-180., 180., 3)
        latA, latB, latC = np.rad2deg(np.arcsin(rng.uniform(-0.95, 0.95, 3)))
        A, B, C = _xyz(lonA, latA), _xyz(lonB, latB), _xyz(lonC, latC)
        tB, tC = B - A*(A @ B), C - A*(A @ C)                 # tangents at A towards B, C
        if min(np.linalg.norm(tB), np.linalg.norm(tC)) < 1e-3:
            continue                                          # B or C (anti)podal to A
        want = np.arccos(np.clip(tB @ tC/np.linalg.norm(tB)/np.linalg.norm(tC), -1., 1.))
        got = spherical_angle(lonA, latA, lonB, latB, lonC, latC)
        assert got == pytest.approx(want, abs=1e-7)


def test_find_closest_grid_point():
    from sectionate.section import find_closest_grid_point

    # check it works with numpy arrays
    i, j = find_closest_grid_point(0, 0, lon, lat)
    assert np.equal(i, 0)
    assert np.equal(j, 80)

    # and xarray
    i, j = find_closest_grid_point(0, 0, ds["lon"], ds["lat"])
    assert np.equal(i, 0)
    assert np.equal(j, 80)

    i, j = find_closest_grid_point(180, 80, ds["lon"], ds["lat"])
    assert np.equal(i, 180)
    assert np.equal(j, 160)







def test_axis_aligned_sections_take_one_step_per_cell():
    """
    On a regular one-degree grid an axis-aligned section has a step count nothing has
    to be looked up: a meridional leg from 80S to 80N crosses 160 rows and so visits
    161 corners, and a zonal leg of 179 degrees visits 180.
    """
    from sectionate.section import grid_section

    grid = _latlon_grid()
    i, j, _f, lons, lats = grid_section(grid, [0., 179.], [0., 0.])
    assert len(i) == 180
    assert np.array_equal(lons, np.arange(0., 180.))
    assert np.all(lats == 0.)

    i, j, _f, lons, lats = grid_section(grid, [0., 0.], [-80., 80.])
    assert len(j) == 161
    assert np.array_equal(lats, np.arange(-80., 81.))
    assert np.all(lons == 0.)


def test_crossing_the_periodic_seam_emits_one_face_per_cell_crossed():
    """
    A seam corner is one point that a grid may spell more than once, and where the
    section is written in both, the step between them spans no cell. How many
    spellings there are is a property of the staggering -- an 'outer' grid stores the
    seam column twice, a 'right' grid once -- so the contract is stated in terms of
    the repeats actually present: every step that is not a repeat is one real face,
    and `q` skips exactly the repeats.
    """
    from sectionate.section import grid_section
    from sectionate.transports import uvindices_from_qindices
    from sectionate.topology import corner_topology

    grid = _latlon_grid()
    i, j, _f, lons, lats = grid_section(grid, [355., 5.], [0., 0.])
    ct = corner_topology(grid)
    nodes = ct.node_id[0, j + ct.t, i + ct.t]
    repeats = int((nodes[1:] == nodes[:-1]).sum())
    # the path really does cross the seam, one cell at a time
    assert lons[0] == 355. and lons[-1] == 5.
    for a, b in zip(nodes[:-1], nodes[1:]):
        assert a == b or int(b) in ct.neighbors(int(a))

    uv = uvindices_from_qindices(grid, i, j)
    assert uv["var"].size == len(i) - 1 - repeats
    assert set(uv["var"].tolist()) <= {"U", "V"}
    # `q` says which corner step each face came from, and skips exactly the hand-off
    skipped = sorted(set(range(len(i) - 1)) - set(uv["q"].tolist()))
    assert skipped == [k for k in range(len(i) - 1) if nodes[k] == nodes[k + 1]]


def test_crossing_the_periodic_seam_against_geography():
    """
    The same seam crossing, checked without the corner topology: the faces are the
    distinct one-degree edges between geographically distinct consecutive corners (ten
    from 355E to 5E), and the transport through them is the northward v summed over
    the ten cells north of the 0N corner row they bound -- the cell whose east edge is
    at longitude L being column L mod 360 on this 'right' grid -- positive to the left
    of eastward travel and negative heading west.
    """
    import warnings
    from sectionate.section import grid_section
    from sectionate.transports import convergent_transport

    grid = _latlon_grid()
    ny, nx = lat.shape
    rng = np.random.default_rng(1)
    v = rng.standard_normal((ny, nx))
    grid._ds["u"] = (("yh", "xq"), rng.standard_normal((ny, nx)))
    grid._ds["v"] = (("yq", "xh"), v)
    i, j, f, lons, lats = grid_section(grid, [355., 5.], [0., 0.])
    assert np.all(lats == 0.)
    steps = [(a % 360., b % 360.) for a, b in zip(lons[:-1], lons[1:]) if a % 360. != b % 360.]
    edges = {tuple(sorted(st)) for st in steps}
    assert len(edges) == len(steps) == 10                       # no edge counted twice
    assert all(min(abs(a - b), 360. - abs(a - b)) == 1. for a, b in steps)

    row = int(np.flatnonzero(lat[:, 0] == 0.)[0])               # the 0N corner row
    east_edges = [int(round(max(a, b) if abs(a - b) == 1. else 0.)) % 360 for a, b in edges]
    want = v[row, east_edges].sum()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                         # open section
        out = convergent_transport(grid, i, j, f_c=f, utr="u", vtr="v")
        back = convergent_transport(grid, i[::-1], j[::-1], f_c=f[::-1], utr="u", vtr="v")
    assert out["conv_mass_transport"].size == 10
    assert set(out["dir"].values) == {"V"}
    assert float(out["conv_mass_transport"].sum()) == pytest.approx(want, abs=1e-12)
    assert float(back["conv_mass_transport"].sum()) == pytest.approx(-want, abs=1e-12)


# ---------------------------------------------------------------------------
# Curves. Ported from sectionate v0.3.6, where they exercised `infer_grid_path`
# and `infer_grid_path_from_geo` on index and coordinate arrays; here the same
# requests go through `grid_section` on the equivalent xgcm grid.
# ---------------------------------------------------------------------------


def test_latitude_and_great_circle_along_grid_lines():
    """A great circle along the equator and along a meridian, and a latitude circle off
    the equator, each follow one grid line."""
    from sectionate.section import grid_section

    grid = _latlon_grid()
    _i, _j, _f, lons, lats = grid_section(grid, [0., 179.], [0., 0.], curve="great circle")
    assert len(lons) == 180 and lons[0] == 0. and lons[-1] == 179.
    assert np.all(lats == 0.)

    _i, _j, _f, lons, lats = grid_section(grid, [180., 180.], [-80., 80.], curve="great circle")
    assert len(lats) == 161 and lats[0] == -80. and lats[-1] == 80.
    assert np.all(lons == 180.)

    _i, _j, _f, lons, lats = grid_section(grid, [0., 179.], [-60., -60.], curve="latitude circle")
    assert len(lons) == 180 and lons[0] == 0. and lons[-1] == 179.
    assert np.all(lats == -60.)


def test_latitude_circle_needs_equal_latitudes():
    """A latitude circle between two different latitudes is ambiguous, so it raises and names the alternative."""
    from sectionate.section import grid_section

    with pytest.raises(ValueError, match="latitude and great circle"):
        grid_section(_latlon_grid(), [0., 50.], [20., 30.], curve="latitude circle")


def test_section_latitude_circle_needs_equal_latitudes():
    from sectionate.section import Section

    with pytest.raises(ValueError, match="same latitude"):
        Section("s", ([0., 50.], [20., 30.]), curve="latitude circle")


def test_latitude_circle_segment_half_a_circle_long_raises():
    """A segment goes the shorter way round, so one written exactly half a circle long
    has no direction and raises; 0 -> 270 goes 90 degrees west."""
    from sectionate.section import grid_section

    grid = _latlon_grid()
    for lonstart, lonend in [(0., 180.), (0., 540.), (76.1, 256.1)]:
        with pytest.raises(ValueError, match="half a circle apart"):
            grid_section(grid, [lonstart, lonend], [40., 40.], curve="latitude circle")
    _i, _j, _f, lons_west, _ = grid_section(grid, [0., 270.], [40., 40.], curve="latitude circle")
    assert len(lons_west) == 91                  # 0, 359, ..., 270: the shorter way


def test_latitude_and_great_circle():
    """Each segment follows a latitude circle if its ends are at the same latitude, a great circle otherwise."""
    from sectionate.section import grid_section

    grid = _latlon_grid()
    _i, _j, _f, lons_c, lats_c = grid_section(
        grid, [0., 100., 100.], [40., 40., 10.], curve="latitude and great circle"
    )
    zonal_lats = grid_section(grid, [0., 100.], [40., 40.], curve="latitude circle")[4]
    meridional_lons = grid_section(grid, [100., 100.], [40., 10.], curve="great circle")[3]
    np.testing.assert_array_equal(lats_c[:len(zonal_lats)], zonal_lats)
    assert np.all(lats_c[:len(zonal_lats)] == 40.)          # stays on 40N, unlike the great circle
    np.testing.assert_array_equal(lons_c[-len(meridional_lons):], meridional_lons)


def test_latitude_circle_between_rows_ends_at_its_end_point():
    """Between corners on different rows, a latitude-circle walk still ends at the end
    corner it was given: reaching the right longitude on the wrong row is not arriving."""
    from sectionate.walk import infer_grid_path

    ct = corner_topology(_latlon_grid())
    n1 = int(ct.node_id[0, 90 + ct.t, 0 + ct.t])
    n2 = int(ct.node_id[0, 100 + ct.t, 50 + ct.t])
    nodes = infer_grid_path(n1, n2, ct, curve="latitude circle")
    assert nodes[0] == n1 and nodes[-1] == n2
    for a, b in zip(nodes[:-1], nodes[1:]):
        assert int(b) in ct.neighbors(int(a))   # each step to a neighbour


def test_section_unknown_curve_raises():
    from sectionate.section import Section

    with pytest.raises(ValueError, match="curve must be one of"):
        Section("s", ([0., 50.], [20., 20.]), curve="latitude-circle")


def test_join_sections_keeps_the_curve():
    from sectionate.section import Section, join_sections

    north = Section("north", ([0., 50.], [40., 40.]), curve="latitude circle")
    east = Section("east", ([50., 100.], [40., 40.]), curve="latitude circle")
    assert join_sections("both", north, east).curve == "latitude circle"

    other = Section("other", ([100., 120.], [40., 10.]), curve="great circle")
    with pytest.raises(ValueError, match="different curves"):
        join_sections("mixed", north, other)
    south = Section("south", ([50., 100.], [30., 30.]), curve="latitude circle")
    with pytest.raises(ValueError, match="same latitude"):
        join_sections("two latitudes", north, south)

def test_v03_calls_get_a_clear_message():
    """The `topology` keyword and pre-0.4 saved sections (no `f_c`) raise and say what to do instead."""
    import json
    import pytest
    from sectionate.section import grid_section
    from sectionate.utils import load_gridded_section

    with pytest.raises(ValueError, match="no longer takes `topology`"):
        grid_section(None, [0, 1], [0, 0], topology="MOM-tripolar")
    with pytest.raises(TypeError, match="unexpected keyword"):
        grid_section(None, [0, 1], [0, 0], curv="great circle")

    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "old.json")
        json.dump({"name": "s", "lons_c": [0., 1.], "lats_c": [0., 0.], "i_c": [0, 1], "j_c": [0, 0]},
                  open(path, "w"))
        with pytest.raises(ValueError, match="saved by sectionate < 0.4"):
            load_gridded_section(path, None)


def test_unknown_geometry_and_removed_tracer_keyword_raise():
    from sectionate.section import grid_section
    from sectionate.transports import convergent_transport
    from sectionate.tracers import extract_tracer
    grid = _latlon_grid()
    ny, nx = lat.shape
    grid._ds["u"] = (("yh", "xq"), np.ones((ny, nx)))
    grid._ds["v"] = (("yq", "xh"), np.ones((ny, nx)))
    grid._ds["T"] = (("yh", "xh"), np.ones((ny, nx)))
    i_c, j_c, f_c, _, _ = grid_section(grid, [10., 40.], [-10., 20.])
    with pytest.raises(ValueError, match="geometry"):
        convergent_transport(grid, i_c, j_c, f_c=f_c, utr="u", vtr="v", geometry="spherial")
    with pytest.raises(ValueError, match="no longer takes `topology`"):
        extract_tracer("T", grid, i_c, j_c, f_c=f_c, topology="MOM-tripolar")


def test_positive_in_is_a_bool_a_point_or_a_mask():
    from sectionate.section import grid_section
    from sectionate.transports import convergent_transport
    grid = _latlon_grid()
    ny, nx = lat.shape
    grid._ds["u"] = (("yh", "xq"), np.ones((ny, nx)))
    grid._ds["v"] = (("yq", "xh"), np.ones((ny, nx)))
    i_c, j_c, f_c, _, _ = grid_section(grid, [10., 40., 40., 10.], [-10., -10., 20., -10.])
    as_tuple = convergent_transport(grid, i_c, j_c, f_c=f_c, utr="u", vtr="v", positive_in=(35., -5.))
    as_list = convergent_transport(grid, i_c, j_c, f_c=f_c, utr="u", vtr="v", positive_in=[35., -5.])
    np.testing.assert_array_equal(as_tuple["conv_mass_transport"], as_list["conv_mass_transport"])

    # Every way of naming the same inside gives the same answer, and naming the outside
    # negates it -- on a random field, so a sign error on any face shows. The mask is
    # the cells whose centres (half a degree south-west of the corner they share an
    # index with, on this 'right' grid) fall inside the traced corner path.
    from test_mask_positive_in import point_in_polygon
    rng = np.random.default_rng(4)
    grid._ds["u"] = (("yh", "xq"), rng.standard_normal((ny, nx)))
    grid._ds["v"] = (("yq", "xh"), rng.standard_normal((ny, nx)))
    _, _, _, lons_c, lats_c = grid_section(grid, [10., 40., 40., 10.], [-10., -10., 20., -10.])
    inside = point_in_polygon(lon - 0.5, lat - 0.5, np.asarray(lons_c), np.asarray(lats_c))
    assert 300 < inside.sum() < 500                              # about the triangle's 450 cells
    mask = xr.DataArray(inside, dims=("yh", "xh"))

    def conv(positive_in):
        return convergent_transport(grid, i_c, j_c, f_c=f_c, utr="u", vtr="v",
                                    positive_in=positive_in)["conv_mass_transport"].values

    into = conv(True)
    assert abs(into.sum()) > 1.
    for same in [(35., -5.), [35., -5.], mask, mask.values]:
        np.testing.assert_array_equal(conv(same), into)
    for other in [False, (200., 50.), ~mask]:
        np.testing.assert_array_equal(conv(other), -into)
    with pytest.raises(TypeError, match="positive_in"):
        convergent_transport(grid, i_c, j_c, f_c=f_c, utr="u", vtr="v", positive_in="False")
