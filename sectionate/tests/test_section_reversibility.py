"""Walking a section from A to B must give the exact reverse of walking it from B to A,
and the transport through it must have the same magnitude either way. This exercises the
deterministic, direction-independent neighbor selection on non-trivial (diagonal,
multi-segment) sections -- not just axis-aligned ones."""

import warnings
import numpy as np
import xarray as xr
import xgcm
import pytest

from sectionate.section import grid_section
from sectionate.transports import convergent_transport


def _fine_grid(nx=24, ny=20, seed=0):
    """A single-tile ('outer') grid with random transports, fine enough that an oblique
    section traces a long, genuinely 2-D staircase."""
    rng = np.random.default_rng(seed)
    xq = np.arange(nx + 1, dtype=float); xh = 0.5 * (xq[:-1] + xq[1:])
    yq = np.arange(ny + 1, dtype=float) - ny / 2.; yh = 0.5 * (yq[:-1] + yq[1:])
    u = rng.standard_normal((ny, nx + 1))   # umo at (yh, xq)
    v = rng.standard_normal((ny + 1, nx))   # vmo at (yq, xh)
    ds = xr.Dataset(
        {"u": (("yh", "xq"), u), "v": (("yq", "xh"), v)},
        coords={
            "xq": (("xq",), np.arange(nx + 1)), "yq": (("yq",), np.arange(ny + 1)),
            "xh": (("xh",), np.arange(nx)), "yh": (("yh",), np.arange(ny)),
            "geolon_c": (("yq", "xq"), np.broadcast_to(xq, (ny + 1, nx + 1))),
            "geolat_c": (("yq", "xq"), np.broadcast_to(yq[:, None], (ny + 1, nx + 1))),
            "geolon": (("yh", "xh"), np.broadcast_to(xh, (ny, nx))),
            "geolat": (("yh", "xh"), np.broadcast_to(yh[:, None], (ny, nx))),
        })
    return xgcm.Grid(ds, coords={"X": {"outer": "xq", "center": "xh"},
                                 "Y": {"outer": "yq", "center": "yh"}},
                     padding={"X": "extend", "Y": "extend"}, autoparse_metadata=False)


def _assert_reverse_equal(grid, lon, lat, curve="great circle"):
    fwd = grid_section(grid, lon, lat, curve=curve)
    rev = grid_section(grid, lon[::-1], lat[::-1], curve=curve)
    i, j, _f, lo, la = fwd
    i2, j2, _f2, lo2, la2 = rev
    # The reverse traversal yields the forward path, reversed -- exactly.
    assert np.array_equal(i, i2[::-1]), f"i not reversible:\n{i}\n{i2[::-1]}"
    assert np.array_equal(j, j2[::-1]), f"j not reversible:\n{j}\n{j2[::-1]}"
    assert np.allclose(lo, lo2[::-1]) and np.allclose(la, la2[::-1])
    return i, j


def test_oblique_section_reversible_and_equal_transport():
    grid = _fine_grid()
    # A ~30-degree, multi-segment section through the grid interior (slope ~tan(30 deg)).
    lon = np.array([2.0, 8.0, 14.0, 21.0])
    lat = np.array([-8.0, -4.5, -1.0, 3.0])

    i, j = _assert_reverse_equal(grid, lon, lat)

    # Genuinely 2-D: the path steps in both i and j (not an axis-aligned line).
    assert np.any(np.diff(i) != 0) and np.any(np.diff(j) != 0)
    assert len(i) >= 20

    # Reversing the traversal swaps left and right, so the open-section (left-of-transect)
    # transport through the same faces is exactly negated.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # open-section UserWarning
        c_fwd = convergent_transport(
            grid, i, j, utr="u", vtr="v", geometry="cartesian"
        )["conv_mass_transport"].sum().values
        c_rev = convergent_transport(
            grid, i[::-1], j[::-1], utr="u", vtr="v", geometry="cartesian"
        )["conv_mass_transport"].sum().values
    assert abs(c_fwd) > 1.                   # non-trivial, so the sign is pinned
    assert np.isclose(c_rev, -c_fwd, rtol=1e-12)


def test_steep_and_shallow_oblique_sections_reversible():
    grid = _fine_grid(seed=3)
    # A steeper (~60-degree) and a shallow (~20-degree) multi-segment section.
    _assert_reverse_equal(grid, np.array([3.0, 6.0, 9.0, 12.0]),
                                np.array([-9.0, -4.0, 1.0, 6.0]))   # steep
    _assert_reverse_equal(grid, np.array([1.0, 9.0, 17.0, 23.0]),
                                np.array([-7.0, -5.0, -3.0, -1.0]))  # shallow


def test_zonal_and_meridional_segments_reversible():
    grid = _fine_grid(seed=5)
    # Constant-latitude hops at two different latitudes, joined by a meridional step.
    # Under "latitude and great circle" the two zonal legs follow their parallels and the
    # meridional leg follows the geodesic; both metrics must reverse exactly, and so must
    # the per-segment choice between them.
    lon = np.array([2.0, 10.0, 10.0, 20.0])
    lat = np.array([-6.0, -6.0, 4.0, 4.0])
    _assert_reverse_equal(grid, lon, lat, curve="latitude and great circle")

    # A purely zonal section reverses exactly under "latitude circle" too.
    _assert_reverse_equal(grid, np.array([2.0, 10.0, 20.0]), np.array([-6.0, -6.0, -6.0]),
                          curve="latitude circle")


def _global_latlon_grid(dlon=10.):
    """A global, zonally periodic 'outer' latitude-longitude grid."""
    xq = np.arange(0., 360. + dlon / 2, dlon); xh = 0.5 * (xq[:-1] + xq[1:])
    yq = np.arange(-80., 80. + dlon / 2, dlon); yh = 0.5 * (yq[:-1] + yq[1:])
    nx, ny = xh.size, yh.size
    ds = xr.Dataset(coords={
        "xq": xq, "yq": yq, "xh": xh, "yh": yh,
        "geolon_c": (("yq", "xq"), np.broadcast_to(xq, (ny + 1, nx + 1))),
        "geolat_c": (("yq", "xq"), np.broadcast_to(yq[:, None], (ny + 1, nx + 1))),
        "geolon": (("yh", "xh"), np.broadcast_to(xh, (ny, nx))),
        "geolat": (("yh", "xh"), np.broadcast_to(yh[:, None], (ny, nx))),
    })
    return xgcm.Grid(ds, coords={"X": {"outer": "xq", "center": "xh"},
                                 "Y": {"outer": "yq", "center": "yh"}},
                     padding={"X": "periodic", "Y": "extend"}, autoparse_metadata=False)


def _node_route(grid, sec):
    """The physical corners a section visits, with a seam crossing's two spellings of one
    corner collapsed to one."""
    from sectionate.topology import corner_topology
    ct = corner_topology(grid)
    i, j, f = (np.asarray(a) for a in sec[:3])
    f = np.zeros_like(i) if f is None or np.ndim(f) == 0 else f
    nodes = ct.node_id[f, j + ct.t, i + ct.t].tolist()
    return [n for k, n in enumerate(nodes) if k == 0 or n != nodes[k - 1]]


def _cube():
    from sectionate.tests.test_cube_left_grid import cube_left_grid
    return cube_left_grid()[0]


@pytest.mark.parametrize("make_grid", [_global_latlon_grid, _cube], ids=["lat-lon", "cube"])
@pytest.mark.parametrize("curve", ["great circle", "latitude circle"])
def test_random_segments_take_one_route_whichever_end_they_start_from(make_grid, curve):
    """Two regions that share a boundary trace it in opposite senses, so the route
    between two waypoints must not depend on which one it starts from. Before the walk
    always started from one canonical end, 11 of 300 random great-circle segments on the
    10-degree lat-lon grid came back by a different route."""
    grid = make_grid()
    rng = np.random.default_rng(7)
    for _ in range(150):
        lon1, lon2 = rng.uniform(0., 360., 2)
        lat1 = rng.uniform(-70., 70.)
        lat2 = lat1 if curve == "latitude circle" else rng.uniform(-70., 70.)
        if curve == "latitude circle":
            lon2 = lon1 + rng.uniform(5., 150.) * rng.choice([-1, 1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fwd = grid_section(grid, [lon1, lon2], [lat1, lat2], curve=curve)
            rev = grid_section(grid, [lon2, lon1], [lat2, lat1], curve=curve)
        assert _node_route(grid, fwd) == _node_route(grid, rev)[::-1], (lon1, lat1, lon2, lat2)
