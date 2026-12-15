"""
Sections across the fold of a real tripolar grid: the quarter-degree MOM5 grid in
`data/MOM5_global_example_grid.nc`, which is tracked in the repository, so these
tests always run.

It is a B-grid, but its velocity points are the cell corners north-east of the
tracer points -- the 'right' corner position -- and its northern boundary is a
corner-pivot bipolar fold, so it serves as a C-grid corner lattice here. The
transports are made up: they come from a streamfunction that is a smooth function of
position on the sphere, so they are single-valued across the fold without being told
where the fold is.
"""

import os

import numpy as np
import pytest
import xarray as xr
import xgcm

from sectionate.section import grid_section
from sectionate.topology import corner_topology
from sectionate.transports import convergent_transport, uvindices_from_qindices

_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "MOM5_global_example_grid.nc")
_COORDS = {"X": {"center": "xt_ocean", "right": "xu_ocean"},
           "Y": {"center": "yt_ocean", "right": "yu_ocean"}}
EARTH_RADIUS_M = 6.371e6


def _grid(ds, pivot="corner"):
    return xgcm.Grid(ds, coords=_COORDS, padding={"X": "periodic", "Y": {"fold": pivot}},
                     autoparse_metadata=False)


def _psi(lon, lat):
    """A smooth streamfunction, with structure on the scale of the polar cap."""
    lo, la = np.deg2rad(lon), np.deg2rad(lat)
    return (0.5 * np.sin(la) + 0.3 * np.cos(la) * np.cos(lo - 0.4)
            + 0.2 * np.cos(la) ** 2 * np.sin(2 * lo) + 0.1 * np.cos(la) ** 3 * np.cos(3 * lo + 1.))


@pytest.fixture(scope="module")
def mom5():
    """The grid, with transports u = d(psi)/dj and v = -d(psi)/di across each face."""
    ds = xr.open_dataset(_PATH).load()
    psi = _psi(ds.geolon_c.values.astype(float), ds.geolat_c.values.astype(float))
    # On the 'right' lattice the corner row south of row 0 and the corner column west
    # of column 0 are not stored. The column is the periodic copy of the last one;
    # the row is on the southern wall, where any single value will do.
    psi_o = np.concatenate([psi[:, -1:], psi], axis=1)
    psi_o = np.concatenate([psi_o[:1], psi_o], axis=0)
    ds["u"] = (("yt_ocean", "xu_ocean"), psi_o[1:, 1:] - psi_o[:-1, 1:])
    ds["v"] = (("yu_ocean", "xt_ocean"), -(psi_o[1:, 1:] - psi_o[1:, :-1]))
    ds["psi"] = (("yu_ocean", "xu_ocean"), psi)
    return _grid(ds)


def _xyz(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def test_coordinates_carry_the_corner_pivot_fold_and_no_other(mom5):
    assert corner_topology(mom5).validate_positions() < 1.0
    for pivot in ("center", "u", "v"):
        with pytest.raises(ValueError, match="disagree with the declared topology"):
            corner_topology(_grid(mom5._ds, pivot)).validate_positions()


def _route_on_fold(ct, i_c, j_c):
    nodes = ct.node_id[0, np.asarray(j_c) + ct.t, np.asarray(i_c) + ct.t]
    return set(nodes.tolist()) & set(ct.node_id[0, ct.nqy - 1, :].tolist())


def test_section_over_the_pole_steps_one_cell_at_a_time(mom5):
    """Across the fold and over the North Pole: every step is to a neighbouring
    corner, at most a cell away, the route is about as long as the great circle,
    and the transport is minus the streamfunction difference (left of the transect)."""
    ct = corner_topology(mom5)
    lons, lats = [-30., 150.], [80., 80.]
    with pytest.warns(UserWarning, match="section is open"):
        i_c, j_c, _f, lons_c, lats_c = grid_section(mom5, lons, lats)
        conv = convergent_transport(mom5, i_c, j_c, utr="u", vtr="v")
    assert _route_on_fold(ct, i_c, j_c)

    p = _xyz(np.asarray(lons_c), np.asarray(lats_c))
    step = np.linalg.norm(np.diff(p, axis=0), axis=-1) * EARTH_RADIUS_M
    # a quarter-degree cell is at most ~28 km across; a step of zero is a seam
    # crossing, written in both frames
    assert step.max() < 30.e3
    length = step.sum()
    great_circle = np.deg2rad(20.) * EARTH_RADIUS_M       # 80N to the pole and back down
    assert great_circle < length < 1.5 * great_circle

    psi = mom5._ds.psi.values
    dpsi = psi[j_c[-1], i_c[-1]] - psi[j_c[0], i_c[0]]
    assert abs(dpsi) > 0.03
    assert float(conv["conv_mass_transport"].sum()) == pytest.approx(-dpsi, abs=1.e-10)
    uv = uvindices_from_qindices(mom5, i_c, j_c)
    faces = list(zip(uv["var"].tolist(), uv["i"].tolist(), uv["j"].tolist()))
    assert len(faces) == len(set(faces))


@pytest.mark.parametrize("fold_lon", [-100., 80.])
def test_closed_loop_across_the_fold_carries_no_transport(mom5, fold_lon):
    """A box between 72N and 86N straddling either half of the fold, which on this
    grid runs along the 100W and 80E meridians north of the poles at ~65N."""
    ct = corner_topology(mom5)
    lon0, lon1 = fold_lon - 30., fold_lon + 30.
    lons, lats = [lon0, lon1, lon1, lon0, lon0], [72., 72., 86., 86., 72.]
    i_c, j_c, _f, _, _ = grid_section(mom5, lons, lats, curve="latitude and great circle")
    nodes = ct.node_id[0, j_c + ct.t, i_c + ct.t]
    assert nodes[0] == nodes[-1]
    assert _route_on_fold(ct, i_c, j_c)
    conv = convergent_transport(mom5, i_c, j_c, utr="u", vtr="v")
    assert abs(float(conv["conv_mass_transport"].sum())) < 1.e-10
