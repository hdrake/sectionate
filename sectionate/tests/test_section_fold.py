"""Tests for sections on single-tile grids with a bipolar north-fold boundary.

The fold is expressed purely as an xgcm boundary, e.g.
``padding={"X": "periodic", "Y": {"fold": "corner"}}``; sectionate derives the
seam connectivity from xgcm's padding with no fold-specific code of its own.
"""
import os
import warnings

import numpy as np
import pytest
import xarray as xr
import xgcm

from sectionate.gridutils import get_geo_corners
from sectionate.section import grid_section, distance_on_unit_sphere
from sectionate.topology import corner_topology
from sectionate.transports import convergent_transport, uvindices_from_qindices


def _fold_grid(nx=8, ny=5, pivot="corner"):
    """A minimal single-tile C-grid, X-periodic with a bipolar north fold."""
    xq, yq = np.arange(nx), np.arange(ny)
    xh, yh = np.arange(nx) + 0.5, np.arange(ny) + 0.5
    lon_c, lat_c = np.meshgrid(xq * (360.0 / nx), yq)
    lon, lat = np.meshgrid(xh * (360.0 / nx), yh)
    ds = xr.Dataset(coords={
        "xq": xq, "yq": yq, "xh": xh, "yh": yh,
        "geolon_c": (("yq", "xq"), lon_c), "geolat_c": (("yq", "xq"), lat_c),
        "geolon": (("yh", "xh"), lon), "geolat": (("yh", "xh"), lat),
    })
    return xgcm.Grid(
        ds,
        coords={"X": {"center": "xh", "right": "xq"}, "Y": {"center": "yh", "right": "yq"}},
        padding={"X": "periodic", "Y": {"fold": pivot}},
        autoparse_metadata=False,
    )


def test_fold_glues_the_seam_row_to_its_own_mirror():
    """
    A declared fold makes the top corner row the same line of points as itself
    reversed, so a section that reaches the seam carries on down the mirrored side
    instead of stopping there. A wall does not, and that is the whole difference.
    """
    nx, ny = 8, 5
    ct = corner_topology(_fold_grid(nx, ny))
    seam = ct.node_id[0, ct.nqy - 1]

    # `I` and its mirror are one corner; only the two poles of the cap are fixed.
    mirror = (-np.arange(ct.nqx)) % ct.Nxc
    assert np.array_equal(seam, seam[mirror])
    assert len(np.unique(seam)) == ct.Nxc // 2 + 1

    # The same grid with a wall in place of the fold shares nothing along that row.
    walled = xgcm.Grid(
        _fold_grid(nx, ny)._ds,
        coords={"X": {"center": "xh", "right": "xq"}, "Y": {"center": "yh", "right": "yq"}},
        padding={"X": "periodic", "Y": "extend"},
        autoparse_metadata=False,
    )
    wct = corner_topology(walled)
    assert len(np.unique(wct.node_id[0, -1])) == wct.Nxc


def _mom6_example_path():
    here = os.path.dirname(__file__)
    return os.path.abspath(os.path.join(
        here, "..", "..", "data", "MOM6_global_example_sigma2_budgets_v0_0_6.nc"
    ))


@pytest.mark.skipif(
    not os.path.exists(_mom6_example_path()),
    reason="MOM6 example dataset not present (download via examples/load_example_model_grid.py)",
)
def test_fold_section_crosses_arctic_on_real_grid():
    """A high-latitude zonal section that clips on an `extend` grid traces the full
    latitude circle once the same grid declares its bipolar fold."""
    ds = xr.open_dataset(_mom6_example_path())
    coords = {"X": {"center": "xh", "outer": "xq"}, "Y": {"center": "yh", "outer": "yq"}}
    lons = np.arange(0.0, 360.0 + 5.0, 5.0)
    lats = [80.0] * len(lons)

    extend = xgcm.Grid(ds, coords=coords, padding={"X": "periodic", "Y": "extend"},
                       autoparse_metadata=False)
    with pytest.raises(RuntimeError):
        grid_section(extend, lons, lats)  # cannot cross the fold without it

    fold = xgcm.Grid(ds, coords=coords, padding={"X": "periodic", "Y": {"fold": "corner"}},
                     autoparse_metadata=False)
    i_c, j_c, _f, lons_c, lats_c = grid_section(fold, lons, lats)
    # The traced path hugs the requested latitude (it did not wander off the seam).
    assert np.all(np.abs(np.asarray(lats_c) - 80.0) < 1.0)
    # It reaches the northern fold row.
    assert j_c.max() == ds.yq.size - 1


# ---------------------------------------------------------------------------
# Transports across a fold seam: a section's transport must count every velocity
# face the section actually crossed, with the right sign, exactly once.
#
# These tests use a streamfunction fixture: psi is a single-valued function of *physical*
# position, so seam twins get identical psi, and transports are built from
# index-space differences of psi. That makes the flow exactly non-divergent and the
# answer for any section known analytically -- transport = psi(end) - psi(start) --
# while automatically reproducing the duplicated, sign-flipped seam row of an
# ORCA-style fold (NEMO 4.2 manual, Appendix E) without hard-coding the flip.
# ---------------------------------------------------------------------------


def _pinched_fold_grid(nxh=16, ny=6):
    """
    A single-tile C-grid that genuinely carries the corner-pivot fold identity.

    Picture a cylinder (X-periodic) whose cross-section is pinched shut as `j` rises:
    at row `j` the corners sit on an ellipse with semi-axes ``(a_j, b_j)``, and
    ``b_{ny-1} = 0``, so the top row collapses onto a segment traversed out and back.
    Under ``i <-> nxh - i`` that row is therefore *exactly* mirror-symmetric, which is
    the corner-pivot fold identity, with its two fold poles at ``i = 0`` and
    ``i = nxh/2``.

    *Both* semi-axes shrink with `j`, so the ellipses strictly nest and the map from
    ``(i, j)`` to the sphere is orientable -- every cell has the same handedness. A
    family whose `a_j` grew while `b_j` shrank would cross, leaving a fifth of the
    cells inside out and their velocity faces signed backwards.

    Unlike `_fold_grid`, whose plain lat/lon coordinates do not carry the fold its
    metadata declares, this one is geometrically consistent with the fold, so
    transports across the seam are well defined.
    """
    i_q, j_q = np.arange(nxh + 1), np.arange(ny)
    i_h, j_h = np.arange(nxh) + 0.5, np.arange(ny - 1) + 0.5

    def lonlat(jj, ii):
        theta = 2.0 * np.pi * np.asarray(ii) / nxh
        t = np.asarray(jj) / (ny - 1)
        x = (1.0 - 0.5 * t) * np.cos(theta)
        y = (1.0 - t) * np.sin(theta)
        return 25.0 * x, 45.0 + 18.0 * y

    lon_c, lat_c = lonlat(*np.meshgrid(j_q, i_q, indexing="ij"))
    lon_h, lat_h = lonlat(*np.meshgrid(j_h, i_h, indexing="ij"))

    ds = xr.Dataset(coords={
        "xq": i_q, "yq": j_q, "xh": i_h, "yh": j_h,
        "geolon_c": (("yq", "xq"), lon_c), "geolat_c": (("yq", "xq"), lat_c),
        "geolon": (("yh", "xh"), lon_h), "geolat": (("yh", "xh"), lat_h),
    })
    return xgcm.Grid(
        ds,
        coords={"X": {"center": "xh", "outer": "xq"}, "Y": {"center": "yh", "outer": "yq"}},
        padding={"X": "periodic", "Y": {"fold": "corner"}},
        autoparse_metadata=False,
    )


def _streamfunction(lon, lat):
    """A degree-1 spherical harmonic: smooth everywhere (poles included) and
    single-valued in physical space, so seam twins receive identical values."""
    lo, la = np.deg2rad(lon), np.deg2rad(lat)
    return (0.3 * np.cos(la) * np.cos(lo)
            - 0.8 * np.cos(la) * np.sin(lo)
            + 0.5 * np.sin(la))


def _add_streamfunction_transports(grid, utr="utest", vtr="vtest"):
    """Attach exactly non-divergent transports derived from `_streamfunction`.

    Returns the corner-array streamfunction and a grid carrying the transports.
    `umo[j,i] = psi[j,i] - psi[j+1,i]` and `vmo[j,i] = psi[j,i+1] - psi[j,i]` make
    the transport across any section telescope to `psi(end) - psi(start)`.
    """
    geo = get_geo_corners(grid)
    psi = _streamfunction(np.asarray(geo["X"].values), np.asarray(geo["Y"].values))
    ydim, xdim = geo["X"].dims[-2], geo["X"].dims[-1]
    ycenter = grid.axes["Y"].coords["center"]
    xcenter = grid.axes["X"].coords["center"]

    ds = grid._ds.copy()
    ds[utr] = xr.DataArray(psi[:-1, :] - psi[1:, :], dims=(ycenter, xdim))
    ds[vtr] = xr.DataArray(psi[:, 1:] - psi[:, :-1], dims=(ydim, xcenter))
    regridded = xgcm.Grid(
        ds,
        coords={ax: dict(grid.axes[ax].coords) for ax in ("X", "Y")},
        padding={ax: grid.axes[ax].padding for ax in ("X", "Y")},
        autoparse_metadata=False,
    )
    return psi, regridded


def _section_transport(grid, i_c, j_c, utr="utest", vtr="vtest"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # open sections warn about `positive_in`
        out = convergent_transport(grid, i_c, j_c, utr=utr, vtr=vtr)
    return float(out["conv_mass_transport"].sum().values)


def test_pinched_fold_grid_carries_the_fold_symmetry():
    """The fixture really does duplicate its seam row, and the streamfunction
    transports really do reproduce the ORCA duplicate-with-sign-flip structure."""
    nxh, ny = 16, 6
    grid = _pinched_fold_grid(nxh, ny)
    geo = get_geo_corners(grid)
    lon, lat = np.asarray(geo["X"].values), np.asarray(geo["Y"].values)
    top = ny - 1

    # Seam row: corner i and its mirror nxh-i are the same physical point ...
    mirrored = distance_on_unit_sphere(lon[top], lat[top], lon[top, ::-1], lat[top, ::-1])
    assert np.nanmax(mirrored) < 1.0e-6
    # ... while the row just below it holds two genuinely distinct halves.
    below = distance_on_unit_sphere(lon[top-1], lat[top-1], lon[top-1, ::-1], lat[top-1, ::-1])
    assert below[1:nxh // 2].min() > 1.0e4

    psi, tgrid = _add_streamfunction_transports(grid)
    v = tgrid._ds["vtest"].values
    # The seam row's V transports are duplicates carrying a sign flip, and the
    # transports are exactly non-divergent -- neither was put in by hand.
    assert np.abs(v[top] + v[top, ::-1]).max() < 1.0e-12 * max(np.abs(v[top]).max(), 1.0)
    u = tgrid._ds["utest"].values
    conv = (u[:, :-1] - u[:, 1:]) + (v[:-1, :] - v[1:, :])
    assert np.abs(conv).max() < 1.0e-12




def test_transport_crossing_the_fold_seam_is_exact():
    """A path that goes up to the seam and back down the mirrored side must transport
    exactly `psi(end) - psi(start)`, using each velocity face once.

    Attributing the crossing to the mirror column's face, whose stored velocity has
    the opposite sign, would make the total wrong by twice that face's transport.
    """
    nxh, ny = 16, 6
    top = ny - 1
    psi, grid = _add_streamfunction_transports(_pinched_fold_grid(nxh, ny))

    for i0 in (3, 5, 11):
        mirror = nxh - i0
        # up to the seam at column i0, across the fold, back down at the mirror column
        j_c = np.array([top - 2, top - 1, top, top - 1, top - 2])
        i_c = np.array([i0, i0, i0, mirror, mirror])

        got = _section_transport(grid, i_c, j_c)
        want = psi[j_c[-1], i_c[-1]] - psi[j_c[0], i_c[0]]
        assert got == pytest.approx(want, abs=1.0e-12), f"column {i0}"

        # no velocity face is used twice, and the zero-length twin edge emits none
        uv = uvindices_from_qindices(grid, i_c, j_c)
        faces = list(zip(uv["var"].tolist(), uv["i"].tolist(), uv["j"].tolist()))
        assert len(faces) == len(set(faces)) == 4


def test_transport_along_the_fold_seam_is_exact():
    """Running *along* the duplicated, sign-flipped seam row needs no fold-specific
    handling: the traversal direction and the stored velocity share an index frame,
    so the flip cancels. This already held before the fix and must keep holding."""
    nxh, ny = 16, 6
    top = ny - 1
    psi, grid = _add_streamfunction_transports(_pinched_fold_grid(nxh, ny))

    for i0, i1 in ((2, 6), (6, 12), (4, 12)):   # last one straddles the fold pivot
        i_c = np.concatenate([np.arange(i0, i1 + 1), [i1]])
        j_c = np.concatenate([np.full(i1 - i0 + 1, top), [top - 1]])
        got = _section_transport(grid, i_c, j_c)
        want = psi[j_c[-1], i_c[-1]] - psi[j_c[0], i_c[0]]
        assert got == pytest.approx(want, abs=1.0e-12), f"columns {i0}..{i1}"


@pytest.mark.skipif(
    not os.path.exists(_mom6_example_path()),
    reason="MOM6 example dataset not present (download via examples/load_example_model_grid.py)",
)
def test_fold_crossing_transport_is_exact_on_real_tripolar_grid():
    """The real-grid counterpart: traced sections that cross the tripolar seam --
    a closed Arctic latitude circle and an open path over the pole -- transport
    exactly `psi(end) - psi(start)`, and use no velocity face twice."""
    ds = xr.open_dataset(_mom6_example_path())
    coords = {"X": {"center": "xh", "outer": "xq"}, "Y": {"center": "yh", "outer": "yq"}}
    grid = xgcm.Grid(ds, coords=coords, padding={"X": "periodic", "Y": {"fold": "corner"}},
                     autoparse_metadata=False)
    psi, tgrid = _add_streamfunction_transports(grid)

    sections = {
        "latitude circle 80N": (np.arange(0.0, 360.0 + 5.0, 5.0), [80.0] * 73, "latitude circle"),
        "meridional over pole": ([100.0, 100.0, 280.0, 280.0], [60.0, 89.0, 89.0, 60.0], "great circle"),
    }
    for name, (lons, lats, curve) in sections.items():
        i_c, j_c, _f, _, _ = grid_section(grid, lons, lats, curve=curve)
        assert j_c.max() == ds.yq.size - 1, f"{name} never reached the seam"

        got = _section_transport(tgrid, i_c, j_c)
        want = psi[j_c[-1], i_c[-1]] - psi[j_c[0], i_c[0]]
        assert got == pytest.approx(want, abs=1.0e-12), name

        uv = uvindices_from_qindices(grid, i_c, j_c)
        faces = list(zip(uv["var"].tolist(), uv["i"].tolist(), uv["j"].tolist()))
        assert len(faces) == len(set(faces)), f"{name} counted a velocity face twice"


def test_zigzag_along_the_fold_seam_counts_each_face_once():
    """
    A section that zigs up into the seam, runs *along* it for several columns, and
    zigs out down the mirrored side.

    This is the shape Geoff Stanley raised against repairing a corner list after the
    fact: every corner of the run along the seam is stored twice, so given only the
    indices there is no single place the hand-off between the two frames obviously
    belongs. Emitting the path while the walk still knows which side it is on makes
    the question moot -- there is nothing to repair.

    The check is the streamfunction: the transport telescopes to the end points, and
    no velocity face is used twice.
    """
    nxh, ny = 16, 6
    top = ny - 1
    psi, grid = _add_streamfunction_transports(_pinched_fold_grid(nxh, ny))

    # up to the seam at i0, along it to i1, back down the mirrored side
    for i0, i1 in ((3, 6), (2, 5), (5, 7)):
        i_c = np.array([i0, i0] + list(range(i0, i1 + 1)) + [nxh - i1, nxh - i1])
        j_c = np.array([top - 2, top - 1] + [top] * (i1 - i0 + 1) + [top - 1, top - 2])

        got = _section_transport(grid, i_c, j_c)
        want = psi[j_c[-1], i_c[-1]] - psi[j_c[0], i_c[0]]
        assert got == pytest.approx(want, abs=1.0e-12), f"zigzag {i0}..{i1}"

        uv = uvindices_from_qindices(grid, i_c, j_c)
        faces = list(zip(uv["var"].tolist(), uv["i"].tolist(), uv["j"].tolist()))
        assert len(faces) == len(set(faces)), f"a velocity face is used twice: {faces}"


def test_section_over_the_pinched_cap_retraces_when_reversed():
    """
    A section over the pinched cap, between two ends placed symmetrically about it,
    with the seam row collapsed onto a segment traversed out and back. (Each fold pole
    here is a single corner; `test_section_through_a_pole_column_is_connected_and_exact`
    covers a pole that is a column of coincident corners.) The route must
    be settled by the section, not by index order: reversing the section has to
    retrace it exactly, corner for corner (letting index order break every tie makes
    the two directions part ways), and the transport has to remain the
    streamfunction difference.
    """
    nxh, ny = 16, 6
    top = ny - 1
    psi, grid = _add_streamfunction_transports(_pinched_fold_grid(nxh, ny))
    ct = corner_topology(grid)

    # The two poles of the cap (I = 0 and I = nxh/2) are the fixed points of the
    # seam mirror: each is one corner stored once along the seam row (plus, for
    # I = 0, its periodic copy at I = nxh), while every other corner of the row is
    # stored twice, at I and nxh - I.
    seam = ct.node_id[0, ct.nqy - 1, :nxh]
    assert ct.node_id[0, ct.nqy - 1, nxh] == seam[0]
    _, counts = np.unique(seam, return_counts=True)
    count_of = dict(zip(np.unique(seam).tolist(), counts.tolist()))
    assert count_of[int(seam[0])] == 1 and count_of[int(seam[nxh // 2])] == 1
    assert sorted(counts.tolist()) == [1, 1] + [2] * (nxh // 2 - 1)

    geo = get_geo_corners(grid)
    lon, lat = np.asarray(geo["X"].values), np.asarray(geo["Y"].values)
    ends = [(lon[1, 2], lat[1, 2]), (lon[1, nxh // 2 + 2], lat[1, nxh // 2 + 2])]

    fwd = grid_section(grid, [ends[0][0], ends[1][0]], [ends[0][1], ends[1][1]])
    rev = grid_section(grid, [ends[1][0], ends[0][0]], [ends[1][1], ends[0][1]])

    def route(path):
        nodes = ct.node_id[0, path[1] + ct.t, path[0] + ct.t].tolist()
        return [n for k, n in enumerate(nodes) if k == 0 or n != nodes[k - 1]]

    # The two directions may write the seam crossing in different native frames,
    # but they are the same chain of physical corners, and it goes over the cap.
    assert route(fwd) == route(rev)[::-1]
    assert (fwd[0][0], fwd[1][0]) == (2, 1) and (fwd[0][-1], fwd[1][-1]) == (nxh // 2 + 2, 1)
    assert fwd[1].max() == top
    for path in (fwd, rev):
        got = _section_transport(grid, path[0], path[1])
        want = psi[path[1][-1], path[0][-1]] - psi[path[1][0], path[0][0]]
        assert abs(want) > 0.1
        assert got == pytest.approx(want, abs=1.0e-12)

    # and every step really is one step: the walk did not jump the pole
    nodes = route(fwd)
    for a, b in zip(nodes[:-1], nodes[1:]):
        assert int(b) in ct.neighbors(int(a))


def _pole_column_grid(nx=16, ny=9, j_pole=4):
    """
    A pinched cap like `_pinched_fold_grid`, but pinched shut from row `j_pole` up, so
    that every corner row from there on sits on the same two points. The corners at
    ``i = 0`` (and at ``i = nx/2``) on those rows are distinct corners of the grid at
    one position: a column of coincident corners, as along a real bipolar cap's
    singular meridian.
    """
    def lonlat(j, i):
        theta = 2.0 * np.pi * np.asarray(i) / nx
        j = np.asarray(j, dtype=float)
        a = np.where(j < j_pole, 1.0 - 0.5 * j / j_pole, 0.5)
        b = 1.0 - j / (ny - 1)
        return 25.0 * a * np.cos(theta), 45.0 + 18.0 * b * np.sin(theta)

    i_q, j_q = np.arange(nx + 1), np.arange(ny)
    i_h, j_h = np.arange(nx) + 0.5, np.arange(ny - 1) + 0.5
    lon_c, lat_c = lonlat(*np.meshgrid(j_q, i_q, indexing="ij"))
    lon_h, lat_h = lonlat(*np.meshgrid(j_h, i_h, indexing="ij"))
    ds = xr.Dataset(coords={
        "xq": i_q, "yq": j_q, "xh": i_h, "yh": j_h,
        "geolon_c": (("yq", "xq"), lon_c), "geolat_c": (("yq", "xq"), lat_c),
        "geolon": (("yh", "xh"), lon_h), "geolat": (("yh", "xh"), lat_h),
    })
    return xgcm.Grid(
        ds,
        coords={"X": {"center": "xh", "outer": "xq"}, "Y": {"center": "yh", "outer": "yq"}},
        padding={"X": "periodic", "Y": {"fold": "corner"}},
        autoparse_metadata=False,
    )


_POLE = (12.5, 45.0)    # where the i = 0 pole column of `_pole_column_grid` sits


@pytest.mark.parametrize("lons, lats", [
    ([16.5, 16.5], [56.0, 34.0]),                      # passes beside the pole (control)
    ([25.0, 2.0], [45.0, 45.0]),                       # runs along the pole column
    ([14.0, _POLE[0], 14.0], [56.0, _POLE[1], 34.0]),  # a waypoint on the pole
    ([25.0, _POLE[0]], [45.0, _POLE[1]]),              # ends on the pole
    ([_POLE[0], 0.0], [_POLE[1], 45.0]),               # starts on the pole
    ([25.0, _POLE[0], 12.0, 25.0], [45.0, _POLE[1], 56.0, 45.0]),  # closed, via the pole
], ids=["beside", "along", "waypoint-on", "end-on", "start-on", "closed"])
def test_section_through_a_pole_column_is_connected_and_exact(lons, lats):
    """
    Where several distinct corners share one position (a pole column), the walk treats
    the column as one place: it enters at whichever corner it reaches, leaves from
    whichever corner's neighbour is best, and steps along the column in between. Those
    steps have zero length, and they must not break the path, double-count a face, or
    make the route depend on direction.

    On a real tripolar grid the poles sit on land, so the transport there is zero (or
    NaN) anyway: what matters is that the path stays connected and its transport stays
    exact. Checked on a synthetic flow: each section's transport equals the
    streamfunction difference between its ends (zero for the closed loop), and the
    reversed section visits the same corners backwards.
    """
    psi, grid = _add_streamfunction_transports(_pole_column_grid())
    ct = corner_topology(grid)
    columns = [m for m in ct.plateau_members().values() if len(m) > 1]
    assert len(columns) == 2 and all(len(m) == 5 for m in columns)

    def route(path):
        nodes = ct.node_id[0, path[1] + ct.t, path[0] + ct.t].tolist()
        return [n for k, n in enumerate(nodes) if k == 0 or n != nodes[k - 1]]

    fwd = grid_section(grid, lons, lats)
    rev = grid_section(grid, lons[::-1], lats[::-1])
    assert route(fwd) == route(rev)[::-1]
    for a, b in zip(route(fwd)[:-1], route(fwd)[1:]):
        assert int(b) in ct.neighbors(int(a))

    got = _section_transport(grid, fwd[0], fwd[1])
    want = psi[fwd[1][-1], fwd[0][-1]] - psi[fwd[1][0], fwd[0][0]]
    assert got == pytest.approx(want, abs=1.0e-12)
    if lons[0] == lons[-1] and lats[0] == lats[-1]:
        assert want == 0.0

    column = {int(n) for m in columns for n in m}
    touched = column & set(route(fwd))
    if lons[0] == 16.5:
        assert not touched          # the control does not reach the pole
    else:
        assert touched
    if lons == [25.0, 2.0]:
        assert len(touched) > 1     # and this one walks along the column


# ---------------------------------------------------------------------------
# Sections across the fold of a bipolar cap built from bipolar coordinates.
#
# Ported from sectionate v0.3.6's `test_tripolar_fold.py` and `test_tripolar_tpivot.py`.
# There the fold was named by `topology="MOM-tripolar"` / `"tripolar-Fpivot"` /
# `"tripolar-Tpivot"`; here it is declared on the grid, as
# ``padding={"Y": {"fold": "corner"}}`` (F-pivot: the fold runs along the top row of
# vorticity points, with the poles on vorticity points), ``{"fold": "v"}`` (the fold
# still runs along the top vorticity row, but the poles sit on tracer columns) or
# ``{"fold": "center"}`` (T-pivot: the fold runs along the top row of tracer points).
#
# The grid is regular in latitude and longitude south of LAT0. North of it is a
# bipolar cap, built in the north-polar stereographic plane, whose two poles sit on the
# cap's southern edge, as in MOM5/MOM6. Transports come from a random streamfunction on
# vorticity points that is single-valued across the fold, u = psi[j+1, i] - psi[j, i]
# and v = -(psi[j, i+1] - psi[j, i]), so the transport across any section is
# psi(end) - psi(start), whatever path it takes: exactly zero around a closed one.
# ---------------------------------------------------------------------------

NX = 72        # vorticity points around a latitude circle
NYC = 12       # rows of cells in the bipolar cap
LAT_SOUTH = 30.
LAT0 = 60.     # southern edge of the bipolar cap
DLAT = 2.
LON0 = 80.     # longitude of the first pole


def _bipolar_supergrid():
    """Longitude and latitude on a supergrid with twice the resolution of the model grid."""
    m = 2*NX
    lam = 2*np.pi*np.arange(m+1)/m          # angle from the first pole, including the periodic repeat
    lam_deg = np.rad2deg(lam)

    # regular latitude-longitude grid up to and including the edge of the cap
    lat_s = np.arange(LAT_SOUTH, LAT0 + DLAT/4, DLAT/2)
    x_s = np.broadcast_to(LON0 + lam_deg, (lat_s.size, m+1))
    y_s = np.broadcast_to(lat_s[:, None], (lat_s.size, m+1))

    # bipolar cap: z = tan(colatitude/2) exp(i longitude) in the north-polar stereographic
    # plane, with the poles at z = +a and -a on the cap's edge |z| = a. In bipolar coordinates
    # zeta = tau + i sigma, (z + a)/(z - a) = exp(zeta): grid rows are arcs of constant sigma
    # through both poles, from |sigma| = pi/2 on the cap's edge to |sigma| = pi on the segment
    # between the poles, which is the fold; columns are curves of constant tau, matching the
    # cap's edge at the longitude of each column.
    a = np.tan(np.deg2rad(90. - LAT0)/2)
    upper = lam < np.pi
    with np.errstate(divide="ignore"):
        tau = np.log(np.abs(1/np.tan(lam/2)))
    frac = np.arange(1, 2*NYC+1)[:, None]/(2*NYC)
    sigma = np.where(upper, -1., 1.)[None, :]*(np.pi/2)*(1. + frac)
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp(tau[None, :] + 1j*sigma)
        z = a*(e + 1)/(e - 1)
    z[-1] = a*np.tanh(tau/2)                     # the fold row, exactly: the same point on both sides
    poles = np.isinf(tau)
    z[:, poles & (tau > 0)] = a                  # columns through the poles collapse onto the poles
    z[:, poles & (tau < 0)] = -a
    x_c = LON0 + np.rad2deg(np.angle(z))
    y_c = 90. - 2*np.rad2deg(np.arctan(np.abs(z)))

    return np.concatenate([x_s, x_c], axis=0), np.concatenate([y_s, y_c], axis=0)


def _bipolar_streamfunction(shape, seed=0):
    """Random streamfunction on the vorticity points of the symmetric F-pivot grid,
    single-valued across the fold."""
    psi = np.random.default_rng(seed).standard_normal(shape)
    psi[:, -1] = psi[:, 0]
    twin = (NX - np.arange(NX+1)) % NX
    psi[-1] = 0.5*(psi[-1] + psi[-1, twin])
    return psi


def _xgrid(ds, position, pivot):
    return xgcm.Grid(
        ds,
        coords={"X": {"center": "xh", position: "xq"}, "Y": {"center": "yh", position: "yq"}},
        padding={"X": "periodic", "Y": {"fold": pivot}},
        autoparse_metadata=False,
    )


def fpivot_grid(symmetric):
    """F-pivot bipolar grid: the fold runs along the top row of vorticity points."""
    x, y = _bipolar_supergrid()
    psi = _bipolar_streamfunction(x[::2, ::2].shape)
    u = psi[1:, :] - psi[:-1, :]                   # (yh, xq)
    v = -(psi[:, 1:] - psi[:, :-1])                # (yq, xh)
    ny = u.shape[0]
    ds = xr.Dataset(
        {"u": (("yh", "xq"), u), "v": (("yq", "xh"), v), "psi": (("yq", "xq"), psi)},
        coords={
            "xh": np.arange(NX) + 0.5, "xq": np.arange(NX+1) + 0.,
            "yh": np.arange(ny) + 0.5, "yq": np.arange(ny+1) + 0.,
            "geolon_c": (("yq", "xq"), x[::2, ::2]), "geolat_c": (("yq", "xq"), y[::2, ::2]),
            "geolon": (("yh", "xh"), x[1::2, 1::2]), "geolat": (("yh", "xh"), y[1::2, 1::2]),
            "geolon_u": (("yh", "xq"), x[1::2, ::2]), "geolat_u": (("yh", "xq"), y[1::2, ::2]),
            "geolon_v": (("yq", "xh"), x[::2, 1::2]), "geolat_v": (("yq", "xh"), y[::2, 1::2]),
        },
    )
    position = "outer"
    if not symmetric:
        # vorticity points to the north-east of tracer points only
        ds = ds.isel(xq=slice(1, None), yq=slice(1, None))
        position = "right"
    return _xgrid(ds, position, "corner")


def vpivot_grid():
    """
    Non-symmetric bipolar grid whose poles sit on tracer-point columns rather than on
    vorticity points: the vorticity points are on the odd columns of the supergrid, so the
    top-row point i folds onto NX - 1 - i and no vorticity point is its own twin.
    """
    x, y = _bipolar_supergrid()
    x, y = x[:, :-1], y[:, :-1]                    # without the periodic repeat
    lon_c, lat_c = x[::2, 1::2], y[::2, 1::2]
    psi = np.random.default_rng(1).standard_normal(lon_c.shape)
    psi[-1] = 0.5*(psi[-1] + psi[-1, ::-1])        # single-valued across the fold
    u = psi[1:, :] - psi[:-1, :]                   # (yh, xq): between vorticity points j-1 and j
    v = -(psi - np.roll(psi, 1, axis=1))[1:]       # (yq, xh): between vorticity points i-1 and i
    ny = u.shape[0]
    ds = xr.Dataset(
        {"u": (("yh", "xq"), u), "v": (("yq", "xh"), v), "psi": (("yq", "xq"), psi[1:])},
        coords={
            "xh": np.arange(NX) + 0.5, "xq": np.arange(NX) + 1.,
            "yh": np.arange(ny) + 0.5, "yq": np.arange(ny) + 1.,
            "geolon_c": (("yq", "xq"), lon_c[1:]), "geolat_c": (("yq", "xq"), lat_c[1:]),
            "geolon": (("yh", "xh"), x[1::2, ::2]), "geolat": (("yh", "xh"), y[1::2, ::2]),
            "geolon_u": (("yh", "xq"), x[1::2, 1::2]), "geolat_u": (("yh", "xq"), y[1::2, 1::2]),
            "geolon_v": (("yq", "xh"), x[2::2, ::2]), "geolat_v": (("yq", "xh"), y[2::2, ::2]),
        },
    )
    return _xgrid(ds, "right", "v")


def _tpivot_supergrid():
    """
    Supergrid with tracer points on its odd rows and columns and vorticity points on its
    even ones. Compared to `_bipolar_supergrid`, it has one more column on the west (the
    periodic copy of the last column), one more row on the south, and one more row beyond
    the fold, which mirrors the row below the fold. The fold itself is then the
    second-to-last row, an odd row: a row of tracer points.
    """
    x, y = _bipolar_supergrid()
    m = 2*NX
    twin = (m - np.arange(m+1)) % m
    x = np.concatenate([x, x[-2:-1, twin]], axis=0)
    y = np.concatenate([y, y[-2:-1, twin]], axis=0)
    x = np.concatenate([x[:1], x], axis=0)
    y = np.concatenate([2*y[:1] - y[1:2], y], axis=0)
    x = np.concatenate([x[:, m-1:m] - 360., x], axis=1)
    y = np.concatenate([y[:, m-1:m], y], axis=1)
    return x, y


def tpivot_grid(symmetric, seed=0):
    """T-pivot bipolar grid (NEMO ORCA2, eORCA025): the fold runs along the top row of
    tracer points, and the top row of vorticity points repeats the row below it, mirrored."""
    x, y = _tpivot_supergrid()
    lon_c, lat_c = x[::2, ::2], y[::2, ::2]
    c = slice(1, 2*NX, 2)
    twin = (NX + 1 - np.arange(NX+1)) % NX         # (top, i) is the same point as (top-1, twin[i])
    assert np.allclose(lat_c[-1], lat_c[-2, twin])

    psi = np.random.default_rng(seed).standard_normal(lon_c.shape)
    psi[:, -1] = psi[:, 0]
    psi[-1] = psi[-2, twin]
    u = psi[1:, :] - psi[:-1, :]
    v = -(psi[:, 1:] - psi[:, :-1])
    ny = u.shape[0]
    ds = xr.Dataset(
        {"u": (("yh", "xq"), u), "v": (("yq", "xh"), v), "psi": (("yq", "xq"), psi)},
        coords={
            "xh": np.arange(NX) + 0.5, "xq": np.arange(NX+1) + 0.,
            "yh": np.arange(ny) + 0.5, "yq": np.arange(ny+1) + 0.,
            "geolon_c": (("yq", "xq"), lon_c), "geolat_c": (("yq", "xq"), lat_c),
            "geolon": (("yh", "xh"), x[1::2, c]), "geolat": (("yh", "xh"), y[1::2, c]),
            "geolon_u": (("yh", "xq"), x[1::2, ::2]), "geolat_u": (("yh", "xq"), y[1::2, ::2]),
            "geolon_v": (("yq", "xh"), x[::2, c]), "geolat_v": (("yq", "xh"), y[::2, c]),
        },
    )
    position = "outer"
    if not symmetric:
        ds = ds.isel(xq=slice(1, None), yq=slice(1, None))
        position = "right"
    return _xgrid(ds, position, "center")


def upivot_grid(seed=0):
    """
    U-pivot bipolar grid: the poles sit on U points, so along the seam they are on
    corner columns (as for an F pivot) while the fold runs through the top row of
    cells (as for a T pivot). It is the T-pivot supergrid sampled one supergrid
    column over, so the corner columns are the bipolar supergrid's own even columns,
    through the poles; the top corner row repeats the row below it, mirrored about
    corner column 0: (top, I) is the same point as (top - 1, -I mod NX).
    """
    x, y = _tpivot_supergrid()
    lon_c, lat_c = x[::2, 1::2], y[::2, 1::2]
    c = slice(2, 2*NX + 1, 2)
    twin = (-np.arange(NX+1)) % NX
    assert np.allclose(lat_c[-1], lat_c[-2, twin])

    psi = np.random.default_rng(seed).standard_normal(lon_c.shape)
    psi[:, -1] = psi[:, 0]
    psi[-1] = psi[-2, twin]
    u = psi[1:, :] - psi[:-1, :]
    v = -(psi[:, 1:] - psi[:, :-1])
    ny = u.shape[0]
    ds = xr.Dataset(
        {"u": (("yh", "xq"), u), "v": (("yq", "xh"), v), "psi": (("yq", "xq"), psi)},
        coords={
            "xh": np.arange(NX) + 0.5, "xq": np.arange(NX+1) + 0.,
            "yh": np.arange(ny) + 0.5, "yq": np.arange(ny+1) + 0.,
            "geolon_c": (("yq", "xq"), lon_c), "geolat_c": (("yq", "xq"), lat_c),
            "geolon": (("yh", "xh"), x[1::2, c]), "geolat": (("yh", "xh"), y[1::2, c]),
            "geolon_u": (("yh", "xq"), x[1::2, 1::2]), "geolat_u": (("yh", "xq"), y[1::2, 1::2]),
            "geolon_v": (("yq", "xh"), x[::2, c]), "geolat_v": (("yq", "xh"), y[::2, c]),
        },
    )
    return _xgrid(ds, "outer", "u")


def test_tpivot_fold_glues_the_top_corner_row_to_the_row_below():
    """With the pole on a tracer point, the fold runs through the top row of cells, so
    corner (top, I) is corner (top - 1, NX + 1 - I) on the 'outer' lattice."""
    for symmetric in (True, False):
        ct = corner_topology(tpivot_grid(symmetric))
        top = ct.nqy - 1
        I = np.arange(ct.nqx)
        a = ct.node_id[0, top, I]
        b = ct.node_id[0, top - 1, (NX + 1 - I) % NX]
        np.testing.assert_array_equal(a, b)
        assert ct.validate_positions() < 1.0


BIPOLAR_GRIDS = {
    "F symmetric": lambda: fpivot_grid(True),
    "F non-symmetric": lambda: fpivot_grid(False),
    "V-pivot": vpivot_grid,
    "T symmetric": lambda: tpivot_grid(True),
    "T non-symmetric": lambda: tpivot_grid(False),
    "U-pivot": upivot_grid,
}
bipolar_grids = pytest.mark.parametrize(
    "make_grid", list(BIPOLAR_GRIDS.values()), ids=list(BIPOLAR_GRIDS)
)


def _fold_row_nodes(grid):
    """The corners on the top corner row: the fold line itself for an F or V pivot,
    and for a T or U pivot the row glued, mirrored, to the row below it -- either way
    a section through one of them is at the fold."""
    ct = corner_topology(grid)
    return ct, set(ct.node_id[0, ct.nqy - 1, :].tolist())


def _route(ct, i_c, j_c):
    """The chain of physical corners a section visits, with repeated spellings of one
    corner (a seam crossing written in both frames) collapsed."""
    nodes = ct.node_id[0, np.asarray(j_c) + ct.t, np.asarray(i_c) + ct.t].tolist()
    return [n for k, n in enumerate(nodes) if k == 0 or n != nodes[k - 1]]


def _psi_transport(grid, lons, lats, **kwargs):
    i_c, j_c, _f, lons_c, lats_c = grid_section(grid, lons, lats, **kwargs)
    conv = convergent_transport(grid, i_c, j_c, utr="u", vtr="v")
    return float(conv["conv_mass_transport"].sum()), i_c, j_c


def test_fpivot_fixture_is_a_tripolar_grid():
    grid = fpivot_grid(symmetric=True)
    lat = grid._ds.geolat_c.values
    top = lat[-1, :NX]
    assert np.allclose(top, top[(NX - np.arange(NX)) % NX])        # the top row folds onto itself
    # the North Pole is the middle of the fold, a quarter of the way round from either pole
    assert np.flatnonzero(np.isclose(lat, 90.)).tolist() == [lat.size - (NX+1) + k for k in (NX//4, 3*NX//4)]
    assert np.allclose(lat[:, 0][lat[:, 0] >= LAT0], LAT0)         # column 0 collapses onto a pole
    v = grid._ds.v.values[-1]
    assert np.allclose(v, -v[::-1])                                 # flow across the fold is consistent


def test_tpivot_fixture_top_row_repeats_row_below():
    grid = tpivot_grid(symmetric=False)
    lat_t = grid._ds.geolat.values
    # the fold runs through the top row of tracer points, and the North Pole, midway
    # along it, is a tracer point (twice: a T point and its mirror across the fold)
    assert np.flatnonzero(np.isclose(lat_t, 90.)).tolist() == [lat_t.size - NX + k for k in (NX//4, 3*NX//4)]
    assert not np.isclose(grid._ds.geolat_c.values, 90.).any()
    lon_c, lat_c = grid._ds.geolon_c.values, grid._ds.geolat_c.values
    twin = (-1 - np.arange(NX)) % NX
    assert np.allclose(lat_c[-1], lat_c[-2, twin])
    assert np.allclose(np.cos(np.deg2rad(lon_c[-1] - lon_c[-2, twin])), 1.)


@bipolar_grids
def test_declared_fold_agrees_with_coordinates(make_grid):
    """v0.3.6 read the fold partner offset from the coordinates (`fold_partner_offset`).
    Here the fold is declared, and the coordinates only check it: every spelling of a
    corner that the declared fold identifies is stored at the same position."""
    assert corner_topology(make_grid()).validate_positions() < 1.0


@bipolar_grids
def test_wrong_pivot_is_reported_by_validate_positions(make_grid):
    """v0.3.6 raised when the named pivot did not match the coordinates. The topology no
    longer comes from the coordinates, but a declared pivot they do not carry is still
    caught, by `validate_positions`: each fixture validates with its own pivot only."""
    grid = make_grid()
    position = "right" if "right" in grid.axes["X"].coords else "outer"
    own = grid.axes["Y"].padding["fold"]
    assert corner_topology(grid).validate_positions() < 1.0
    for pivot in {"corner", "v", "center", "u"} - {own}:
        with pytest.raises(ValueError, match="disagree with the declared topology"):
            corner_topology(_xgrid(grid._ds, position, pivot)).validate_positions()


@bipolar_grids
@pytest.mark.parametrize("lat", [62., 65., 70., 75., 80., 85., 88.])
def test_ring_of_waypoints_across_fold_is_closed(make_grid, lat):
    """A ring of waypoints north of the cap's edge crosses the fold twice; zero net transport."""
    grid = make_grid()
    lons = np.linspace(3., 363., 37)
    transport, i_c, j_c = _psi_transport(grid, lons, np.full(lons.size, lat))
    ct, fold = _fold_row_nodes(grid)
    route = _route(ct, i_c, j_c)
    assert route[0] == route[-1]
    assert fold & set(route), "the ring never reaches the fold"
    assert abs(transport) < 1.e-10


@bipolar_grids
def test_closed_section_through_top_row_points(make_grid):
    """Waypoints on the top row of vorticity points (on the fold, or beyond it for a
    T-pivot), reached from both sides of it."""
    grid = make_grid()
    lon_c, lat_c = grid._ds.geolon_c.values, grid._ds.geolat_c.values
    lons = [lon_c[-1, 6], LON0 + 150., lon_c[-1, 30], LON0 + 250., lon_c[-1, 6]]
    lats = [lat_c[-1, 6], 72., lat_c[-1, 30], 70., lat_c[-1, 6]]
    transport, _, _ = _psi_transport(grid, lons, lats)
    assert abs(transport) < 1.e-10


@bipolar_grids
def test_open_section_across_fold(make_grid):
    """Across the fold and the pole: the transport is the streamfunction difference between the ends."""
    grid = make_grid()
    lons, lats = [LON0 + 40., LON0 + 220.], [70., 70.]
    with pytest.warns(UserWarning, match="section is open"):
        transport, i_c, j_c = _psi_transport(grid, lons, lats)
    assert j_c.max() >= grid._ds.yq.size - 2         # the section does reach the fold
    psi = grid._ds.psi.values
    dpsi = psi[j_c[-1], i_c[-1]] - psi[j_c[0], i_c[0]]
    assert abs(dpsi) > 0.1
    # With u = d(psi)/dj and v = -d(psi)/di, the flow to the left of a step that
    # raises i is v = -(change in psi), so left-of-transect transport is -dpsi.
    assert np.isclose(transport, -dpsi, rtol=0., atol=1.e-10)
    # and the reverse section carries the opposite transport
    with pytest.warns(UserWarning, match="section is open"):
        back, i_r, j_r = _psi_transport(grid, lons[::-1], lats[::-1])
    assert np.isclose(back, -(psi[j_r[-1], i_r[-1]] - psi[j_r[0], i_r[0]]), rtol=0., atol=1.e-10)
    assert np.isclose(back, -transport, rtol=0., atol=1.e-10)


def _xyz(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def _with_source_and_sink(grid, source, sink):
    """
    The grid's transports plus one unit flowing from tracer cell `source` to tracer
    cell `sink`, `(j, i)` each, through a chain of cells that runs first along `i` and
    then along `j`. Its divergence is +1 in `source`, -1 in `sink` and zero elsewhere.

    Both cells must lie in rows 1 .. ny-3 and columns 1 .. NX-2: the chain then uses
    no face of the periodic column or of the fold rows, so no face it touches is
    stored twice.
    """
    ds = grid._ds.copy(deep=True)
    u, v = ds["u"].values, ds["v"].values
    position = "right" if "right" in grid.axes["X"].coords else "outer"
    # index of the face between cell k and cell k+1, along either axis
    east = (lambda k: k) if position == "right" else (lambda k: k + 1)
    (j, i), (j1, i1) = source, sink
    while i != i1:
        if i1 > i:
            u[j, east(i)] += 1.; i += 1
        else:
            u[j, east(i - 1)] -= 1.; i -= 1
    while j != j1:
        if j1 > j:
            v[east(j), i] += 1.; j += 1
        else:
            v[east(j - 1), i] -= 1.; j -= 1
    return _xgrid(ds, position, grid.axes["Y"].padding["fold"])


@bipolar_grids
def test_closed_loops_across_the_fold_enclose_what_they_should(make_grid):
    """
    Closed loops in the bipolar cap -- out along one latitude circle, up a meridian,
    back along a higher latitude circle and down another meridian -- that straddle a
    fold meridian, so that they cross the fold twice.

    A non-divergent flow (from the fixture's streamfunction) carries no net transport
    through any of them. Adding a divergent flow, from a unit source in one cell to a
    unit sink in another, changes the convergence into a loop by exactly minus the
    divergence it encloses: -1 with the source well inside and the sink well outside,
    +1 the other way round, and 0 with both outside. So the loop really encloses the
    patch between its two latitudes and meridians, across the fold.
    """
    grid = make_grid()
    ct, fold = _fold_row_nodes(grid)
    lon_t, lat_t = grid._ds.geolon.values, grid._ds.geolat.values
    ny = lat_t.shape[0]
    cell_xyz = _xyz(lon_t, lat_t)
    corner_xyz = _xyz(grid._ds.geolon_c.values, grid._ds.geolat_c.values).reshape(-1, 3)
    # a cell's size: the distance from its centre to the nearest corner of the grid
    h = np.arccos(np.clip((cell_xyz.reshape(-1, 3) @ corner_xyz.T).max(axis=1), -1, 1)).reshape(lat_t.shape)
    # cells none of whose faces is stored twice (see `_with_point_source`)
    jj, ii = np.meshgrid(np.arange(ny), np.arange(NX), indexing="ij")
    candidate = (jj >= 1) & (jj <= ny - 3) & (ii >= 1) & (ii <= NX - 2)

    rng = np.random.default_rng(3)
    for _ in range(6):
        fold_lon = rng.choice([LON0, LON0 + 180.]) + rng.uniform(-20., 20.)
        half = rng.uniform(25., 60.)
        lon0, lon1 = fold_lon - half, fold_lon + half
        lo = rng.uniform(62., 70.)
        hi = rng.uniform(lo + 10., 88.)
        lons, lats = [lon0, lon1, lon1, lon0, lon0], [lo, lo, hi, hi, lo]
        i_c, j_c, _f, _, _ = grid_section(grid, lons, lats, curve="latitude and great circle")
        route = _route(ct, i_c, j_c)

        assert route[0] == route[-1]                          # closed ...
        assert route != route[::-1]                           # ... not retracing itself ...
        assert fold & set(route)                              # ... and through the fold
        conv = convergent_transport(grid, i_c, j_c, utr="u", vtr="v")
        assert abs(float(conv["conv_mass_transport"].sum())) < 1.e-10

        # where each cell is relative to the requested patch, and how far from the loop
        east = (lon_t - lon0) % 360.
        inside = (lat_t > lo) & (lat_t < hi) & (east < lon1 - lon0)
        on_route = _xyz(ct.node_lon[route], ct.node_lat[route])
        dist = np.arccos(np.clip((cell_xyz @ on_route.T).max(axis=-1), -1, 1))
        clear = candidate & (dist > 3. * h)
        assert (clear & inside).any() and (clear & ~inside).any()
        cells_in, cells_out = np.argwhere(clear & inside), np.argwhere(clear & ~inside)
        a = tuple(cells_in[rng.integers(len(cells_in))])
        b, c = (tuple(cells_out[k]) for k in rng.choice(len(cells_out), 2, replace=False))
        for source, sink, want in ((a, b, -1.), (b, a, 1.), (b, c, 0.)):
            dgrid = _with_source_and_sink(grid, source, sink)
            out = convergent_transport(dgrid, i_c, j_c, utr="u", vtr="v")
            got = float(out["conv_mass_transport"].sum())
            assert got == pytest.approx(want, abs=1.e-10), (source, sink)


# Segments whose route depended on the direction of travel before the walk was made to
# always start from the lower-numbered end, found by random search on these fixtures;
# each lists (curve, lons, lats) from one end to the other.
_REVERSAL_CASES = [
    ("great circle", [177.488, 294.142], [72.184, 62.733]),
    ("latitude circle", [117.846, 286.008], [87.325, 87.325]),
    ("latitude circle", [202.652, 293.202], [86.8, 86.8]),
    ("latitude circle", [74.589, 152.049], [87.081, 87.081]),
    ("latitude circle", [70.257, 131.634], [61.078, 61.078]),
]


@bipolar_grids
def test_reversed_segment_visits_the_same_corners(make_grid):
    """`infer_grid_path` documents that the route does not depend on which end it
    starts from: reversing a segment must visit the same physical corners (seam
    twins identified) in reverse order."""
    grid = make_grid()
    ct = corner_topology(grid)
    for curve, lons, lats in _REVERSAL_CASES:
        fwd = grid_section(grid, lons, lats, curve=curve)
        rev = grid_section(grid, lons[::-1], lats[::-1], curve=curve)
        assert _route(ct, fwd[0], fwd[1]) == _route(ct, rev[0], rev[1])[::-1], (curve, lons, lats)


def test_long_latitude_circle_segment_in_the_cap_goes_the_short_way():
    """v0.3.6 raised for this segment ("does not have one clear direction"), because its
    index-space walk could go round the curvilinear cap the wrong way. Here a segment
    always takes the shorter way round (153 degrees east), as does the same segment split
    in two."""
    grid = fpivot_grid(False)
    for lons in ([21.22, 174.49], [21.22, 97.855, 174.49]):
        _, _, _f, lons_c, _ = grid_section(grid, lons, [68.05]*len(lons), curve="latitude circle")
        eastward = (np.asarray(lons_c[1:]) - np.asarray(lons_c[:-1]) + 180.) % 360. - 180.
        assert 140. < eastward.sum() < 170.


def test_periodic_seam_without_velocity_point_coordinates():
    """Without `geolon_u/v` and `geolat_u/v`, a section across the periodic seam of a
    non-symmetric grid is still closed and carries no net transport."""
    ds = fpivot_grid(symmetric=False)._ds.drop_vars(["geolon_u", "geolat_u", "geolon_v", "geolat_v"])
    grid = _xgrid(ds, "right", "corner")
    lons = np.linspace(3., 363., 37)
    transport, i_c, _ = _psi_transport(grid, lons, np.full(lons.size, 45.))
    assert {0, NX-1} <= set(i_c.tolist())           # the section does cross the seam
    assert abs(transport) < 1.e-10


@pytest.mark.parametrize("make_grid", [
    lambda: fpivot_grid(True), lambda: fpivot_grid(False), vpivot_grid,
], ids=["symmetric", "non-symmetric", "V-pivot"])
def test_tracer_on_fold_row_uses_cell_across_fold(make_grid):
    """A V point on the fold lies between a top-row cell and the cell across the fold --
    not the cell at the opposite (southern) edge of the grid."""
    from sectionate.tracers import extract_tracer
    from sectionate.transports import uvcoords_from_uvindices
    grid = make_grid()
    grid._ds["tracer"] = (("yh", "xh"), grid._ds.geolat.values)      # tracer = latitude
    i_c, j_c, _f, _, _ = grid_section(grid, [LON0 + 40., LON0 + 220.], [70., 70.])
    uv = uvindices_from_qindices(grid, i_c, j_c)
    _, lats_uv = uvcoords_from_uvindices(grid, uv)
    on_fold = (uv["var"] == "V") & (lats_uv > grid._ds.geolat.values.max())
    assert on_fold.any()                                               # the section runs along the fold
    tracer = extract_tracer("tracer", grid, i_c, j_c).values
    assert tracer.size == lats_uv.size
    assert np.all(np.abs(tracer - lats_uv) < 1.5)                      # within a cell of the velocity point

    # ... and it is the right cell across the fold: the two cells either side of a
    # velocity point on the fold are the two top-row cells whose centres are nearest to it
    values = np.random.default_rng(2).standard_normal(grid._ds.geolat.shape)
    grid._ds["random"] = (("yh", "xh"), values)
    random = extract_tracer("random", grid, i_c, j_c).values
    lons_uv, _ = uvcoords_from_uvindices(grid, uv)
    for k in np.flatnonzero(on_fold):
        d = distance_on_unit_sphere(lons_uv[k], lats_uv[k], grid._ds.geolon.values[-1], grid._ds.geolat.values[-1])
        nearest = np.argsort(d)[:2]
        assert np.isclose(random[k], values[-1, nearest].mean())


def test_tracer_at_edge_of_grid_uses_interior_cell():
    """A V point on the southern edge of the grid has one cell next to it; the tracer is that cell's."""
    from sectionate.tracers import extract_tracer
    grid = fpivot_grid(True)
    grid._ds["tracer"] = (("yh", "xh"), grid._ds.geolat.values)
    i_c, j_c = np.array([10, 11, 12]), np.array([0, 0, 0])
    tracer = extract_tracer("tracer", grid, i_c, j_c).values
    assert np.allclose(tracer, grid._ds.geolat.values[0, 10:12])


def _cells_used_by_extract_tracer(grid, i_c, j_c):
    """
    Flat indices (a, b) of the two tracer cells that `extract_tracer` averages at each
    velocity point. Number the cells n = 1, 2, 3, ... and extract both n and n**2: then
    mean = (a + b)/2 and mean_sq = (a**2 + b**2)/2, so ab = ((2*mean)**2 - 2*mean_sq)/2,
    and a and b are the roots mean -/+ sqrt(mean**2 - ab).
    """
    from sectionate.tracers import extract_tracer
    shape = grid._ds.geolat.shape
    n = np.arange(1, np.prod(shape) + 1, dtype=float).reshape(shape)
    grid._ds["cell_number"] = (("yh", "xh"), n)
    grid._ds["cell_number_squared"] = (("yh", "xh"), n**2)
    mean = extract_tracer("cell_number", grid, i_c, j_c).values
    mean_sq = extract_tracer("cell_number_squared", grid, i_c, j_c).values
    product = ((2*mean)**2 - 2*mean_sq)/2
    root = np.sqrt(np.maximum(mean**2 - product, 0.))
    return np.rint(mean - root).astype(int) - 1, np.rint(mean + root).astype(int) - 1


@pytest.mark.parametrize("symmetric", [True, False])
def test_tracer_across_tpivot_fold(symmetric):
    """Each velocity point lies halfway between the two cells whose tracer values are
    averaged there, including where the section runs along the top row of vorticity
    points, beyond the T-pivot fold."""
    from sectionate.transports import uvcoords_from_uvindices
    grid = tpivot_grid(symmetric)
    # along the top row of vorticity points (beyond the fold), then back along the row below it
    top = grid._ds.yq.size - 1
    i_c = np.concatenate([np.arange(10, 30), np.arange(29, 9, -1)])
    j_c = np.concatenate([np.full(20, top), np.full(20, top - 1)])
    a, b = _cells_used_by_extract_tracer(grid, i_c, j_c)
    uv = uvindices_from_qindices(grid, i_c, j_c)
    lons_uv, lats_uv = uvcoords_from_uvindices(grid, uv)
    lon_t, lat_t = grid._ds.geolon.values.ravel(), grid._ds.geolat.values.ravel()
    d_a = distance_on_unit_sphere(lons_uv, lats_uv, lon_t[a], lat_t[a])
    d_b = distance_on_unit_sphere(lons_uv, lats_uv, lon_t[b], lat_t[b])
    d_ab = distance_on_unit_sphere(lon_t[a], lat_t[a], lon_t[b], lat_t[b])
    assert np.all(a != b)
    assert np.allclose(d_a + d_b, d_ab, rtol=0.01)      # the velocity point lies between the two cells
    assert np.allclose(d_a, d_b, rtol=0.2)              # ... roughly halfway
    on_top_row = (uv["var"] == "V") & (uv["j"] == uv["j"][uv["var"] == "V"].max())
    assert on_top_row.sum() >= 19                       # including beyond the fold

def _latlon_grid_with_random_transports(seed=0):
    """A global 10-degree lat-lon grid ('outer' corners, periodic in X) with random,
    divergent transports, so that which side of a section is inside changes the sign."""
    lon_q, lat_q = np.arange(0., 361., 10.), np.arange(-80., 81., 10.)
    lon_h, lat_h = lon_q[:-1] + 5., lat_q[:-1] + 5.
    LONq, LATq = np.meshgrid(lon_q, lat_q)
    LONh, LATh = np.meshgrid(lon_h, lat_h)
    rng = np.random.default_rng(seed)
    ds = xr.Dataset(
        {"utest": (("yh", "xq"), rng.normal(size=(lat_h.size, lon_q.size))),
         "vtest": (("yq", "xh"), rng.normal(size=(lat_q.size, lon_h.size)))},
        coords={"xq": lon_q, "yq": lat_q, "xh": lon_h, "yh": lat_h,
                "geolon_c": (("yq", "xq"), LONq), "geolat_c": (("yq", "xq"), LATq),
                "geolon": (("yh", "xh"), LONh), "geolat": (("yh", "xh"), LATh)},
    )
    ds["utest"][:, -1] = ds["utest"][:, 0]          # the periodic column is one face
    grid = xgcm.Grid(
        ds, coords={"X": {"center": "xh", "outer": "xq"}, "Y": {"center": "yh", "outer": "yq"}},
        padding={"X": "periodic", "Y": "fill"}, autoparse_metadata=False,
    )
    return grid


@pytest.mark.parametrize("lat", [60., 20., -20., -60.])
@pytest.mark.parametrize("eastward", [True, False])
def test_inside_of_a_ring_is_the_side_without_the_north_pole(lat, eastward):
    """By default a ring around the globe encloses everything south of it, in both hemispheres and
    whichever way it runs; `positive_in=(lon, lat)` picks the other side, and both agree with a
    cell mask, which states the inside outright."""
    from sectionate.section import grid_section

    grid = _latlon_grid_with_random_transports()
    lons = [0., 120., 240., 360.] if eastward else [360., 240., 120., 0.]
    i_c, j_c, f_c, _, _ = grid_section(grid, lons, [lat] * 4, curve="latitude circle")
    south = xr.DataArray(grid._ds.geolat.values < lat, dims=("yh", "xh"))

    def total(positive_in):
        out = convergent_transport(grid, i_c, j_c, f_c=f_c, utr="utest", vtr="vtest",
                                   positive_in=positive_in)
        return float(out["conv_mass_transport"].sum().values)

    assert np.isclose(total(True), total(south))
    assert np.isclose(total((0., 90.)), total(~south))
    assert np.isclose(total((0., 90.)), -total(True))
    assert np.isclose(total((30., -90.)), total(True))


def test_a_point_on_the_section_or_an_open_section_cannot_say_which_side_is_inside():
    """`positive_in=(lon, lat)` raises for a point on the section itself, and for an open section."""
    from sectionate.section import grid_section

    grid = _latlon_grid_with_random_transports()
    i_c, j_c, f_c, _, _ = grid_section(grid, [0., 120., 240., 360.], [20.] * 4, curve="latitude circle")
    with pytest.raises(ValueError, match="passes through"):
        convergent_transport(grid, i_c, j_c, f_c=f_c, utr="utest", vtr="vtest", positive_in=(120., 20.))
    i_c, j_c, f_c, _, _ = grid_section(grid, [0., 100.], [20., 20.], curve="latitude circle")
    with pytest.raises(ValueError, match="section is open"):
        convergent_transport(grid, i_c, j_c, f_c=f_c, utr="utest", vtr="vtest", positive_in=(0., 90.))


def test_tracer_on_the_fold_row_averages_the_cell_across_the_fold():
    """A face on the fold row lies between a top-row cell and its mirror across the fold
    (as on master since v0.3.5), not the cell at the opposite edge of the grid."""
    from sectionate.tracers import extract_tracer
    nxh, ny = 16, 6
    grid = _pinched_fold_grid(nxh, ny)
    values = np.random.default_rng(3).standard_normal((ny - 1, nxh))
    grid._ds["tracer"] = (("yh", "xh"), values)
    top = ny - 1
    i_c = np.arange(2, 7)
    j_c = np.full_like(i_c, top)
    uv = uvindices_from_qindices(grid, i_c, j_c)
    assert np.all(uv["var"] == "V")
    i = uv["i"]
    np.testing.assert_allclose(
        extract_tracer("tracer", grid, i_c, j_c).values,
        0.5 * (values[-1, i] + values[-1, nxh - 1 - i]),
    )
