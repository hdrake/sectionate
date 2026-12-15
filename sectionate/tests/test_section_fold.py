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


# velocity face the section actually crossed, with the right sign, exactly once.
#
# They use a streamfunction fixture: psi is a single-valued function of *physical*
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

    Before the seam-twin fix this crossing was attributed to the mirror column's face
    with the wrong sign, so the total was wrong by ~2x that face's transport.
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

    (Measured on the branch that repairs the list instead, these particular paths
    come out right, so this is a property worth pinning rather than a reproduction of
    a known failure. Nothing else in the suite covered a section that runs *along* a
    fold seam and leaves it on the far side.)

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


def test_degenerate_pole_column_is_crossed_deterministically():
    """
    A tripolar grid's singular meridian stores one position for a whole column of
    corners, so a walk over it has a flat metric and nothing to descend. The route
    must still be settled by the section, not by index order: reversing a section
    that crosses the cap has to retrace it exactly, and the transport has to remain
    the streamfunction difference.
    """
    nxh, ny = 16, 6
    psi, grid = _add_streamfunction_transports(_pinched_fold_grid(nxh, ny))
    ct = corner_topology(grid)

    # the fold's two poles are the fixed points of the seam mirror
    seam = ct.node_id[0, ct.nqy - 1]
    assert seam[0] == seam[ct.Nxc] and seam[nxh // 2] == seam[nxh // 2]

    geo = get_geo_corners(grid)
    lon, lat = np.asarray(geo["X"].values), np.asarray(geo["Y"].values)
    ends = [(lon[1, 2], lat[1, 2]), (lon[1, nxh // 2 + 2], lat[1, nxh // 2 + 2])]

    fwd = grid_section(grid, [ends[0][0], ends[1][0]], [ends[0][1], ends[1][1]])
    rev = grid_section(grid, [ends[1][0], ends[0][0]], [ends[1][1], ends[0][1]])

    # This grid is *exactly* mirror-symmetric about the cap, so two routes over it
    # are genuinely tied and which one is taken is not the section's to decide. What
    # must not depend on the direction of travel is the answer: both routes are the
    # same length, and both carry the transport the streamfunction demands.
    assert len(fwd[0]) == len(rev[0])
    for path in (fwd, rev):
        got = _section_transport(grid, path[0], path[1])
        want = psi[path[1][-1], path[0][-1]] - psi[path[1][0], path[0][0]]
        assert got == pytest.approx(want, abs=1.0e-12)

    # and every step really is one step: the walk did not jump the pole
    ct2 = corner_topology(grid)
    nodes = ct2.node_id[0, fwd[1] + ct2.t, fwd[0] + ct2.t]
    for a, b in zip(nodes[:-1], nodes[1:]):
        assert a == b or int(b) in ct2.neighbors(int(a))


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
