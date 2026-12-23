"""Which side of a closed loop on the sphere a point is on.

`_left_side_contains` decides it exactly (see `transports._fan_area`). These tests
check it against an independent reference: densify every great-circle arc, map the
loop with an azimuthal-equidistant projection centred on the point, and read the
answer off the plane, where the point is the origin and sides are unambiguous.
"""

import numpy as np
import pytest

from sectionate.transports import _left_side_contains, is_section_counterclockwise


def _xyz(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def _lonlat(p):
    return np.rad2deg(np.arctan2(p[..., 1], p[..., 0])), np.rad2deg(np.arcsin(np.clip(p[..., 2], -1, 1)))


def _densify(p, n):
    """Points along each great-circle arc of the closed loop p (first point repeated at the end)."""
    out = []
    for a, b in zip(p[:-1], p[1:]):
        w = np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)
        t = np.linspace(0., 1., n, endpoint=False)[:, None]
        out.append((np.sin((1 - t) * w) * a + np.sin(t * w) * b) / np.sin(w))
    return np.vstack(out + [p[:1]])


def _reference_left_side_contains(lons, lats, lon, lat):
    """The point is the origin of an azimuthal-equidistant map; returns None where that map
    cannot decide (loop near the point's antipode, or not simple enough to read)."""
    x = _xyz(lon, lat)
    d = _densify(_xyz(lons, lats), 2000)
    e1 = np.cross([0., 0., 1.], x)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(x, e1)
    r = np.arctan2(np.linalg.norm(np.cross(d, x), axis=1), d @ x)
    if r.max() > np.pi - 0.05:
        return None
    az = np.arctan2(d @ e2, d @ e1)
    X, Y = r * np.cos(az), r * np.sin(az)
    winding = np.round(np.sum(np.angle(np.exp(1j * np.diff(az)))) / (2 * np.pi))
    signed_area = 0.5 * np.sum(X[:-1] * Y[1:] - X[1:] * Y[:-1])
    if winding not in (-1, 0, 1) or (winding != 0 and np.sign(winding) != np.sign(signed_area)):
        return None   # not a simple loop around the origin
    # Encircled counterclockwise: the origin is on the left. Not encircled: the left side
    # is the unbounded one exactly when the loop runs clockwise.
    return bool(winding == 1 or (winding == 0 and signed_area < 0))


def _random_loop(rng):
    """A star-shaped loop of 3-8 great-circle arcs around a random centre, 100 m to 100 degrees
    across, in either direction."""
    n = rng.integers(3, 9)
    centre = _xyz(rng.uniform(-180, 180), np.rad2deg(np.arcsin(rng.uniform(-1, 1))))
    e1 = np.cross([0., 0., 1.], centre)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(centre, e1)
    ang = np.sort(rng.uniform(0, 2 * np.pi, n)) * rng.choice([1, -1])
    rad = np.deg2rad(10 ** rng.uniform(-3, 2)) * rng.uniform(0.5, 1., n)
    p = np.cos(rad)[:, None] * centre + np.sin(rad)[:, None] * (
        np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
    )
    lons, lats = _lonlat(np.vstack([p, p[:1]]))
    return lons, lats, np.rad2deg(rad.max())


def test_side_test_agrees_with_an_independent_reference():
    """Random loops, with points anywhere and points a few metres to centimetres from an arc,
    where a test that joins projected corners with straight lines goes wrong."""
    rng = np.random.default_rng(20261215)
    compared = 0
    for k in range(600):
        lons, lats, size = _random_loop(rng)
        if k % 2:
            lon, lat = rng.uniform(-180, 180), np.rad2deg(np.arcsin(rng.uniform(-1, 1)))
        else:
            d = _densify(_xyz(lons, lats), 50)
            q = d[rng.integers(len(d))] + rng.normal(size=3) * np.deg2rad(size) * 10 ** rng.uniform(-5, -1)
            lon, lat = _lonlat(q / np.linalg.norm(q))
        expected = _reference_left_side_contains(lons, lats, lon, lat)
        if expected is None:
            continue
        try:
            got = _left_side_contains(lons, lats, lon, lat)
        except ValueError:
            continue   # within ~1 mm of the loop: on neither side
        assert got == expected, (lons, lats, lon, lat)
        compared += 1
    assert compared > 500


def _random_maze(rng, n):
    """A random perfect maze on an n x n lattice of rooms, as a boolean array of (2n+1)^2
    unit cells: True for rooms and the doors between them. A perfect maze is a tree, so
    the True cells form one region with no holes, bounded by a single loop."""
    M = np.zeros((2 * n + 1, 2 * n + 1), bool)
    M[1, 1] = True
    stack, seen = [(0, 0)], {(0, 0)}
    while stack:
        a, b = stack[-1]
        nxt = [(a + da, b + db) for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1))
               if 0 <= a + da < n and 0 <= b + db < n and (a + da, b + db) not in seen]
        if not nxt:
            stack.pop()
            continue
        c = nxt[rng.integers(len(nxt))]
        seen.add(c)
        stack.append(c)
        M[2 * c[0] + 1, 2 * c[1] + 1] = M[a + c[0] + 1, b + c[1] + 1] = True
    return M


def _maze_outline(M):
    """The corners of the boundary of the True cells of M, counterclockwise in (i, j)
    (True cells on the left), first corner repeated at the end."""
    succ = {}
    for i, j in zip(*np.nonzero(M)):
        for (di, dj), (p, q) in {(0, -1): ((i, j), (i + 1, j)), (1, 0): ((i + 1, j), (i + 1, j + 1)),
                                 (0, 1): ((i + 1, j + 1), (i, j + 1)), (-1, 0): ((i, j + 1), (i, j))}.items():
            ii, jj = i + di, j + dj
            if not (0 <= ii < M.shape[0] and 0 <= jj < M.shape[1] and M[ii, jj]):
                succ[p] = q
    loop = [next(iter(succ))]
    while succ[loop[-1]] != loop[0]:
        loop.append(succ[loop[-1]])
    assert len(loop) == len(succ)   # one loop: the region has no holes
    return np.array(loop + loop[:1], float)


def test_side_test_on_mazes():
    """Highly re-entrant loops: the outline of a random maze, up to 15 x 15 cells and a few
    hundred corners, which a star-shaped loop never is. Each is put on the sphere with a
    gnomonic projection (whose straight lines are exactly great circles, so the plane's
    answer is the sphere's) at a random place and orientation, from metres to about 100
    degrees across. Points in random cells are checked against the maze itself, with the
    loop run both ways, and so is the point opposite the maze on the globe."""
    rng = np.random.default_rng(20261222)
    for _ in range(60):
        M = _random_maze(rng, int(rng.integers(2, 8)))
        c = M.shape[0] / 2
        h = 10 ** rng.uniform(-5, np.log10(1.2 / c))           # radians per cell at the centre
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]           # a random rotation...
        R[:, 0] *= np.sign(np.linalg.det(R))                   # ...not a reflection

        def to_sphere(ij):
            v = np.c_[(ij - c) * h, np.ones(len(ij))] @ R.T
            return _lonlat(v / np.linalg.norm(v, axis=1)[:, None])

        lons, lats = to_sphere(_maze_outline(M))
        cells = rng.choice(M.size, 20, replace=False)
        i, j = np.unravel_index(cells, M.shape)
        qlons, qlats = to_sphere(np.c_[i, j] + rng.uniform(0.02, 0.98, (len(cells), 2)))
        for inside, lon, lat in zip(M.ravel()[cells], qlons, qlats):
            assert _left_side_contains(lons, lats, lon, lat) == inside
            assert _left_side_contains(lons[::-1], lats[::-1], lon, lat) == (not inside)
        far_lon, far_lat = to_sphere(np.array([[c, c]]))
        assert not _left_side_contains(lons, lats, far_lon[0] + 180, -far_lat[0])


def test_a_coarse_polar_triangle_is_oriented_by_its_arcs_not_its_chords():
    """Found in review: joining the projected corners of this loop with straight lines winds
    the other way from its great-circle arcs."""
    assert is_section_counterclockwise([45., 90., 180., 45.], [89.9, 80., 80., 89.9])
    assert not is_section_counterclockwise([45., 180., 90., 45.], [89.9, 80., 80., 89.9])


def test_a_point_on_the_loop_is_on_neither_side():
    lons, lats = [0., 10., 10., 0., 0.], [0., 0., 10., 10., 0.]
    with pytest.raises(ValueError, match="passes through"):
        _left_side_contains(lons, lats, 10., 5.)
    # A centimetre inside or outside is decided, and correctly.
    cm = np.rad2deg(1.e-2 / 6.371e6)
    assert _left_side_contains(lons, lats, 10. - cm, 5.)
    assert not _left_side_contains(lons, lats, 10. + cm, 5.)


def test_loops_through_the_north_pole_take_their_smaller_side():
    """The default rule (the side without the North Pole) has no answer for a loop through
    the pole; there inside is the smaller side, whichever way the loop runs."""
    ccw = ([0., 90., 0., 0.], [90., 80., 80., 90.])
    # From the pole down 90E, west along 80N, back up 0E: the small cap sector is on the right.
    assert not is_section_counterclockwise(*ccw)
    assert is_section_counterclockwise(ccw[0][::-1], ccw[1][::-1])


def test_a_point_inside_a_cartesian_loop():
    from sectionate.transports import _planar_left_side_contains
    X, Y = [0., 100., 100., 0., 0.], [0., 0., 100., 100., 0.]   # counterclockwise
    assert _planar_left_side_contains(X, Y, 50., 50.)
    assert not _planar_left_side_contains(X, Y, 150., 50.)
    assert not _planar_left_side_contains(X[::-1], Y[::-1], 50., 50.)
    assert _planar_left_side_contains(X[::-1], Y[::-1], 150., 50.)
