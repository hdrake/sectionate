"""Real-data topology checks on the ECCOv4r4 native 13-tile lat-lon-cap (LLC90)
grid. These validate the corner topology on a genuine, hard multi-tile grid --
rotated seams, the Arctic cap, the tiles-2/6/10 three-tile junction, and the
65E/115W polar grid cut -- rather than on a synthetic fixture.

The grid geometry file lives under ``data/`` (fetched from Zenodo by the ECCO
example loader). If it is absent (e.g. a bare CI checkout), the tests that read it
skip, so the suite still passes without the data. The LLC90 *connectivity* needs no
data, so one test checks it offline on a coordinate-free grid of the same shape.
"""
import os
import numpy as np
import pytest

# The ECCO loader lives alongside the example notebooks.
_HERE = os.path.dirname(__file__)
_EXAMPLES = os.path.abspath(os.path.join(_HERE, "..", "..", "examples"))
_DATA = os.path.abspath(os.path.join(_HERE, "..", "..", "data"))
_GEOM = os.path.join(_DATA, "GRID_GEOMETRY_ECCO_V4r4_native_llc0090.nc")

needs_data = pytest.mark.skipif(
    not os.path.exists(_GEOM),
    reason="ECCO LLC90 geometry file not present under data/",
)


def _load_grid():
    import sys
    if _EXAMPLES not in sys.path:
        sys.path.insert(0, _EXAMPLES)
    from load_example_ECCO_grid import load_ECCO_LLC90_grid
    return load_ECCO_LLC90_grid(_DATA)


@needs_data
def test_llc90_corner_topology_builds_and_is_well_formed():
    """the corner topology builds on the real LLC90 grid, and every corner node is
    well formed: no node has more than four neighbours (a >4 valence would mean the
    corner graph is inconsistent), every node has as many neighbours as it has
    tracer cells, and the corners stored on no face -- the rows a 'left' staggering
    drops along the domain's outer edge -- are corners all the same, with no native
    index to report."""
    from sectionate.topology import corner_topology
    ot = corner_topology(_load_grid())

    deg = np.array([len(a) for a in ot.node_adj])
    native = ot.node_native[:, 0] >= 0

    assert deg.max() <= 4                                   # no folded-on-itself corner
    assert deg.min() >= 1                                   # nothing is walled off
    # A corner's edges and its cells count the same way round it: a closed ring of
    # k cells has k edges, and an open fan against a boundary has one more edge than
    # it has cells. Anything else means the graph and the mesh disagree.
    for n in range(0, ot.n_nodes, 97):                      # a sample, for speed
        assert deg[n] in (len(ot._cells_around(n)), len(ot._cells_around(n)) + 1)
    # the corners a 'left' staggering drops along the domain's outer edge, once
    # the southern boundary fold is declared and its two lips are one line again
    assert int(np.count_nonzero(~native)) == 78
    import pytest as _pytest
    with _pytest.raises(ValueError, match="stores it on no face"):
        ot.native_of(np.where(~native)[0][:1])


@needs_data
def test_llc90_three_tile_junction_resolves_to_one_node():
    """The tiles-2/6/10 three-tile junction (a corner where three rotated tiles
    meet, stored on no face) must resolve to a SINGLE node whose representations
    span all three tiles -- its tiles' declared seams meeting at one corner.

    Regression: when the three tiles' extrapolated coordinates for that corner
    disagreed, merging corners by coordinate could not see it was one physical point and
    the junction split into three separate degree-0 nodes. The velocity faces
    around it then read as zero from every neighbour's frame, leaking a spurious
    convergence into the junction's cells."""
    from sectionate.topology import corner_topology
    ot = corner_topology(_load_grid())

    junctions = [
        n for n in range(len(ot.node_reps))
        if {f for (f, _, _) in ot.node_reps[n]} == {2, 6, 10}
    ]
    assert len(junctions) == 1
    n = junctions[0]
    assert ot.node_native[n, 0] < 0                         # stored on no face
    assert len(ot.node_reps[n]) == 3                        # one slot per touching tile


@needs_data
def test_llc90_polar_cut_lips_share_nodes():
    """The 65E/115W polar cut has two coincident lips. The STORED lip (tiles 0/3
    at lon +65) is native and identified by the declared seams: at least one node must
    carry native representations on BOTH tile 0 and tile 3 (the same physical
    corner stored twice, once per tile)."""
    from sectionate.topology import corner_topology
    ot = corner_topology(_load_grid())

    shared = [
        n for n in range(len(ot.node_reps))
        if ot.node_native[n, 0] >= 0
        and {f for (f, _, _) in ot.node_reps[n]} >= {0, 3}
    ]
    assert shared, "no node shares native storage across tiles 0 and 3"


@needs_data
def test_llc90_face_corners_resolve_topologically():
    """Every corner slot of every face resolves to a node, and every node that is
    stored reports a native index inside the grid's own arrays. The four-tile
    junctions are where a halo-derived topology used to need repairing; read from
    the declarations they are ordinary corners."""
    from sectionate.topology import corner_topology
    ot = corner_topology(_load_grid())
    nat = ot.node_native[ot.node_is_stored]
    assert (nat[:, 0] >= 0).all() and (nat[:, 0] < ot.nf).all()
    assert (nat[:, 1] >= 0).all() and (nat[:, 1] < ot.nyq).all()
    assert (nat[:, 2] >= 0).all() and (nat[:, 2] < ot.nxq).all()


@needs_data
def test_llc90_meridional_segment_traces_both_directions():
    """A meridional segment on a real multi-tile grid, under
    ``curve="latitude and great circle"``. Its endpoints do not share a latitude, so the
    combined option routes it to the geodesic -- which is what makes it traceable at all:
    the constant-latitude metrics measure progress purely in longitude, so along a
    meridian they are flat, the walk never converges, and it eventually gives up with
    "Should have reached the endpoint by now." Being direction-independent, it must also
    trace identically whichever end it starts from."""
    from sectionate.section import grid_section

    grid = _load_grid()
    fwd = grid_section(grid, [0., 0.], [60., 80.], curve="latitude and great circle")
    rev = grid_section(grid, [0., 0.], [80., 60.], curve="latitude and great circle")

    i, j, f, lons, lats = fwd
    assert len(i) == 49
    assert lats[0] < lats[-1]                               # it really does head north
    for a, b in zip(fwd, rev):
        assert np.array_equal(a, b[::-1])

    # curve="latitude circle" refuses the same segment outright rather than walking it.
    with pytest.raises(ValueError, match="constant latitude"):
        grid_section(grid, [0., 0.], [60., 80.], curve="latitude circle")


@needs_data
def test_llc90_zonal_segment_holds_its_parallel():
    """The complement of the test above: a segment whose endpoints do share a latitude is
    routed to the parallel by the combined option, giving the same path as an explicit
    ``curve="latitude circle"``. The grid stores its corner latitudes in float32, so this
    also exercises the classification tolerance on real single-precision coordinates."""
    from sectionate.section import grid_section

    grid = _load_grid()
    combined = grid_section(grid, [0., 60.], [20., 20.],
                            curve="latitude and great circle")
    parallel = grid_section(grid, [0., 60.], [20., 20.], curve="latitude circle")
    for a, b in zip(combined, parallel):
        assert np.array_equal(a, b)

    lats = combined[4]
    assert np.ptp(lats) < 2.                                # stays within a cell of 20N


def test_llc90_connectivity_closes_into_a_sphere_offline():
    """The LLC90 tile connectivity, with no grid data: the 13 tiles of 90 x 90 cells
    glued by `LLC90_FACE_CONNECTIONS` form a disc (Euler characteristic V - E + F = 1)
    whose rim is the Antarctic coastline, and declaring the southern boundary fold
    sews that rim shut into a sphere (V - E + F = 2), as the real ocean grid's
    connectivity is. The counts follow from the tiles alone: 13*91*91 corner slots,
    less those the seams identify. No corner may have more than four edges."""
    import sys
    from sectionate.topology import CornerTopology
    from test_section_multitile import _make_grid
    if _EXAMPLES not in sys.path:
        sys.path.insert(0, _EXAMPLES)
    from load_example_ECCO_grid import LLC90_FACE_CONNECTIONS, llc90_southern_fold

    nc = 90
    zeros = np.zeros((13, nc + 1, nc + 1))
    grid = _make_grid(zeros, zeros.copy(), {"face": LLC90_FACE_CONNECTIONS["tile"]})
    F = 13*nc*nc
    for fold, chi, V in [(None, 1, 105481), (llc90_southern_fold(nc + 1), 2, 105302)]:
        ct = CornerTopology(grid, identifications=fold)
        E = len(ct.edges)
        assert ct.n_nodes == V
        assert V - E + F == chi
        deg = np.array([len(a) for a in ct.node_adj])
        assert deg.max() == 4 and deg.min() >= 2
