import numpy as np
import xarray as xr
import xgcm
import pytest

# define simple xgcm grid
xq = np.array([0., 60, 120, 180, 240, 300., 360.])
yq = np.array([-80., -40, 0, 40, 80.])

lon_c, lat_c = np.meshgrid(xq, yq)
ds = xr.Dataset({}, coords={
    "xq":xr.DataArray(xq, dims=("xq",)),
    "yq":xr.DataArray(yq, dims=("yq",)),
    "lon_c":xr.DataArray(lon_c, dims=("yq", "xq",)),
    "lat_c":xr.DataArray(lat_c, dims=("yq", "xq",))
})
coords = {
    'X': {'outer': 'xq'},
    'Y': {'outer': 'yq'}
}
boundary = {
    'X': 'periodic',
    'Y': 'extend'
}
grid = xgcm.Grid(ds, coords=coords, padding=boundary, autoparse_metadata=False)

def modequal(a,b):
    return np.equal(np.mod(a, 360.), np.mod(b, 360.))

def test_open_gridded_section():
    from sectionate.section import Section, GriddedSection
    lonseg = np.array([0., 120, 120, 0])
    latseg = np.array([-80., -80, 0, 0])
    sec = Section("testsec", (lonseg, latseg))
    sec_gridded = GriddedSection(sec, grid)

    assert np.all([
        modequal(sec_gridded.i_c, np.array([0, 1, 2, 2, 2, 1, 0])),
        modequal(sec_gridded.j_c, np.array([0, 0, 0, 1, 2, 2, 2])),
        modequal(sec_gridded.lons_c, np.array([0.,  60., 120., 120., 120.,  60., 0.])),
        modequal(sec_gridded.lats_c, np.array([-80., -80., -80., -40.,   0.,   0.,   0.]))
    ])

def test_gridded_section_copy():
    from sectionate.section import Section, GriddedSection
    lonseg = np.array([0., 120, 120, 0])
    latseg = np.array([-80., -80, 0, 0])
    sec_gridded = GriddedSection(Section("testsec", (lonseg, latseg)), grid)

    dup = sec_gridded.copy()
    # a real GriddedSection is returned (the old implementation returned None)
    assert isinstance(dup, GriddedSection)
    assert dup is not sec_gridded
    # same contents ...
    assert np.array_equal(dup.i_c, sec_gridded.i_c)
    assert np.array_equal(dup.j_c, sec_gridded.j_c)
    assert np.array_equal(dup.lons_c, sec_gridded.lons_c)
    assert np.array_equal(dup.lats_c, sec_gridded.lats_c)
    assert dup.name == sec_gridded.name
    # ... grid shared, index arrays are independent copies
    assert dup.grid is sec_gridded.grid
    assert dup.i_c is not sec_gridded.i_c
    dup.i_c[0] = 999
    assert sec_gridded.i_c[0] != 999


def test_closed_gridded_parent_section():
    from sectionate.section import Section, join_sections, GriddedSection
    lonseg = np.array([  0., 120, 120,  0,   0])
    latseg = np.array([-80., -80,   0,  0, -80.])
    # Test join_sections and children/parent relationships
    sec1 = Section("sec1", (lonseg[0:3], latseg[0:3]))
    sec2 = Section("sec2", (lonseg[2: ], latseg[2: ]))
    sec = join_sections("sec", sec1, sec2)
    assert isinstance(sec.children["sec1"], Section)
    # Test results from join_section
    sec_gridded = GriddedSection(sec, grid)
    assert np.all([
        modequal(sec_gridded.i_c, np.array([0, 1, 2, 2, 2, 1, 0, 0, 0])),
        modequal(sec_gridded.j_c, np.array([0, 0, 0, 1, 2, 2, 2, 1, 0])),
        modequal(sec_gridded.lons_c, np.array([0.,  60., 120., 120., 120.,  60., 0., 0., 0.])),
        modequal(sec_gridded.lats_c, np.array([-80., -80., -80., -40.,   0.,   0.,   0., -40., -80.]))
    ])

def test_node_ids_are_derived_and_survive_a_save_roundtrip(tmp_path):
    """
    A section carries which physical corner each of its points is, and that is
    always derived from the grid rather than stored: a node id is an artefact of how
    the topology was built, so a saved one could disagree with the grid it is loaded
    against. Deriving it is what makes a reloaded section, or one built by hand from
    indices, behave exactly like one this package traced.
    """
    import numpy as np
    from sectionate.section import Section, GriddedSection
    from sectionate.utils import save_gridded_section, load_gridded_section

    sec = GriddedSection(Section("box", ([0., 120.], [-80., -80.])), grid)
    assert sec.n_c.shape == sec.i_c.shape
    assert (sec.n_c >= 0).all()
    # a single-tile grid is one face, so the face index is present and zero
    assert np.array_equal(sec.f_c, np.zeros_like(sec.i_c))

    path = tmp_path / "box.json"
    save_gridded_section(str(path), sec)
    back = load_gridded_section(str(path), grid)
    for name in ("i_c", "j_c", "f_c", "n_c", "lons_c", "lats_c"):
        np.testing.assert_array_equal(getattr(sec, name), getattr(back, name))
    assert back.coords == sec.coords    # the waypoints, not the traced corners

    # built by hand from the same indices: same nodes, no repair pass needed
    hand = GriddedSection(Section("hand", (sec.lons_c, sec.lats_c)), grid,
                          i_c=sec.i_c, j_c=sec.j_c, f_c=sec.f_c)
    np.testing.assert_array_equal(hand.n_c, sec.n_c)


@pytest.mark.xfail(strict=True, raises=TypeError, reason=(
    "Capability missing in 0.4 (present in v0.3.6, #45): `Section` takes no `curve`, so a "
    "GriddedSection cannot follow the curve of its Section, and conflicting or ignored "
    "tracing options are not rejected."))
def test_gridded_section_takes_its_curve_from_the_section():
    from sectionate.section import Section, GriddedSection

    section = Section("s", ([0., 120.], [40., 40.]), curve="latitude circle")
    with pytest.raises(ValueError, match="pass `curve` to Section"):
        GriddedSection(section, grid, curve="great circle")
    gridded = GriddedSection(section, grid)
    assert np.all(gridded.lats_c == 40.)
    with pytest.raises(ValueError, match="does not trace the section"):
        GriddedSection(section, grid, i_c=gridded.i_c, j_c=gridded.j_c)

def test_given_indices_are_used_whatever_their_container():
    """Found in review: indices given as a tuple or DataArray, or i_c without j_c, were
    silently dropped and the section re-traced from its waypoints."""
    import pytest
    from sectionate.section import Section, GriddedSection

    sec = Section("short", ([0., 120.], [-80., -80.]))
    i_c, j_c = (0, 1, 2), (0, 0, 0)
    for wrap in (tuple, list, np.asarray, lambda x: xr.DataArray(list(x), dims="pt")):
        g = GriddedSection(sec, grid, i_c=wrap(i_c), j_c=wrap(j_c))
        np.testing.assert_array_equal(g.i_c, i_c)
        np.testing.assert_array_equal(g.j_c, j_c)
    with pytest.raises(ValueError, match="both"):
        GriddedSection(sec, grid, i_c=i_c)
    with pytest.raises(ValueError, match="same length"):
        GriddedSection(sec, grid, i_c=i_c, j_c=j_c[:2])


def test_corner_axis_stays_one_to_one_and_retrace_uses_the_waypoints():
    """Found in review: indices passed in left `lons_c` as the waypoints, and re-tracing a
    GriddedSection traced its own corners again instead of its waypoints."""
    from sectionate.section import Section, GriddedSection, grid_section
    sec = Section("arc", ([0., 120.], [-40., 0.]))
    traced = GriddedSection(sec, grid)
    by_hand = GriddedSection(sec, grid, i_c=traced.i_c, j_c=traced.j_c)
    np.testing.assert_array_equal(by_hand.lons_c, traced.lons_c)
    np.testing.assert_array_equal(by_hand.lats_c, traced.lats_c)

    redone = traced.grid_section(curve="latitude and great circle")
    fresh = grid_section(grid, [0., 120.], [-40., 0.], curve="latitude and great circle")
    for a, b in zip(redone, fresh):
        np.testing.assert_array_equal(a, b)


def test_joined_children_run_the_same_way_as_the_parent():
    """Found in review: aligning a third section could reverse the joined parent without
    reversing the children already attached."""
    from sectionate.section import Section, join_sections
    s1 = Section("s1", ([0, 10], [0, 0]))
    s2 = Section("s2", ([10, 10], [0, 10]))
    s3 = Section("s3", ([0, -5], [1, 5]))
    joined = join_sections("j", s1, s2, s3)
    flat = [c for child in joined.children.values() for c in child.coords]
    assert flat == joined.coords


def test_a_section_needs_two_waypoints():
    import pytest
    from sectionate.section import grid_section
    with pytest.raises(ValueError, match="two waypoints"):
        grid_section(grid, [10.], [0.])


def test_join_sections_refuses_gridded_sections():
    """Aligning may reverse a section, which a GriddedSection's indices would not follow."""
    import pytest
    from sectionate.section import Section, GriddedSection, join_sections
    a = GriddedSection(Section("a", ([0., 120.], [-40., -40.])), grid)
    with pytest.raises(TypeError, match="GriddedSection"):
        join_sections("p", a, Section("b", ([-120., 0.], [-40., -40.])))
