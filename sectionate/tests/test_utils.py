import pytest

def _catalog():
    """Every catalog file's raw JSON, read directly (not through sectionate)."""
    import json, os
    import sectionate
    d = os.path.join(os.path.dirname(sectionate.__file__), "catalog")
    return {f: json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith(".json")}


def test_catalog_listing():
    from sectionate.utils import get_section_catalog, get_all_section_names
    raw = _catalog()
    assert sorted(get_section_catalog()) == sorted(raw)
    assert "Atlantic_transport_arrays.json" in raw
    names = get_all_section_names()
    assert len(names) == len(set(names))                     # no duplicates
    assert set(names) == {n for c in raw.values() for n in c}
    assert {"OSNAP West", "RAPID 26N", "Fram Strait"} <= set(names)


def test_load_section():
    import numpy as np
    from sectionate.section import Section
    from sectionate.utils import get_all_section_names, load_section, load_sections_from_catalog
    raw = {n: v for c in _catalog().values() for n, v in c.items()}
    for name in get_all_section_names():
        sec = load_section(name)
        assert isinstance(sec, Section) and sec.name == name
        lons, lats = np.asarray(sec.lons_c), np.asarray(sec.lats_c)
        assert lons.shape == lats.shape and lons.size >= 2
        assert np.isfinite(lons).all() and np.isfinite(lats).all()
        assert (np.abs(lats) <= 90.).all() and (np.abs(lons) <= 360.).all()
        np.testing.assert_array_equal(lons, raw[name]["lon"])  # exactly what the file says,
        np.testing.assert_array_equal(lats, raw[name]["lat"])  # in the file's order
    # A known section where it should be: OSNAP West crosses the Labrador Sea.
    osnap = load_section("OSNAP West")
    assert (-60. <= np.min(osnap.lons_c)) and (np.max(osnap.lons_c) <= -40.)
    assert (50. <= np.min(osnap.lats_c)) and (np.max(osnap.lats_c) <= 65.)
    assert load_section("no such section") is None

    for fname, content in _catalog().items():
        loaded = load_sections_from_catalog(fname)
        assert set(loaded) == set(content)
        for name, sec in loaded.items():
            np.testing.assert_array_equal(sec.lons_c, content[name]["lon"])
            np.testing.assert_array_equal(sec.lats_c, content[name]["lat"])

def test_get_geo_corners():
    import numpy as np
    import xarray as xr
    import xgcm
    coords = {
        "xh": np.arange(0, 10),
        "yh": np.arange(0, 10),
        "xq": np.arange(0, 11),
        "yq": np.arange(0, 11),
    }

    # Without coordinates
    ds = xr.Dataset(coords=coords)
    grid = xgcm.Grid(
        ds = ds,
        coords={
            "X":{"center":"xh", "outer":"xq"},
            "Y":{"center":"yh", "outer":"yq"}
        },
        padding={"X":"periodic", "Y":"extend"},
        autoparse_metadata=False
    )

    from sectionate.gridutils import get_geo_corners

    # Fail when (lon, lat) coordinates are missing
    with pytest.raises(ValueError):
        get_geo_corners(grid)

    # Pass when coordinates are there
    grid._ds = grid._ds.assign_coords({
        "lon_c": xr.DataArray(xr.broadcast(grid._ds.xq, grid._ds.yq)[0]),
        "lat_c": xr.DataArray(xr.broadcast(grid._ds.xq, grid._ds.yq)[1])
    })
    get_geo_corners(grid)