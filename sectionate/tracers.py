import numpy as np
import xarray as xr

from .transports import uvindices_from_qindices
from .gridutils import coord_dict, get_facedim


def extract_tracer(
    name,
    grid,
    i_c,
    j_c,
    f_c=None,
    sect_coord="sect",
    **removed
    ):
    """
    Extract tracer data along the section through the corners (i_c, j_c[, f_c]), at
    its velocity faces, for plotting.

    The value at each face is the mean of the two tracer cells the face separates,
    or of the one that is not NaN (e.g. next to land). Which cells those are is read
    from the grid's corner topology, so a face on a periodic boundary, a tripolar
    fold or a tile seam averages the cells that really are on either side of it, and
    a face on a wall takes the one cell it has.

    PARAMETERS:
    -----------
    name: str
        name of the tracer variable in `grid._ds`, at cell centers
    grid: xgcm.Grid
        grid describing model and containing data
    i_c: array of int
        vorticity point indices along 'X' dimension
    j_c: array of int
        vorticity point indices along 'Y' dimension
    f_c: array of int, optional
        tile (face) index of each corner; required on a multi-tile grid. Pass what
        `grid_section` returned.
    sect_coord: str
        Name of the dimension describing along-section data in the output. Default: 'sect'.

    RETURNS:
    --------
    xarray.DataArray with the tracer at the velocity faces along the section.
    """
    from .topology import corner_topology

    if "topology" in removed:
        raise ValueError(
            "extract_tracer no longer takes `topology`: since sectionate 0.4 it is read from "
            "the xgcm.Grid itself (see `grid_section`)."
        )
    if removed:
        raise TypeError(f"extract_tracer got unexpected keyword arguments {sorted(removed)}.")

    da = grid._ds[name]
    coords = coord_dict(grid)
    topology = corner_topology(grid)
    uvindices = uvindices_from_qindices(grid, i_c, j_c, f_c=f_c)
    nodes = topology.nodes_at(i_c, j_c, f_c)

    # The cells on either side of each face; a wall face repeats its one cell.
    sides = []
    for k in uvindices["q"]:
        cells = topology.edge_cells(int(nodes[k]), int(nodes[k + 1]))
        sides.append((cells[0], cells[-1]))
    sides = np.array(sides, dtype=np.int64).reshape(-1, 2, 3)

    facedim = get_facedim(grid)
    def side(n):
        sel = {
            coords["Y"]["center"]: xr.DataArray(sides[:, n, 1], dims=sect_coord),
            coords["X"]["center"]: xr.DataArray(sides[:, n, 2], dims=sect_coord),
        }
        if facedim is not None:
            sel[facedim] = xr.DataArray(sides[:, n, 0], dims=sect_coord)
        return da.isel(sel)

    tracer = xr.concat([side(0), side(1)], dim="_side").mean("_side", skipna=True)
    tracer.name = da.name
    tracer.attrs = da.attrs
    return tracer
