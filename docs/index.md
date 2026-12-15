# sectionate

**Sample grid-consistent sections from structured ocean model output.**

**sectionate** turns a geographic section, given as a list of (lon, lat)
waypoints, into a path along the edges of a model's grid cells. Because the
path follows the cell edges exactly, the transport through it is the sum of the
model's own velocity-face fluxes, with no interpolation. For a closed section,
that transport exactly balances the change in volume, heat, or salt inside it,
so regional budgets close.

It works with [`xgcm`](https://xgcm.readthedocs.io/en/stable/) grids, and its
sibling package [`regionate`](https://regionate.readthedocs.io/en/stable/)
builds on it to make region masks and their boundaries.

The worked examples below go from building a section (OSNAP), to transports
across it, to the convergence into a closed region (Labrador Sea), to sections
on a global tripolar grid and the meridional overturning circulation.

```{toctree}
:maxdepth: 2
:caption: Contents

installation
examples/1_creating_an_OSNAP_section
examples/2_OSNAP_transports_CM4p25
examples/3_Labrador_convergence_CM4p25
examples/4_sections_on_global_tripolar_grid
examples/5_MOC_transports_CM4p25
contributing
api
```
