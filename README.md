# sectionate
A package to sample grid-consistent sections from ocean model outputs

(Currently only supports structured grids.)

[![PyPI](https://badge.fury.io/py/sectionate.svg)](https://badge.fury.io/py/sectionate)
[![Conda Version](https://img.shields.io/conda/vn/conda-forge/sectionate)](https://anaconda.org/conda-forge/sectionate)
[![Docs](https://readthedocs.org/projects/sectionate/badge/?version=latest)](https://sectionate.readthedocs.io/en/latest/)
[![License](https://img.shields.io/github/license/MOM6-Community/sectionate)](https://github.com/MOM6-Community/sectionate)

Quick Start Guide
-----------------

**For users: minimal installation within an existing environment**
```bash
conda install -c conda-forge sectionate
```

**For developers: installing dependencies from scratch using `conda`**
```bash
git clone https://github.com/MOM6-community/sectionate.git
cd sectionate
conda env create -f docs/environment.yml
conda activate docs_env_sectionate
pip install -e .
python -m ipykernel install --user --name docs_env_sectionate --display-name "docs_env_sectionate"
jupyter-lab
```

Upgrading from 0.3 to 0.4
-------------------------

0.4 reads the grid's topology from the `xgcm.Grid` itself, which is what lets it trace
sections across tripolar folds and multi-tile grids. Code written for 0.3 needs these
changes:

- **No `topology` keyword.** Declare the topology on the grid instead: a zonally
  periodic axis with `padding={"X": "periodic", ...}`, a tripolar fold with
  `padding={"Y": {"fold": "corner"}}` (F-point pivot, as in MOM6) or `{"fold": "center"}`
  (T-point pivot, as in NEMO's ORCA2/ORCA025), and tiles with `face_connections`. This
  needs `xgcm >= 0.10.2`. Where a model puts the pole somewhere other than xgcm's default
  column (Oceananigans' T pivot, or a rolled grid), declare it with the fold's `"pole"`
  key, e.g. `{"fold": "T", "pole": {"X": -0.5}}`.
  `grid_section(..., topology=...)` and `extract_tracer(..., topology=...)` raise a
  `ValueError` saying so.
- **`grid_section` returns five arrays**, `i_c, j_c, f_c, lons_c, lats_c`. `f_c` is each
  point's tile index (zeros on a single-tile grid). Pass it on to the transport and
  tracer functions; it is required on a multi-tile grid.
- **Open sections use a left-of-transect sign.** For a section that does not end on the
  corner it started from, `positive_in=True` means positive transport to the left of the
  direction of travel, from the first waypoint to the last, and a `UserWarning` says so.
  Some open sections change sign relative to 0.3.
- **`f_c` comes after `j_c`.** `convergent_transport`, `extract_tracer`,
  `uvindices_from_qindices` and `uvcoords_from_qindices` take `f_c` as their argument
  after `j_c`, so pass the arguments that follow it (`utr`, `vtr`, `sect_coord`, ...) by
  keyword. A 0.3-style positional call raises a `TypeError` that says so.
- **Removed functions:** `create_section`, `create_section_composite`,
  `infer_grid_path_from_geo`, `fold_partner_offset`, `wrap_corner_idx`,
  `stereographic_projection`, `check_topology`, `check_curve`,
  `check_latitude_circle_direction` and `signed_longitude_difference`, and the constants
  `TOPOLOGIES` and `TRIPOLAR_FOLD_ROWS`. Use `grid_section`, and
  `is_section_counterclockwise` for a loop's orientation. `sectionate.infer_grid_path` is
  no longer exported: the walk is now `sectionate.walk.infer_grid_path`, which takes
  corner nodes and a topology. `check_symmetric` (formerly also exported at the top
  level) is now `sectionate.gridutils.check_outer` (True only for `"outer"` corners; see
  `corner_position`).
- **Closed sections:** inside is the side of the loop that does not contain the North
  Pole, as before, now decided robustly at any size and latitude; `positive_in=(lon, lat)`
  names a point inside instead. Both hold for any loop that does not cross itself, however
  re-entrant; a self-crossing loop (a figure eight) is not detected and gives one lobe's
  convergence minus the other's.
- **`is_mask_inside`** no longer takes `idx`: it checks the mask against every face of
  the section and raises if they disagree.
- **New modules.** `sectionate.topology` holds the corner topology
  (`corner_topology(grid)`, and `declare_identifications` for seams that
  `face_connections` cannot express, such as LLC90's southern fold), and
  `sectionate.walk` the walk. Most users need neither directly.
- **`join_sections`** takes waypoint `Section`s only; join first, then grid the result
  with `GriddedSection`.
- **Tracers:** `extract_tracer` now also works across tile seams (taking the cells on
  either side of each face from the grid's topology, as it already did across periodic
  boundaries and folds), and a tracer value of exactly zero is no longer turned into NaN.
- **Vertical axis:** `convergent_transport` no longer takes `layer` or `interface`:
  declare the vertical axis on the grid instead.
- **Saved sections:** files saved by `save_gridded_section` before 0.4 have no `f_c` and
  must be traced again.

Releasing
---------

**The git tag is the version.** `sectionate` has no version string checked into
the source tree: `hatch-vcs` derives it from the tag at build time and writes
`sectionate/_version.py` (gitignored, but shipped inside the sdist and wheel).
To cut a release you tag; there is no file to bump and nothing to keep in sync.

1. Make sure `master` is green and has everything you want in the release.
2. **Publish a GitHub Release** whose tag is `vX.Y.Z`, targeting the commit you
   want to ship:
   ```bash
   gh release create vX.Y.Z --target "$(git rev-parse origin/master)" \
     --title vX.Y.Z --generate-notes
   ```
   Publishing it (not merely pushing a tag) is what fires the workflow. Target
   the commit you actually want: a tag placed *before* the commit you meant to
   release builds the previous version, and PyPI rejects it as a duplicate.
3. The **Publish to PyPI** workflow builds from that tag and uploads. It checks
   out with `fetch-depth: 0` so the tag is visible to `hatch-vcs`, and asserts
   that the built version matches the tag before publishing.
4. Verify: <https://pypi.org/project/sectionate/>.
5. conda-forge builds from the PyPI sdist and lags by design; the autotick bot
   opens the version-bump PR. Its recipe must list `hatch-vcs` alongside
   `hatchling` in `host`, since it builds with `--no-build-isolation`.

Two things follow from the tag being the version. Never add a version literal
back to the tree — `sectionate/version.py` is a shim over the generated file, and
a `0.0.0+unknown` from it means the package was imported without being built or
installed, not that a number is missing. And any checkout that installs the
package needs its tags: a shallow clone, or a fork that never fetched them,
resolves a `.devN` version instead of the release line. That is why CI checks out
with `fetch-depth: 0` and Read the Docs unshallows in `post_checkout`.
