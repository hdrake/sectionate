"""
Generate the animation for the appendix of ``docs/source/algorithm.md``: how
``convergent_transport`` decides which side of a closed loop a point is on.

Run by hand from the repository root, in the docs environment (needs ``ffmpeg``)::

    python docs/make_side_test_animation.py

It writes ``docs/source/_static/algorithm/side_test.mp4``, which is committed --
Read the Docs never executes anything, so the file must already exist at build time.

The side test sums the signed areas of spherical triangles fanned from the
antipode of the point (``sectionate.transports._fan_area``). The animation turns
each globe so that the point P is at the North Pole; the antipode is then the
South Pole, and each triangle is the area below one edge of the loop. It adds the
triangles one at a time, showing each on its own and then how many times every
point of the globe is covered so far, counting + and -.

Every signed area drawn comes from the package's own ``_triangle_areas``, and
``main`` asserts that the three loops give the side that
``_left_side_contains`` gives, and that the coverage drawn integrates to the
running sum shown. If the side test changes, those assertions fail and the
animation cannot be regenerated until it is brought back in sync.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import to_rgb

from sectionate.transports import _fan_area, _left_side_contains, _triangle_areas

# Colours: blue for a positive triangle, orange for a negative one (a pair that
# stays distinct under colour-vision deficiency); pale tints of the same two for
# the running coverage, darker for a point covered twice.
BLUE, ORANGE = np.array(to_rgb("#4a90c8")), np.array(to_rgb("#e8833a"))
BLUE_DARK, ORANGE_DARK = np.array(to_rgb("#2f7fc1")), np.array(to_rgb("#e0701f"))
GLOBE = np.array(to_rgb("#f2f2f2"))
GREY, INK_2 = "#c4c4c4", "#4d4d4d"

SOUTH_POLE = np.array([0., 0., -1.])   # the antipode of P, once P is turned to the North Pole
NORTH_POLE = np.array([0., 0., 1.])
ELEVATION = np.deg2rad(40.)            # the viewer looks down on the globes from 40N
N_PIXELS = 300                         # raster resolution of each globe


def unit_vectors(lons, lats):
    lon, lat = np.deg2rad(lons), np.deg2rad(lats)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def great_circle(a, b, n=60):
    """n points along the great-circle arc from unit vector a to unit vector b."""
    w = np.arccos(np.clip(a @ b, -1., 1.))
    t = np.linspace(0., 1., n)[:, None]
    return (np.sin((1. - t) * w) * a + np.sin(t * w) * b) / np.sin(w)


def rotation_to_north_pole(p):
    """The rotation that takes the unit vector p to the North Pole (Rodrigues' formula)."""
    k = np.cross(p, NORTH_POLE)
    s, c = np.linalg.norm(k), p @ NORTH_POLE
    k /= s
    K = np.array([[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]])
    return np.eye(3) + s * K + (1. - c) * K @ K


def in_fan_triangle(X, a, b):
    """Whether each point of X lies in the spherical triangle (South Pole, a, b)."""
    s = np.sign(np.cross(a, b) @ SOUTH_POLE)
    if s == 0.:
        return np.zeros(len(X), bool)
    return ((s * (X @ np.cross(SOUTH_POLE, a)) >= 0.) & (s * (X @ np.cross(a, b)) >= 0.)
            & (s * (X @ np.cross(b, SOUTH_POLE)) >= 0.))


def coverage(X, corners, n):
    """How many times the first n fan triangles cover each point of X, counting + and -."""
    E = signed_areas(corners)
    cov = np.zeros(len(X))
    for k in range(n):
        cov += np.sign(E[k]) * in_fan_triangle(X, corners[k], corners[k + 1])
    return cov


def signed_areas(corners):
    """The signed areas E_k of the triangles (South Pole, corner k, corner k+1), from the package."""
    return _triangle_areas(SOUTH_POLE, corners[:-1], corners[1:])


# ---------------------------------------------------------------------------
# The three examples. Each is a loop of great-circle arcs (corners in lon, lat, first
# repeated at the end) and a point P; the loop is turned so that P is at the North Pole.
# ---------------------------------------------------------------------------
U_SHAPE = np.array([(-25, 10), (25, 10), (25, 50), (12, 50), (12, 22),
                    (-12, 22), (-12, 50), (-25, 50), (-25, 10)], float)
RING = np.array([(45 * k, 55 if k % 2 == 0 else 35) for k in range(8)] + [(0, 55)], float)
EXAMPLES = [
    ("$P$ in the U's notch (not inside)", U_SHAPE, (0., 40.)),
    ("$P$ inside the U", U_SHAPE, (18., 36.)),
    ("Loop that goes round $P$", RING, (0., 90.)),
]


def turned(loop, P):
    """The loop's corners as unit vectors, turned so that P is at the North Pole."""
    corners = unit_vectors(loop[:, 0], loop[:, 1])
    if P[1] == 90.:   # already at the North Pole
        return corners
    return corners @ rotation_to_north_pole(unit_vectors(*P)).T


def check(examples):
    """Every number the animation shows must agree with the package's side test."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400_000, 3))
    X /= np.linalg.norm(X, axis=1)[:, None]
    for title, loop, P in examples:
        corners = turned(loop, P)
        E = signed_areas(corners)
        total = _fan_area(SOUTH_POLE, corners)
        assert np.isclose(E.sum(), total)
        left = bool(_left_side_contains(loop[:, 0], loop[:, 1], *P))
        assert (total < 0) == left, title          # the sign of the sum is the side
        for n in range(1, len(E) + 1):              # the shading integrates to the running sum
            area = 4 * np.pi * coverage(X, corners, n).mean()
            assert abs(area - E[:n].sum()) < 0.05, (title, n, area, E[:n].sum())
    print("checked: signs agree with _left_side_contains; coverage integrates to the sums")


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
_g = np.linspace(-1.05, 1.05, N_PIXELS)
_GX, _GY = np.meshgrid(_g, _g[::-1])
_DISK = _GX**2 + _GY**2 <= 1.
_GZ = np.sqrt(np.clip(1. - _GX**2 - _GY**2, 0., None))


def view_basis(az):
    """Orthographic view from longitude az, latitude ELEVATION: (right, up, toward viewer)."""
    toward = unit_vectors(np.rad2deg(az), np.rad2deg(ELEVATION))
    right = np.cross(NORTH_POLE, toward)
    right /= np.linalg.norm(right)
    return right, np.cross(toward, right), toward


def fmt(v):
    return f"{v:+.2f}".replace("-", "\u2212")


def draw_globe(ax, corners, az, title, k=None, n=0, mode="net", final=None):
    """One globe. mode 'add' shows triangle k on its own over the cover of the first k
    triangles; mode 'net' shows the cover of the first n triangles."""
    right, up, toward = view_basis(az)
    X = _GX[_DISK][:, None] * right + _GY[_DISK][:, None] * up + _GZ[_DISK][:, None] * toward
    E = signed_areas(corners)

    cov = coverage(X, corners, n - 1 if mode == "add" else n)
    col = np.tile(GLOBE, (len(X), 1))
    for v, C, w in ((1, BLUE, .4), (-1, ORANGE, .4), (2, BLUE, .75), (-2, ORANGE, .75)):
        col[cov == v] = w * C + (1 - w) * GLOBE
    if mode == "add" and abs(E[k]) > 1e-9:
        col[in_fan_triangle(X, corners[k], corners[k + 1])] = BLUE_DARK if E[k] > 0 else ORANGE_DARK
    img = np.ones((N_PIXELS, N_PIXELS, 3))
    img[_DISK] = col * (0.8 + 0.2 * _GZ[_DISK])[:, None]       # soft limb shading
    ax.imshow(img, extent=(-1.05, 1.05, -1.05, 1.05), interpolation="bilinear")

    def line(p, **kw):   # draw the front half of a curve of unit vectors
        front = p @ toward > 0
        ax.plot(np.where(front, p @ right, np.nan), np.where(front, p @ up, np.nan), **kw)

    for lon in range(0, 360, 30):
        line(unit_vectors(np.full(91, lon), np.linspace(-90, 90, 91)), color=GREY, lw=0.4)
    for lat in (-60, -30, 0, 30, 60):
        line(unit_vectors(np.linspace(0, 360, 181), np.full(181, lat)), color=GREY, lw=0.4)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#6B6B6B", lw=0.8))
    line(np.vstack([great_circle(a, b) for a, b in zip(corners[:-1], corners[1:])]), color="k", lw=1.5)
    if k is not None:    # the current edge, with an arrow, and its meridians to the South Pole
        a, b = corners[k], corners[k + 1]
        for q in (a, b):
            line(great_circle(q, SOUTH_POLE), color="k", lw=0.9, ls=(0, (3, 2)))
        edge = great_circle(a, b)
        line(edge, color="k", lw=3.2)
        if np.all(edge[[36, 44]] @ toward > 0):
            ax.annotate("", xy=(edge[44] @ right, edge[44] @ up), xytext=(edge[36] @ right, edge[36] @ up),
                        arrowprops=dict(arrowstyle="-|>", color="k", lw=1.4, mutation_scale=14))
    x, y = NORTH_POLE @ right, NORTH_POLE @ up
    ax.plot(x, y, "o", color="k", ms=6)
    ax.text(x + 0.05, y + 0.04, "$P$", fontsize=11)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.32, 1.12)
    ax.set_aspect(1)
    ax.axis("off")
    ax.set_title(title, loc="center", fontsize=11)

    if final is not None:
        l1, l2 = final
    elif abs(E[k]) < 1e-9:
        l1 = f"edge {k+1} of {len(E)} runs north\u2013south: $E_{{{k+1}}}$ = 0"
        l2 = "a triangle of zero area" if mode == "add" else f"running sum $\\Sigma E$ = {fmt(E[:n].sum())}"
    else:
        way = "west" if E[k] > 0 else "east"
        l1 = f"edge {k+1} of {len(E)} runs {way}: signed area $E_{{{k+1}}}$ = {fmt(E[k])}"
        if mode == "add":
            l2 = ("+: S\u2192a\u2192b turns counterclockwise" if E[k] > 0
                  else "\u2212: S\u2192a\u2192b turns clockwise")
        else:
            l2 = f"running sum $\\Sigma E$ = {fmt(E[:n].sum())}"
    ax.text(0, -1.12, l1, ha="center", va="top", fontsize=9)
    ax.text(0, -1.25, l2, ha="center", va="top", fontsize=9)


KEY = ("Each globe is turned so that $P$ is at the North Pole. Triangle $k$ has corners S (the antipode of $P$:\n"
       "the South Pole, behind) and a, b (the ends of edge $k$). Its signed area $E_k$ is its area in steradians,\n"
       "+ if S\u2192a\u2192b turns counterclockwise seen from outside (a westward edge), \u2212 if clockwise (eastward).\n"
       "Dark: the triangle being added (blue +, orange \u2212). Pale: how many times each point is covered\n"
       "so far, counting + and \u2212 (light \u00b11, darker \u00b12, white 0).")


def final_lines(total):
    if total > 0:
        return f"$\\Sigma E$ = {fmt(total)} = area inside the loop", "> 0, so $P$ is not on the loop's left"
    return (f"$\\Sigma E$ = {fmt(total)} = (area on left) \u2212 4\u03c0",
            "< 0, so $P$ is on the loop's left")


def storyboard(n_edges, fps):
    """(azimuth step, edge, triangles added, mode, final, seconds held) for every shot."""
    shots = []
    for k in range(n_edges):
        for t in np.linspace(0, 1, 7)[1:]:              # turn to face the edge
            shots.append(((k - 1, k, 0.5 - 0.5 * np.cos(np.pi * t)), k, k + 1, "add", False, 1 / fps))
        shots.append(((k, k, 1.), k, k + 1, "add", False, 2.0))
        shots.append(((k, k, 1.), k, k + 1, "net", False, 1.8))
    for j, t in enumerate(np.linspace(0, 2 * np.pi, 37)[:-1]):   # spin once to show what is left
        shots.append(((n_edges - 1, n_edges - 1, 1., t), None, n_edges, "net", True, 3.0 if j == 0 else 1 / fps))
    return shots


def edge_azimuths(corners):
    mids = corners[:-1] + corners[1:]
    return np.unwrap(np.arctan2(mids[:, 1], mids[:, 0]))


def _resolve_ffmpeg():
    """Point matplotlib at ffmpeg even when the env was not activated (as in
    make_algorithm_animation.py)."""
    if shutil.which("ffmpeg"):
        return
    beside = Path(sys.executable).parent / "ffmpeg"
    if beside.exists():
        matplotlib.rcParams["animation.ffmpeg_path"] = str(beside)
        return
    raise SystemExit("ffmpeg not found. It is listed in docs/environment.yml; either activate "
                     "the docs environment or install ffmpeg on PATH.")


def write_animation(out, fps=10):
    _resolve_ffmpeg()
    turned_loops = [turned(loop, P) for _, loop, P in EXAMPLES]
    azimuths = [edge_azimuths(c) for c in turned_loops]
    finals = [final_lines(signed_areas(c).sum()) for c in turned_loops]
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 5.4))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.17, wspace=0.02)
    writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=-1,
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "34", "-preset", "slow"])
    n = 0
    with writer.saving(fig, str(out), dpi=100):
        for (k0, k1, s, *spin), k, n_added, mode, final, hold in storyboard(len(EXAMPLES[0][1]) - 1, fps):
            for ax in axs:
                ax.clear()
            fig.texts.clear()
            for j, (ax, (title, _, _)) in enumerate(zip(axs, EXAMPLES)):
                az = azimuths[j]
                a0 = az[k0] if k0 >= 0 else az[0] - np.deg2rad(40)
                a = a0 + s * (az[k1] - a0) + (spin[0] if spin else 0.)
                draw_globe(ax, turned_loops[j], a, title, k, n_added, mode, finals[j] if final else None)
            fig.text(0.5, 0.005, KEY, ha="center", va="bottom", fontsize=9, color=INK_2, linespacing=1.35)
            for _ in range(max(1, round(hold * fps))):
                writer.grab_frame()
                n += 1
    plt.close(fig)
    print(f"wrote {out}  ({n} frames, {n / fps:.1f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", type=Path,
                    default=Path(__file__).resolve().parent / "source" / "_static" / "algorithm")
    args = ap.parse_args()
    check(EXAMPLES)
    args.outdir.mkdir(parents=True, exist_ok=True)
    write_animation(args.outdir / "side_test.mp4")


if __name__ == "__main__":
    main()
