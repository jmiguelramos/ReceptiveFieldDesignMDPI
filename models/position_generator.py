import pathlib
import numpy as np


# ── Helpers ───────────────────────────────────────────────────────────────────

def _RotM(angle):
    theta = (angle / 180.0) * np.pi
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def _radial_positions(N, max_size, param):
    radii         = param[0]
    n_rad         = param[1]
    add_center    = param[2] if len(param) > 2 else True
    initial_angle = param[3] if len(param) > 3 else -90

    if np.asarray(n_rad).sum() + int(add_center) != N:
        raise ValueError(
            f"Expected {N} RF points, got "
            f"{int(np.asarray(n_rad).sum())} + {int(add_center)}"
        )

    positions = []
    if add_center:
        positions.append(np.asarray([max_size // 2, max_size // 2]))

    initial_point = np.dot(np.array([[0, 1]]), _RotM(initial_angle))
    for i in range(len(radii)):
        r        = radii[i]
        point    = r / 2 * initial_point
        rotation = 360 / n_rad[i]
        for _ in range(n_rad[i]):
            real_point = np.trunc(
                point[0] * max_size + np.array([max_size / 2, max_size / 2])
            )
            positions.append(np.asarray([int(real_point[0]), int(real_point[1])]))
            point = np.round(np.dot(point, _RotM(rotation)), decimals=3)
        initial_point = np.dot(initial_point, _RotM(rotation / 2))

    return positions


def _sampling_positions(N, max_size, mode, param, rng):
    occupied  = np.zeros((max_size, max_size), dtype=bool)
    positions = []
    while len(positions) < N:
        if mode == 0:
            p = rng.integers(0, max_size, size=2)
        else:  # mode == 1, Gaussian
            v = rng.multivariate_normal(
                mean=[0, 0], cov=[[param[0], 0], [0, param[0]]]
            )
            p = np.digitize(v, np.linspace(-1, 1, max_size - 1))
        p = np.asarray(p, dtype=np.int64)
        if not occupied[p[0], p[1]]:
            occupied[p[0], p[1]] = True
            positions.append(p)
    return positions


# ── Main function ─────────────────────────────────────────────────────────────

def plan_positions(N, img_size, pos_param, seed=None):
    """
    Return (N, 2) array of [row, col] RF centre positions.

    pos_param : [mode, *params]
        mode 0 : random uniform
        mode 1 : Gaussian           — params: [sigma]
        mode 2 : radial rings       — params: [radii, n_rad, add_center=True, initial_angle=-90]
    seed : int or None
    """
    rng      = np.random.default_rng(seed)
    mode     = pos_param[0]
    param    = pos_param[1:]
    max_size = img_size[0]

    if mode in [0, 1]:
        positions = _sampling_positions(N, max_size, mode, param, rng)
    elif mode == 2:
        positions = _radial_positions(N, max_size, param)
    else:
        raise ValueError(f"Unknown RF position mode: {mode}")

    return np.stack(positions)


# ── Info-map based placement ──────────────────────────────────────────────────

MAPS_DIR    = pathlib.Path(__file__).parent.parent / "data" / "global_saliency_maps"
METHOD_KEYS = ["entropy", "gradient", "log", "variance"]


def info_positions(dataset, n, method="entropy", mode="suppress",
                   margin=0, suppress_r=0.15, seed=0, maps_dir=None):
    """
    Sample RF positions from a pre-computed global information map.

    dataset    : "mnist" | "fashion_mnist" | "olivetti"
    method     : "entropy" | "gradient" | "log" | "variance"
    mode       : "free"     — weighted sampling, no suppression
                 "suppress" — weighted sampling with disk suppression (default)
                 "argmax"   — greedy peaks, deterministic
    suppress_r : suppression radius as a fraction of the image size (default 0.15)
    """
    mdir = pathlib.Path(maps_dir) if maps_dir else MAPS_DIR
    gmap = np.load(mdir / (dataset + ".npz"))[method]

    r_px = max(1, int(round(suppress_r * gmap.shape[0])))

    if mode == "free":
        return _sample_from_map(gmap, n=n, margin=margin, suppress_r=0,    seed=seed)
    elif mode == "suppress":
        return _sample_from_map(gmap, n=n, margin=margin, suppress_r=r_px, seed=seed)
    elif mode == "argmax":
        return _argmax_from_map( gmap, n=n, margin=margin, suppress_r=r_px)
    else:
        raise ValueError(f"Unknown mode: {mode!r}. Use 'free', 'suppress', or 'argmax'.")


def _sample_from_map(info_map, n=10, margin=0, suppress_r=0, seed=None):
    rng     = np.random.default_rng(seed)
    H, W    = info_map.shape
    weights = np.maximum(info_map, 0).astype(np.float64)
    if margin > 0:
        weights[:margin, :]  = 0
        weights[-margin:, :] = 0
        weights[:, :margin]  = 0
        weights[:, -margin:] = 0
    if suppress_r <= 0:
        total    = weights.sum()
        flat_idx = rng.choice(H * W, size=n, replace=False, p=weights.flatten() / total)
        return np.array([np.unravel_index(i, (H, W)) for i in flat_idx], dtype=int)
    ys, xs    = np.mgrid[-suppress_r:suppress_r + 1, -suppress_r:suppress_r + 1]
    disk_mask = (ys ** 2 + xs ** 2) <= suppress_r ** 2
    dy, dx    = ys[disk_mask], xs[disk_mask]
    positions = []
    for _ in range(n):
        total = weights.sum()
        if total == 0:
            break
        flat_idx = rng.choice(H * W, p=weights.flatten() / total)
        r, c     = np.unravel_index(flat_idx, (H, W))
        positions.append((r, c))
        nr, nc = r + dy, c + dx
        valid  = (nr >= 0) & (nr < H) & (nc >= 0) & (nc < W)
        weights[nr[valid], nc[valid]] = 0.0
    return np.array(positions, dtype=int)


def _argmax_from_map(info_map, n=10, margin=0, suppress_r=4):
    H, W    = info_map.shape
    weights = np.maximum(info_map, 0).astype(np.float64)
    if margin > 0:
        weights[:margin, :]  = 0
        weights[-margin:, :] = 0
        weights[:, :margin]  = 0
        weights[:, -margin:] = 0
    ys, xs    = np.mgrid[-suppress_r:suppress_r + 1, -suppress_r:suppress_r + 1]
    disk_mask = (ys ** 2 + xs ** 2) <= suppress_r ** 2
    dy, dx    = ys[disk_mask], xs[disk_mask]
    positions = []
    for _ in range(n):
        if weights.max() == 0:
            break
        r, c = np.unravel_index(np.argmax(weights), (H, W))
        positions.append((r, c))
        nr, nc = r + dy, c + dx
        valid  = (nr >= 0) & (nr < H) & (nc >= 0) & (nc < W)
        weights[nr[valid], nc[valid]] = 0.0
    return np.array(positions, dtype=int)
