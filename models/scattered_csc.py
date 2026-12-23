import numpy as np
from models.csc import CSC


def scatter_rf_pixels(N, img_size, n_pixels, seed=None):
    """
    Sample N independent sets of scattered pixel positions.

    Parameters
    ----------
    N         : number of RFs
    img_size  : (H, W) image dimensions
    n_pixels  : number of pixels per RF
    seed      : int or None

    Returns
    -------
    list of N arrays, each of shape (n_pixels, 2) with [row, col] coordinates
    """
    rng = np.random.default_rng(seed)
    H, W = img_size
    rf_pixels = []
    for _ in range(N):
        rows = rng.integers(0, H, size=n_pixels)
        cols = rng.integers(0, W, size=n_pixels)
        rf_pixels.append(np.stack([rows, cols], axis=1))
    return rf_pixels


class ScatteredCSC(CSC):
    """
    Competitive Sparse Coding with scattered-pixel Receptive Fields.

    Each RF is an independently sampled set of pixels from anywhere in the
    image. The weight vector learns which linear combination of those scattered
    pixels activates each neuron. Training and encoding are identical to CSC.

    Parameters
    ----------
    data      : (n_samples, H, W)
    N         : number of RFs
    K         : number of competing neurons per RF
    rf_pixels : list of N arrays of shape (n_pixels, 2) — [row, col] per pixel
    train_param : [alpha, beta, gamma]
    dist      : "euc" | "cos"
    weight_init : "uniform" | "gaussian" | "sparse" | "orthogonal"
    random_seed : int or None
    """

    def __init__(
        self,
        data,
        N,
        K,
        rf_pixels,
        train_param=[0.1, 0.001, 20],
        dist="cos",
        weight_init="uniform",
        random_seed=None,
    ):
        self.rf_pixels = [np.asarray(p, dtype=np.int64) for p in rf_pixels]

        # bypass CSC.__init__ — call grandparent logic manually
        self.data = np.asarray(data, dtype=np.float32)
        self.original_data_shape = self.data.shape
        self.img_size = None

        self.N = N
        self.K = K
        self.rf_sizes = None      # not used in this variant
        self.rf_positions = None  # not used in this variant

        self.alpha = train_param[0]
        self.beta  = train_param[1]
        self.gamma = train_param[2]
        self.d_func = dist

        self.weight_init = weight_init
        self.random_seed = random_seed

        self.X = None
        self.trained_epochs = 0

        self._pre_process_data()
        self._get_data_for_all_RF()
        self._init_weights()

    # ── Data extraction ───────────────────────────────────────────────────────

    def _get_data_for_all_RF(self):
        self.X = []
        for pixels in self.rf_pixels:
            rows, cols = pixels[:, 0], pixels[:, 1]
            self.X.append(self.data[:, rows, cols])  # (n_samples, n_pixels)

    def load_data(self, data):
        self.data = np.asarray(data, dtype=np.float32)
        self._pre_process_data()
        self._get_data_for_all_RF()

    # ── Encoding (vectorised, FP=False path) ─────────────────────────────────

    def encode(self, X=None, FP=False):
        if X is None:
            X = self.X
        elif isinstance(X, np.ndarray):
            data = np.asarray(X, dtype=np.float32)
            if data.ndim == 4:
                data = data.mean(axis=3)
            X = []
            for pixels in self.rf_pixels:
                rows, cols = pixels[:, 0], pixels[:, 1]
                X.append(data[:, rows, cols])

        n_rf      = len(X)
        n_samples = X[0].shape[0]
        codes     = np.zeros((n_samples, n_rf * self.K), dtype=np.float32)
        rows_idx  = np.arange(n_samples)

        if not FP:
            for rf in range(n_rf):
                xr = X[rf].astype(np.float64)
                w  = self.Ws[rf]
                if self.d_func == "cos":
                    xn = xr / np.maximum(np.linalg.norm(xr, axis=1, keepdims=True), 1e-10)
                    wn = w  / np.maximum(np.linalg.norm(w,  axis=1, keepdims=True), 1e-10)
                    winners = (xn @ wn.T).argmax(axis=1)
                else:
                    x2 = (xr ** 2).sum(axis=1)
                    w2 = (w  ** 2).sum(axis=1)
                    d2 = x2[:, None] + w2[None, :] - 2.0 * (xr @ w.T)
                    winners = np.maximum(d2, 0.0).argmin(axis=1)
                codes[rows_idx, rf * self.K + winners] = 1.0
        else:
            for i in range(n_samples):
                for rf in range(n_rf):
                    x = X[rf][i]
                    w = self.Ws[rf]
                    b = self.fire_penalty(self.Fs[rf])
                    z = -self.distance(w, x) + b
                    codes[i, rf * self.K + int(z.argmax())] = 1.0

        return codes

    # ── Visualisation ─────────────────────────────────────────────────────────

    def show_rf(self, X, rf_idx, sample_id=0):
        """
        Show the scattered pixel positions of one RF overlaid on a sample image.

        X      : (n_samples, H, W) image array
        rf_idx : which RF to visualise
        """
        from matplotlib import pyplot as plt

        img     = np.asarray(X)[sample_id]
        pixels  = self.rf_pixels[rf_idx]
        rows, cols = pixels[:, 0], pixels[:, 1]

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(img, cmap="gray", interpolation="nearest")
        ax.scatter(cols, rows, s=18, c="red", marker="s", linewidths=0, alpha=0.6)
        ax.set_title(f"RF {rf_idx} — {len(pixels)} scattered pixels (sample {sample_id})")
        ax.axis("off")
        plt.tight_layout()
        plt.show()
