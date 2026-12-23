import numpy as np
import pickle
from skimage.util import view_as_windows

class CSC:
    """
    Competitive Sparse Coding with square-patch Receptive Fields.

    Parameters
    ----------
    data : (n_samples, H, W)
        Grayscale image dataset.
    N : int
        Number of receptive fields.
    K : int
        Number of competing cells per RF.
    sizes : list of int
        RF window sizes (e.g. [7]).
    train_param : [alpha, beta, gamma]
    pos_param : positions of the RFs
    dist : "euc" | "cos"
    weight_init : "uniform" | "gaussian" | "sparse" | "orthogonal"
    random_seed : int or None
    """

    _VALID_INITS = ("uniform", "gaussian", "sparse", "orthogonal")

    def __init__(
        self,
        data,
        N,
        K,
        sizes,
        rf_pos,
        train_param=[0.1, 0.001, 20],
        dist="cos",
        weight_init="uniform",
        random_seed=None,
    ):
        self.data = np.asarray(data, dtype=np.float32)
        self.original_data_shape = self.data.shape
        self.img_size = None

        self.N = N
        self.K = K
        self.rf_sizes = sizes * (N - len(sizes) + 1)

        self.alpha = train_param[0]
        self.beta = train_param[1]
        self.gamma = train_param[2]
        self.d_func = dist
        self.rf_positions = rf_pos

        self.weight_init = weight_init
        self.random_seed = random_seed

        self.X = None
        self.trained_epochs = 0

        self._pre_process_data()
        self._get_data_for_all_RF()
        self._init_weights()

    # ── Weight initialisation ─────────────────────────────────────────────────

    def _init_weights(self):
        scheme = getattr(self, "weight_init", "uniform")
        if scheme not in self._VALID_INITS:
            raise ValueError(f"weight_init must be one of {self._VALID_INITS}")
        rng = np.random.default_rng(getattr(self, "random_seed", None))
        self.Ws = []
        self.Fs = []
        for e in self.X:
            D = e.shape[-1]
            self.Ws.append(self._sample_weights(self.K, D, scheme, rng))
            self.Fs.append(np.zeros((self.K,)))

    @staticmethod
    def _sample_weights(K, D, scheme, rng):
        if scheme == "uniform":
            return rng.uniform(0.0, 1.0, size=(K, D)).astype(np.float32)

        elif scheme == "gaussian":
            W = rng.standard_normal((K, D)).astype(np.float32)
            norms = np.linalg.norm(W, axis=1, keepdims=True)
            return W / norms

        elif scheme == "sparse":
            vals = rng.choice([-1.0, 0.0, 0.0, 0.0, 1.0],
                              size=(K, D)).astype(np.float32)
            norms = np.linalg.norm(vals, axis=1, keepdims=True)
            zero_rows = (norms == 0).ravel()
            if zero_rows.any():
                vals[zero_rows] = rng.standard_normal(
                    (zero_rows.sum(), D)).astype(np.float32)
                norms[zero_rows] = np.linalg.norm(
                    vals[zero_rows], axis=1, keepdims=True)
            return vals / norms

        elif scheme == "orthogonal":
            n_blocks = int(np.ceil(K / D))
            blocks = []
            for _ in range(n_blocks):
                G = rng.standard_normal((D, D)).astype(np.float32)
                Q, _ = np.linalg.qr(G)
                blocks.append(Q.T)
            return np.vstack(blocks)[:K]

    # ── Data processing ───────────────────────────────────────────────────────

    def _pre_process_data(self):
        if self.data.ndim == 4:
            self.data = self.data.mean(axis=3)
        if self.data.shape[-1] != self.data.shape[-2]:
            raise ValueError("Images must be square (H == W).")
        self.img_size = self.data.shape[1:]

    def _get_data_for_all_RF(self):
        self.X = self._receive_fields(self.data, self.rf_positions, self.rf_sizes)

    def _receive_fields(self, data, positions, sizes):
        radiuses = np.repeat((np.array(sizes) // 2)[:, None], 2, axis=1)
        n, I, J = data.shape
        pad = radiuses.max()
        f = pad * 2 + 1
        windows = np.squeeze(
            view_as_windows(np.pad(data, ((0, 0), (pad, pad), (pad, pad))), (1, f, f))
        ).reshape(n, I, J, f, f)
        windows = windows[:, positions[:, 0], positions[:, 1], :, :]
        mid = f // 2
        D = []
        for k in range(len(positions)):
            r = radiuses[k]
            D.append(
                windows[:, k, (mid - r[0]):(mid + r[0] + 1), (mid - r[1]):(mid + r[1] + 1)]
                .reshape(n, -1)
            )
        return D

    def load_data(self, data):
        self.data = np.asarray(data, dtype=np.float32)
        self._pre_process_data()
        self._get_data_for_all_RF()

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, epochs):
        rng = np.random.default_rng(self.random_seed)
        for epoch in range(epochs):
            for rf in range(len(self.X)):
                X = self.X[rf]
                w = self.Ws[rf]
                f = self.Fs[rf]

                ind = rng.permutation(X.shape[0])

                for i in range(X.shape[0]):
                    x = X[ind[i]]
                    d = self.distance(w, x)
                    b = self.fire_penalty(f)
                    z = -d + b
                    winner = int(z.argmax())
                    w = self.update_rule(w, x, winner)
                    h = np.zeros_like(f)
                    h[winner] = 1
                    f = self.update_fire(f, h)

                self.Ws[rf] = np.copy(w)
                self.Fs[rf] = np.copy(f)

            self.trained_epochs += 1

    def update_rule(self, w, x, winner):
        w[winner] = (1 - self.alpha) * w[winner] + self.alpha * x
        return w

    def update_fire(self, f, h):
        return f + self.beta * (h - f)

    def fire_penalty(self, F):
        return self.gamma * (1.0 / self.K - F)

    # ── Distance ──────────────────────────────────────────────────────────────

    def distance(self, W, x):
        if self.d_func == "euc":
            return self.euclidean_distance(W, x)
        elif self.d_func == "cos":
            return self.cosine_distance(W, x)
        raise ValueError(f"Unknown distance function: {self.d_func}")

    def euclidean_distance(self, W, x):
        w2 = np.sum(W * W, axis=-1)
        if x.ndim == 1:
            x2 = np.sum(x * x)
            dot = W @ x
            return np.sqrt(np.maximum(x2 + w2 - 2.0 * dot, 0.0))
        elif x.ndim == 2:
            x2 = np.sum(x * x, axis=-1)
            dot = x @ W.T
            return np.sqrt(np.maximum(x2[:, None] + w2[None, :] - 2.0 * dot, 0.0))
        raise ValueError(f"x must be (D,) or (S, D); got shape {x.shape}")

    def cosine_distance(self, W, x):
        norms = np.sqrt((x ** 2).sum(axis=-1, keepdims=True))
        norms[norms == 0] = 1
        x_ = x / norms
        norms = np.sqrt((W ** 2).sum(axis=-1, keepdims=True))
        w_ = W / norms
        return 1 - (x_ @ w_.T)

    # ── Encoding ─────────────────────────────────────────────────────────────

    def encode(self, X=None, FP=False):
        if X is None:
            X = self.X
        elif isinstance(X, np.ndarray):
            X = self._receive_fields(
                np.asarray(X, dtype=np.float32), self.rf_positions, self.rf_sizes
            )
        n_rf      = len(X)
        n_samples = X[0].shape[0]
        codes     = np.zeros((n_samples, n_rf * self.K), dtype=np.float32)
        rows      = np.arange(n_samples)

        if not FP:
            # vectorised over all samples at once per RF
            for rf in range(n_rf):
                xr = X[rf].astype(np.float64)   # (n_samples, D)
                w  = self.Ws[rf]                 # (K, D)
                if self.d_func == "cos":
                    xn = xr / np.maximum(np.linalg.norm(xr, axis=1, keepdims=True), 1e-10)
                    wn = w  / np.maximum(np.linalg.norm(w,  axis=1, keepdims=True), 1e-10)
                    winners = (xn @ wn.T).argmax(axis=1)
                else:
                    x2 = (xr ** 2).sum(axis=1)
                    w2 = (w  ** 2).sum(axis=1)
                    d2 = x2[:, None] + w2[None, :] - 2.0 * (xr @ w.T)
                    winners = np.maximum(d2, 0.0).argmin(axis=1)
                codes[rows, rf * self.K + winners] = 1.0
        else:
            for i in range(n_samples):
                for rf in range(n_rf):
                    x = X[rf][i]
                    w = self.Ws[rf]
                    b = self.fire_penalty(self.Fs[rf])
                    z = -self.distance(w, x) + b
                    codes[i, rf * self.K + int(z.argmax())] = 1.0

        return codes

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, filename):
        if not filename.endswith(".pkl"):
            filename += ".pkl"
        backup = {"X": self.X}
        self.X = None
        with open(filename, "wb") as f:
            pickle.dump(self, f)
        self.X = backup["X"]

    @classmethod
    def load(cls, filename):
        if not filename.endswith(".pkl"):
            filename += ".pkl"
        with open(filename, "rb") as f:
            return pickle.load(f)

