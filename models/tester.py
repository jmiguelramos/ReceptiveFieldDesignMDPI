import numpy as np


class Tester:
    """
    Evaluates a sparse code matrix Sx on a fixed set of metrics.

    Usage
    -----
        tester = Tester(X, Y)
        results = tester.evaluate(Sx)       # returns list aligned with HEADERS
        tester.print_results(results)

    Parameters
    ----------
    X  : (N, ...) raw input data
    Y  : (N,)     class labels
    """

    HEADERS = [
        "COS",
        "KNN",
        "H",
    ]

    def __init__(self, X, Y, K=30):
        self.X = X
        self.Y = Y
        self.K = K

    # ── Public API ────────────────────────────────────────────────────────────

    def evaluate(self, Sx):
        """
        Run metrics on sparse code matrix Sx.

        Sx : (N, code_dim) binary sparse codes
        Returns list of scalar results aligned with HEADERS:
          [COS, KNN, H]
        """
        Sx = np.asarray(Sx)
        results = []

        k_active = float(Sx.sum(axis=1).mean())
        if k_active <= 0:
            k_active = 1.0

        M = self.mean_similarity_matrix_sampled(Sx, self.Y)
        M = np.asarray(M, dtype=float)
        diag = np.diag(M)

        # 1. COS: Class Overlap Separability
        off_mask = ~np.eye(M.shape[0], dtype=bool)
        mean_intra = np.nanmean(diag)
        mean_inter = np.nanmean(M[off_mask])
        results.append(round((mean_intra - mean_inter) / k_active, 3))

        # 2. KNN accuracy
        o_idx, _ = self.topk_dot_product_neighbors(Sx, self.K)
        o_perc = self.neighbor_class_sim_matrix(o_idx[:, :self.K], self.Y)
        results.append(o_perc.mean().round(3))

        # 3. Usage Entropy (normalized)
        _, h_norm, _ = self.usage_entropy(Sx)
        results.append(round(float(h_norm), 3))

        return results

    def print_results(self, results):
        """Pretty-print evaluate() output."""
        col = max(len(h) for h in self.HEADERS)
        for header, value in zip(self.HEADERS, results):
            print(f"  {header:<{col}} : {value}")

    def summary(self, Sx, label=None):
        """
        Evaluate Sx and print a concise, human-readable report.

        Sx    : (N, code_dim) binary sparse codes
        label : optional model name shown in the header
        """
        results = self.evaluate(Sx)
        r = results

        header = f"── {label} ──" if label else "── Summary ──"
        sparsity = np.asarray(Sx).mean()
        active   = np.asarray(Sx).sum(axis=1).mean()

        print(header)
        print(f"  Codes    : {np.asarray(Sx).shape}  |  active/sample: {active:.1f}  |  sparsity: {sparsity:.4f}")
        print(f"  COS    : {r[0]:+.3f}   class overlap separability  (higher is better)")
        print(f"  KNN    : {r[1]:+.3f}   k={self.K}  (higher is better)")
        print(f"  H      : {r[2]:.3f}    normalized usage entropy  (higher is better)")
        return results

    # ── Metric implementations ────────────────────────────────────────────────

    @staticmethod
    def mean_similarity_matrix_sampled(x, y, classes=None, n_pairs=20000, seed=0):
        """
        C×C matrix where entry [a, b] is the mean overlap between
        samples of class a and samples of class b.
        """
        rng = np.random.default_rng(seed)
        x = np.asarray(x)
        y = np.asarray(y).squeeze()

        if classes is None:
            classes = np.unique(y)
        classes = np.asarray(classes)
        C = len(classes)

        idx_by_class = {c: np.flatnonzero(y == c) for c in classes}
        S = np.full((C, C), np.nan, dtype=np.float32)

        for a, ca in enumerate(classes):
            ia = idx_by_class[ca]
            if ia.size == 0:
                continue
            for b, cb in enumerate(classes):
                ib = idx_by_class[cb]
                if ib.size == 0:
                    continue

                if ca == cb:
                    if ia.size < 2:
                        continue
                    m = min(n_pairs, ia.size * (ia.size - 1) // 2)
                    i1 = rng.choice(ia, size=m, replace=True)
                    i2 = rng.choice(ia, size=m, replace=True)
                    mask = i1 != i2
                    i1, i2 = i1[mask], i2[mask]
                    if i1.size == 0:
                        continue
                    S[a, b] = (x[i1] * x[i2]).sum(axis=1).mean()
                else:
                    m = min(n_pairs, ia.size * ib.size)
                    i1 = rng.choice(ia, size=m, replace=True)
                    i2 = rng.choice(ib, size=m, replace=True)
                    S[a, b] = (x[i1] * x[i2]).sum(axis=1).mean()

        return S

    @staticmethod
    def topk_dot_product_neighbors(A, K):
        """Overlap (dot product) kNN on sparse codes. Returns (indices, scores) of shape (N, K)."""
        N = A.shape[0]
        sim_matrix = (A @ A.T).astype(np.float64)
        np.fill_diagonal(sim_matrix, -np.inf)

        nn_indices = np.argpartition(-sim_matrix, K, axis=1)[:, :K]
        row_idx = np.arange(N)[:, None]
        nn_scores = sim_matrix[row_idx, nn_indices]
        order = np.argsort(-nn_scores, axis=1)
        nn_indices = nn_indices[row_idx, order]
        nn_scores = nn_scores[row_idx, order]

        return nn_indices, nn_scores

    @staticmethod
    def neighbor_class_sim_matrix(neighbor_idx, Y):
        """Binary matrix: 1 where neighbor class == query class, else 0. Shape (N, k)."""
        main_classes = Y[:, None]
        neighbor_classes = Y[neighbor_idx]
        return (main_classes == neighbor_classes).astype(np.int32)

    @staticmethod
    def usage_entropy(arr):
        """
        Normalized Shannon entropy of neuron usage.

        Returns (H, H_norm, observed). H is in nats; H_norm = H / log(M) is in
        [0, 1] regardless of M. H_norm == 1 means every neuron fires equally
        often; H_norm == 0 means firing has collapsed onto a single neuron.
        """
        arr = np.asarray(arr)
        M = arr.shape[1]
        observed = arr.sum(axis=0)

        total = observed.sum()
        p = observed / total if total > 0 else np.zeros(M)

        nonzero = p > 0
        H = -np.sum(p[nonzero] * np.log(p[nonzero]))
        H_norm = H / np.log(M)

        return H, H_norm, observed
