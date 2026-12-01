import numpy as np

def generate_raw_dataset(seed=42, separation=1.0, n_train=7000, n_val=1500, n_test=1500, anomaly_rate=0.10):
    """
    Generates raw 6D detector events: [x (cm), y (cm), z (cm), energy (GeV), time (ns), multiplicity].
    separation=1.0 corresponds to the standard benchmark shift; separation=0.5 tests subtle anomalies.
    """
    rng = np.random.default_rng(seed)

    def sample_normal(n):
        x = rng.normal(0.0, 1.0, (n, 1))
        y = rng.normal(0.0, 1.0, (n, 1))
        z = rng.normal(0.0, 2.0, (n, 1))
        energy = rng.gamma(shape=4.0, scale=2.5, size=(n, 1))      # Mean 10.0 GeV
        time = rng.normal(25.0, 1.5, (n, 1))                       # Mean 25.0 ns
        mult = rng.poisson(lam=5.0, size=(n, 1)).astype(np.float32)
        return np.hstack([x, y, z, energy, time, mult]).astype(np.float32)

    def sample_anomalous(n):
        s = float(separation)
        x = rng.normal(2.2 * s, 1.0 + 0.5 * s, (n, 1))
        y = rng.normal(-2.2 * s, 1.0 + 0.5 * s, (n, 1))
        z = rng.normal(3.5 * s, 2.0 + 0.5 * s, (n, 1))
        energy = rng.gamma(shape=4.0 + 3.0 * s, scale=2.5 + 1.0 * s, size=(n, 1))
        time = rng.normal(25.0 + 4.5 * s, 1.5 + 1.3 * s, (n, 1))
        mult = rng.poisson(lam=5.0 + 5.0 * s, size=(n, 1)).astype(np.float32)
        return np.hstack([x, y, z, energy, time, mult]).astype(np.float32)

    def make_split(n_total):
        n_anom = int(round(n_total * anomaly_rate))
        n_norm = n_total - n_anom
        X = np.vstack([sample_normal(n_norm), sample_anomalous(n_anom)])
        y = np.array([0] * n_norm + [1] * n_anom, dtype=int)
        perm = rng.permutation(n_total)
        return X[perm], y[perm]

    X_train = sample_normal(n_train)
    X_clean_holdout = sample_normal(1000)  # Held-out clean set to measure forgetting
    X_val, y_val = make_split(n_val)
    X_test, y_test = make_split(n_test)

    return X_train, X_clean_holdout, X_val, y_val, X_test, y_test