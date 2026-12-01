import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from train import train_vae


class PureADWIN:
    """Self-contained ADWIN (Bhatia/Bifet & Gavalda) change detector using Hoeffding bound."""
    def __init__(self, delta=0.002, max_window=1000):
        self.delta = delta
        self.max_window = max_window
        self.window = []
        self.drift_detected = False

    def update(self, val):
        self.drift_detected = False
        self.window.append(float(val))
        if len(self.window) > self.max_window:
            self.window.pop(0)

        W = len(self.window)
        if W < 20:
            return

        arr = np.asarray(self.window, dtype=np.float64)
        vmin, vmax = arr.min(), arr.max()
        r = max(vmax - vmin, 1e-9)
        csum = np.cumsum(arr)
        total = csum[-1]

        # Check binary splits for statistically significant mean shift
        for n0 in range(10, W - 9, 5):
            n1 = W - n0
            mu0 = csum[n0 - 1] / n0
            mu1 = (total - csum[n0 - 1]) / n1
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            eps_cut = r * np.sqrt((1.0 / (2.0 * m)) * np.log(4.0 * W / self.delta))
            if abs(mu0 - mu1) > eps_cut:
                self.drift_detected = True
                self.window = self.window[n0:]
                break


def run_periodic_retrain(base_model, X_stream, y_stream, tau_0, seed=42, N=100, retrain_every_k=5, window_m=500):
    """Retrains a fresh VAE every K blocks on the last M unflagged events."""
    model = base_model
    tau = float(tau_0)
    X_t = torch.tensor(X_stream, dtype=torch.float32)
    T = len(X_t)
    scores_all, flags_all = [], []
    clean_history = []
    retrain_times = []

    for block_idx, start in enumerate(range(0, T, N)):
        bx = X_t[start:start+N]
        bs = model.anomaly_score(bx).numpy()
        b_flags = (bs > tau).astype(int)
        scores_all.append(bs)
        flags_all.append(b_flags)

        clean_pts = X_stream[start:start+N][bs <= tau]
        if len(clean_pts) > 0:
            clean_history.append(clean_pts)

        if (block_idx + 1) % retrain_every_k == 0 and len(clean_history) > 0:
            hist = np.vstack(clean_history)[-window_m:]
            if len(hist) >= 50:
                t0 = time.perf_counter()
                model = train_vae(hist, seed=seed + block_idx, epochs=40, batch_size=128)
                retrain_times.append(time.perf_counter() - t0)
                tau = float(np.percentile(model.anomaly_score(torch.tensor(hist, dtype=torch.float32)).numpy(), 90))

    scores = np.concatenate(scores_all)
    flags = np.concatenate(flags_all)
    fpr_c, tpr_c, _ = roc_curve(y_stream, scores)
    return {
        "roc_auc": float(roc_auc_score(y_stream, scores)),
        "fpr": float(np.sum((flags == 1) & (y_stream == 0)) / np.sum(y_stream == 0)),
        "tpr_at_fpr1": float(np.interp(0.01, fpr_c, tpr_c)),
        "retrain_sec_per_trigger": float(np.mean(retrain_times)) if retrain_times else 0.0,
        "n_retrains": len(retrain_times),
    }


def run_adwin_retrain(base_model, X_stream, y_stream, tau_0, seed=42, N=100, window_m=500):
    """Monitors per-event score with ADWIN and retrains VAE upon drift detection."""
    model = base_model
    tau = float(tau_0)
    adwin = PureADWIN(delta=0.002)
    X_t = torch.tensor(X_stream, dtype=torch.float32)
    T = len(X_t)
    scores_all, flags_all = [], []
    clean_history = []
    retrain_times = []

    for block_idx, start in enumerate(range(0, T, N)):
        bx = X_t[start:start+N]
        bs = model.anomaly_score(bx).numpy()
        b_flags = (bs > tau).astype(int)
        scores_all.append(bs)
        flags_all.append(b_flags)

        clean_pts = X_stream[start:start+N][bs <= tau]
        if len(clean_pts) > 0:
            clean_history.append(clean_pts)

        drift_detected = False
        for val in bs:
            adwin.update(float(val))
            if adwin.drift_detected:
                drift_detected = True

        if drift_detected and len(clean_history) > 0:
            hist = np.vstack(clean_history)[-window_m:]
            if len(hist) >= 50:
                t0 = time.perf_counter()
                model = train_vae(hist, seed=seed + block_idx, epochs=40, batch_size=128)
                retrain_times.append(time.perf_counter() - t0)
                tau = float(np.percentile(model.anomaly_score(torch.tensor(hist, dtype=torch.float32)).numpy(), 90))
                adwin = PureADWIN(delta=0.002)

    scores = np.concatenate(scores_all)
    flags = np.concatenate(flags_all)
    fpr_c, tpr_c, _ = roc_curve(y_stream, scores)
    return {
        "roc_auc": float(roc_auc_score(y_stream, scores)),
        "fpr": float(np.sum((flags == 1) & (y_stream == 0)) / np.sum(y_stream == 0)),
        "tpr_at_fpr1": float(np.interp(0.01, fpr_c, tpr_c)),
        "retrain_sec_per_trigger": float(np.mean(retrain_times)) if retrain_times else 0.0,
        "n_retrains": len(retrain_times),
    }


def run_memstream(X_train, X_stream, y_stream, mem_size=256, beta=0.05):
    """Streaming memory-bank baseline (MemStream): FIFO normal prototypes + L2 distance scoring."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_train), size=min(mem_size, len(X_train)), replace=False)
    memory = X_train[idx].copy()

    ref = X_train[:1000]
    ref_dists = np.min(np.linalg.norm(ref[:, None, :] - memory[None, :, :], axis=2), axis=1)
    tau = float(np.percentile(ref_dists, 90))

    scores = np.zeros(len(X_stream), dtype=np.float32)
    flags = np.zeros(len(X_stream), dtype=int)
    ptr = 0

    for t in range(len(X_stream)):
        x = X_stream[t]
        d = float(np.min(np.linalg.norm(memory - x[None, :], axis=1)))
        scores[t] = d
        if d > tau:
            flags[t] = 1
        else:
            memory[ptr] = x
            ptr = (ptr + 1) % len(memory)
        if (t + 1) % 100 == 0:
            tau = (1.0 - beta) * tau + beta * float(np.percentile(scores[t-99:t+1], 90))

    fpr_c, tpr_c, _ = roc_curve(y_stream, scores)
    return {
        "roc_auc": float(roc_auc_score(y_stream, scores)),
        "fpr": float(np.sum((flags == 1) & (y_stream == 0)) / np.sum(y_stream == 0)),
        "tpr_at_fpr1": float(np.interp(0.01, fpr_c, tpr_c)),
    }