import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, roc_curve

torch.set_num_threads(1)

TRAIN_CONFIG = {
    "epochs": 80,
    "batch_size": 512,
    "lr": 3e-3,
    "beta_kl": 0.5,
}

class VAE(nn.Module):
    def __init__(self, input_dim=6, latent_dim=8, hidden_dim=16):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        h = F.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z):
        return self.fc4(F.relu(self.fc3(z)))

    def forward(self, x, deterministic=False):
        mu, logvar = self.encode(x)
        z = mu if deterministic else self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z

    def loss_function(self, x_recon, x, mu, logvar, beta_kl=0.5):
        recon_loss = F.mse_loss(x_recon, x, reduction="mean")
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + beta_kl * kl_loss

    @torch.no_grad()
    def anomaly_score(self, x):
        x_recon, _, _, _ = self.forward(x, deterministic=True)
        return torch.norm(x - x_recon, p=2, dim=1)


def train_vae(X_train_scaled, seed=42, epochs=None, batch_size=None, lr=None):
    """Canonical training routine shared across scripts and notebooks."""
    epochs = epochs or TRAIN_CONFIG["epochs"]
    batch_size = batch_size or TRAIN_CONFIG["batch_size"]
    lr = lr or TRAIN_CONFIG["lr"]

    torch.manual_seed(seed)
    model = VAE(input_dim=X_train_scaled.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    n_samples = len(X_tensor)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            bx = X_tensor[perm[i:i+batch_size]]
            x_recon, mu, logvar, _ = model(bx, deterministic=False)
            loss = model.loss_function(x_recon, bx, mu, logvar, beta_kl=TRAIN_CONFIG["beta_kl"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def clean_fpr(model, X_clean_normal, tau):
    s = model.anomaly_score(torch.tensor(X_clean_normal, dtype=torch.float32)).numpy()
    return float(np.mean(s > tau))


def evaluate_stream(base_model, X_stream_scaled, y_stream, tau_0,
                    X_clean_holdout=None, seed=42,
                    update_weights=True, update_threshold=True,
                    lr=1e-4, N=100, beta=0.05, pct=90, filter_flagged=True):
    """
    Evaluates streaming detection with exact weight-delta diagnostics, operating-point
    TPR@FPR, 500-event windowed FPR, clean-baseline forgetting curve, and latency timers.
    """
    torch.manual_seed(seed)
    model = copy.deepcopy(base_model)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    tau = float(tau_0)

    w0 = torch.cat([p.detach().flatten() for p in base_model.parameters()])
    X_tensor = torch.tensor(X_stream_scaled, dtype=torch.float32)
    T = len(X_tensor)

    scores_list, flags_list, taus_list = [], [], []
    clean_fpr_curve = []
    score_times, update_times = [], []

    for start in range(0, T, N):
        bx_t = X_tensor[start:start+N]

        t0 = time.perf_counter()
        bs = model.anomaly_score(bx_t).numpy()
        score_times.append((time.perf_counter() - t0) / len(bx_t))

        b_flags = (bs > tau).astype(int)
        scores_list.append(bs)
        flags_list.append(b_flags)
        taus_list.append(np.full(len(bs), tau))

        if len(bs) == N:
            t_u0 = time.perf_counter()
            if update_weights:
                if filter_flagged:
                    clean_mask = bs <= tau
                    train_t = bx_t[clean_mask] if np.sum(clean_mask) >= 10 else bx_t
                else:
                    train_t = bx_t
                model.train()
                x_recon, mu, logvar, _ = model(train_t, deterministic=False)
                loss = model.loss_function(x_recon, train_t, mu, logvar)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                model.eval()

            if update_threshold:
                tau = (1.0 - beta) * tau + beta * float(np.percentile(bs, pct))
            update_times.append(time.perf_counter() - t_u0)

            if X_clean_holdout is not None:
                clean_fpr_curve.append(clean_fpr(model, X_clean_holdout, tau))

    w1 = torch.cat([p.detach().flatten() for p in model.parameters()])
    weight_delta_norm = float((w1 - w0).norm().item())
    weight_rel_change = float(((w1 - w0).norm() / (w0.norm() + 1e-12)).item())

    scores = np.concatenate(scores_list)
    flags = np.concatenate(flags_list)

    fpr = float(np.sum((flags == 1) & (y_stream == 0)) / np.sum(y_stream == 0))
    tpr = float(np.sum((flags == 1) & (y_stream == 1)) / np.sum(y_stream == 1))
    fpr_c, tpr_c, _ = roc_curve(y_stream, scores)

    win = 500
    fpr_windows = [
        float(np.mean(flags[i:i+win][y_stream[i:i+win] == 0]))
        for i in range(0, len(flags) - win + 1, win)
    ]

    # Detection delay for abrupt change at T // 2
    cp = T // 2
    pre_fpr = max(float(np.mean(flags[:cp][y_stream[:cp] == 0])), 1e-4)
    delay = None
    for t_idx in range(cp + win, T):
        w_fpr = float(np.mean(flags[t_idx-win:t_idx][y_stream[t_idx-win:t_idx] == 0]))
        if w_fpr > 2.0 * pre_fpr:
            delay = int(t_idx - cp)
            break

    return {
        "roc_auc": float(roc_auc_score(y_stream, scores)),
        "pr_auc": float(average_precision_score(y_stream, scores)),
        "f1": float(f1_score(y_stream, flags)),
        "acc": float(accuracy_score(y_stream, flags)),
        "fpr": fpr,
        "tpr": tpr,
        "flag_rate": float(np.mean(flags)),
        "tpr_at_fpr1": float(np.interp(0.01, fpr_c, tpr_c)),
        "tpr_at_fpr5": float(np.interp(0.05, fpr_c, tpr_c)),
        "fpr_windows": fpr_windows,
        "clean_fpr_start": float(clean_fpr_curve[0]) if clean_fpr_curve else 0.0,
        "clean_fpr_end": float(clean_fpr_curve[-1]) if clean_fpr_curve else 0.0,
        "weight_delta_norm": weight_delta_norm,
        "weight_rel_change": weight_rel_change,
        "score_ms_per_event": float(np.mean(score_times) * 1000.0),
        "update_ms_per_block": float(np.mean(update_times) * 1000.0) if update_times else 0.0,
        "abrupt_delay": delay,
        "scores": scores,
        "flags": flags,
        "taus": np.concatenate(taus_list),
    }