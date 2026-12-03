import os
import sys
import json
import platform
import subprocess
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.abspath("src/simulator"))
sys.path.insert(0, os.path.abspath("src/models"))

from generator import generate_raw_dataset
from drift_simulator import DetectorDriftSimulator
from train import train_vae, evaluate_stream, TRAIN_CONFIG
from baselines import run_periodic_retrain, run_adwin_retrain, run_memstream

os.makedirs("results/metrics", exist_ok=True)
os.makedirs("results/plots", exist_ok=True)
import numpy as np
from scipy.stats import wilcoxon

def paired_wilcoxon(a, b):
    """Two-sided paired Wilcoxon test that keeps zero differences (Pratt method)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.all(d == 0):
        return 1.0, "all differences zero"
    res = wilcoxon(a, b, zero_method="pratt", alternative="two-sided")
    note = "exact" if (d.size <= 50 and np.all(d != 0)) else "normal approximation"
    return float(res.pvalue), note


def save_environment_info():
    info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "processor": platform.processor() or "CPU",
        "torch": torch.__version__,
        "numpy": np.__version__,
        "train_config": TRAIN_CONFIG,
    }
    with open("results/metrics/environment.json", "w") as f:
        json.dump(info, f, indent=2)
    return info


def fmt(vals):
    return f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"


def run_reproduce(n_seeds=30):
    env_info = save_environment_info()
    lrs = [1e-6, 1e-5, 1e-4, 1e-3]
    val_lr_aucs = {lr: [] for lr in lrs}
    val_lr_wdelta = {lr: [] for lr in lrs}

    scenarios = ["no_drift", "gain_drift", "noise_growth", "mixed_drift", "abrupt", "recurring"]
    static_res = {sc: [] for sc in scenarios}
    adapt_res = {sc: [] for sc in scenarios}

    ablation_keys = ["no_adapt", "thresh_only", "vae_only", "combined"]
    ablation_res = {k: [] for k in ablation_keys}

    baseline_comp = {"periodic": [], "adwin": [], "memstream": [], "oracle": []}
    sep05_res = {"static": [], "adapt": []}
    long_stream_res = {"static": [], "adapt": []}

    iforest_aucs = []
    sample_traj = None

    for seed in range(n_seeds):
        X_tr, X_clean_hold, X_val, y_val, X_te, y_te = generate_raw_dataset(seed=seed, separation=1.0)
        scaler = StandardScaler().fit(X_tr)
        X_tr_s = scaler.transform(X_tr)
        X_clean_s = scaler.transform(X_clean_hold)
        X_val_s = scaler.transform(X_val)
        X_te_s = scaler.transform(X_te)

        # Isolation Forest sanity check
        ifo = IsolationForest(n_estimators=50, contamination=0.10, random_state=seed).fit(X_tr_s)
        iforest_aucs.append(roc_auc_score(y_te, -ifo.score_samples(X_te_s)))

        # Canonical VAE training
        vae = train_vae(X_tr_s, seed=seed)
        tau_0 = float(np.percentile(vae.anomaly_score(torch.tensor(X_val_s)).numpy(), 90))

        # Validation-only LR sweep + weight-delta diagnostic
        X_val_mix_s = scaler.transform(DetectorDriftSimulator(X_val, "mixed_drift", seed=seed+100).get_drifted_data())
        for lr in lrs:
            rv = evaluate_stream(vae, X_val_mix_s, y_val, tau_0, seed=seed, update_weights=True, update_threshold=True, lr=lr)
            val_lr_aucs[lr].append(rv["roc_auc"])
            val_lr_wdelta[lr].append(rv["weight_rel_change"])

        # All 6 drift scenarios (Static vs Adaptive)
        for idx_sc, sc in enumerate(scenarios):
            X_sc_s = scaler.transform(DetectorDriftSimulator(X_te, sc, seed=seed+200+idx_sc).get_drifted_data())
            r_st = evaluate_stream(vae, X_sc_s, y_te, tau_0, X_clean_s, seed=seed, update_weights=False, update_threshold=False)
            r_ad = evaluate_stream(vae, X_sc_s, y_te, tau_0, X_clean_s, seed=seed, update_weights=True, update_threshold=True, lr=1e-4)
            static_res[sc].append(r_st)
            adapt_res[sc].append(r_ad)

            if sc == "mixed_drift":
                ablation_res["no_adapt"].append(r_st)
                ablation_res["thresh_only"].append(
                    evaluate_stream(vae, X_sc_s, y_te, tau_0, X_clean_s, seed=seed, update_weights=False, update_threshold=True)
                )
                ablation_res["vae_only"].append(
                    evaluate_stream(vae, X_sc_s, y_te, tau_0, X_clean_s, seed=seed, update_weights=True, update_threshold=False, lr=1e-4)
                )
                ablation_res["combined"].append(r_ad)

                if seed == 0:
                    sample_traj = (y_te, r_st, r_ad)

                # Retraining & Streaming Baselines on Mixed Drift (first 10 seeds for tractable runtime)
                if seed < 10:
                    baseline_comp["periodic"].append(run_periodic_retrain(vae, X_sc_s, y_te, tau_0, seed=seed))
                    baseline_comp["adwin"].append(run_adwin_retrain(vae, X_sc_s, y_te, tau_0, seed=seed))
                    baseline_comp["memstream"].append(run_memstream(X_tr_s, X_sc_s, y_te))

                    # Oracle: trained directly on drifted training distribution
                    X_tr_drifted_s = scaler.transform(DetectorDriftSimulator(X_tr, "mixed_drift", seed=seed+900).get_drifted_data())
                    oracle_vae = train_vae(X_tr_drifted_s, seed=seed)
                    tau_or = float(np.percentile(oracle_vae.anomaly_score(torch.tensor(X_val_mix_s)).numpy(), 90))
                    baseline_comp["oracle"].append(
                        evaluate_stream(oracle_vae, X_sc_s, y_te, tau_or, seed=seed, update_weights=False, update_threshold=False)
                    )

        # Subtle separation (separation=0.5) check on first 10 seeds
        if seed < 10:
            X_tr05, _, X_val05, _, X_te05, y_te05 = generate_raw_dataset(seed=seed, separation=0.5)
            sc05 = StandardScaler().fit(X_tr05)
            vae05 = train_vae(sc05.transform(X_tr05), seed=seed)
            tau05 = float(np.percentile(vae05.anomaly_score(torch.tensor(sc05.transform(X_val05))).numpy(), 90))
            X_te05_mix = sc05.transform(DetectorDriftSimulator(X_te05, "mixed_drift", seed=seed+500).get_drifted_data())
            sep05_res["static"].append(evaluate_stream(vae05, X_te05_mix, y_te05, tau05, seed=seed, update_weights=False, update_threshold=False))
            sep05_res["adapt"].append(evaluate_stream(vae05, X_te05_mix, y_te05, tau05, seed=seed, update_weights=True, update_threshold=True, lr=1e-4))

        # Long-horizon 100,000-event stream (first 5 seeds)
        if seed < 5:
            _, _, _, _, X_te_long, y_te_long = generate_raw_dataset(seed=seed, separation=1.0, n_test=100000)
            X_long_mix = scaler.transform(DetectorDriftSimulator(X_te_long, "mixed_drift", seed=seed+700).get_drifted_data())
            long_stream_res["static"].append(evaluate_stream(vae, X_long_mix, y_te_long, tau_0, seed=seed, update_weights=False, update_threshold=False))
            long_stream_res["adapt"].append(evaluate_stream(vae, X_long_mix, y_te_long, tau_0, seed=seed, update_weights=True, update_threshold=True, lr=1e-4))

        if (seed + 1) % 5 == 0:
            print(f"Completed seed {seed + 1}/{n_seeds}")

    # Holm-Bonferroni corrected Wilcoxon tests across all drift scenarios
    drift_scs = ["gain_drift", "noise_growth", "mixed_drift", "abrupt", "recurring"]
    raw_p_fpr = [
        float(paired_wilcoxon([r["fpr"] for r in adapt_res[sc]], [r["fpr"] for r in static_res[sc]]).pvalue)
        for sc in drift_scs
    ]
    _, holm_p_fpr, _, _ = multipletests(raw_p_fpr, method="holm")

    summary = {
        "environment": env_info,
        "IsolationForest_Clean_AUC": fmt(iforest_aucs),
        "Baseline_Clean": {
            "ROC_AUC": fmt([r["roc_auc"] for r in static_res["no_drift"]]),
            "PR_AUC": fmt([r["pr_auc"] for r in static_res["no_drift"]]),
            "F1": fmt([r["f1"] for r in static_res["no_drift"]]),
            "FPR": fmt([r["fpr"] for r in static_res["no_drift"]]),
            "TPR": fmt([r["tpr"] for r in static_res["no_drift"]]),
            "TPR_at_FPR1": fmt([r["tpr_at_fpr1"] for r in static_res["no_drift"]]),
            "TPR_at_FPR5": fmt([r["tpr_at_fpr5"] for r in static_res["no_drift"]]),
        },
        "Drift_Scenarios": {
            sc: {
                "Static_AUC": fmt([r["roc_auc"] for r in static_res[sc]]),
                "Adapt_AUC": fmt([r["roc_auc"] for r in adapt_res[sc]]),
                "Static_FPR": fmt([r["fpr"] for r in static_res[sc]]),
                "Adapt_FPR": fmt([r["fpr"] for r in adapt_res[sc]]),
                "Adapt_TPR_at_FPR1": fmt([r["tpr_at_fpr1"] for r in adapt_res[sc]]),
                "FPR_Windows_500_Mean": [round(float(x), 4) for x in np.mean([r["fpr_windows"] for r in adapt_res[sc]], axis=0)],
                "Clean_Holdout_FPR_Start": fmt([r["clean_fpr_start"] for r in adapt_res[sc]]),
                "Clean_Holdout_FPR_End": fmt([r["clean_fpr_end"] for r in adapt_res[sc]]),
                "Weight_Rel_Change": fmt([r["weight_rel_change"] for r in adapt_res[sc]]),
            }
            for sc in scenarios
        },
        "Holm_Bonferroni_FPR_pvalues": dict(zip(drift_scs, [float(p) for p in holm_p_fpr])),
        "Abrupt_Detection_Delay_Events": {
            "Static": fmt([r["abrupt_delay"] for r in static_res["abrupt"] if r["abrupt_delay"] is not None]),
            "Adaptive": fmt([r["abrupt_delay"] for r in adapt_res["abrupt"] if r["abrupt_delay"] is not None]),
        },
        "Ablation_Mixed": {
            k: {
                "AUC": fmt([r["roc_auc"] for r in ablation_res[k]]),
                "FPR": fmt([r["fpr"] for r in ablation_res[k]]),
                "TPR": fmt([r["tpr"] for r in ablation_res[k]]),
                "TPR_at_FPR1": fmt([r["tpr_at_fpr1"] for r in ablation_res[k]]),
                "Weight_Rel_Change": fmt([r["weight_rel_change"] for r in ablation_res[k]]),
            }
            for k in ablation_keys
        },
        "Validation_LR_Sweep": {
            str(lr): {
                "Val_AUC": fmt(val_lr_aucs[lr]),
                "Weight_Rel_Change": fmt(val_lr_wdelta[lr]),
            }
            for lr in lrs
        },
        "Retraining_And_Streaming_Baselines_Mixed": {
            "Periodic_Retrain": {
                "AUC": fmt([r["roc_auc"] for r in baseline_comp["periodic"]]),
                "FPR": fmt([r["fpr"] for r in baseline_comp["periodic"]]),
                "TPR_at_FPR1": fmt([r["tpr_at_fpr1"] for r in baseline_comp["periodic"]]),
                "Sec_Per_Retrain": fmt([r["retrain_sec_per_trigger"] for r in baseline_comp["periodic"]]),
            },
            "ADWIN_Retrain": {
                "AUC": fmt([r["roc_auc"] for r in baseline_comp["adwin"]]),
                "FPR": fmt([r["fpr"] for r in baseline_comp["adwin"]]),
                "TPR_at_FPR1": fmt([r["tpr_at_fpr1"] for r in baseline_comp["adwin"]]),
                "Sec_Per_Retrain": fmt([r["retrain_sec_per_trigger"] for r in baseline_comp["adwin"]]),
            },
            "MemStream": {
                "AUC": fmt([r["roc_auc"] for r in baseline_comp["memstream"]]),
                "FPR": fmt([r["fpr"] for r in baseline_comp["memstream"]]),
                "TPR_at_FPR1": fmt([r["tpr_at_fpr1"] for r in baseline_comp["memstream"]]),
            },
            "Oracle_Drifted_Train": {
                "AUC": fmt([r["roc_auc"] for r in baseline_comp["oracle"]]),
                "FPR": fmt([r["fpr"] for r in baseline_comp["oracle"]]),
                "TPR_at_FPR1": fmt([r["tpr_at_fpr1"] for r in baseline_comp["oracle"]]),
            },
        },
        "Subtle_Separation_0_5_Mixed": {
            "Static_AUC": fmt([r["roc_auc"] for r in sep05_res["static"]]),
            "Adapt_AUC": fmt([r["roc_auc"] for r in sep05_res["adapt"]]),
            "Static_FPR": fmt([r["fpr"] for r in sep05_res["static"]]),
            "Adapt_FPR": fmt([r["fpr"] for r in sep05_res["adapt"]]),
        },
        "Long_Stream_100k_Mixed": {
            "Static_AUC": fmt([r["roc_auc"] for r in long_stream_res["static"]]),
            "Adapt_AUC": fmt([r["roc_auc"] for r in long_stream_res["adapt"]]),
            "Static_FPR": fmt([r["fpr"] for r in long_stream_res["static"]]),
            "Adapt_FPR": fmt([r["fpr"] for r in long_stream_res["adapt"]]),
        },
        "Latency": {
            "Score_ms_per_event": fmt([r["score_ms_per_event"] for r in adapt_res["mixed_drift"]]),
            "Adapt_ms_per_100_block": fmt([r["update_ms_per_block"] for r in adapt_res["mixed_drift"]]),
        },
    }

    with open("results/metrics/multiseed_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

    # Generate sliding-window figure
    y_te, st_mix, cb_mix = sample_traj
    win = 200
    t_idx = np.arange(win, len(y_te))
    auc_st_win = [roc_auc_score(y_te[i-win:i], st_mix["scores"][i-win:i]) for i in t_idx]
    auc_cb_win = [roc_auc_score(y_te[i-win:i], cb_mix["scores"][i-win:i]) for i in t_idx]
    fpr_st_win = [np.mean(st_mix["flags"][i-win:i][y_te[i-win:i] == 0]) for i in t_idx]
    fpr_cb_win = [np.mean(cb_mix["flags"][i-win:i][y_te[i-win:i] == 0]) for i in t_idx]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(t_idx, auc_st_win, label="Static VAE", color="#4C72B0", lw=1.8)
    axes[0].plot(t_idx, auc_cb_win, label="Adaptive VAE", color="#DD8452", lw=1.8)
    axes[0].set_xlabel("Stream Event Index $t$")
    axes[0].set_ylabel("Sliding-Window ROC-AUC ($W=200$)")
    axes[0].set_title("(a) Detection Sensitivity Under Mixed Drift")
    axes[0].legend(frameon=False)

    axes[1].plot(t_idx, fpr_st_win, label="Static Threshold ($\\tau_0$)", color="#4C72B0", lw=1.8)
    axes[1].plot(t_idx, fpr_cb_win, label="Adaptive EMA Threshold ($\\tau_t$)", color="#DD8452", lw=1.8)
    axes[1].axhline(0.10, color="k", ls="--", lw=1, label="Nominal Target FPR (0.10)")
    axes[1].set_xlabel("Stream Event Index $t$")
    axes[1].set_ylabel("Sliding-Window False Positive Rate")
    axes[1].set_title("(b) Alarm-Rate Stability Under Mixed Drift")
    axes[1].legend(frameon=False)

    plt.tight_layout()
    plt.savefig("results/plots/fig_streaming_dynamics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("✓ Saved results/metrics/multiseed_summary.json and results/plots/fig_streaming_dynamics.png")


if __name__ == "__main__":
    run_reproduce(n_seeds=30)