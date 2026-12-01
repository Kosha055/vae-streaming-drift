import numpy as np

class DetectorDriftSimulator:
    """
    Applies physically realistic detector degradation to RAW physical features
    prior to StandardScaler normalization.
    """
    # Channel-specific sensitivities across [x, y, z, energy, time, multiplicity]
    CHANNEL_GAIN_WEIGHTS = np.array([0.4, 0.4, 0.5, 1.4, 0.2, 1.1], dtype=np.float32)
    CHANNEL_PEDESTAL_WEIGHTS = np.array([0.10, -0.10, 0.15, 0.35, 0.20, 0.15], dtype=np.float32)

    def __init__(self, X_raw, scenario="no_drift", seed=42):
        self.X_original = X_raw.astype(np.float32).copy()
        self.scenario = scenario
        self.rng = np.random.default_rng(seed)

    def _base_profile(self, T):
        t_frac = (np.arange(T, dtype=np.float32) / max(T, 1))[:, None]
        feat_std = np.std(self.X_original, axis=0, keepdims=True)
        eps = self.rng.normal(0.0, 0.25 * feat_std, size=self.X_original.shape).astype(np.float32)
        return t_frac, feat_std, eps

    def apply_gain_drift(self, drift_rate=0.05):
        T = len(self.X_original)
        t_frac, feat_std, _ = self._base_profile(T)
        gain = 1.0 + drift_rate * t_frac * self.CHANNEL_GAIN_WEIGHTS[None, :]
        pedestal = drift_rate * t_frac * feat_std * self.CHANNEL_PEDESTAL_WEIGHTS[None, :]
        return self.X_original * gain + pedestal

    def apply_noise_growth(self, noise_increase=0.10):
        T = len(self.X_original)
        t_frac, _, eps = self._base_profile(T)
        return self.X_original + eps * (1.0 + noise_increase * t_frac)

    def apply_mixed_drift(self, gain_rate=0.05, noise_increase=0.10):
        T = len(self.X_original)
        t_frac, feat_std, eps = self._base_profile(T)
        gain = 1.0 + gain_rate * t_frac * self.CHANNEL_GAIN_WEIGHTS[None, :]
        pedestal = gain_rate * t_frac * feat_std * self.CHANNEL_PEDESTAL_WEIGHTS[None, :]
        return self.X_original * gain + pedestal + eps * (1.0 + noise_increase * t_frac)

    def apply_abrupt_drift(self, gain_step=0.08, noise_step=0.15):
        """Step-change hardware shift at t = T // 2."""
        T = len(self.X_original)
        _, feat_std, eps = self._base_profile(T)
        step = (np.arange(T) >= (T // 2)).astype(np.float32)[:, None]
        gain = 1.0 + gain_step * step * self.CHANNEL_GAIN_WEIGHTS[None, :]
        pedestal = gain_step * step * feat_std * self.CHANNEL_PEDESTAL_WEIGHTS[None, :]
        return self.X_original * gain + pedestal + eps * (1.0 + noise_step * step)

    def apply_recurring_drift(self, gain_amp=0.05, noise_amp=0.10, cycles=2.0):
        """Sinusoidal diurnal/operational drift cycle."""
        T = len(self.X_original)
        t_frac, feat_std, eps = self._base_profile(T)
        wave = 0.5 * (1.0 - np.cos(2.0 * np.pi * cycles * t_frac))
        gain = 1.0 + gain_amp * wave * self.CHANNEL_GAIN_WEIGHTS[None, :]
        pedestal = gain_amp * wave * feat_std * self.CHANNEL_PEDESTAL_WEIGHTS[None, :]
        return self.X_original * gain + pedestal + eps * (1.0 + noise_amp * wave)

    def get_drifted_data(self):
        if self.scenario == "no_drift":
            return self.X_original.copy()
        elif self.scenario == "gain_drift":
            return self.apply_gain_drift(drift_rate=0.05)
        elif self.scenario == "noise_growth":
            return self.apply_noise_growth(noise_increase=0.10)
        elif self.scenario == "mixed_drift":
            return self.apply_mixed_drift(gain_rate=0.05, noise_increase=0.10)
        elif self.scenario == "abrupt":
            return self.apply_abrupt_drift(gain_step=0.08, noise_step=0.15)
        elif self.scenario == "recurring":
            return self.apply_recurring_drift(gain_amp=0.05, noise_amp=0.10)
        else:
            raise ValueError(f"Unknown scenario: {self.scenario}")