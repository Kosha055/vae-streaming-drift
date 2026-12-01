import numpy as np

class DetectorDriftSimulator:
    """Simulate detector degradation on RAW physical features prior to StandardScaler."""
    def __init__(self, X_raw, scenario='no_drift', seed=42):
        self.X_original = X_raw.copy()
        self.scenario = scenario
        self.rng = np.random.default_rng(seed)
        
    def apply_gain_drift(self, drift_rate=0.05):
        """Linear gain ramp across detector channels matching Eq. (6)."""
        T = len(self.X_original)
        t_frac = (np.arange(T) / T)[:, None]
        return self.X_original * (1.0 + drift_rate * t_frac)
    
    def apply_noise_growth(self, noise_increase=0.10, base_noise_ratio=0.25):
        """Electronic noise growth scaled to baseline feature std matching Eq. (7)."""
        T = len(self.X_original)
        t_frac = (np.arange(T) / T)[:, None]
        feat_std = np.std(self.X_original, axis=0, keepdims=True)
        eps = self.rng.normal(0.0, base_noise_ratio * feat_std, size=self.X_original.shape)
        return self.X_original + eps * (1.0 + noise_increase * t_frac)
    
    def apply_mixed_drift(self, gain_rate=0.05, noise_increase=0.10, base_noise_ratio=0.25):
        """Combined gain drift and noise growth matching Eq. (8)."""
        T = len(self.X_original)
        t_frac = (np.arange(T) / T)[:, None]
        feat_std = np.std(self.X_original, axis=0, keepdims=True)
        eps = self.rng.normal(0.0, base_noise_ratio * feat_std, size=self.X_original.shape)
        return self.X_original * (1.0 + gain_rate * t_frac) + eps * (1.0 + noise_increase * t_frac)
    
    def get_drifted_data(self):
        if self.scenario == 'no_drift':
            return self.X_original.copy()
        elif self.scenario == 'gain_drift':
            return self.apply_gain_drift(drift_rate=0.05)
        elif self.scenario == 'noise_growth':
            return self.apply_noise_growth(noise_increase=0.10)
        elif self.scenario == 'mixed_drift':
            return self.apply_mixed_drift(gain_rate=0.05, noise_increase=0.10)
        else:
            raise ValueError(f"Unknown scenario: {self.scenario}")