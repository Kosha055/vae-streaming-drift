import numpy as np

class DetectorDriftSimulator:
    """Simulate detector degradation and drift"""
    
    def __init__(self, X, scenario='no_drift'):
        self.X_original = X.copy()
        self.scenario = scenario
        
    def apply_gain_drift(self, drift_rate=0.05):
        """Linear gain increase over time"""
        n_samples = len(self.X_original)
        X_drifted = self.X_original.copy()
        
        for i in range(n_samples):
            # Gain increases from 1.0 to (1 + drift_rate)
            gain = 1.0 + (drift_rate * i / n_samples)
            X_drifted[i, 3] *= gain  # Scale energy dimension
        
        return X_drifted
    
    def apply_noise_growth(self, noise_increase=0.10):
        """Electronic noise grows over time"""
        n_samples = len(self.X_original)
        X_drifted = self.X_original.copy()
        
        for i in range(n_samples):
            # Noise increases gradually
            noise_factor = 1.0 + (noise_increase * i / n_samples)
            noise = np.random.randn(X_drifted.shape[1]) * noise_factor * 0.1
            X_drifted[i] += noise
        
        return X_drifted
    
    def apply_mixed_drift(self, gain_rate=0.05, noise_increase=0.10):
        """Combined gain drift and noise growth"""
        X_drift = self.apply_gain_drift(gain_rate)
        
        n_samples = len(X_drift)
        for i in range(n_samples):
            noise_factor = 1.0 + (noise_increase * i / n_samples)
            noise = np.random.randn(X_drift.shape[1]) * noise_factor * 0.1
            X_drift[i] += noise
        
        return X_drift
    
    def get_drifted_data(self):
        """Return drifted data based on scenario"""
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