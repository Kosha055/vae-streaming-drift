import torch
import numpy as np
from vae import VAE

class DynamicAnomalyThreshold:
    """EMA-based adaptive percentile threshold."""
    def __init__(self, initial_threshold, beta=0.05):
        self.threshold = float(initial_threshold)
        self.beta = beta
    
    def update(self, recent_errors, percentile=90):
        new_threshold = float(np.percentile(recent_errors, percentile))
        self.threshold = (1.0 - self.beta) * self.threshold + self.beta * new_threshold
        return self.threshold
    
    def get_threshold(self):
        return self.threshold


class StreamingAnomalyDetector:
    """Online adaptive anomaly detector matching Eq. (3) and Algorithm 1."""
    def __init__(self, model, initial_threshold, learning_rate=1e-4, beta=0.05,
                 update_weights=True, update_threshold=True, filter_flagged=True, device='cpu'):
        self.model = model.to(device)
        self.threshold_tracker = DynamicAnomalyThreshold(initial_threshold, beta=beta)
        self.learning_rate = learning_rate
        self.update_weights = update_weights
        self.update_threshold = update_threshold
        self.filter_flagged = filter_flagged
        self.device = device
        # Plain SGD matches Eq. (3): theta_t = theta_{t-1} - alpha * grad(L)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate)
        
        self.event_buffer = []
        self.error_buffer = []
        self.update_frequency = 100
    
    def process_event(self, x):
        x_tensor = torch.FloatTensor(x).unsqueeze(0).to(self.device)
        error = self.model.anomaly_score(x_tensor).item()
        current_tau = self.threshold_tracker.get_threshold()
        anomaly_flag = error > current_tau
        
        self.event_buffer.append(x)
        self.error_buffer.append(error)
        
        if len(self.event_buffer) >= self.update_frequency:
            self._perform_adaptation()
        
        return anomaly_flag, error, current_tau
    
    def _perform_adaptation(self):
        errors_arr = np.array(self.error_buffer)
        events_arr = np.array(self.event_buffer)
        current_tau = self.threshold_tracker.get_threshold()

        # 1. Update weights using clean (unflagged) buffered events to prevent poisoning
        if self.update_weights:
            if self.filter_flagged:
                clean_mask = errors_arr <= current_tau
                train_events = events_arr[clean_mask] if np.sum(clean_mask) >= 10 else events_arr
            else:
                train_events = events_arr

            X_batch = torch.FloatTensor(train_events).to(self.device)
            self.model.train()
            x_recon, mu, logvar, _ = self.model(X_batch, deterministic=False)
            loss, _, _ = self.model.loss_function(x_recon, X_batch, mu, logvar)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.model.eval()

        # 2. Update EMA threshold
        if self.update_threshold:
            self.threshold_tracker.update(errors_arr, percentile=90)
        
        self.event_buffer = []
        self.error_buffer = []