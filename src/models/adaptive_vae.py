import torch
import torch.nn as nn
import numpy as np

class AdaptiveVAE(nn.Module):
    """VAE with online weight updates"""
    
    def __init__(self, input_dim=6, latent_dim=8, hidden_dim=16):
        super(AdaptiveVAE, self).__init__()
        
        # Same as baseline VAE
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)
        
        self.latent_dim = latent_dim
    
    def encode(self, x):
        h = torch.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z):
        h = torch.relu(self.fc3(z))
        x_recon = self.fc4(h)
        return x_recon
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar, z
    
    def loss_function(self, x_recon, x, mu, logvar):
        recon_loss = torch.nn.functional.mse_loss(x_recon, x, reduction='mean')
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + kl_loss, recon_loss, kl_loss
    
    def anomaly_score(self, x):
        with torch.no_grad():
            x_recon, _, _, _ = self.forward(x)
            error = torch.norm(x - x_recon, dim=1)
        return error

class DynamicAnomalyThreshold:
    """EMA-based adaptive threshold"""
    
    def __init__(self, initial_threshold, beta=0.05):
        self.threshold = initial_threshold
        self.beta = beta
    
    def update(self, recent_errors, percentile=90):
        """Update threshold using EMA"""
        new_threshold = np.percentile(recent_errors, percentile)
        self.threshold = (1 - self.beta) * self.threshold + self.beta * new_threshold
        return self.threshold
    
    def get_threshold(self):
        return self.threshold

class StreamingAnomalyDetector:
    """Online adaptive anomaly detector"""
    
    def __init__(self, model, initial_threshold, learning_rate=1e-5, device='cpu'):
        self.model = model.to(device)
        self.threshold_tracker = DynamicAnomalyThreshold(initial_threshold)
        self.learning_rate = learning_rate
        self.device = device
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        self.event_buffer = []
        self.error_buffer = []
        self.update_frequency = 100
    
    def process_event(self, x):
        """Process single event and return anomaly flag"""
        x_tensor = torch.FloatTensor(x).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            error = self.model.anomaly_score(x_tensor).item()
        
        # Check anomaly
        anomaly_flag = error > self.threshold_tracker.get_threshold()
        
        # Buffer for adaptation
        self.event_buffer.append(x)
        self.error_buffer.append(error)
        
        # Periodic update
        if len(self.event_buffer) >= self.update_frequency:
            self._perform_adaptation()
        
        return anomaly_flag, error
    
    def _perform_adaptation(self):
        """Update model and threshold"""
        # Update threshold
        self.threshold_tracker.update(np.array(self.error_buffer), percentile=90)
        
        # Update model weights
        X_batch = torch.FloatTensor(np.array(self.event_buffer)).to(self.device)
        
        self.model.train()
        x_recon, mu, logvar, _ = self.model(X_batch)
        loss, _, _ = self.model.loss_function(x_recon, X_batch, mu, logvar)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Clear buffers
        self.event_buffer = []
        self.error_buffer = []