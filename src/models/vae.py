import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    """Variational Autoencoder for anomaly detection with deterministic inference scoring."""
    
    def __init__(self, input_dim=6, latent_dim=8, hidden_dim=16):
        super(VAE, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)
        self.latent_dim = latent_dim
        
    def encode(self, x):
        h = F.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h = F.relu(self.fc3(z))
        return self.fc4(h)
    
    def forward(self, x, deterministic=False):
        mu, logvar = self.encode(x)
        z = mu if deterministic else self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar, z
    
    def loss_function(self, x_recon, x, mu, logvar, beta_kl=0.5):
        recon = F.mse_loss(x_recon, x, reduction="mean")
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        self.last_recon = recon.detach()
        self.last_kl = kl.detach()
        return recon + beta_kl * kl
    
    def anomaly_score(self, x):
        """Deterministic L2 reconstruction error using encoder mean mu(x)."""
        with torch.no_grad():
            x_recon, _, _, _ = self.forward(x, deterministic=True)
            error = torch.norm(x - x_recon, p=2, dim=1)
        return error