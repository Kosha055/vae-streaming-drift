import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, auc, precision_recall_curve, f1_score
import pickle
import json

from vae import VAE

def train_vae(train_loader, val_loader, epochs=50, learning_rate=1e-3, device='cpu'):
    """Train baseline VAE"""
    
    model = VAE(input_dim=6, latent_dim=8, hidden_dim=16).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    train_losses = []
    val_losses = []
    
    print("=" * 60)
    print("WEEK 2: BASELINE VAE TRAINING")
    print("=" * 60)
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        for batch_x, _ in train_loader:
            batch_x = batch_x.to(device)
            
            # Forward pass
            x_recon, mu, logvar, _ = model(batch_x)
            loss, recon_loss, kl_loss = model.loss_function(x_recon, batch_x, mu, logvar)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_x, _ in val_loader:
                batch_x = batch_x.to(device)
                x_recon, mu, logvar, _ = model(batch_x)
                loss, _, _ = model.loss_function(x_recon, batch_x, mu, logvar)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
    
    return model, train_losses, val_losses

def evaluate_vae(model, test_loader, test_labels, device='cpu', threshold_percentile=90):
    """Evaluate VAE on test set"""
    
    model.eval()
    all_errors = []
    all_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            
            # Compute reconstruction error
            errors = model.anomaly_score(batch_x)
            all_errors.append(errors.cpu().numpy())
            all_labels.append(batch_y.numpy())
    
    all_errors = np.concatenate(all_errors)
    all_labels = np.concatenate(all_labels)
    
    # Set threshold
    threshold = np.percentile(all_errors, threshold_percentile)
    
    # Predictions
    predictions = (all_errors > threshold).astype(int)
    
    # Metrics
    roc_auc = roc_auc_score(all_labels, all_errors)
    f1 = f1_score(all_labels, predictions)
    
    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(all_labels, all_errors)
    pr_auc = auc(recall, precision)
    
    metrics = {
        'ROC-AUC': roc_auc,
        'PR-AUC': pr_auc,
        'F1-Score': f1,
        'Threshold': threshold,
        'Mean Error (Normal)': all_errors[all_labels == 0].mean(),
        'Mean Error (Anomaly)': all_errors[all_labels == 1].mean(),
    }
    
    return metrics, all_errors, all_labels, predictions

def plot_evaluation(all_errors, all_labels, predictions, save_path='results/plots/02_baseline_evaluation.png'):
    """Create 4-panel evaluation plot"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Panel 1: Reconstruction Error Distribution
    axes[0, 0].hist(all_errors[all_labels == 0], bins=50, alpha=0.6, label='Normal')
    axes[0, 0].hist(all_errors[all_labels == 1], bins=30, alpha=0.6, label='Anomaly')
    axes[0, 0].set_xlabel('Reconstruction Error')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Reconstruction Error Distribution')
    axes[0, 0].legend()
    
    # Panel 2: ROC Curve
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(all_labels, all_errors)
    axes[0, 1].plot(fpr, tpr, linewidth=2)
    axes[0, 1].plot([0, 1], [0, 1], 'k--', label='Random')
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curve')
    axes[0, 1].legend()
    
    # Panel 3: Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(all_labels, all_errors)
    axes[1, 0].plot(recall, precision, linewidth=2)
    axes[1, 0].set_xlabel('Recall')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_title('Precision-Recall Curve')
    
    # Panel 4: Confusion Matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(all_labels, predictions)
    im = axes[1, 1].imshow(cm, cmap='Blues')
    axes[1, 1].set_xlabel('Predicted')
    axes[1, 1].set_ylabel('Actual')
    axes[1, 1].set_title('Confusion Matrix')
    axes[1, 1].set_xticks([0, 1])
    axes[1, 1].set_yticks([0, 1])
    axes[1, 1].set_xticklabels(['Normal', 'Anomaly'])
    axes[1, 1].set_yticklabels(['Normal', 'Anomaly'])
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            axes[1, 1].text(j, i, str(cm[i, j]), ha='center', va='center', color='black')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✓ Evaluation plot saved to {save_path}")