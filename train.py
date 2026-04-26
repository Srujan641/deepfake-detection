import os
import sys
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import logging
from tqdm import tqdm

from data_loader import download_dataset, prepare_dataloaders
from model import AudioDeepfakeModel

# Ensure logs dir exists
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    filename='logs/training.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def log(msg):
    print(msg)
    logging.info(msg)

def check_device(model=None, optimizer=None, epoch=None, f1_score=None):
    """
    Strict constraints for Apple Silicon (MPS).
    If fallback to CPU occurs, training halts, saves checkpoint, and logs.
    """
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    else:
        log("MPS is NOT active! Switched to CPU. Training halted.")
        if model is not None:
            save_checkpoint(model, optimizer, epoch, f1_score, "models/halted_checkpoint.pth")
            log("Checkpoint saved at models/halted_checkpoint.pth. Resume ONLY when MPS is active again.")
        sys.exit(1)

def save_checkpoint(model, optimizer, epoch, f1, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'f1': f1,
    }
    torch.save(checkpoint, filepath)
    log(f"Checkpoint saved: {filepath}")

def load_checkpoint(model, optimizer, filepath):
    if os.path.exists(filepath):
        checkpoint = torch.load(filepath, map_location=check_device())
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        f1 = checkpoint['f1']
        log(f"Resumed from checkpoint: {filepath} (epoch {epoch})")
        return epoch, f1
    return 0, 0.0

def evaluate(model, val_loader, device, criterion):
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for features, labels in tqdm(val_loader, desc="Validating batches", leave=False):
            # Strictly check device periodically or at least rely on the main check
            waveform = features['waveform'].to(device)
            mel_spec = features['mel_spec'].to(device)
            labels = labels.to(device)

            logits, _ = model(waveform, mel_spec)
            loss = criterion(logits, labels)
            val_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_loss /= len(val_loader)
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)
    
    return val_loss, acc, precision, recall, f1

def train_one_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for batch_idx, (features, labels) in enumerate(tqdm(train_loader, desc="Training batches", leave=False)):
        # HARD CONSTRAINT: Check device. While we can't easily catch a mid-operation fallback 
        # seamlessly without checking the tensor devices, verifying `device` variable is 'mps' is the closest proxy.
        if device.type != 'mps':
            check_device(model, optimizer)

        waveform = features['waveform'].to(device)
        mel_spec = features['mel_spec'].to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits, _ = model(waveform, mel_spec)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(train_loader)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)
    
    return avg_loss, f1

def train(data_dir, subset_fraction=0.05, max_epochs=15, patience=3, target_f1=0.85):
    device = check_device()
    log(f"Using device: {device}")

    # Set up data
    download_dataset(data_dir)
    batch_size = 16 # Start small for MPS
    base_lr = 1e-4

    train_loader, val_loader, test_loader, _ = prepare_dataloaders(data_dir, batch_size=batch_size, subset_fraction=subset_fraction)

    model = AudioDeepfakeModel().to(device)
    # L2 Regularization explicitly implemented with weight_decay
    optimizer = optim.Adam(model.parameters(), lr=base_lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_f1 = 0.0
    best_val_loss = float('inf')
    epochs_no_improve = 0
    current_epoch = 0

    checkpoint_path = "models/best_model.pth"
    if os.path.exists(checkpoint_path):
        current_epoch, best_f1 = load_checkpoint(model, optimizer, checkpoint_path)
        log(f"Auto-resuming training from Epoch {current_epoch} to retain learned states.")

    log(f"Starting Phase with {subset_fraction*100}% data. Training for {max_epochs} epochs max.")

    while current_epoch < max_epochs:
        log(f"--- Epoch {current_epoch+1}/{max_epochs} ---")
        
        # Train
        train_loss, train_f1 = train_one_epoch(model, train_loader, optimizer, criterion, device)
        log(f"Train - Loss: {train_loss:.4f}, F1: {train_f1:.4f}")
        
        # Val
        val_loss, acc, val_prec, val_rec, val_f1 = evaluate(model, val_loader, device, criterion)
        log(f"Val - Loss: {val_loss:.4f}, Acc: {acc:.4f}, Prec: {val_prec:.4f}, Rec: {val_rec:.4f}, F1: {val_f1:.4f}")

        # Checkpoint: Save model if F1 improves, but track Early Stopping purely on Val Loss to strictly avoid overfitting
        if val_f1 > best_f1:
            best_f1 = val_f1
            save_checkpoint(model, optimizer, current_epoch, best_f1, "models/best_model.pth")
            log(f"New best F1 score: {best_f1:.4f}. Model saved.")
            
        # Strict Early Stopping based on loss generalization
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            log(f"Validation Loss reached new low: {best_val_loss:.4f}")
        else:
            epochs_no_improve += 1
            log(f"Validation Loss failed to improve for {epochs_no_improve} epochs. (Current: {val_loss:.4f}, Best: {best_val_loss:.4f})")

        if epochs_no_improve >= patience:
            log(f"Early stopping triggered after {patience} epochs with no improvement.")
            
            # Phase 2: Auto Adjustment
            if best_f1 < target_f1:
                log(f"Performance is low (Best F1 {best_f1:.4f} < Target {target_f1}). Auto-adjusting hyperparams.")
                base_lr = base_lr * 0.5 # Reduce LR
                batch_size = max(4, batch_size // 2) # Reduce Batch Size
                log(f"New LR: {base_lr}, New Batch Size: {batch_size}. Retrying Phase...")
                
                optimizer = optim.Adam(model.parameters(), lr=base_lr, weight_decay=1e-5) # add some dropout/weight decay
                train_loader, val_loader, _, _ = prepare_dataloaders(data_dir, batch_size=batch_size, subset_fraction=subset_fraction)
                
                # Reset patience but don't reset best_f1
                epochs_no_improve = 0
            else:
                break
        
        current_epoch += 1

    log(f"Phase completed. Best Val F1: {best_f1:.4f}")
    return best_f1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default="data", help="Directory where dataset is stored")
    parser.add_argument('--subset', type=float, default=0.16, help="Fraction of dataset to use for training phase (0.0 to 1.0)")
    parser.add_argument('--dummy', action='store_true', help="Run setup check without long training")
    args = parser.parse_args()
    
    if args.dummy:
        print("Running dummy check...")
        _ = check_device()
        print("MPS setup is correct and strict constraint passed. Ending dummy run.")
        sys.exit(0)

    # Example Scaling (Phase 1 -> Phase 3)
    phases = [args.subset, min(1.0, args.subset * 4), min(1.0, args.subset * 10)]
    
    for idx, fraction in enumerate(phases):
        if fraction > 1.0: fraction = 1.0
        log(f"==== STARTING SCALING PHASE {idx+1} WITH {fraction * 100}% DATA ====")
        best_f1 = train(args.data_dir, subset_fraction=fraction, max_epochs=2, patience=3)
        if best_f1 > 0.90:
            log("Reached High F1 score. Stopping scaling early.")
            break
