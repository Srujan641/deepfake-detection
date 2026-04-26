import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
from tqdm import tqdm

from model import AudioDeepfakeModel
from data_loader import prepare_dataloaders
from train import check_device

def evaluate_model(data_dir, model_path="models/best_model.pth", batch_size=16):
    device = check_device()
    print(f"Using device: {device}")

    _, _, test_loader, _ = prepare_dataloaders(data_dir, batch_size=batch_size, subset_fraction=0.16)
    
    model = AudioDeepfakeModel().to(device)
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from {model_path}")
    else:
        print(f"Model path {model_path} not found. Evaluating with random weights for demo.")

    model.eval()
    all_preds = []
    all_labels = []

    print("Evaluating on test set...")
    with torch.no_grad():
        for features, labels in tqdm(test_loader, desc="Testing Model"):
            waveform = features['waveform'].to(device)
            mel_spec = features['mel_spec'].to(device)

            logits, _ = model(waveform, mel_spec)
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)

    print("\n--- Evaluation Metrics ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("--------------------------")

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    
    os.makedirs('logs', exist_ok=True)
    plt.savefig('logs/confusion_matrix.png')
    print("Saved confusion matrix plot to logs/confusion_matrix.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default="data", help="Directory where dataset is stored")
    parser.add_argument('--model_path', type=str, default="models/best_model.pth", help="Path to saved model")
    args = parser.parse_args()

    evaluate_model(args.data_dir, args.model_path)
