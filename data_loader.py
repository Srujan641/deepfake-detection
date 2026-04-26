import os
import glob
import subprocess
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from preprocess import process_audio

class AudioDataset(Dataset):
    def __init__(self, file_paths, labels, target_sample_rate=16000, max_duration=5.0, augment=False):
        self.file_paths = file_paths
        self.labels = labels
        self.target_sample_rate = target_sample_rate
        self.max_duration = max_duration
        self.augment = augment

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]
        
        # Audio is processed in the preprocess module
        features = process_audio(file_path, self.target_sample_rate, self.max_duration, augment_audio=self.augment)
        
        return features, torch.tensor(label, dtype=torch.long)

def download_dataset(data_dir, dataset_name="mohammedabdeldayem/the-fake-or-real-dataset"):
    """
    Downloads and extracts the dataset using Kaggle API.
    Ensure kaggle.json is configured properly.
    """
    # Create dir if not exists
    os.makedirs(data_dir, exist_ok=True)
    
    # Check if data already seems to exist (simple check by seeing if subdirs are there)
    # The actual folder structure might be: data_dir/for-2seconds or similar
    existing_files = os.listdir(data_dir)
    if any(os.path.isdir(os.path.join(data_dir, f)) for f in existing_files):
        print(f"Dataset already appears to be present in {data_dir}. Skipping download.")
        return

    print(f"Downloading dataset '{dataset_name}' to {data_dir}. This might take a while...")
    try:
        # Requires kaggle CLI
        subprocess.run(["kaggle", "datasets", "download", "-d", dataset_name, "-p", data_dir, "--unzip"], check=True)
        print("Download and extraction completed.")
    except Exception as e:
        print(f"Failed to download dataset. Ensure kaggle API is set up: {e}")

def prepare_dataloaders(data_dir, batch_size=32, subset_fraction=1.0):
    """
    Scans the data_dir for 'real' and 'fake' folders, splits them, and creates DataLoaders.
    The dataset structure typically has 'for-2seconds/training/fake', etc. 
    We will just aggressively search for anything with 'fake' and 'real' in the path.
    """
    print(f"Scanning {data_dir} for audio files...")
    all_files = glob.glob(os.path.join(data_dir, '**', '*.wav'), recursive=True)
    
    file_paths = []
    labels = []
    
    for f in all_files:
        # Simple heuristic: if 'fake' is in the path, it's fake. If 'real', it's real.
        f_lower = f.lower()
        if 'fake' in f_lower:
            file_paths.append(f)
            labels.append(1) # Fake = 1
        elif 'real' in f_lower:
            file_paths.append(f)
            labels.append(0) # Real = 0
            
    assert len(file_paths) > 0, f"No valid .wav files found in {data_dir}"

    print(f"Found {len(file_paths)} audio files.")
    
    # Take a subset if requested
    if subset_fraction < 1.0:
        subset_size = int(len(file_paths) * subset_fraction)
        print(f"Using {subset_fraction*100}% subset = {subset_size} samples.")
        
        # We use train_test_split just to uniformly subsample while maintaining class balance
        file_paths, _, labels, _ = train_test_split(
            file_paths, labels, train_size=subset_size, stratify=labels, random_state=42
        )

    # Train/Val/Test Split: 70/15/15
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        file_paths, labels, test_size=0.3, stratify=labels, random_state=42
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.5, stratify=temp_labels, random_state=42
    )

    print(f"Train: {len(train_paths)}, Val: {len(val_paths)}, Test: {len(test_paths)}")

    train_ds = AudioDataset(train_paths, train_labels, augment=True)
    val_ds = AudioDataset(val_paths, val_labels, augment=False)
    test_ds = AudioDataset(test_paths, test_labels, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, test_ds
