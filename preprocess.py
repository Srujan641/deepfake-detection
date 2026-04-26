import torch
import torchaudio
import torchaudio.transforms as T
import librosa
import numpy as np

def process_audio(file_path, target_sample_rate=16000, max_duration=5.0, augment_audio=False):
    """
    Loads audio, resamples, pads/truncates to max_duration, 
    applies optional augmentations, and computes Mel Spectrogram.
    Returns dictionary with waveform and mel_spectrogram.
    """
    try:
        waveform, sample_rate = torchaudio.load(file_path)
        
        # Convert to mono if necessary
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Resample
        if sample_rate != target_sample_rate:
            resampler = T.Resample(orig_freq=sample_rate, new_freq=target_sample_rate)
            waveform = resampler(waveform)
            
        # Optional augmentations
        if augment_audio:
            # Random volume scaling
            if torch.rand(1).item() > 0.5:
                waveform = waveform * torch.FloatTensor(1).uniform_(0.5, 2.0)
            # Additive White Gaussian Noise
            if torch.rand(1).item() > 0.5:
                noise = torch.randn_like(waveform) * 0.015
                waveform = waveform + noise
        
        # Pad or truncate
        target_length = int(target_sample_rate * max_duration)
        if waveform.shape[1] > target_length:
            waveform = waveform[:, :target_length]
        else:
            padding = target_length - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
            
        # Extract Mel Spectrogram
        mel_spectrogram_transform = T.MelSpectrogram(
            sample_rate=target_sample_rate,
            n_fft=1024,
            hop_length=512,
            n_mels=64
        )
        mel_spec = mel_spectrogram_transform(waveform)
        
        # Log scale
        mel_spec = torchaudio.transforms.AmplitudeToDB()(mel_spec)
        
        return {
            'waveform': waveform.squeeze(0), # (T,)
            'mel_spec': mel_spec.squeeze(0)  # (n_mels, time)
        }
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        # Return zeros in case of failure
        target_length = int(target_sample_rate * max_duration)
        return {
            'waveform': torch.zeros(target_length),
            'mel_spec': torch.zeros(64, target_length // 512 + 1)
        }

def get_explainability_features(file_path):
    """
    Uses librosa to extract heuristic features that typically
    differentiate real vs AI-generated audio (pitch artifacts, noise).
    Used for inference explainability.
    """
    y, sr = librosa.load(file_path, sr=16000)
    
    # 1. Pitch variation / unnatural transitions
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
    f0 = f0[~np.isnan(f0)]
    pitch_std = np.std(f0) if len(f0) > 0 else 0
    pitch_mean = np.mean(f0) if len(f0) > 0 else 0
    
    # 2. Spectral Flatness (indicates noise / synthesis artifacts)
    flatness = librosa.feature.spectral_flatness(y=y)
    mean_flatness = np.mean(flatness)
    
    # 3. High frequency content (Phase issues / synthetic artifacts often show here)
    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)
    mean_zcr = np.mean(zcr)

    return {
        'pitch_std': float(pitch_std),
        'pitch_mean': float(pitch_mean),
        'spectral_flatness': float(mean_flatness),
        'zero_crossing_rate': float(mean_zcr)
    }
