import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WavLMModel, WavLMConfig

class MelCNN(nn.Module):
    def __init__(self):
        super(MelCNN, self).__init__()
        # Input shape: (Batch, 1, 64, Time)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Global Average Pool to bypass MPS AdaptiveAvgPool2d limitation
        self.fc = nn.Linear(64, 256)

    def forward(self, x):
        # x is (B, 64, T)
        x = x.unsqueeze(1) # (B, 1, 64, T)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        # Global Average Pooling
        x = x.mean(dim=[2, 3])
        # x is now (B, 64)
        x = F.relu(self.fc(x))
        return x

class AttentionBlock(nn.Module):
    def __init__(self, hidden_dim):
        super(AttentionBlock, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        # x: (Batch, Seq_len, Hidden)
        attn_weights = F.softmax(self.attention(x), dim=1) # (B, S, 1)
        context = torch.sum(attn_weights * x, dim=1) # (B, H)
        return context, attn_weights

class AudioDeepfakeModel(nn.Module):
    def __init__(self, wavlm_pretrained="microsoft/wavlm-base"):
        super(AudioDeepfakeModel, self).__init__()
        
        # Due to Apple Silicon sometimes having issues with downloading large models continuously,
        # we configure WavLM. In a production state, weights are loaded.
        try:
            self.wavlm = WavLMModel.from_pretrained(wavlm_pretrained)
        except Exception as e:
            print(f"Failed to load pretrained WavLM, initializing random weights. {e}")
            config = WavLMConfig()
            self.wavlm = WavLMModel(config)
            
        # Freeze WavLM feature extractor to save memory and compute on MPS
        self.wavlm.feature_extractor._freeze_parameters()

        wavlm_hidden_size = self.wavlm.config.hidden_size
        
        # WavLM Attention
        self.wav_attn = AttentionBlock(wavlm_hidden_size)
        
        # Mel Spectrogram CNN
        self.mel_cnn = MelCNN()
        
        # Fusion Layer
        # CNN gives 256, WavLM gives wavlm_hidden_size (usually 768)
        fusion_dim = wavlm_hidden_size + 256
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5), # Increased strict regularization
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.5), # Increased strict regularization
            nn.Linear(128, 2) # classes: Real (0), Fake (1)
        )

    def forward(self, waveform, mel_spec):
        # 1. WavLM Branch
        # waveform: (B, T)
        wavlm_out = self.wavlm(waveform).last_hidden_state # (B, S, H)
        wav_context, attn_weights = self.wav_attn(wavlm_out) # (B, H)
        
        # 2. CNN Branch
        # mel_spec: (B, 64, T)
        mel_context = self.mel_cnn(mel_spec) # (B, 256)
        
        # 3. Fusion
        fusion_features = torch.cat((wav_context, mel_context), dim=1) # (B, fusion_dim)
        
        # 4. Classification
        logits = self.classifier(fusion_features)
        
        return logits, attn_weights
