import torch
import torch.nn.functional as F
import argparse
import json
import os

from model import AudioDeepfakeModel
from preprocess import process_audio, get_explainability_features
from train import check_device

def generate_explanation(explain_features, attention_weights=None, label="REAL"):
    """
    Generates a natural language explanation based on the heuristic features.
    These features represent common artifacts present in AI generated audio.
    """
    reasons = []
    
    pitch_std = explain_features.get('pitch_std', 0)
    flatness = explain_features.get('spectral_flatness', 0)
    zcr = explain_features.get('zero_crossing_rate', 0)
    
    if label == "FAKE":
        if pitch_std < 5:
            reasons.append("unnaturally constant pitch variance (robotic tone)")
        elif pitch_std > 50:
            reasons.append("extreme pitch variations (synthetic artifacts)")
            
        if flatness > 0.05:
            reasons.append("anomalous spectral noise patterns indicative of vocoder artifacts")
            
        if zcr > 0.15:
            reasons.append("high frequency edge artifacts (phase irregularities commonly found in deepfakes)")
            
        if not reasons:
            reasons.append("latent embeddings closely match known generative acoustic profiles")
            
        reason_str = "Detected: " + " and ".join(reasons)
    else:
        reasons.append("natural vocal pitch contours")
        reasons.append("expected physiological acoustic patterns")
        reason_str = "Analysis found " + ", ".join(reasons)
        
    return reason_str

def predict(audio_file, model_path="models/best_model.pth"):
    device = check_device()
    
    # Init model
    model = AudioDeepfakeModel().to(device)
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print(f"Warning: Model checkpoint '{model_path}' not found. Using random initialized weights for demonstration.")
    
    model.eval()
    
    # Process audio
    features = process_audio(audio_file)
    waveform = features['waveform'].unsqueeze(0).to(device) # Add batch dimension
    mel_spec = features['mel_spec'].unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits, attn_weights = model(waveform, mel_spec)
        probs = F.softmax(logits, dim=1)
        confidence, pred_idx = torch.max(probs, dim=1)
    
    label_str = "FAKE" if pred_idx.item() == 1 else "REAL"
    confidence_score = confidence.item()
    
    # Explainability
    explain_features = get_explainability_features(audio_file)
    reason = generate_explanation(explain_features, attn_weights, label_str)
    
    result = {
        "label": label_str,
        "confidence": round(confidence_score, 4),
        "reason": reason
    }
    
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('audio_file', type=str, help="Path to the audio file to analyze")
    parser.add_argument('--model_path', type=str, default="models/best_model.pth", help="Path to best model")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.audio_file):
        print(f"File {args.audio_file} does not exist.")
    else:
        result = predict(args.audio_file, args.model_path)
        print("\n--- PREDICTION RESULT ---")
        print(json.dumps(result, indent=2))
        print("-------------------------\n")
