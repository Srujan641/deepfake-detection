# Audio Deepfake Detector

A robust, production-ready audio deepfake detection system optimized for Apple Silicon (Mac M4/MPS). This project leverages a multi-branch architecture (WavLM + Mel Spectrogram CNN) to analyze acoustic features and differentiate between REAL and FAKE audio clips. It features advanced regularization and custom explainability heuristics to interpret prediction reasoning.

## Key Features
- **Multi-Branch Architecture:** Combines transformer-based audio embeddings (`microsoft/wavlm-base`) with a custom Convolutional Neural Network processing Mel Spectrograms.
- **Apple Silicon Optimized:** Strict enforcement of MPS (Metal Performance Shaders) ensures optimal GPU utilization on Mac M4. Includes fallback detection to halt training appropriately.
- **Explainability Module:** Heuristic-based analysis leveraging pitch patterns, spectral flatness, and zero-crossing rates to generate human-readable explanations (e.g., "unnaturally constant pitch variance").
- **Automated Data Pipeline:** Integrated Kaggle dataset downloading, splitting, and advanced on-the-fly audio augmentation framework (resampling, scaling, noise injection).
- **Adaptive Training & Scalability:** Checkpointing, phase-wise subset scaling, and strict early-stopping based on validation loss generalization.

## Project Structure
- `data_loader.py`: Downloads the Kaggle dataset (`mohammedabdeldayem/the-fake-or-real-dataset`), and manages data splits/DataLoaders.
- `preprocess.py`: Handles audio resampling, padding/truncation, Mel Spectrogram generation, data augmentation, and explainability feature extraction.
- `model.py`: Defines the dual-branch neural network (`MelCNN`, `AttentionBlock`, and `AudioDeepfakeModel`).
- `train.py`: Main training loop implementing adaptive learning rates, checkpoint saving/resuming, and strict device checks.
- `evaluate.py`: Evaluates a saved model against test splits and generates a confusion matrix.
- `predict.py`: Runs inference on a target `.wav` file to output probability, label, and localized AI-generated textual explanation.

## Training Results
The model was successfully trained utilizing Apple Silicon's MPS acceleration. During the scaling phase, the training yielded the following evaluation metrics on the validation set, demonstrating high generalization capability:

- **Accuracy:** 90.29%
- **Precision:** 88.91%
- **Recall:** 92.43%
- **F1 Score:** 90.63%
- **Validation Loss:** 0.2520

These results indicate strong performance in distinguishing between authentic and deepfake audio files, with particularly high recall ensuring fewer false negatives for deepfakes.

## Requirements

Ensure you meet the basic framework requirements (Python 3.8+ recommended). Note that to download the dataset seamlessly, you must have the `kaggle` CLI configured with your `kaggle.json` credentials.

Install Python dependencies:
```bash
pip install -r requirements.txt
```

## Quickstart

### 1. Training the Model
You can start training directly; `train.py` will automatically attempt to fetch the dataset and begin a scaled phase-wise training logic.

```bash
python train.py --data_dir data --subset 0.16
```
- Use `--dummy` to simply check that MPS initialization constraints are respected.
- Early stopping and model checkpointing (`models/best_model.pth`) are automatically handled.

### 2. Evaluating the Model
Evaluate the pre-trained weights to check metrics like Accuracy, Precision, Recall, and F1 Score. This will also generate a `confusion_matrix.png` in the `logs` folder.

```bash
python evaluate.py --data_dir data --model_path models/best_model.pth
```

### 3. Inference / Prediction
Run individual `.wav` files through the pipeline to identify if they are deepfakes, alongside a reason indicating typical heuristic anomalies.

```bash
python predict.py path_to_test_audio.wav --model_path models/best_model.pth
```
*Output Example:*
```json
{
  "label": "FAKE",
  "confidence": 0.9852,
  "reason": "Detected: extreme pitch variations (synthetic artifacts) and anomalous spectral noise patterns indicative of vocoder artifacts"
}
```

## Logs
Training behaviors and statuses are monitored through standard logging output to `logs/training.log`.
