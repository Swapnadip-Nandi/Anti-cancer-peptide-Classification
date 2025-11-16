# Deep Learning Module for ACP Classification

## Overview
This module implements state-of-the-art deep learning models for Anti-Cancer Peptide (ACP) classification:

- **CNN**: 1D Convolutional Neural Network with multiple filter sizes
- **BiLSTM**: Bidirectional LSTM with attention mechanism
- **Transformer**: Lightweight transformer encoder
- **Hybrid Models**: ESM-2 embeddings + CNN/BiLSTM/Transformer

## Features

✅ **Auto GPU/CPU Detection**: Automatically detects and uses available hardware  
✅ **Hybrid Architecture**: Combines ESM-2 protein language model with custom classifiers  
✅ **Cross-Validation**: 5-fold stratified CV support  
✅ **Early Stopping**: Prevents overfitting  
✅ **Comprehensive Metrics**: Accuracy, Precision, Recall, F1, AUC-ROC, MCC  
✅ **Model Checkpointing**: Saves best models automatically

## System Requirements

### Hardware
- **CPU**: Multi-core processor (8+ cores recommended)
- **RAM**: 16GB minimum, 32GB+ recommended
- **GPU** (optional but recommended):
  - NVIDIA GPU with 4GB+ VRAM (RTX 3050/3060 or better)
  - CUDA 12.1+ support

### Software
- Python 3.11-3.13
- PyTorch 2.0+
- CUDA Toolkit 12.1+ (for GPU support)

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# For GPU support, install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install ESM-2
pip install fair-esm
```

## Quick Start

### 1. Train CNN Model (Fastest)
```bash
cd src
python train_deep_learning.py --model cnn --dataset balanced1 --epochs 50
```

### 2. Train BiLSTM with Cross-Validation
```bash
python train_deep_learning.py --model bilstm --dataset balanced1 --cv --cv-folds 5
```

### 3. Train Hybrid Model (ESM-2 + CNN)
```bash
python train_deep_learning.py --model hybrid_cnn --dataset balanced1 --esm-model 35M
```

### 4. Train on CPU Only
```bash
python train_deep_learning.py --model cnn --dataset balanced1 --device cpu
```

## Model Architectures

### 1. CNN Classifier
- **Input**: Amino acid sequences (one-hot encoded)
- **Architecture**: Multiple 1D convolutions with different kernel sizes (3, 5, 7, 9)
- **Parameters**: ~1-2M
- **Best for**: Fast training, good baseline performance

### 2. BiLSTM Classifier
- **Input**: Amino acid sequences
- **Architecture**: 2-layer bidirectional LSTM + attention mechanism
- **Parameters**: ~2-3M
- **Best for**: Capturing long-range dependencies

### 3. Transformer
- **Input**: Amino acid sequences with positional encoding
- **Architecture**: 4-layer transformer encoder
- **Parameters**: ~3-4M
- **Best for**: State-of-the-art performance, parallel processing

### 4. Hybrid Models
- **Input**: ESM-2 pre-computed embeddings
- **Architecture**: ESM-2 (8M/35M/150M) → CNN/BiLSTM/Transformer
- **Parameters**: Variable (depends on ESM-2 size)
- **Best for**: Transfer learning, protein language understanding

## ESM-2 Model Sizes

| Model | Parameters | Embedding Dim | GPU Required | Recommended Use |
|-------|-----------|---------------|--------------|-----------------|
| 8M | 8 million | 320 | No (CPU-friendly) | Quick experiments |
| 35M | 35 million | 480 | 4GB+ VRAM | **Recommended for RTX 3050** |
| 150M | 150 million | 640 | 6GB+ VRAM | Better performance |
| 650M | 650 million | 1280 | 16GB+ VRAM | Best performance (Colab T4) |

## Training Options

### Command-Line Arguments

```
--model              : Model architecture (cnn, bilstm, transformer, hybrid_*)
--dataset            : Dataset (main, balanced1, balanced2, independent1/2)
--epochs             : Number of training epochs (default: 50)
--batch-size         : Batch size (auto-detected if not specified)
--learning-rate      : Learning rate (default: 0.001)
--weight-decay       : L2 regularization (default: 1e-5)
--early-stopping     : Early stopping patience (default: 10)
--cv                 : Use cross-validation
--cv-folds           : Number of CV folds (default: 5)
--esm-model          : ESM-2 model size for hybrid models (8M, 35M, 150M, 650M)
--use-cached-embeddings : Use cached ESM-2 embeddings
--device             : Device (auto, cuda, cpu)
--output-dir         : Output directory (default: models/)
--experiment-name    : Experiment name (auto-generated if not specified)
```

## Usage Examples

### Basic Training
```bash
# Train CNN on balanced dataset
python train_deep_learning.py \
    --model cnn \
    --dataset balanced1 \
    --epochs 50 \
    --batch-size 64
```

### Cross-Validation
```bash
# 5-fold CV with BiLSTM
python train_deep_learning.py \
    --model bilstm \
    --dataset balanced1 \
    --cv \
    --cv-folds 5 \
    --epochs 30
```

### Hybrid Model with ESM-2
```bash
# Hybrid CNN with ESM-2 35M
python train_deep_learning.py \
    --model hybrid_cnn \
    --dataset balanced1 \
    --esm-model 35M \
    --epochs 50 \
    --use-cached-embeddings
```

### GPU-Optimized Training
```bash
# Use GPU with larger batch size
python train_deep_learning.py \
    --model transformer \
    --dataset balanced1 \
    --device cuda \
    --batch-size 64 \
    --epochs 100
```

## Output Structure

```
models/
└── <experiment_name>/
    ├── best_model.pt              # Best model checkpoint
    ├── results.npy                # Training results
    ├── esm2_*_embeddings.npy      # Cached ESM-2 embeddings
    └── cv_results.npy             # Cross-validation results
```

## Performance Tips

### For RTX 3050 (4GB VRAM):
- Use `--esm-model 35M` for hybrid models
- Keep batch size ≤ 64 for CNN/BiLSTM
- Keep batch size ≤ 32 for Transformer
- Use `--use-cached-embeddings` to avoid recomputing ESM-2

### For CPU Only:
- Use smaller models (CNN, BiLSTM)
- Reduce batch size (16-32)
- Avoid ESM-2 150M/650M
- Consider using cached embeddings

### For Google Colab (T4 GPU):
- Use larger models (ESM-2 150M/650M)
- Increase batch size (128-256)
- Train multiple models in parallel

## Datasets

- **balanced1**: 225 positive, 225 negative (recommended for training)
- **balanced2**: 225 positive, 225 negative (alternative balanced set)
- **main**: 225 positive, 2250 negative (imbalanced, for testing)
- **independent1**: Independent test set 1
- **independent2**: Independent test set 2

## Evaluation Metrics

All models are evaluated using:
- **Accuracy**: Overall correctness
- **Precision**: Positive predictive value
- **Recall (Sensitivity)**: True positive rate
- **F1 Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under ROC curve
- **MCC**: Matthews correlation coefficient
- **Confusion Matrix**: TP, TN, FP, FN

## Model Selection Guide

| Use Case | Recommended Model | ESM-2 Size |
|----------|------------------|------------|
| Quick baseline | CNN | N/A |
| Best single model | Transformer | N/A |
| Transfer learning | Hybrid CNN | 35M |
| Best performance | Hybrid Transformer | 150M (Colab) |
| CPU-only | CNN or BiLSTM | N/A |
| Limited VRAM (4GB) | Hybrid CNN | 35M |
| Large VRAM (16GB+) | Hybrid Transformer | 650M |

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size
python train_deep_learning.py --model cnn --batch-size 16

# Use smaller ESM-2 model
python train_deep_learning.py --model hybrid_cnn --esm-model 8M
```

### Slow Training on CPU
```bash
# Use cached embeddings for hybrid models
python train_deep_learning.py --model hybrid_cnn --use-cached-embeddings

# Reduce model complexity
python train_deep_learning.py --model cnn --epochs 30
```

### Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

## Advanced Usage

### Using in Python Scripts

```python
from deep_learning.model_architectures import get_model
from deep_learning.trainer import DeepLearningTrainer
from deep_learning.data_utils import load_acp_data, prepare_dataloaders

# Load data
df = load_acp_data('balanced1')
loaders = prepare_dataloaders(df, batch_size=32)

# Create model
model = get_model('cnn', device='cuda')

# Train
trainer = DeepLearningTrainer(model, device='cuda')
history = trainer.train(loaders['train'], loaders['val'], num_epochs=50)

# Evaluate
metrics = trainer.evaluate(loaders['test'])

# Save
trainer.save_model('my_model.pt')
```

## Citation

If you use this code in your research, please cite:
```
[Your citation here]
```

## License

[Your license here]
