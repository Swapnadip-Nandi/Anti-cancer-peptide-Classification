"""
Run CNN Training for ACP Classification
This script executes the CNN training workflow outside of Jupyter to avoid caching issues
"""

import sys
import os
sys.path.append(os.path.abspath('src'))

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from deep_learning.model_architectures import get_model
from deep_learning.trainer import DeepLearningTrainer
from deep_learning.device_utils import DeviceManager
from dataset_loader import AntiCPDatasetLoader
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# Set style
sns.set_style('whitegrid')

print("="*70)
print("CNN Model Training for ACP Classification")
print("="*70)

# 1. Setup Device
print("\n1. Setting up device...")
device_manager = DeviceManager(prefer_gpu=True)
print(device_manager)

# 2. Load Dataset
print("\n2. Loading dataset...")
loader = AntiCPDatasetLoader()
df = loader.load_balanced_dataset_1()

print(f"Dataset shape: {df.shape}")
print(f"\nClass distribution:")
print(df['label'].value_counts())

# 3. Prepare DataLoaders
print("\n3. Preparing data loaders...")

class ACPDataset(Dataset):
    def __init__(self, sequences, labels, max_length=200):
        self.sequences = sequences
        self.labels = labels
        self.max_length = max_length
        self.aa_to_idx = {aa: idx for idx, aa in enumerate('ACDEFGHIKLMNPQRSTVWY', 1)}
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        label = self.labels[idx]
        
        # Encode sequence
        encoded = [self.aa_to_idx.get(aa, 0) for aa in seq[:self.max_length]]
        # Pad
        if len(encoded) < self.max_length:
            encoded += [0] * (self.max_length - len(encoded))
        
        return {
            'encoded': torch.LongTensor(encoded),
            'label': torch.FloatTensor([label])
        }

# Split data
train_val, test = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)
train, val = train_test_split(train_val, test_size=0.111, stratify=train_val['label'], random_state=42)  # 0.111 * 0.8 ≈ 0.1

batch_size = 64 if device_manager.device.type == 'cuda' else 32

train_dataset = ACPDataset(train['sequence'].tolist(), train['label'].tolist())
val_dataset = ACPDataset(val['sequence'].tolist(), val['label'].tolist())
test_dataset = ACPDataset(test['sequence'].tolist(), test['label'].tolist())

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

print(f"Batch size: {batch_size}")
print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(val_dataset)}")
print(f"Test samples: {len(test_dataset)}")

# 4. Create Model
print("\n4. Creating CNN model...")
model = get_model(
    'cnn',
    device=str(device_manager.device),
    vocab_size=22,
    embedding_dim=128,
    num_filters=256,
    filter_sizes=[3, 5, 7, 9],
    dropout=0.5
)

print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

# 5. Initialize Trainer
print("\n5. Initializing trainer...")
trainer = DeepLearningTrainer(
    model,
    device=str(device_manager.device),
    learning_rate=0.001,
    weight_decay=1e-5,
    early_stopping_patience=10
)

# 6. Train Model
print("\n6. Training model...")
history = trainer.train(
    train_loader,
    val_loader,
    num_epochs=50,
    verbose=True
)

# 7. Plot Training History
print("\n7. Plotting training history...")
os.makedirs('results', exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

axes[0, 0].plot(history['train_loss'], label='Train', linewidth=2)
axes[0, 0].plot(history['val_loss'], label='Validation', linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Training and Validation Loss')
axes[0, 0].legend()
axes[0, 0].grid(True)

axes[0, 1].plot(history['train_acc'], label='Train', linewidth=2)
axes[0, 1].plot(history['val_acc'], label='Validation', linewidth=2)
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].set_title('Training and Validation Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True)

axes[1, 0].plot(history['val_f1'], label='Validation F1', linewidth=2, color='green')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('F1 Score')
axes[1, 0].set_title('Validation F1 Score')
axes[1, 0].legend()
axes[1, 0].grid(True)

axes[1, 1].plot(history['val_auc'], label='Validation AUC', linewidth=2, color='orange')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('AUC-ROC')
axes[1, 1].set_title('Validation AUC-ROC')
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig('results/cnn_training_history.png', dpi=300, bbox_inches='tight')
print("Saved: results/cnn_training_history.png")

# 8. Evaluate on Test Set
print("\n8. Evaluating on test set...")
test_metrics, predictions = trainer.evaluate(test_loader, return_predictions=True)

print("\n" + "="*70)
print("Final Test Results")
print("="*70)
for metric, value in test_metrics.items():
    print(f"{metric:12s}: {value:.4f}")

# 9. Confusion Matrix
print("\n9. Creating confusion matrix...")
cm = predictions['confusion_matrix']

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Non-ACP', 'ACP'],
            yticklabels=['Non-ACP', 'ACP'])
plt.title('CNN Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('results/cnn_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Saved: results/cnn_confusion_matrix.png")

# 10. ROC Curve
print("\n10. Creating ROC curve...")
from sklearn.metrics import roc_curve, auc

fpr, tpr, thresholds = roc_curve(predictions['labels'], predictions['probabilities'])
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('CNN Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.savefig('results/cnn_roc_curve.png', dpi=300, bbox_inches='tight')
print("Saved: results/cnn_roc_curve.png")

# 11. Save Model
print("\n11. Saving model...")
os.makedirs('models', exist_ok=True)
model_path = 'models/cnn_best_model.pt'
trainer.save_model(model_path)

results = {
    'test_metrics': test_metrics,
    'history': history,
    'predictions': predictions
}
np.save('models/cnn_results.npy', results)

print(f"Model saved to: {model_path}")
print(f"Results saved to: models/cnn_results.npy")

print("\n" + "="*70)
print("CNN Model Training Complete!")
print("="*70)
