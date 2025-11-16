"""
Unified Training Pipeline for Deep Learning Models
Supports training, validation, testing, and cross-validation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                            f1_score, roc_auc_score, matthews_corrcoef,
                            confusion_matrix, classification_report)
from typing import Dict, List, Optional, Tuple
import time
import os
from tqdm import tqdm

from .device_utils import DeviceManager


class DeepLearningTrainer:
    """
    Unified training pipeline for all deep learning models
    """
    
    def __init__(self, model, device='auto', learning_rate=0.001,
                 weight_decay=1e-5, early_stopping_patience=10):
        """
        Args:
            model (nn.Module): PyTorch model
            device (str): Device to use ('auto', 'cuda', 'cpu')
            learning_rate (float): Learning rate
            weight_decay (float): L2 regularization
            early_stopping_patience (int): Patience for early stopping
        """
        # Device management
        if device == 'auto':
            self.device_manager = DeviceManager(prefer_gpu=True)
        else:
            self.device_manager = DeviceManager(prefer_gpu=(device == 'cuda'))
        
        self.device = self.device_manager.device
        self.model = model.to(self.device)
        
        # Training hyperparameters
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.early_stopping_patience = early_stopping_patience
        
        # Optimizer and loss
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.criterion = nn.CrossEntropyLoss()
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'val_auc': []
        }
        
        self.best_model_state = None
        self.best_val_loss = float('inf')
        
        print(f"\n{self.device_manager}")
        print(f"Optimizer: AdamW (lr={learning_rate}, weight_decay={weight_decay})")
        
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Tuple of (avg_loss, accuracy)
        """
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        for batch in train_loader:
            # Get data
            labels = batch['label'].to(self.device)
            
            if 'embedding' in batch:
                inputs = batch['embedding'].to(self.device)
            else:
                inputs = batch['encoded'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(train_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        
        return avg_loss, accuracy
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validate model
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary of metrics
        """
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in val_loader:
                labels = batch['label'].to(self.device)
                
                if 'embedding' in batch:
                    inputs = batch['embedding'].to(self.device)
                else:
                    inputs = batch['encoded'].to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                preds = outputs.argmax(dim=1).cpu().numpy()
                
                all_probs.extend(probs[:, 1])  # Probability of positive class
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        metrics = {
            'loss': total_loss / len(val_loader),
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, zero_division=0),
            'recall': recall_score(all_labels, all_preds, zero_division=0),
            'f1': f1_score(all_labels, all_preds, zero_division=0),
            'auc': roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0,
            'mcc': matthews_corrcoef(all_labels, all_preds)
        }
        
        return metrics
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              num_epochs=50, verbose=True) -> Dict[str, List[float]]:
        """
        Train model with validation
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs
            verbose: Print progress
            
        Returns:
            Training history dictionary
        """
        print(f"\n{'='*60}")
        print(f"Starting Training")
        print(f"{'='*60}")
        
        patience_counter = 0
        start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validate
            val_metrics = self.validate(val_loader)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_auc'].append(val_metrics['auc'])
            
            # Early stopping check
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.best_model_state = self.model.state_dict().copy()
                patience_counter = 0
                improvement = "✓"
            else:
                patience_counter += 1
                improvement = ""
            
            # Print progress
            if verbose:
                epoch_time = time.time() - epoch_start
                print(f"Epoch {epoch:3d}/{num_epochs} | "
                      f"Time: {epoch_time:5.1f}s | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_metrics['loss']:.4f} | "
                      f"Val Acc: {val_metrics['accuracy']:.4f} | "
                      f"Val F1: {val_metrics['f1']:.4f} | "
                      f"Val AUC: {val_metrics['auc']:.4f} {improvement}")
            
            # Check early stopping
            if patience_counter >= self.early_stopping_patience:
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break
            
            # Clear GPU cache periodically
            if epoch % 10 == 0:
                self.device_manager.empty_cache()
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print(f"\n✓ Loaded best model (val_loss: {self.best_val_loss:.4f})")
        
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Training completed in {total_time:.1f}s ({total_time/60:.1f} min)")
        print(f"{'='*60}")
        
        return self.history
    
    def evaluate(self, test_loader: DataLoader, return_predictions=False):
        """
        Evaluate model on test set
        
        Args:
            test_loader: Test data loader
            return_predictions: Whether to return predictions
            
        Returns:
            Dictionary of metrics (and predictions if requested)
        """
        print(f"\n{'='*60}")
        print(f"Evaluating Model")
        print(f"{'='*60}")
        
        metrics = self.validate(test_loader)
        
        # Get detailed predictions for confusion matrix
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in test_loader:
                labels = batch['label'].to(self.device)
                
                if 'embedding' in batch:
                    inputs = batch['embedding'].to(self.device)
                else:
                    inputs = batch['encoded'].to(self.device)
                
                outputs = self.model(inputs)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                preds = outputs.argmax(dim=1).cpu().numpy()
                
                all_probs.extend(probs[:, 1])
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        # Print results
        print(f"\nTest Results:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print(f"  AUC-ROC:   {metrics['auc']:.4f}")
        print(f"  MCC:       {metrics['mcc']:.4f}")
        print(f"\nConfusion Matrix:")
        print(f"  TN: {cm[0,0]:4d} | FP: {cm[0,1]:4d}")
        print(f"  FN: {cm[1,0]:4d} | TP: {cm[1,1]:4d}")
        
        # Classification report
        print(f"\nClassification Report:")
        print(classification_report(all_labels, all_preds,
                                   target_names=['Non-ACP', 'ACP'],
                                   digits=4))
        
        if return_predictions:
            return metrics, {
                'predictions': all_preds,
                'probabilities': all_probs,
                'labels': all_labels,
                'confusion_matrix': cm
            }
        
        return metrics
    
    def save_model(self, filepath: str):
        """Save model state"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'best_val_loss': self.best_val_loss
        }, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model state"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', {})
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f"✓ Model loaded from {filepath}")


def train_with_cross_validation(model_class, cv_dataloaders, model_kwargs={},
                                trainer_kwargs={}, num_epochs=50, device='auto'):
    """
    Perform k-fold cross-validation training
    
    Args:
        model_class: Model class to instantiate
        cv_dataloaders: Cross-validation data loaders generator
        model_kwargs: Kwargs for model initialization
        trainer_kwargs: Kwargs for trainer initialization
        num_epochs: Number of epochs per fold
        device: Device to use
        
    Returns:
        Dictionary with CV results
    """
    cv_results = {
        'fold_metrics': [],
        'mean_metrics': {},
        'std_metrics': {}
    }
    
    for fold, train_loader, val_loader in cv_dataloaders:
        print(f"\n{'='*60}")
        print(f"Fold {fold}")
        print(f"{'='*60}")
        
        # Create fresh model
        model = model_class(**model_kwargs)
        trainer = DeepLearningTrainer(model, device=device, **trainer_kwargs)
        
        # Train
        trainer.train(train_loader, val_loader, num_epochs=num_epochs)
        
        # Evaluate
        val_metrics = trainer.validate(val_loader)
        cv_results['fold_metrics'].append(val_metrics)
        
        print(f"\nFold {fold} Results:")
        for metric, value in val_metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    # Calculate mean and std across folds
    metrics_names = list(cv_results['fold_metrics'][0].keys())
    for metric in metrics_names:
        values = [fold[metric] for fold in cv_results['fold_metrics']]
        cv_results['mean_metrics'][metric] = np.mean(values)
        cv_results['std_metrics'][metric] = np.std(values)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Cross-Validation Summary")
    print(f"{'='*60}")
    for metric in metrics_names:
        mean = cv_results['mean_metrics'][metric]
        std = cv_results['std_metrics'][metric]
        print(f"{metric:12s}: {mean:.4f} ± {std:.4f}")
    
    return cv_results
