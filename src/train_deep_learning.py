"""
Main Deep Learning Training Script for ACP Classification
Supports CNN, BiLSTM, Transformer, and Hybrid models
"""

import argparse
import os
import sys
import torch
import numpy as np
import pandas as pd
from datetime import datetime

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from deep_learning.model_architectures import get_model
from deep_learning.hybrid_models import get_hybrid_model
from deep_learning.trainer import DeepLearningTrainer, train_with_cross_validation
from deep_learning.data_utils import load_acp_data, prepare_dataloaders, prepare_cv_dataloaders
from deep_learning.esm2_embedder import get_esm2_embedder
from deep_learning.device_utils import DeviceManager, get_optimal_batch_size


def main():
    parser = argparse.ArgumentParser(description='Train deep learning models for ACP classification')
    
    # Model arguments
    parser.add_argument('--model', type=str, required=True,
                       choices=['cnn', 'bilstm', 'transformer', 
                               'hybrid_cnn', 'hybrid_bilstm', 'hybrid_transformer'],
                       help='Model architecture')
    
    # Dataset arguments
    parser.add_argument('--dataset', type=str, default='balanced1',
                       choices=['main', 'balanced1', 'balanced2', 'independent1', 'independent2'],
                       help='Dataset to use')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Batch size (auto-detected if not specified)')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-5,
                       help='Weight decay (L2 regularization)')
    parser.add_argument('--early-stopping', type=int, default=10,
                       help='Early stopping patience')
    
    # Cross-validation
    parser.add_argument('--cv', action='store_true',
                       help='Use 5-fold cross-validation')
    parser.add_argument('--cv-folds', type=int, default=5,
                       help='Number of CV folds')
    
    # ESM-2 arguments (for hybrid models)
    parser.add_argument('--esm-model', type=str, default='35M',
                       choices=['8M', '35M', '150M', '650M'],
                       help='ESM-2 model size')
    parser.add_argument('--use-cached-embeddings', action='store_true',
                       help='Use cached ESM-2 embeddings if available')
    
    # Device arguments
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use')
    
    # Output arguments
    parser.add_argument('--output-dir', type=str, default='models',
                       help='Directory to save models')
    parser.add_argument('--experiment-name', type=str, default=None,
                       help='Experiment name (auto-generated if not specified)')
    
    args = parser.parse_args()
    
    # Setup experiment name
    if args.experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.experiment_name = f"{args.model}_{args.dataset}_{timestamp}"
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    experiment_dir = os.path.join(args.output_dir, args.experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"ACP Classification - Deep Learning Training")
    print(f"{'='*70}")
    print(f"Experiment: {args.experiment_name}")
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Output: {experiment_dir}")
    print(f"{'='*70}\n")
    
    # Initialize device manager
    device_manager = DeviceManager(prefer_gpu=(args.device != 'cpu'))
    device = device_manager.device
    
    # Auto-detect batch size if not specified
    if args.batch_size is None:
        model_size = 'medium' if 'transformer' in args.model else 'small'
        args.batch_size = get_optimal_batch_size(device.type, model_size)
        print(f"Auto-detected batch size: {args.batch_size}")
    
    # Load dataset
    print(f"\n{'='*70}")
    print(f"Loading Dataset")
    print(f"{'='*70}")
    df = load_acp_data(args.dataset)
    
    # Handle hybrid models (need ESM-2 embeddings)
    embeddings = None
    if 'hybrid' in args.model:
        print(f"\n{'='*70}")
        print(f"Generating ESM-2 Embeddings")
        print(f"{'='*70}")
        
        embeddings_cache_path = os.path.join(
            experiment_dir,
            f"esm2_{args.esm_model}_{args.dataset}_embeddings.npy"
        )
        
        if args.use_cached_embeddings and os.path.exists(embeddings_cache_path):
            print(f"Loading cached embeddings from {embeddings_cache_path}")
            embeddings = np.load(embeddings_cache_path)
            print(f"✓ Loaded embeddings: {embeddings.shape}")
        else:
            embedder = get_esm2_embedder(args.esm_model, device=str(device))
            sequences = df['sequence'].tolist()
            embeddings = embedder.embed_sequences(sequences, batch_size=args.batch_size)
            
            # Cache embeddings
            embedder.save_embeddings(embeddings, embeddings_cache_path)
    
    # Prepare data loaders
    print(f"\n{'='*70}")
    print(f"Preparing Data Loaders")
    print(f"{'='*70}")
    
    if args.cv:
        # Cross-validation
        cv_loaders = prepare_cv_dataloaders(
            df, n_splits=args.cv_folds, batch_size=args.batch_size,
            embeddings=embeddings, max_length=200, num_workers=0
        )
        
        # Get model class for CV
        if 'hybrid' in args.model:
            from deep_learning.hybrid_models import HybridCNN, HybridBiLSTM, HybridTransformerClassifier
            model_map = {
                'hybrid_cnn': HybridCNN,
                'hybrid_bilstm': HybridBiLSTM,
                'hybrid_transformer': HybridTransformerClassifier
            }
            model_class = model_map[args.model]
            model_kwargs = {'input_dim': embeddings.shape[1]}
        else:
            from deep_learning.model_architectures import ACPCNNClassifier, ACPBiLSTMClassifier, ACPTransformer
            model_map = {
                'cnn': ACPCNNClassifier,
                'bilstm': ACPBiLSTMClassifier,
                'transformer': ACPTransformer
            }
            model_class = model_map[args.model]
            model_kwargs = {}
        
        # Run CV
        cv_results = train_with_cross_validation(
            model_class=model_class,
            cv_dataloaders=cv_loaders,
            model_kwargs=model_kwargs,
            trainer_kwargs={
                'learning_rate': args.learning_rate,
                'weight_decay': args.weight_decay,
                'early_stopping_patience': args.early_stopping
            },
            num_epochs=args.epochs,
            device=str(device)
        )
        
        # Save CV results
        results_path = os.path.join(experiment_dir, 'cv_results.npy')
        np.save(results_path, cv_results)
        print(f"\n✓ CV results saved to {results_path}")
        
    else:
        # Single train/val/test split
        loaders = prepare_dataloaders(
            df, batch_size=args.batch_size, test_size=0.2, val_size=0.1,
            embeddings=embeddings, max_length=200, num_workers=0
        )
        
        # Create model
        print(f"\n{'='*70}")
        print(f"Creating Model")
        print(f"{'='*70}")
        
        if 'hybrid' in args.model:
            model = get_hybrid_model(
                args.model, esm_embedding_dim=embeddings.shape[1],
                device=str(device)
            )
        else:
            model = get_model(args.model, device=str(device))
        
        # Train
        trainer = DeepLearningTrainer(
            model, device=str(device),
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            early_stopping_patience=args.early_stopping
        )
        
        history = trainer.train(
            loaders['train'], loaders['val'],
            num_epochs=args.epochs, verbose=True
        )
        
        # Evaluate on test set
        test_metrics, predictions = trainer.evaluate(
            loaders['test'], return_predictions=True
        )
        
        # Save model
        model_path = os.path.join(experiment_dir, 'best_model.pt')
        trainer.save_model(model_path)
        
        # Save results
        results = {
            'args': vars(args),
            'history': history,
            'test_metrics': test_metrics,
            'predictions': predictions
        }
        results_path = os.path.join(experiment_dir, 'results.npy')
        np.save(results_path, results)
        
        print(f"\n✓ Model saved to {model_path}")
        print(f"✓ Results saved to {results_path}")
    
    print(f"\n{'='*70}")
    print(f"Training Complete!")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
