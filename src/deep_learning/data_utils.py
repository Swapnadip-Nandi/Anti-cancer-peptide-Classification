"""
Dataset and DataLoader for Deep Learning Models
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from sklearn.model_selection import StratifiedKFold
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset_loader import AntiCPDatasetLoader


class ACPDataset(Dataset):
    """
    PyTorch Dataset for ACP classification
    """
    
    def __init__(self, sequences, labels, embeddings=None, max_length=200):
        """
        Args:
            sequences (List[str]): Peptide sequences
            labels (List[int]): Binary labels (0 or 1)
            embeddings (np.ndarray, optional): Pre-computed ESM-2 embeddings
            max_length (int): Maximum sequence length
        """
        self.sequences = sequences
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.embeddings = embeddings
        self.max_length = max_length
        
        # Import encoding function
        from .esm2_embedder import encode_sequences, AA_TO_IDX
        self.encode_sequences = encode_sequences
        self.vocab_size = len(AA_TO_IDX)
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        """
        Returns:
            dict with keys:
                - 'encoded': Encoded sequence tensor (if no embeddings)
                - 'embedding': ESM-2 embedding (if provided)
                - 'label': Label tensor
                - 'sequence': Original sequence string
        """
        item = {
            'label': self.labels[idx],
            'sequence': self.sequences[idx]
        }
        
        if self.embeddings is not None:
            item['embedding'] = torch.tensor(self.embeddings[idx], dtype=torch.float32)
        else:
            # Encode sequence on-the-fly
            encoded = self.encode_sequences([self.sequences[idx]], self.max_length)
            item['encoded'] = encoded.squeeze(0)
        
        return item


def prepare_dataloaders(df: pd.DataFrame, batch_size=32, test_size=0.2,
                        val_size=0.1, embeddings=None, max_length=200,
                        num_workers=0, random_state=42):
    """
    Prepare train, validation, and test dataloaders
    
    Args:
        df (pd.DataFrame): Dataset with 'sequence' and 'label' columns
        batch_size (int): Batch size
        test_size (float): Test set proportion
        val_size (float): Validation set proportion (from training set)
        embeddings (np.ndarray, optional): Pre-computed embeddings
        max_length (int): Maximum sequence length
        num_workers (int): Number of dataloader workers
        random_state (int): Random seed
        
    Returns:
        dict: Dictionary with 'train', 'val', 'test' dataloaders
    """
    from sklearn.model_selection import train_test_split
    
    sequences = df['sequence'].tolist()
    labels = df['label'].tolist()
    
    # Split data
    train_idx, test_idx = train_test_split(
        range(len(sequences)),
        test_size=test_size,
        stratify=labels,
        random_state=random_state
    )
    
    train_sequences = [sequences[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    test_sequences = [sequences[i] for i in test_idx]
    test_labels = [labels[i] for i in test_idx]
    
    # Further split training into train and validation
    train_idx2, val_idx2 = train_test_split(
        range(len(train_sequences)),
        test_size=val_size,
        stratify=train_labels,
        random_state=random_state
    )
    
    val_sequences = [train_sequences[i] for i in val_idx2]
    val_labels = [train_labels[i] for i in val_idx2]
    train_sequences = [train_sequences[i] for i in train_idx2]
    train_labels = [train_labels[i] for i in train_idx2]
    
    # Split embeddings if provided
    train_embeddings = embeddings[train_idx][train_idx2] if embeddings is not None else None
    val_embeddings = embeddings[train_idx][val_idx2] if embeddings is not None else None
    test_embeddings = embeddings[test_idx] if embeddings is not None else None
    
    # Create datasets
    train_dataset = ACPDataset(train_sequences, train_labels, train_embeddings, max_length)
    val_dataset = ACPDataset(val_sequences, val_labels, val_embeddings, max_length)
    test_dataset = ACPDataset(test_sequences, test_labels, test_embeddings, max_length)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"Dataset splits:")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Validation: {len(val_dataset)} samples")
    print(f"  Test: {len(test_dataset)} samples")
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }


def prepare_cv_dataloaders(df: pd.DataFrame, n_splits=5, batch_size=32,
                           embeddings=None, max_length=200, num_workers=0,
                           random_state=42):
    """
    Prepare cross-validation dataloaders
    
    Args:
        df (pd.DataFrame): Dataset with 'sequence' and 'label' columns
        n_splits (int): Number of CV folds
        batch_size (int): Batch size
        embeddings (np.ndarray, optional): Pre-computed embeddings
        max_length (int): Maximum sequence length
        num_workers (int): Number of workers
        random_state (int): Random seed
        
    Yields:
        tuple: (fold_num, train_loader, val_loader)
    """
    sequences = df['sequence'].tolist()
    labels = df['label'].tolist()
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(sequences, labels), 1):
        train_sequences = [sequences[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_sequences = [sequences[i] for i in val_idx]
        val_labels = [labels[i] for i in val_idx]
        
        # Split embeddings if provided
        train_embeddings = embeddings[train_idx] if embeddings is not None else None
        val_embeddings = embeddings[val_idx] if embeddings is not None else None
        
        # Create datasets
        train_dataset = ACPDataset(train_sequences, train_labels, train_embeddings, max_length)
        val_dataset = ACPDataset(val_sequences, val_labels, val_embeddings, max_length)
        
        # Create loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        print(f"\nFold {fold}/{n_splits}:")
        print(f"  Train: {len(train_dataset)} samples")
        print(f"  Validation: {len(val_dataset)} samples")
        
        yield fold, train_loader, val_loader


def load_acp_data(dataset_type='balanced1'):
    """
    Load ACP dataset using AntiCPDatasetLoader
    
    Args:
        dataset_type (str): Dataset to load
            Options: 'main', 'balanced1', 'balanced2', 'independent1', 'independent2'
            
    Returns:
        pd.DataFrame: Dataset with 'sequence' and 'label' columns
    """
    loader = AntiCPDatasetLoader()
    
    dataset_map = {
        'main': loader.load_main_dataset,
        'balanced1': loader.load_balanced_dataset_1,
        'balanced2': loader.load_balanced_dataset_2,
        'independent1': loader.load_independent_test_set_1,
        'independent2': loader.load_independent_test_set_2
    }
    
    if dataset_type not in dataset_map:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    df = dataset_map[dataset_type]()
    
    print(f"\nLoaded {dataset_type} dataset:")
    print(f"  Total samples: {len(df)}")
    print(f"  Positive (ACP): {(df['label'] == 1).sum()}")
    print(f"  Negative (non-ACP): {(df['label'] == 0).sum()}")
    
    return df
