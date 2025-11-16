"""
ESM-2 Embedder for Protein Language Model Features
Uses Facebook's ESM-2 model for generating sequence embeddings
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Optional
import warnings

# Try importing ESM
try:
    import esm
    ESM_AVAILABLE = True
except ImportError:
    ESM_AVAILABLE = False
    warnings.warn("ESM not installed. Install with: pip install fair-esm")


class ESM2Embedder:
    """
    Wrapper for ESM-2 protein language model
    Generates embeddings for peptide sequences
    """
    
    def __init__(self, model_name='esm2_t12_35M_UR50D', device='cuda', use_mean_pooling=True):
        """
        Initialize ESM-2 embedder
        
        Args:
            model_name (str): ESM-2 model variant
                Options:
                - 'esm2_t6_8M_UR50D' (8M params, CPU-friendly)
                - 'esm2_t12_35M_UR50D' (35M params, good balance)
                - 'esm2_t30_150M_UR50D' (150M params, GPU recommended)
                - 'esm2_t33_650M_UR50D' (650M params, GPU required)
            device (str): 'cuda' or 'cpu'
            use_mean_pooling (bool): Use mean pooling (else use CLS token)
        """
        if not ESM_AVAILABLE:
            raise ImportError("ESM not installed. Install with: pip install fair-esm")
        
        self.device = torch.device(device)
        self.model_name = model_name
        self.use_mean_pooling = use_mean_pooling
        
        print(f"Loading ESM-2 model: {model_name}...")
        
        # Load model
        self.model, self.alphabet = self._load_model(model_name)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.batch_converter = self.alphabet.get_batch_converter()
        
        # Get embedding dimension
        self.embedding_dim = self.model.embed_dim
        
        print(f"✓ ESM-2 loaded successfully")
        print(f"  Embedding dimension: {self.embedding_dim}")
        print(f"  Device: {self.device}")
        print(f"  Pooling: {'mean' if use_mean_pooling else 'CLS token'}")
        
    def _load_model(self, model_name):
        """Load ESM-2 model"""
        try:
            model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
            return model, alphabet
        except Exception as e:
            raise RuntimeError(f"Failed to load ESM-2 model {model_name}: {e}")
    
    @torch.no_grad()
    def embed_sequences(self, sequences: List[str], batch_size=32, 
                       show_progress=True) -> np.ndarray:
        """
        Generate embeddings for a list of sequences
        
        Args:
            sequences (List[str]): List of peptide sequences
            batch_size (int): Batch size for processing
            show_progress (bool): Show progress bar
            
        Returns:
            np.ndarray: Embeddings of shape (n_sequences, embedding_dim)
        """
        all_embeddings = []
        
        n_batches = (len(sequences) + batch_size - 1) // batch_size
        
        for i in range(0, len(sequences), batch_size):
            batch_sequences = sequences[i:i + batch_size]
            
            # Prepare batch data
            data = [(f"seq_{j}", seq) for j, seq in enumerate(batch_sequences)]
            batch_labels, batch_strs, batch_tokens = self.batch_converter(data)
            batch_tokens = batch_tokens.to(self.device)
            
            # Get embeddings
            results = self.model(batch_tokens, repr_layers=[self.model.num_layers])
            embeddings = results["representations"][self.model.num_layers]
            
            if self.use_mean_pooling:
                # Mean pooling (excluding special tokens)
                # Token 0 is <cls>, token -1 is <eos>
                embeddings = embeddings[:, 1:-1, :].mean(dim=1)
            else:
                # Use CLS token
                embeddings = embeddings[:, 0, :]
            
            all_embeddings.append(embeddings.cpu().numpy())
            
            if show_progress and i % (batch_size * 5) == 0:
                print(f"  Processed {min(i + batch_size, len(sequences))}/{len(sequences)} sequences...")
        
        embeddings_array = np.vstack(all_embeddings)
        
        if show_progress:
            print(f"✓ Generated embeddings: {embeddings_array.shape}")
        
        return embeddings_array
    
    def get_embedding_dim(self):
        """Get embedding dimension"""
        return self.embedding_dim
    
    def save_embeddings(self, embeddings, filepath):
        """
        Save embeddings to file
        
        Args:
            embeddings (np.ndarray): Embeddings array to save
            filepath (str): Path to save file
        """
        np.save(filepath, embeddings)
        print(f"✓ Saved embeddings to: {filepath}")
    
    @staticmethod
    def load_embeddings(filepath):
        """
        Load embeddings from file
        
        Args:
            filepath (str): Path to embeddings file
            
        Returns:
            np.ndarray: Loaded embeddings
        """
        embeddings = np.load(filepath)
        print(f"✓ Loaded embeddings: {embeddings.shape}")
        return embeddings
    
    @staticmethod
    def get_recommended_model(device_type, vram_gb=None):
        """
        Get recommended ESM-2 model based on hardware
        
        Args:
            device_type (str): 'cuda' or 'cpu'
            vram_gb (float): Available VRAM in GB (for GPU)
            
        Returns:
            str: Recommended model name
        """
        if device_type == 'cpu':
            return 'esm2_t12_35M_UR50D'  # 35M model works well on CPU
        else:
            if vram_gb is None or vram_gb < 6:
                return 'esm2_t12_35M_UR50D'  # 35M for low VRAM
            elif vram_gb < 12:
                return 'esm2_t30_150M_UR50D'  # 150M for medium VRAM
            else:
                return 'esm2_t33_650M_UR50D'  # 650M for high VRAM


def extract_esm2_features(sequences: List[str], model_name='esm2_t12_35M_UR50D',
                          device='cuda', batch_size=32) -> Dict[str, np.ndarray]:
    """
    Convenience function to extract ESM-2 features
    
    Args:
        sequences (List[str]): List of peptide sequences
        model_name (str): ESM-2 model variant
        device (str): 'cuda' or 'cpu'
        batch_size (int): Batch size for processing
        
    Returns:
        Dict containing:
            - 'embeddings': Feature embeddings
            - 'model_name': Model used
            - 'embedding_dim': Dimension of embeddings
    """
    embedder = ESM2Embedder(model_name=model_name, device=device)
    embeddings = embedder.embed_sequences(sequences, batch_size=batch_size)
    
    return {
        'embeddings': embeddings,
        'model_name': model_name,
        'embedding_dim': embedder.get_embedding_dim()
    }


# Amino acid vocabulary for sequence encoding
AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
AA_TO_IDX = {aa: idx + 1 for idx, aa in enumerate(AMINO_ACIDS)}  # 0 reserved for padding
AA_TO_IDX['<PAD>'] = 0
AA_TO_IDX['<UNK>'] = len(AA_TO_IDX)


def encode_sequences(sequences: List[str], max_length=200) -> torch.Tensor:
    """
    Encode peptide sequences as integer tensors
    
    Args:
        sequences (List[str]): List of peptide sequences
        max_length (int): Maximum sequence length (pad/truncate)
        
    Returns:
        torch.Tensor: Encoded sequences of shape (n_sequences, max_length)
    """
    encoded = []
    
    for seq in sequences:
        # Convert to indices
        seq_encoded = [AA_TO_IDX.get(aa, AA_TO_IDX['<UNK>']) for aa in seq.upper()]
        
        # Pad or truncate
        if len(seq_encoded) < max_length:
            seq_encoded += [AA_TO_IDX['<PAD>']] * (max_length - len(seq_encoded))
        else:
            seq_encoded = seq_encoded[:max_length]
        
        encoded.append(seq_encoded)
    
    return torch.tensor(encoded, dtype=torch.long)


def decode_sequence(encoded_seq: torch.Tensor) -> str:
    """
    Decode integer tensor back to peptide sequence
    
    Args:
        encoded_seq (torch.Tensor): Encoded sequence tensor
        
    Returns:
        str: Decoded peptide sequence
    """
    idx_to_aa = {idx: aa for aa, idx in AA_TO_IDX.items()}
    
    decoded = []
    for idx in encoded_seq.tolist():
        aa = idx_to_aa.get(idx, '<UNK>')
        if aa == '<PAD>':
            break
        decoded.append(aa)
    
    return ''.join(decoded)


def get_esm2_embedder(model_size='35M', device='cuda', use_mean_pooling=True):
    """
    Factory function to create ESM2Embedder with simplified size selection
    
    Args:
        model_size (str): Model size - '8M', '35M', '150M', or '650M'
        device (str): 'cuda' or 'cpu'
        use_mean_pooling (bool): Use mean pooling (else use CLS token)
        
    Returns:
        ESM2Embedder: Initialized embedder instance
    """
    model_map = {
        '8M': 'esm2_t6_8M_UR50D',
        '35M': 'esm2_t12_35M_UR50D',
        '150M': 'esm2_t30_150M_UR50D',
        '650M': 'esm2_t33_650M_UR50D'
    }
    
    if model_size not in model_map:
        raise ValueError(f"Invalid model_size: {model_size}. Choose from: {list(model_map.keys())}")
    
    model_name = model_map[model_size]
    return ESM2Embedder(model_name=model_name, device=device, use_mean_pooling=use_mean_pooling)
