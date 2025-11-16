"""
Hybrid Models: Combining ESM-2 embeddings with CNN/BiLSTM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridCNN(nn.Module):
    """
    Hybrid model: ESM-2 embeddings + CNN classifier
    Uses pre-computed ESM-2 embeddings as input features
    """
    
    def __init__(self, input_dim=480, num_filters=256, filter_sizes=[3, 5, 7],
                 dropout=0.5, hidden_dims=[256, 128]):
        """
        Args:
            input_dim (int): Dimension of ESM-2 embeddings
            num_filters (int): Number of filters per size
            filter_sizes (list): Convolutional filter sizes
            dropout (float): Dropout rate
            hidden_dims (list): Hidden layer dimensions
        """
        super(HybridCNN, self).__init__()
        
        # Project embeddings if needed
        self.projection = nn.Linear(input_dim, 256)
        
        # Multiple 1D convolutions
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=1, out_channels=num_filters, kernel_size=k)
            for k in filter_sizes
        ])
        
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(num_filters) for _ in filter_sizes
        ])
        
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layers
        fc_input_dim = len(filter_sizes) * num_filters
        layers = []
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(fc_input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            layers.append(nn.LayerNorm(hidden_dim))
            fc_input_dim = hidden_dim
        
        layers.append(nn.Linear(fc_input_dim, 2))
        
        self.classifier = nn.Sequential(*layers)
        
    def forward(self, x):
        """
        Args:
            x (torch.Tensor): ESM-2 embeddings of shape (batch, embed_dim)
            
        Returns:
            torch.Tensor: Logits of shape (batch, 2)
        """
        # Project embeddings
        x = F.relu(self.projection(x))
        
        # Add channel dimension: (batch, 1, embed_dim)
        x = x.unsqueeze(1)
        
        # Apply convolutions
        conv_outputs = []
        for conv, bn in zip(self.convs, self.batch_norms):
            conv_out = F.relu(bn(conv(x)))
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
            conv_outputs.append(pooled)
        
        # Concatenate
        concatenated = torch.cat(conv_outputs, dim=1)
        concatenated = self.dropout(concatenated)
        
        # Classification
        logits = self.classifier(concatenated)
        
        return logits


class HybridBiLSTM(nn.Module):
    """
    Hybrid model: ESM-2 embeddings + BiLSTM classifier
    """
    
    def __init__(self, input_dim=480, hidden_dim=256, num_layers=2,
                 dropout=0.5, use_attention=True, hidden_dims=[128, 64]):
        """
        Args:
            input_dim (int): Dimension of ESM-2 embeddings
            hidden_dim (int): LSTM hidden dimension
            num_layers (int): Number of LSTM layers
            dropout (float): Dropout rate
            use_attention (bool): Use attention mechanism
            hidden_dims (list): FC layer dimensions
        """
        super(HybridBiLSTM, self).__init__()
        
        self.use_attention = use_attention
        
        # Project embeddings
        self.projection = nn.Linear(input_dim, 256)
        
        # Since we have sequence-level embeddings, treat as single timestep
        # or we can expand and use LSTM
        self.use_sequence = False
        
        if not self.use_sequence:
            # Direct classification from embeddings
            fc_input_dim = 256
            layers = []
            
            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(fc_input_dim, hidden_dim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
                layers.append(nn.LayerNorm(hidden_dim))
                fc_input_dim = hidden_dim
            
            layers.append(nn.Linear(fc_input_dim, 2))
            
            self.classifier = nn.Sequential(*layers)
        
    def forward(self, x):
        """
        Args:
            x (torch.Tensor): ESM-2 embeddings (batch, embed_dim)
            
        Returns:
            torch.Tensor: Logits (batch, 2)
        """
        x = F.relu(self.projection(x))
        x = self.classifier(x)
        return x


class HybridTransformerClassifier(nn.Module):
    """
    Hybrid: ESM-2 embeddings + Transformer classifier
    """
    
    def __init__(self, input_dim=480, num_heads=8, num_layers=2,
                 dim_feedforward=512, dropout=0.1):
        """
        Args:
            input_dim (int): ESM-2 embedding dimension
            num_heads (int): Number of attention heads
            num_layers (int): Number of transformer layers
            dim_feedforward (int): FFN dimension
            dropout (float): Dropout rate
        """
        super(HybridTransformerClassifier, self).__init__()
        
        self.projection = nn.Linear(input_dim, 256)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )
        
    def forward(self, x):
        """
        Args:
            x (torch.Tensor): ESM-2 embeddings (batch, embed_dim)
            
        Returns:
            torch.Tensor: Logits (batch, 2)
        """
        # Project and add sequence dimension
        x = F.relu(self.projection(x))
        x = x.unsqueeze(1)  # (batch, 1, 256)
        
        # Transformer
        x = self.transformer(x)
        x = x.squeeze(1)  # (batch, 256)
        
        # Classify
        logits = self.classifier(x)
        return logits


def get_hybrid_model(model_type, esm_embedding_dim=480, device='cuda', **kwargs):
    """
    Factory function for hybrid models
    
    Args:
        model_type (str): 'hybrid_cnn', 'hybrid_bilstm', 'hybrid_transformer'
        esm_embedding_dim (int): ESM-2 embedding dimension
        device (str): Device to place model on
        **kwargs: Additional model arguments
        
    Returns:
        nn.Module: Initialized hybrid model
    """
    models = {
        'hybrid_cnn': HybridCNN,
        'hybrid_bilstm': HybridBiLSTM,
        'hybrid_transformer': HybridTransformerClassifier
    }
    
    if model_type.lower() not in models:
        raise ValueError(f"Unknown model: {model_type}")
    
    model = models[model_type.lower()](input_dim=esm_embedding_dim, **kwargs)
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n{model_type.upper()} created:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Device: {device}")
    
    return model
