"""
Neural Network Architectures for ACP Classification
Includes CNN, BiLSTM, and Transformer models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ACPCNNClassifier(nn.Module):
    """
    1D Convolutional Neural Network for peptide sequence classification
    Uses multiple filter sizes to capture different n-gram patterns
    """
    
    def __init__(self, vocab_size=21, embedding_dim=128, num_filters=256,
                 filter_sizes=[3, 5, 7, 9], dropout=0.5, max_length=200):
        """
        Args:
            vocab_size (int): Size of amino acid vocabulary (20 + padding)
            embedding_dim (int): Dimension of character embeddings
            num_filters (int): Number of filters per filter size
            filter_sizes (list): List of filter sizes (n-gram sizes)
            dropout (float): Dropout rate
            max_length (int): Maximum sequence length
        """
        super(ACPCNNClassifier, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Multiple convolutional layers with different kernel sizes
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embedding_dim,
                     out_channels=num_filters,
                     kernel_size=k)
            for k in filter_sizes
        ])
        
        # Batch normalization for each conv layer
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(num_filters) for _ in filter_sizes
        ])
        
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layers
        self.fc1 = nn.Linear(len(filter_sizes) * num_filters, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 2)  # Binary classification
        
        self.layer_norm = nn.LayerNorm(256)
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_length)
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, 2)
        """
        # Embedding: (batch, seq_len) -> (batch, seq_len, embed_dim)
        embedded = self.embedding(x)
        
        # Transpose for conv1d: (batch, embed_dim, seq_len)
        embedded = embedded.transpose(1, 2)
        
        # Apply convolutions and pooling
        conv_outputs = []
        for conv, bn in zip(self.convs, self.batch_norms):
            # Conv: (batch, num_filters, seq_len - kernel_size + 1)
            conv_out = F.relu(bn(conv(embedded)))
            # Max pool over time: (batch, num_filters)
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
            conv_outputs.append(pooled)
        
        # Concatenate all filters: (batch, num_filters * len(filter_sizes))
        concatenated = torch.cat(conv_outputs, dim=1)
        concatenated = self.dropout(concatenated)
        
        # Fully connected layers
        fc1_out = F.relu(self.layer_norm(self.fc1(concatenated)))
        fc1_out = self.dropout(fc1_out)
        
        fc2_out = F.relu(self.fc2(fc1_out))
        fc2_out = self.dropout(fc2_out)
        
        logits = self.fc3(fc2_out)
        
        return logits


class ACPBiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM with Attention mechanism for ACP classification
    """
    
    def __init__(self, vocab_size=21, embedding_dim=128, hidden_dim=256,
                 num_layers=2, dropout=0.5, use_attention=True):
        """
        Args:
            vocab_size (int): Size of amino acid vocabulary
            embedding_dim (int): Dimension of character embeddings
            hidden_dim (int): Hidden dimension of LSTM
            num_layers (int): Number of LSTM layers
            dropout (float): Dropout rate
            use_attention (bool): Whether to use attention mechanism
        """
        super(ACPBiLSTMClassifier, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_attention = use_attention
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Attention mechanism
        if use_attention:
            self.attention = AttentionLayer(hidden_dim * 2)
        
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layers
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)
        
        self.layer_norm = nn.LayerNorm(128)
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_length)
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, 2)
        """
        # Embedding: (batch, seq_len, embed_dim)
        embedded = self.embedding(x)
        embedded = self.dropout(embedded)
        
        # LSTM: (batch, seq_len, hidden_dim * 2)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        
        if self.use_attention:
            # Apply attention: (batch, hidden_dim * 2)
            attended, attention_weights = self.attention(lstm_out)
            output = attended
        else:
            # Use last hidden states from both directions
            # hidden: (num_layers * 2, batch, hidden_dim)
            forward_hidden = hidden[-2, :, :]
            backward_hidden = hidden[-1, :, :]
            output = torch.cat([forward_hidden, backward_hidden], dim=1)
        
        output = self.dropout(output)
        
        # Fully connected layers
        fc1_out = F.relu(self.layer_norm(self.fc1(output)))
        fc1_out = self.dropout(fc1_out)
        
        fc2_out = F.relu(self.fc2(fc1_out))
        fc2_out = self.dropout(fc2_out)
        
        logits = self.fc3(fc2_out)
        
        return logits


class AttentionLayer(nn.Module):
    """
    Attention mechanism for BiLSTM
    """
    
    def __init__(self, hidden_dim):
        super(AttentionLayer, self).__init__()
        self.attention_weights = nn.Linear(hidden_dim, 1, bias=False)
        
    def forward(self, lstm_output):
        """
        Args:
            lstm_output (torch.Tensor): LSTM output (batch, seq_len, hidden_dim)
            
        Returns:
            tuple: (attended_output, attention_weights)
        """
        # Calculate attention scores: (batch, seq_len, 1)
        attention_scores = self.attention_weights(lstm_output)
        
        # Apply softmax: (batch, seq_len, 1)
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Apply attention: (batch, hidden_dim)
        attended = torch.sum(attention_weights * lstm_output, dim=1)
        
        return attended, attention_weights


class ACPTransformer(nn.Module):
    """
    Lightweight Transformer encoder for ACP classification
    """
    
    def __init__(self, vocab_size=21, embedding_dim=128, num_heads=8,
                 num_layers=4, dim_feedforward=512, dropout=0.1, max_length=200):
        """
        Args:
            vocab_size (int): Size of amino acid vocabulary
            embedding_dim (int): Dimension of embeddings
            num_heads (int): Number of attention heads
            num_layers (int): Number of transformer layers
            dim_feedforward (int): Dimension of feedforward network
            dropout (float): Dropout rate
            max_length (int): Maximum sequence length
        """
        super(ACPTransformer, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.pos_encoder = PositionalEncoding(embedding_dim, dropout, max_length)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Classification head
        self.fc1 = nn.Linear(embedding_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)
        
        self.layer_norm = nn.LayerNorm(128)
        
    def forward(self, x, mask=None):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_length)
            mask (torch.Tensor): Padding mask
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, 2)
        """
        # Embedding with positional encoding
        embedded = self.embedding(x) * math.sqrt(self.embedding.embedding_dim)
        embedded = self.pos_encoder(embedded)
        
        # Create padding mask if not provided
        if mask is None:
            mask = (x == 0)  # Padding token is 0
        
        # Transformer encoding
        encoded = self.transformer_encoder(embedded, src_key_padding_mask=mask)
        
        # Global average pooling (excluding padding)
        mask_expanded = mask.unsqueeze(-1).expand(encoded.size())
        sum_encoded = torch.sum(encoded * (~mask_expanded), dim=1)
        lengths = torch.sum(~mask, dim=1, keepdim=True).float()
        pooled = sum_encoded / lengths
        
        pooled = self.dropout(pooled)
        
        # Classification head
        fc1_out = F.relu(self.layer_norm(self.fc1(pooled)))
        fc1_out = self.dropout(fc1_out)
        
        fc2_out = F.relu(self.fc2(fc1_out))
        fc2_out = self.dropout(fc2_out)
        
        logits = self.fc3(fc2_out)
        
        return logits


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer
    """
    
    def __init__(self, d_model, dropout=0.1, max_len=200):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor (batch, seq_len, d_model)
            
        Returns:
            torch.Tensor: Input with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


def get_model(model_type, device='cuda', **kwargs):
    """
    Factory function to create models
    
    Args:
        model_type (str): Type of model ('cnn', 'bilstm', 'transformer')
        device (str): Device to place model on
        **kwargs: Additional model parameters
        
    Returns:
        nn.Module: Initialized model
    """
    model_classes = {
        'cnn': ACPCNNClassifier,
        'bilstm': ACPBiLSTMClassifier,
        'transformer': ACPTransformer
    }
    
    if model_type.lower() not in model_classes:
        raise ValueError(f"Unknown model type: {model_type}. "
                        f"Available: {list(model_classes.keys())}")
    
    model = model_classes[model_type.lower()](**kwargs)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n{model_type.upper()} Model created:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Device: {device}")
    
    return model
