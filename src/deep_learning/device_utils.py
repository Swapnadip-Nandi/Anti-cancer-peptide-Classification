"""
Device Detection and Management Utilities
Auto-detects GPU/CPU availability and manages device placement
"""

import torch
import platform

class DeviceManager:
    """Manages device detection and placement for deep learning models"""
    
    def __init__(self, prefer_gpu=True):
        """
        Initialize device manager
        
        Args:
            prefer_gpu (bool): Prefer GPU if available
        """
        self.prefer_gpu = prefer_gpu
        self.device = self._detect_device()
        self.device_info = self._get_device_info()
        
    def _detect_device(self):
        """
        Auto-detect best available device
        
        Returns:
            torch.device: Selected device
        """
        if self.prefer_gpu and torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        else:
            device = torch.device('cpu')
            print(f"✓ Running on CPU: {platform.processor()}")
            if torch.cuda.is_available():
                print(f"  (GPU available but not selected)")
        
        return device
    
    def _get_device_info(self):
        """Get detailed device information"""
        info = {
            'device_type': self.device.type,
            'device_name': None,
            'memory_gb': None,
            'cuda_version': None
        }
        
        if self.device.type == 'cuda':
            info['device_name'] = torch.cuda.get_device_name(0)
            info['memory_gb'] = torch.cuda.get_device_properties(0).total_memory / 1024**3
            info['cuda_version'] = torch.version.cuda
        else:
            info['device_name'] = platform.processor()
            
        return info
    
    def to_device(self, *tensors_or_models):
        """
        Move tensors or models to the selected device
        
        Args:
            *tensors_or_models: Tensors or models to move
            
        Returns:
            tuple or single: Moved tensors/models
        """
        moved = []
        for item in tensors_or_models:
            if hasattr(item, 'to'):
                moved.append(item.to(self.device))
            else:
                moved.append(item)
        
        return moved[0] if len(moved) == 1 else tuple(moved)
    
    def empty_cache(self):
        """Clear GPU cache if using CUDA"""
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
    
    def get_memory_stats(self):
        """Get current memory statistics"""
        if self.device.type == 'cuda':
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            reserved = torch.cuda.memory_reserved(0) / 1024**3
            return {
                'allocated_gb': allocated,
                'reserved_gb': reserved,
                'free_gb': self.device_info['memory_gb'] - reserved
            }
        return None
    
    def __str__(self):
        return f"Device: {self.device} ({self.device_info['device_name']})"


def get_optimal_batch_size(device_type, model_type='small'):
    """
    Recommend optimal batch size based on device and model
    
    Args:
        device_type (str): 'cuda' or 'cpu'
        model_type (str): 'small', 'medium', 'large'
        
    Returns:
        int: Recommended batch size
    """
    if device_type == 'cuda':
        # Assuming 4GB VRAM (RTX 3050)
        batch_sizes = {
            'small': 64,      # CNN, BiLSTM with embeddings
            'medium': 32,     # Transformer, larger models
            'large': 16       # ESM-2 150M+
        }
    else:
        # CPU optimized batch sizes
        batch_sizes = {
            'small': 32,
            'medium': 16,
            'large': 8
        }
    
    return batch_sizes.get(model_type, 32)


def get_optimal_num_workers():
    """Get optimal number of workers for data loading"""
    import psutil
    cpu_count = psutil.cpu_count(logical=False)
    # Use half of physical cores, max 8
    return min(cpu_count // 2, 8)
