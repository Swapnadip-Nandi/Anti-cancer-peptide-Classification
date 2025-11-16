"""
Dimensionality reduction module for Anti-Cancer Peptides (ACP) classification.
Implements PCA for feature selection and dimensionality reduction.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, List
import pandas as pd

class DimensionalityReducer:
    def __init__(self):
        self.pca_models = {}
        self.scalers = {}
        
    def apply_pca(self, X_train: np.ndarray, X_test: np.ndarray, 
                  feature_name: str, n_components: float = 0.95, 
                  standardize: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Apply PCA to reduce dimensionality while preserving variance.
        
        Args:
            X_train: Training feature matrix
            X_test: Test feature matrix
            feature_name: Name of the feature type for storing models
            n_components: Number of components or variance to preserve
            standardize: Whether to standardize features before PCA
            
        Returns:
            Reduced training features, reduced test features, PCA info
        """
        print(f"Applying PCA to {feature_name} features...")
        print(f"Original shape: {X_train.shape}")
        
        # Standardize if requested
        if standardize:
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            self.scalers[feature_name] = scaler
        else:
            X_train_scaled = X_train
            X_test_scaled = X_test
        
        # Apply PCA
        if isinstance(n_components, float) and n_components < 1.0:
            # Find number of components for desired variance
            pca_temp = PCA()
            pca_temp.fit(X_train_scaled)
            cumsum_variance = np.cumsum(pca_temp.explained_variance_ratio_)
            n_components_actual = np.argmax(cumsum_variance >= n_components) + 1
        else:
            n_components_actual = int(n_components)
        
        # Fit final PCA
        pca = PCA(n_components=n_components_actual, random_state=42)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)
        
        # Store model
        self.pca_models[feature_name] = pca
        
        # Calculate metrics
        total_variance_explained = np.sum(pca.explained_variance_ratio_)
        
        pca_info = {
            'n_components': n_components_actual,
            'variance_explained': total_variance_explained,
            'explained_variance_ratio': pca.explained_variance_ratio_,
            'original_dims': X_train.shape[1],
            'reduced_dims': X_train_pca.shape[1]
        }
        
        print(f"Reduced shape: {X_train_pca.shape}")
        print(f"Components: {n_components_actual}")
        print(f"Variance explained: {total_variance_explained:.3f}")
        print(f"Compression ratio: {X_train_pca.shape[1]/X_train.shape[1]:.3f}")
        
        return X_train_pca, X_test_pca, pca_info
    
    def apply_pca_to_all_features(self, features_train: Dict[str, np.ndarray], 
                                 features_test: Dict[str, np.ndarray],
                                 variance_thresholds: Dict[str, float] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Dict]]:
        """
        Apply PCA to all feature types with appropriate thresholds.
        """
        if variance_thresholds is None:
            variance_thresholds = {
                'AAC': 0.95,      # Keep most variance for small feature space
                'DPC': 0.90,      # Moderate reduction for medium feature space
                'TPC': 0.80,      # More aggressive reduction for large feature space
                'IPseAAC': 0.95   # Keep most variance for small feature space
            }
        
        reduced_train = {}
        reduced_test = {}
        pca_info = {}
        
        for feature_type in features_train.keys():
            threshold = variance_thresholds.get(feature_type, 0.90)
            
            X_train_reduced, X_test_reduced, info = self.apply_pca(
                features_train[feature_type],
                features_test[feature_type],
                feature_type,
                threshold
            )
            
            reduced_train[feature_type] = X_train_reduced
            reduced_test[feature_type] = X_test_reduced
            pca_info[feature_type] = info
        
        return reduced_train, reduced_test, pca_info
    
    def plot_variance_explained(self, pca_info: Dict[str, Dict], save_path: str = None):
        """
        Plot variance explained by components for different feature types.
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, (feature_type, info) in enumerate(pca_info.items()):
            if i >= 4:  # Only plot first 4 feature types
                break
                
            # Plot cumulative variance
            cumvar = np.cumsum(info['explained_variance_ratio'])
            components = range(1, len(cumvar) + 1)
            
            axes[i].plot(components, cumvar, 'bo-', markersize=4)
            axes[i].axhline(y=0.95, color='r', linestyle='--', alpha=0.7, label='95% variance')
            axes[i].axhline(y=0.90, color='orange', linestyle='--', alpha=0.7, label='90% variance')
            axes[i].set_xlabel('Number of Components')
            axes[i].set_ylabel('Cumulative Variance Explained')
            axes[i].set_title(f'{feature_type} - PCA Variance Explained')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()
            
            # Add text with final info
            final_variance = info['variance_explained']
            n_components = info['n_components']
            axes[i].text(0.05, 0.05, f'Components: {n_components}\nVariance: {final_variance:.3f}', 
                        transform=axes[i].transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Variance plot saved to {save_path}")
        
        plt.show()
    
    def get_feature_importance(self, feature_type: str, top_n: int = 10) -> List[Tuple[int, float]]:
        """
        Get the most important original features for a given PCA model.
        """
        if feature_type not in self.pca_models:
            raise ValueError(f"PCA model for {feature_type} not found")
        
        pca = self.pca_models[feature_type]
        
        # Calculate feature importance as sum of absolute loadings across all components
        importance = np.sum(np.abs(pca.components_), axis=0)
        
        # Get top features
        top_indices = np.argsort(importance)[-top_n:][::-1]
        top_importance = [(idx, importance[idx]) for idx in top_indices]
        
        return top_importance
    
    def combine_reduced_features(self, reduced_features: Dict[str, np.ndarray], 
                               feature_types: List[str] = None) -> np.ndarray:
        """
        Combine reduced features from multiple feature types.
        """
        if feature_types is None:
            feature_types = list(reduced_features.keys())
        
        combined = []
        for feat_type in feature_types:
            if feat_type in reduced_features:
                combined.append(reduced_features[feat_type])
        
        if combined:
            return np.hstack(combined)
        else:
            raise ValueError("No valid feature types found")
    
    def transform_new_data(self, new_features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Transform new data using fitted PCA models.
        """
        transformed = {}
        
        for feature_type, features in new_features.items():
            if feature_type in self.pca_models:
                # Apply scaler if available
                if feature_type in self.scalers:
                    features_scaled = self.scalers[feature_type].transform(features)
                else:
                    features_scaled = features
                
                # Apply PCA
                transformed[feature_type] = self.pca_models[feature_type].transform(features_scaled)
            else:
                print(f"Warning: No PCA model found for {feature_type}")
                transformed[feature_type] = features
        
        return transformed
    
    def print_reduction_summary(self, pca_info: Dict[str, Dict]):
        """
        Print a summary of dimensionality reduction results.
        """
        print("\n" + "="*60)
        print("DIMENSIONALITY REDUCTION SUMMARY")
        print("="*60)
        
        total_original = 0
        total_reduced = 0
        
        for feature_type, info in pca_info.items():
            original = info['original_dims']
            reduced = info['reduced_dims']
            variance = info['variance_explained']
            compression = reduced / original
            
            total_original += original
            total_reduced += reduced
            
            print(f"\n{feature_type}:")
            print(f"  Original dimensions: {original}")
            print(f"  Reduced dimensions: {reduced}")
            print(f"  Compression ratio: {compression:.3f}")
            print(f"  Variance preserved: {variance:.3f}")
        
        overall_compression = total_reduced / total_original
        print(f"\nOVERALL:")
        print(f"  Total original dimensions: {total_original}")
        print(f"  Total reduced dimensions: {total_reduced}")
        print(f"  Overall compression ratio: {overall_compression:.3f}")
        print("="*60)

def test_dimensionality_reduction():
    """Test the dimensionality reduction functionality."""
    # Create sample data
    np.random.seed(42)
    
    # Simulate different feature types with different dimensions
    n_samples = 100
    features_train = {
        'AAC': np.random.rand(n_samples, 20),
        'DPC': np.random.rand(n_samples, 400),
        'IPseAAC': np.random.rand(n_samples, 28)
    }
    
    features_test = {
        'AAC': np.random.rand(30, 20),
        'DPC': np.random.rand(30, 400), 
        'IPseAAC': np.random.rand(30, 28)
    }
    
    # Test dimensionality reduction
    reducer = DimensionalityReducer()
    
    reduced_train, reduced_test, pca_info = reducer.apply_pca_to_all_features(
        features_train, features_test
    )
    
    # Print summary
    reducer.print_reduction_summary(pca_info)
    
    # Test feature combination
    combined_train = reducer.combine_reduced_features(reduced_train)
    combined_test = reducer.combine_reduced_features(reduced_test)
    
    print(f"\nCombined features shape:")
    print(f"  Training: {combined_train.shape}")
    print(f"  Test: {combined_test.shape}")

if __name__ == "__main__":
    test_dimensionality_reduction()