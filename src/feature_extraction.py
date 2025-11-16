"""
Feature extraction module for Anti-Cancer Peptides (ACP) classification.
Implements AAC, DPC, TPC, and IPseAAC feature extraction methods.
"""

import numpy as np
from typing import List, Dict, Tuple
import pandas as pd
from itertools import product

class FeatureExtractor:
    def __init__(self):
        self.amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
        
        # Physicochemical properties for IPseAAC
        self.physicochemical_properties = {
            'hydrophobicity': {
                'A': 0.62, 'C': 0.29, 'D': -0.90, 'E': -0.74, 'F': 1.19,
                'G': 0.48, 'H': -0.40, 'I': 1.38, 'K': -1.50, 'L': 1.06,
                'M': 0.64, 'N': -0.78, 'P': 0.12, 'Q': -0.85, 'R': -2.53,
                'S': -0.18, 'T': -0.05, 'V': 1.08, 'W': 0.81, 'Y': 0.26
            },
            'hydrophilicity': {
                'A': -0.5, 'C': -1.0, 'D': 3.0, 'E': 3.0, 'F': -2.5,
                'G': 0.0, 'H': -0.5, 'I': -1.8, 'K': 3.0, 'L': -1.8,
                'M': -1.3, 'N': 0.2, 'P': 0.0, 'Q': 0.2, 'R': 3.0,
                'S': 0.3, 'T': -0.4, 'V': -1.5, 'W': -3.4, 'Y': -2.3
            },
            'charge': {
                'A': 0, 'C': 0, 'D': -1, 'E': -1, 'F': 0,
                'G': 0, 'H': 1, 'I': 0, 'K': 1, 'L': 0,
                'M': 0, 'N': 0, 'P': 0, 'Q': 0, 'R': 1,
                'S': 0, 'T': 0, 'V': 0, 'W': 0, 'Y': 0
            },
            'flexibility': {
                'A': 0.36, 'C': 0.35, 'D': 0.51, 'E': 0.50, 'F': 0.31,
                'G': 0.54, 'H': 0.32, 'I': 0.46, 'K': 0.47, 'L': 0.37,
                'M': 0.30, 'N': 0.46, 'P': 0.51, 'Q': 0.49, 'R': 0.53,
                'S': 0.51, 'T': 0.43, 'V': 0.39, 'W': 0.31, 'Y': 0.42
            },
            'polarity': {
                'A': 8.1, 'C': 5.5, 'D': 13.0, 'E': 12.3, 'F': 5.2,
                'G': 9.0, 'H': 10.4, 'I': 5.2, 'K': 11.3, 'L': 4.9,
                'M': 5.7, 'N': 11.6, 'P': 8.0, 'Q': 10.5, 'R': 10.5,
                'S': 9.2, 'T': 8.6, 'V': 5.9, 'W': 5.4, 'Y': 6.2
            },
            'polarizability': {
                'A': 0.046, 'C': 0.128, 'D': 0.105, 'E': 0.151, 'F': 0.290,
                'G': 0.000, 'H': 0.230, 'I': 0.186, 'K': 0.219, 'L': 0.186,
                'M': 0.221, 'N': 0.134, 'P': 0.131, 'Q': 0.180, 'R': 0.291,
                'S': 0.062, 'T': 0.108, 'V': 0.140, 'W': 0.409, 'Y': 0.298
            },
            'solvent_accessibility': {
                'A': 1.18, 'C': 1.48, 'D': 1.60, 'E': 1.56, 'F': 1.13,
                'G': 1.48, 'H': 1.68, 'I': 1.02, 'K': 1.15, 'L': 1.06,
                'M': 1.40, 'N': 1.61, 'P': 1.80, 'Q': 1.56, 'R': 1.93,
                'S': 1.42, 'T': 1.32, 'V': 1.06, 'W': 1.08, 'Y': 1.39
            },
            'rigidity': {
                'A': 0.64, 'C': 0.65, 'D': 0.49, 'E': 0.50, 'F': 0.69,
                'G': 0.46, 'H': 0.68, 'I': 0.54, 'K': 0.53, 'L': 0.63,
                'M': 0.70, 'N': 0.54, 'P': 0.49, 'Q': 0.51, 'R': 0.47,
                'S': 0.49, 'T': 0.57, 'V': 0.61, 'W': 0.69, 'Y': 0.58
            }
        }
        
    def amino_acid_composition(self, sequence: str) -> np.ndarray:
        """
        Calculate Amino Acid Composition (AAC) features.
        Returns 20-dimensional vector representing frequency of each amino acid.
        """
        composition = np.zeros(20)
        seq_len = len(sequence)
        
        if seq_len == 0:
            return composition
            
        for i, aa in enumerate(self.amino_acids):
            composition[i] = sequence.count(aa) / seq_len
            
        return composition
    
    def dipeptide_composition(self, sequence: str) -> np.ndarray:
        """
        Calculate Dipeptide Composition (DPC) features.
        Returns 400-dimensional vector (20x20 combinations).
        """
        dipeptides = [''.join(pair) for pair in product(self.amino_acids, repeat=2)]
        composition = np.zeros(400)
        
        if len(sequence) < 2:
            return composition
            
        total_dipeptides = len(sequence) - 1
        
        for i, dipeptide in enumerate(dipeptides):
            count = 0
            for j in range(len(sequence) - 1):
                if sequence[j:j+2] == dipeptide:
                    count += 1
            composition[i] = count / total_dipeptides if total_dipeptides > 0 else 0
            
        return composition
    
    def tripeptide_composition(self, sequence: str) -> np.ndarray:
        """
        Calculate Tripeptide Composition (TPC) features.
        Returns 8000-dimensional vector (20x20x20 combinations).
        """
        tripeptides = [''.join(triplet) for triplet in product(self.amino_acids, repeat=3)]
        composition = np.zeros(8000)
        
        if len(sequence) < 3:
            return composition
            
        total_tripeptides = len(sequence) - 2
        
        for i, tripeptide in enumerate(tripeptides):
            count = 0
            for j in range(len(sequence) - 2):
                if sequence[j:j+3] == tripeptide:
                    count += 1
            composition[i] = count / total_tripeptides if total_tripeptides > 0 else 0
            
        return composition
    
    def calculate_sequence_order_correlation(self, sequence: str, property_name: str, lag: int) -> float:
        """
        Calculate sequence order correlation for a given physicochemical property.
        """
        if len(sequence) <= lag:
            return 0.0
            
        property_values = self.physicochemical_properties[property_name]
        correlations = []
        
        for i in range(len(sequence) - lag):
            if sequence[i] in property_values and sequence[i + lag] in property_values:
                correlations.append(
                    (property_values[sequence[i]] - property_values[sequence[i + lag]]) ** 2
                )
        
        return sum(correlations) / len(correlations) if correlations else 0.0
    
    def improved_pseudo_amino_acid_composition(self, sequence: str, lamda: int = 1) -> np.ndarray:
        """
        Calculate Improved Pseudo Amino Acid Composition (IPseAAC) features.
        Returns (20 + lamda * num_properties) dimensional vector.
        """
        # Start with AAC
        aac = self.amino_acid_composition(sequence)
        
        # Calculate sequence order correlations
        properties = list(self.physicochemical_properties.keys())
        correlations = []
        
        for lag in range(1, lamda + 1):
            for prop in properties:
                correlation = self.calculate_sequence_order_correlation(sequence, prop, lag)
                correlations.append(correlation)
        
        # Combine AAC and correlations
        pseudo_aac = np.concatenate([aac, correlations])
        
        # Normalize
        total_sum = np.sum(pseudo_aac) + 1e-10  # Add small value to avoid division by zero
        normalized_pseudo_aac = pseudo_aac / total_sum
        
        return normalized_pseudo_aac
    
    def extract_all_features(self, sequences: List[str]) -> Dict[str, np.ndarray]:
        """
        Extract all feature types for a list of sequences.
        Returns dictionary with feature matrices.
        """
        n_sequences = len(sequences)
        
        # Initialize feature matrices
        features = {
            'AAC': np.zeros((n_sequences, 20)),
            'DPC': np.zeros((n_sequences, 400)),
            'TPC': np.zeros((n_sequences, 8000)),
            'IPseAAC': np.zeros((n_sequences, 20 + 8))  # 20 AAC + 1*8 properties
        }
        
        print("Extracting features...")
        for i, sequence in enumerate(sequences):
            if i % 100 == 0:
                print(f"Processing sequence {i+1}/{n_sequences}")
                
            features['AAC'][i] = self.amino_acid_composition(sequence)
            features['DPC'][i] = self.dipeptide_composition(sequence)
            features['TPC'][i] = self.tripeptide_composition(sequence)
            features['IPseAAC'][i] = self.improved_pseudo_amino_acid_composition(sequence)
        
        print("Feature extraction complete!")
        return features
    
    def extract_combined_features(self, sequences: List[str], 
                                feature_types: List[str] = None) -> np.ndarray:
        """
        Extract and combine specified feature types.
        """
        if feature_types is None:
            feature_types = ['AAC', 'DPC', 'IPseAAC']  # Skip TPC for efficiency
            
        all_features = self.extract_all_features(sequences)
        
        # Combine selected features
        combined = []
        for feat_type in feature_types:
            if feat_type in all_features:
                combined.append(all_features[feat_type])
        
        if combined:
            return np.hstack(combined)
        else:
            raise ValueError("No valid feature types specified")

def test_feature_extraction():
    """Test the feature extraction methods."""
    extractor = FeatureExtractor()
    
    # Test sequences
    sequences = [
        "FLPIIAKLLSGLL",
        "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
        "GIGKFLHSAKKFGKAFVGEIMNS"
    ]
    
    print("Testing feature extraction methods...")
    
    for i, seq in enumerate(sequences):
        print(f"\nSequence {i+1}: {seq}")
        print(f"Length: {len(seq)}")
        
        # Test AAC
        aac = extractor.amino_acid_composition(seq)
        print(f"AAC shape: {aac.shape}, sum: {aac.sum():.3f}")
        
        # Test DPC
        dpc = extractor.dipeptide_composition(seq)
        print(f"DPC shape: {dpc.shape}, sum: {dpc.sum():.3f}")
        
        # Test IPseAAC
        ipseaac = extractor.improved_pseudo_amino_acid_composition(seq)
        print(f"IPseAAC shape: {ipseaac.shape}, sum: {ipseaac.sum():.3f}")
    
    # Test batch extraction
    print("\nTesting batch feature extraction...")
    features = extractor.extract_all_features(sequences)
    
    for feat_type, feat_matrix in features.items():
        print(f"{feat_type} shape: {feat_matrix.shape}")
        print(f"{feat_type} mean: {feat_matrix.mean():.6f}")

if __name__ == "__main__":
    test_feature_extraction()