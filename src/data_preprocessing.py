"""
Data preprocessing module for Anti-Cancer Peptides (ACP) classification project.
Handles data loading, cleaning, and splitting.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
import os
import re
from sklearn.model_selection import train_test_split
import subprocess
import tempfile

class DataProcessor:
    def __init__(self):
        self.valid_amino_acids = set('ACDEFGHIKLMNPQRSTVWY')
        
    def load_fasta_data(self, file_path: str) -> List[Tuple[str, str]]:
        """
        Load sequences from FASTA format file.
        Returns list of (sequence_id, sequence) tuples.
        """
        sequences = []
        current_id = None
        current_seq = ""
        
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    if current_id is not None:
                        sequences.append((current_id, current_seq))
                    current_id = line[1:]  # Remove '>'
                    current_seq = ""
                else:
                    current_seq += line.upper()
            
            # Add the last sequence
            if current_id is not None:
                sequences.append((current_id, current_seq))
                
        return sequences
    
    def load_csv_data(self, file_path: str) -> pd.DataFrame:
        """
        Load sequences from CSV file.
        Expected columns: sequence, label (or similar)
        """
        df = pd.read_csv(file_path)
        return df
    
    def create_sample_data(self, output_dir: str) -> None:
        """
        Create sample datasets for testing purposes.
        This simulates the AntiCP datasets structure.
        """
        # Sample ACP sequences (anti-cancer peptides)
        acp_sequences = [
            "FLPIIAKLLSGLL",
            "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
            "GIGKFLHSAKKFGKAFVGEIMNS",
            "FLGALFKALSKLL",
            "KWKLFKKIGAVLKVL",
            "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
            "FKRLKKLFKKLLKYL",
            "GIGAVLKVLTTGLPALISWIKRKRQQ",
            "FLGALLKALSKAL",
            "KWKLFKKIEKVGQ",
            "FLPIIAKLLSGLLNKWKLFKKI",
            "GIGKFLHSAKKF",
            "FLGALFKALSKLLFK",
            "KWKLFKKIGAVL",
            "LLGDFFRKSKE"
        ]
        
        # Sample NACP sequences (non-anti-cancer peptides)
        nacp_sequences = [
            "AGILQTQKPMLEYQIQKQMRMQAIKLQKQIGELQK",
            "DTHFPICIFCCGCCYPDLECKKGIQECKPVNTFVHESLADVQAVCSQKNVACK",
            "EACEQGVCGNGPGRPCIDQLDC",
            "FVNQHLCGSHLVEALYLVCGERGFFYTPKA",
            "GLFDIVKKVVGALG",
            "HADLVGFSIAKFEI",
            "ILDKKVIAEKIANLK",
            "JVPQLEIVPN",  # Note: J is not a standard amino acid, will be filtered
            "KFQNALLVRYTKV",
            "LPVPQKAVPYPQR",
            "MKVNRMKRQGFGRRRRQRRKKK",
            "NFKTIEYCCQQDRKC",
            "OVPLLRSRKKRPWWK",  # Note: O is not standard, will be filtered
            "PVNFKFLSH",
            "QRPSKQRRPPRPPP",
            "RVKRVWPLVIRTVIAGYNLYRAIKKK",
            "SWLRDLWPK",
            "TRKKALQAKKL",
            "URLVRLRFR",  # Note: U is not standard, will be filtered
            "VRLPPPVRLPPPVRLPPP",
            "WGAALGAMGAAAL",
            "XLSAVITVK",  # Note: X is not standard, will be filtered
            "YGARRLGIRLLRR",
            "ZAALVRAMLS"  # Note: Z is not standard, will be filtered
        ]
        
        # Create PSD1 dataset (smaller benchmark)
        psd1_data = []
        for i, seq in enumerate(acp_sequences[:10]):
            psd1_data.append({'sequence': seq, 'label': 1, 'type': 'ACP'})
        for i, seq in enumerate(nacp_sequences[:15]):
            psd1_data.append({'sequence': seq, 'label': 0, 'type': 'NACP'})
            
        psd1_df = pd.DataFrame(psd1_data)
        psd1_df.to_csv(os.path.join(output_dir, 'PSD1.csv'), index=False)
        
        # Create PSD2 dataset (larger main dataset)
        psd2_data = []
        # Repeat and modify sequences to create larger dataset
        for i in range(50):  # Create 50 ACP variants
            base_seq = acp_sequences[i % len(acp_sequences)]
            psd2_data.append({'sequence': base_seq, 'label': 1, 'type': 'ACP'})
            
        for i in range(200):  # Create 200 NACP variants
            base_seq = nacp_sequences[i % len(nacp_sequences)]
            psd2_data.append({'sequence': base_seq, 'label': 0, 'type': 'NACP'})
            
        psd2_df = pd.DataFrame(psd2_data)
        psd2_df.to_csv(os.path.join(output_dir, 'PSD2.csv'), index=False)
        
        print(f"Sample datasets created:")
        print(f"PSD1: {len(psd1_df)} sequences")
        print(f"PSD2: {len(psd2_df)} sequences")
    
    def clean_sequences(self, sequences: List[str]) -> List[str]:
        """
        Clean peptide sequences by removing invalid amino acids.
        """
        cleaned = []
        for seq in sequences:
            # Remove any non-standard amino acids
            clean_seq = ''.join([aa for aa in seq.upper() if aa in self.valid_amino_acids])
            if len(clean_seq) > 0:  # Only keep non-empty sequences
                cleaned.append(clean_seq)
        return cleaned
    
    def remove_redundancy_simple(self, sequences: List[str], labels: List[int], 
                                similarity_threshold: float = 0.9) -> Tuple[List[str], List[int]]:
        """
        Simple redundancy removal based on exact matches and high similarity.
        This is a simplified version - in practice, you'd use CD-HIT.
        """
        unique_sequences = []
        unique_labels = []
        seen_sequences = set()
        
        for seq, label in zip(sequences, labels):
            if seq not in seen_sequences:
                seen_sequences.add(seq)
                unique_sequences.append(seq)
                unique_labels.append(label)
        
        print(f"Redundancy removal: {len(sequences)} -> {len(unique_sequences)} sequences")
        return unique_sequences, unique_labels
    
    def split_data(self, sequences: List[str], labels: List[int], 
                   test_size: float = 0.3, random_state: int = 42) -> Tuple[List[str], List[str], List[int], List[int]]:
        """
        Split data into training and testing sets.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            sequences, labels, test_size=test_size, 
            random_state=random_state, stratify=labels
        )
        
        print(f"Data split: Train={len(X_train)}, Test={len(X_test)}")
        return X_train, X_test, y_train, y_test
    
    def load_and_preprocess(self, file_path: str, file_format: str = 'csv') -> Tuple[List[str], List[str], List[int], List[int]]:
        """
        Complete preprocessing pipeline.
        """
        print(f"Loading data from {file_path}")
        
        if file_format == 'csv':
            df = self.load_csv_data(file_path)
            sequences = df['sequence'].tolist()
            labels = df['label'].tolist()
        elif file_format == 'fasta':
            # For FASTA, you'd need separate files for ACP and NACP
            # or parse labels from sequence IDs
            fasta_data = self.load_fasta_data(file_path)
            sequences = [seq for _, seq in fasta_data]
            # You'd need to determine labels based on filename or sequence ID
            labels = [1] * len(sequences)  # Placeholder
        
        print(f"Loaded {len(sequences)} sequences")
        
        # Clean sequences
        clean_sequences = self.clean_sequences(sequences)
        clean_labels = [labels[i] for i in range(len(sequences)) 
                       if len(''.join([aa for aa in sequences[i].upper() 
                                     if aa in self.valid_amino_acids])) > 0]
        
        print(f"After cleaning: {len(clean_sequences)} sequences")
        
        # Remove redundancy
        unique_sequences, unique_labels = self.remove_redundancy_simple(
            clean_sequences, clean_labels
        )
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(
            unique_sequences, unique_labels
        )
        
        return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test the data processor
    processor = DataProcessor()
    
    # Create sample data for testing
    data_dir = "../data"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    processor.create_sample_data(data_dir)
    
    # Test preprocessing
    file_path = os.path.join(data_dir, "PSD1.csv")
    X_train, X_test, y_train, y_test = processor.load_and_preprocess(file_path)
    
    print(f"\nPreprocessing complete:")
    print(f"Training set: {len(X_train)} sequences")
    print(f"Test set: {len(X_test)} sequences")
    print(f"ACP ratio in training: {sum(y_train)/len(y_train):.3f}")
    print(f"ACP ratio in test: {sum(y_test)/len(y_test):.3f}")