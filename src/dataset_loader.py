"""
Dataset Loader for Anti-Cancer Peptides (ACP) classification project.
Handles loading and preprocessing of specific datasets from the AntiCP website.
"""

import os
import pandas as pd
import numpy as np
from data_preprocessing import DataProcessor

class AntiCPDatasetLoader:
    """
    Utility to load AntiCP datasets from files downloaded from the AntiCP website.
    Supports various dataset formats and combinations.
    """
    
    def __init__(self):
        """Initialize dataset loader with data processor."""
        self.data_processor = DataProcessor()
        # Base directory for data files (resolve relative to this module)
        self.module_data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    
    def load_from_txt_files(self, positive_file_path, negative_file_path):
        """
        Load sequences from separate positive and negative TXT files.
        
        Args:
            positive_file_path (str): Path to positive (ACP) sequences file
            negative_file_path (str): Path to negative (non-ACP) sequences file
            
        Returns:
            pd.DataFrame: Combined dataset with sequences and labels
        """
        positive_sequences = []
        negative_sequences = []

        # Normalize and validate input paths
        positive_file_path = str(positive_file_path).strip()
        negative_file_path = str(negative_file_path).strip()

        # Resolve relative paths to absolute paths (relative to repository root)
        if not os.path.isabs(positive_file_path):
            positive_file_path = os.path.abspath(os.path.join(os.path.dirname(__file__), positive_file_path))
        if not os.path.isabs(negative_file_path):
            negative_file_path = os.path.abspath(os.path.join(os.path.dirname(__file__), negative_file_path))

        # Helpful diagnostics if files are missing
        if not os.path.exists(positive_file_path) or not os.path.exists(negative_file_path):
            print(f"DEBUG: cwd={os.getcwd()}")
            print(f"DEBUG: expected positive file: {positive_file_path}")
            print(f"DEBUG: expected negative file: {negative_file_path}")
            # list the parent directories to help debugging
            for p in [os.path.dirname(positive_file_path), os.path.dirname(negative_file_path)]:
                try:
                    print(f"DEBUG: listing {p} ->", os.listdir(p))
                except Exception as e:
                    print(f"DEBUG: cannot list {p}: {e}")
            raise FileNotFoundError(f"One or both dataset files not found: {positive_file_path}, {negative_file_path}")

        # Read positive sequences
        with open(positive_file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('>'):
                    positive_sequences.append(line.upper())

        # Read negative sequences
        with open(negative_file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('>'):
                    negative_sequences.append(line.upper())
        
        # Create DataFrame
        data = []
        for seq in positive_sequences:
            data.append({'sequence': seq, 'label': 1, 'type': 'ACP'})
        for seq in negative_sequences:
            data.append({'sequence': seq, 'label': 0, 'type': 'NACP'})
        
        df = pd.DataFrame(data)
        
        print(f"Loaded dataset:")
        print(f"Total sequences: {len(df)}")
        print(f"Positive (ACP): {len(positive_sequences)} ({len(positive_sequences)/len(df)*100:.1f}%)")
        print(f"Negative (NACP): {len(negative_sequences)} ({len(negative_sequences)/len(df)*100:.1f}%)")
        
        return df
    
    def load_main_dataset(self, base_path="../data/Main Dataset"):
        """
        Load Main Dataset (PSD2 equivalent).
        
        Args:
            base_path (str): Base path to the Main Dataset directory
            
        Returns:
            pd.DataFrame: Dataset with sequences and labels
        """
        # Resolve base_path relative to the module if a relative path is supplied
        if not os.path.isabs(base_path):
            base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), base_path))

        positive_file = os.path.join(base_path, "225_amp_pos.txt")
        negative_file = os.path.join(base_path, "neg_2250.txt")
        
        print("Loading Main Dataset (PSD2 equivalent)...")
        return self.load_from_txt_files(positive_file, negative_file)
    
    def load_balanced_dataset_1(self, base_path="../data/Balanced Dataset 1"):
        """
        Load Balanced Dataset 1 (PSD1 equivalent).
        
        Args:
            base_path (str): Base path to the Balanced Dataset 1 directory
            
        Returns:
            pd.DataFrame: Dataset with sequences and labels
        """
        if not os.path.isabs(base_path):
            base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), base_path))

        positive_file = os.path.join(base_path, "225_amp_pos.txt")
        negative_file = os.path.join(base_path, "neg_swiss_225.txt")
        
        print("Loading Balanced Dataset 1 (PSD1 equivalent)...")
        return self.load_from_txt_files(positive_file, negative_file)
    
    def load_balanced_dataset_2(self, base_path="../data/Balanced Dataset 2"):
        """
        Load Balanced Dataset 2.
        
        Args:
            base_path (str): Base path to the Balanced Dataset 2 directory
            
        Returns:
            pd.DataFrame: Dataset with sequences and labels
        """
        if not os.path.isabs(base_path):
            base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), base_path))

        positive_file = os.path.join(base_path, "225_amp_pos.txt")
        negative_file = os.path.join(base_path, "225_amp_neg.txt")
        
        print("Loading Balanced Dataset 2...")
        return self.load_from_txt_files(positive_file, negative_file)
    
    def load_alternate_dataset(self, base_path="../data/Alternate Dataset"):
        """
        Load Alternate Dataset.
        
        Args:
            base_path (str): Base path to the Alternate Dataset directory
            
        Returns:
            pd.DataFrame: Dataset with sequences and labels
        """
        if not os.path.isabs(base_path):
            base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), base_path))

        positive_file = os.path.join(base_path, "225_amp_pos.txt")
        negative_file = os.path.join(base_path, "1372_amp_neg.txt")
        
        print("Loading Alternate Dataset...")
        return self.load_from_txt_files(positive_file, negative_file)
    
    def load_independent_test_set_1(self, base_path="../data/Independent 1"):
        """
        Load Independent Test Set 1 (ACPs + random non-ACPs).
        
        Args:
            base_path (str): Base path to the Independent 1 directory
            
        Returns:
            pd.DataFrame: Dataset with sequences and labels
        """
        if not os.path.isabs(base_path):
            base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), base_path))

        positive_file = os.path.join(base_path, "blind_anticp.txt")
        negative_file = os.path.join(base_path, "blind_anticp_random_neg.txt")
        
        print("Loading Independent Test Set 1...")
        return self.load_from_txt_files(positive_file, negative_file)
    
    def load_independent_test_set_2(self, base_path="../data/Independent 2"):
        """
        Load Independent Test Set 2 (ACPs + AMPs (non-anticancer)).
        
        Args:
            base_path (str): Base path to the Independent 2 directory
            
        Returns:
            pd.DataFrame: Dataset with sequences and labels
        """
        if not os.path.isabs(base_path):
            base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), base_path))

        positive_file = os.path.join(base_path, "blind_anticp.txt")
        negative_file = os.path.join(base_path, "blind_anticp_amp_neg.txt")
        
        print("Loading Independent Test Set 2...")
        return self.load_from_txt_files(positive_file, negative_file)
    
    def save_as_csv(self, df, output_path):
        """
        Save dataset as CSV file.
        
        Args:
            df (pd.DataFrame): Dataset to save
            output_path (str): Path to save CSV file
        """
        df.to_csv(output_path, index=False)
        print(f"Dataset saved to {output_path}")
    
    def prepare_dataset(self, df, test_size=0.3, random_state=42):
        """
        Prepare dataset by cleaning sequences and splitting into train/test sets.
        
        Args:
            df (pd.DataFrame): Input dataset
            test_size (float): Fraction of data to use for testing
            random_state (int): Random seed for reproducibility
            
        Returns:
            tuple: X_train, X_test, y_train, y_test
        """
        # Extract sequences and labels
        sequences = df['sequence'].tolist()
        labels = df['label'].tolist()
        
        # Clean sequences
        clean_sequences = self.data_processor.clean_sequences(sequences)
        clean_labels = [labels[i] for i in range(len(sequences)) 
                       if len(''.join([aa for aa in sequences[i].upper() 
                                     if aa in self.data_processor.valid_amino_acids])) > 0]
        
        # Remove redundancy
        unique_sequences, unique_labels = self.data_processor.remove_redundancy_simple(
            clean_sequences, clean_labels
        )
        
        # Split data
        X_train, X_test, y_train, y_test = self.data_processor.split_data(
            unique_sequences, unique_labels, test_size=test_size, random_state=random_state
        )
        
        return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test the dataset loader
    loader = AntiCPDatasetLoader()
    
    # Load all available datasets
    datasets = {
        "Main": loader.load_main_dataset(),
        "Balanced1": loader.load_balanced_dataset_1(),
        "Balanced2": loader.load_balanced_dataset_2(),
        "Alternate": loader.load_alternate_dataset(),
        "Independent1": loader.load_independent_test_set_1(),
        "Independent2": loader.load_independent_test_set_2()
    }
    
    # Print statistics for each dataset
    for name, dataset in datasets.items():
        print(f"\n{name} Dataset:")
        print(f"  Total sequences: {len(dataset)}")
        print(f"  Positive (ACP): {sum(dataset['label'] == 1)}")
        print(f"  Negative (NACP): {sum(dataset['label'] == 0)}")
        
        # Save as CSV
        output_path = f"../data/{name}.csv"
        loader.save_as_csv(dataset, output_path)