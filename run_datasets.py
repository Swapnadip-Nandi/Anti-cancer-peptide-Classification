"""
Example script for running the AntiCP classification pipeline with different datasets.
"""

import os
import sys
import pandas as pd
from datetime import datetime

# Add src directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.main_pipeline import ACPClassificationPipeline
from src.dataset_loader import AntiCPDatasetLoader

def run_experiment_with_dataset(dataset_name, csv_path, output_dir, feature_types=None, tune_params=False):
    """
    Run the ACP classification pipeline with a specific dataset.
    
    Args:
        dataset_name (str): Name of the dataset for logging
        csv_path (str): Path to the CSV dataset file
        output_dir (str): Directory to save results
        feature_types (list): Feature types to use (default: ['AAC', 'DPC', 'IPseAAC'])
        tune_params (bool): Whether to tune hyperparameters
    """
    print("*" * 80)
    print(f"RUNNING EXPERIMENT WITH {dataset_name}")
    print("*" * 80)
    
    # Create output directory if it doesn't exist
    dataset_output_dir = os.path.join(output_dir, dataset_name.replace(" ", "_"))
    os.makedirs(dataset_output_dir, exist_ok=True)
    
    # Initialize and run pipeline
    pipeline = ACPClassificationPipeline(random_state=42)
    
    start_time = datetime.now()
    
    # Run complete pipeline
    pipeline.run_complete_pipeline(
        data_path=csv_path,
        output_dir=dataset_output_dir,
        feature_types=feature_types or ['AAC', 'DPC', 'IPseAAC'],
        tune_params=tune_params
    )
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    print(f"\nExperiment with {dataset_name} completed in {duration}")
    print(f"Results saved to: {dataset_output_dir}")
    print("\n" + "=" * 80 + "\n")
    
    return pipeline

def main():
    """
    Main function to run experiments with different datasets.
    """
    print("=" * 80)
    print("ANTI-CANCER PEPTIDES (ACP) CLASSIFICATION PROJECT")
    print("Dataset Evaluation")
    print("=" * 80)
    
    # Define datasets and directories (relative to this script file)
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'data'))
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'results'))
    
    # Initialize dataset loader
    loader = AntiCPDatasetLoader()
    
    # Load and prepare datasets
    print("Loading and preparing datasets...")
    
    # Create list of datasets to process
    datasets = [
        {
            "name": "Main Dataset (PSD2)",
            "loader_func": loader.load_main_dataset,
            "csv_path": os.path.join(data_dir, "Main_Dataset.csv"),
            "description": "225 ACPs + 2,250 non-ACPs"
        },
        {
            "name": "Balanced Dataset 1 (PSD1)",
            "loader_func": loader.load_balanced_dataset_1,
            "csv_path": os.path.join(data_dir, "Balanced_Dataset_1.csv"),
            "description": "225 ACPs + 225 random non-ACPs"
        },
        {
            "name": "Balanced Dataset 2",
            "loader_func": loader.load_balanced_dataset_2,
            "csv_path": os.path.join(data_dir, "Balanced_Dataset_2.csv"),
            "description": "225 ACPs + 225 AMPs (non-anticancer)"
        },
        {
            "name": "Independent Test Set 1",
            "loader_func": loader.load_independent_test_set_1,
            "csv_path": os.path.join(data_dir, "Independent_Test_1.csv"),
            "description": "50 ACPs + 50 random non-ACPs"
        },
        {
            "name": "Independent Test Set 2",
            "loader_func": loader.load_independent_test_set_2,
            "csv_path": os.path.join(data_dir, "Independent_Test_2.csv"),
            "description": "50 ACPs + 50 AMPs (non-anticancer)"
        }
    ]
    
    # Load and save all datasets as CSV
    for dataset in datasets:
        if not os.path.exists(dataset["csv_path"]):
            print(f"\nProcessing {dataset['name']}...")
            df = dataset["loader_func"]()
            loader.save_as_csv(df, dataset["csv_path"])
            print(f"Saved to {dataset['csv_path']}")
        else:
            print(f"\n{dataset['name']} already exists at {dataset['csv_path']}")
    
    print("\nAll datasets prepared and saved as CSV files.")
    
    # Ask user which datasets to use for training and evaluation
    print("\nAvailable datasets:")
    for i, dataset in enumerate(datasets):
        print(f"{i+1}. {dataset['name']} - {dataset['description']}")
    
    try:
        dataset_index = int(input("\nEnter dataset number to use for training (1-5): ")) - 1
        if dataset_index < 0 or dataset_index >= len(datasets):
            print("Invalid choice. Using Main Dataset (1) as default.")
            dataset_index = 0
    except ValueError:
        print("Invalid input. Using Main Dataset (1) as default.")
        dataset_index = 0
    
    selected_dataset = datasets[dataset_index]
    
    # Define feature types to use
    feature_types = ['AAC', 'DPC', 'IPseAAC']  # Skip TPC for efficiency
    
    print(f"\nSelected dataset: {selected_dataset['name']}")
    print(f"Using features: {feature_types}")
    
    # Run experiment with selected dataset
    pipeline = run_experiment_with_dataset(
        dataset_name=selected_dataset['name'],
        csv_path=selected_dataset['csv_path'],
        output_dir=results_dir,
        feature_types=feature_types,
        tune_params=False  # Set to True for better results but longer runtime
    )
    
    # Optional: Test with independent test sets if not used for training
    if dataset_index < 3:  # If not using independent test sets for training
        print("\nWould you like to evaluate the model on independent test sets? (y/n)")
        choice = input().lower()
        
        if choice.startswith('y'):
            # Load both independent test sets for evaluation
            for i in [3, 4]:  # Indices for independent test sets
                test_dataset = datasets[i]
                test_df = pd.read_csv(test_dataset['csv_path'])
                
                print(f"\nEvaluating on {test_dataset['name']}...")
                # Process sequences
                sequences = test_df['sequence'].tolist()
                predictions = pipeline.predict_new_sequences(sequences)
                
                # Compare predictions with actual labels
                actual_labels = test_df['label'].tolist()
                predicted_labels = [1 if p['prediction'] == 'ACP' else 0 for p in predictions]
                
                # Calculate accuracy
                correct = sum(a == p for a, p in zip(actual_labels, predicted_labels))
                accuracy = correct / len(actual_labels) if actual_labels else 0
                
                print(f"Evaluation on {test_dataset['name']}:")
                print(f"Accuracy: {accuracy:.3f} ({correct}/{len(actual_labels)})")

if __name__ == "__main__":
    main()