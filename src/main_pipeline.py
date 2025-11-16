"""
Main pipeline for Anti-Cancer Peptides (ACP) classification project.
Integrates all components for complete end-to-end classification.
"""

import numpy as np
import pandas as pd
import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append(os.path.dirname(__file__))

from data_preprocessing import DataProcessor
from feature_extraction import FeatureExtractor
from dimensionality_reduction import DimensionalityReducer
from ensemble_classifier import EnsembleClassifier
from evaluation import ModelEvaluator

class ACPClassificationPipeline:
    def __init__(self, random_state: int = 42):
        """
        Initialize the complete ACP classification pipeline.
        """
        self.random_state = random_state
        
        # Initialize components
        self.data_processor = DataProcessor()
        self.feature_extractor = FeatureExtractor()
        self.dim_reducer = DimensionalityReducer()
        self.ensemble_classifier = EnsembleClassifier(random_state=random_state)
        self.evaluator = ModelEvaluator()
        
        # Store processed data and features
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.features_train = None
        self.features_test = None
        self.reduced_features_train = None
        self.reduced_features_test = None
        
        # Results
        self.results = None
        self.ablation_results = None
        
    def load_and_preprocess_data(self, data_path: str, file_format: str = 'csv'):
        """
        Load and preprocess the dataset.
        """
        print("="*60)
        print("STEP 1: DATA LOADING AND PREPROCESSING")
        print("="*60)
        
        if not os.path.exists(data_path):
            print(f"Dataset not found at {data_path}")
            print("Creating sample dataset for demonstration...")
            
            # Create data directory if it doesn't exist
            data_dir = os.path.dirname(data_path)
            if not os.path.exists(data_dir):
                os.makedirs(data_dir)
            
            # Create sample data
            self.data_processor.create_sample_data(data_dir)
            
        # Load and preprocess data
        self.X_train, self.X_test, self.y_train, self.y_test = self.data_processor.load_and_preprocess(
            data_path, file_format
        )
        
        print(f"\nDataset Summary:")
        print(f"Training sequences: {len(self.X_train)}")
        print(f"Test sequences: {len(self.X_test)}")
        print(f"ACP ratio in training: {np.mean(self.y_train):.3f}")
        print(f"ACP ratio in test: {np.mean(self.y_test):.3f}")
        
        return self
    
    def extract_features(self, feature_types: list = None):
        """
        Extract features from peptide sequences.
        """
        print("\n" + "="*60)
        print("STEP 2: FEATURE EXTRACTION")
        print("="*60)
        
        if feature_types is None:
            feature_types = ['AAC', 'DPC', 'IPseAAC']  # Skip TPC for efficiency
            
        print(f"Extracting features: {feature_types}")
        
        # Extract training features
        print("\nExtracting training features...")
        self.features_train = self.feature_extractor.extract_all_features(self.X_train)
        
        # Extract test features
        print("\nExtracting test features...")
        self.features_test = self.feature_extractor.extract_all_features(self.X_test)
        
        # Filter only requested features
        self.features_train = {k: v for k, v in self.features_train.items() if k in feature_types}
        self.features_test = {k: v for k, v in self.features_test.items() if k in feature_types}
        
        # Print feature dimensions
        print(f"\nFeature Dimensions:")
        for feat_type in feature_types:
            if feat_type in self.features_train:
                shape = self.features_train[feat_type].shape
                print(f"  {feat_type}: {shape}")
        
        return self
    
    def reduce_dimensions(self):
        """
        Apply dimensionality reduction using PCA.
        """
        print("\n" + "="*60)
        print("STEP 3: DIMENSIONALITY REDUCTION")
        print("="*60)
        
        # Apply PCA to all features
        self.reduced_features_train, self.reduced_features_test, pca_info = self.dim_reducer.apply_pca_to_all_features(
            self.features_train, self.features_test
        )
        
        # Print reduction summary
        self.dim_reducer.print_reduction_summary(pca_info)
        
        return self
    
    def train_ensemble(self, tune_hyperparameters: bool = True):
        """
        Train the ensemble classifier.
        """
        print("\n" + "="*60)
        print("STEP 4: ENSEMBLE CLASSIFIER TRAINING")
        print("="*60)
        
        # Combine reduced features
        X_train_combined = self.dim_reducer.combine_reduced_features(self.reduced_features_train)
        
        print(f"Combined training features shape: {X_train_combined.shape}")
        
        # Train ensemble
        self.ensemble_classifier.fit(X_train_combined, self.y_train, tune_params=tune_hyperparameters)
        
        print("Ensemble training completed!")
        
        return self
    
    def evaluate_model(self, perform_ablation: bool = True):
        """
        Evaluate the trained model comprehensively.
        """
        print("\n" + "="*60)
        print("STEP 5: MODEL EVALUATION")
        print("="*60)
        
        # Combine test features
        X_test_combined = self.dim_reducer.combine_reduced_features(self.reduced_features_test)
        
        # Main evaluation
        self.results = self.ensemble_classifier.evaluate(X_test_combined, self.y_test)
        
        # Print main results
        self.ensemble_classifier.print_evaluation_report(self.results)
        
        # Ablation study
        if perform_ablation:
            print("\n" + "="*40)
            print("ABLATION STUDY")
            print("="*40)
            
            # Perform ablation study with individual classifiers
            from sklearn.svm import SVC
            from sklearn.ensemble import RandomForestClassifier
            
            # Use a simple classifier for ablation (SVM)
            svm_classifier = SVC(random_state=self.random_state, probability=True)
            
            self.ablation_results = self.evaluator.evaluate_ablation_study(
                svm_classifier, 
                self.reduced_features_train,
                self.reduced_features_test,
                self.y_train,
                self.y_test
            )
            
            print("\nAblation Study Results:")
            self.evaluator.print_evaluation_report(self.ablation_results)
        
        return self
    
    def generate_visualizations(self, output_dir: str = None):
        """
        Generate comprehensive visualizations and reports.
        """
        print("\n" + "="*60)
        print("STEP 6: VISUALIZATION AND REPORTING")
        print("="*60)
        
        if output_dir is None:
            output_dir = "../results"
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Combine test features for predictions
        X_test_combined = self.dim_reducer.combine_reduced_features(self.reduced_features_test)
        
        # Get predictions and probabilities
        individual_preds = self.ensemble_classifier.predict_individual(X_test_combined)
        ensemble_pred = self.ensemble_classifier.predict(X_test_combined)
        
        all_predictions = individual_preds.copy()
        all_predictions['Ensemble'] = ensemble_pred
        
        # Get probabilities
        individual_probas = self.ensemble_classifier.predict_proba_individual(X_test_combined)
        ensemble_proba = self.ensemble_classifier.predict_proba(X_test_combined)[:, 1]
        
        all_probabilities = {k: v[:, 1] for k, v in individual_probas.items()}
        all_probabilities['Ensemble'] = ensemble_proba
        
        # Create comprehensive dashboard
        self.evaluator.create_summary_dashboard(
            self.results,
            self.y_test,
            all_predictions,
            all_probabilities,
            output_dir
        )
        
        # Plot confusion matrices
        cm_path = os.path.join(output_dir, 'ensemble_confusion_matrices.png')
        self.ensemble_classifier.plot_confusion_matrices(X_test_combined, self.y_test, cm_path)
        
        # Plot ROC curves
        roc_path = os.path.join(output_dir, 'ensemble_roc_curves.png')
        self.ensemble_classifier.plot_roc_curves(X_test_combined, self.y_test, roc_path)
        
        # Ablation study visualization
        if self.ablation_results:
            ablation_path = os.path.join(output_dir, 'ablation_study.png')
            self.evaluator.plot_performance_comparison(
                self.ablation_results, 
                ablation_path, 
                "Ablation Study - Feature Contribution"
            )
        
        print(f"\nAll visualizations saved to: {output_dir}")
        
        return self
    
    def save_model(self, model_path: str = None):
        """
        Save the trained model for future use.
        """
        if model_path is None:
            model_path = "../results/acp_classifier_model.pkl"
        
        # Create directory if it doesn't exist
        model_dir = os.path.dirname(model_path)
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        
        self.ensemble_classifier.save_model(model_path)
        
        return self
    
    def predict_new_sequences(self, sequences: list) -> dict:
        """
        Predict ACP/NACP for new peptide sequences.
        """
        if not self.ensemble_classifier.is_fitted:
            raise ValueError("Model not trained yet. Run the complete pipeline first.")
        
        print(f"Predicting {len(sequences)} new sequences...")
        
        # Extract features
        new_features = self.feature_extractor.extract_all_features(sequences)
        
        # Filter features used in training
        new_features = {k: v for k, v in new_features.items() if k in self.reduced_features_train.keys()}
        
        # Apply dimensionality reduction
        reduced_features = self.dim_reducer.transform_new_data(new_features)
        
        # Combine features
        X_new = self.dim_reducer.combine_reduced_features(reduced_features)
        
        # Predict
        predictions = self.ensemble_classifier.predict(X_new)
        probabilities = self.ensemble_classifier.predict_proba(X_new)
        
        # Format results
        results = []
        for i, seq in enumerate(sequences):
            result = {
                'sequence': seq,
                'prediction': 'ACP' if predictions[i] == 1 else 'NACP',
                'confidence': probabilities[i, predictions[i]],
                'acp_probability': probabilities[i, 1],
                'nacp_probability': probabilities[i, 0]
            }
            results.append(result)
        
        return results
    
    def run_complete_pipeline(self, data_path: str, output_dir: str = None, 
                            feature_types: list = None, tune_params: bool = True):
        """
        Run the complete ACP classification pipeline.
        """
        start_time = datetime.now()
        
        print("*" * 80)
        print("ANTI-CANCER PEPTIDES (ACP) CLASSIFICATION PIPELINE")
        print("*" * 80)
        print(f"Started at: {start_time}")
        print("")
        
        try:
            # Run pipeline steps
            (self.load_and_preprocess_data(data_path)
             .extract_features(feature_types)
             .reduce_dimensions()
             .train_ensemble(tune_params)
             .evaluate_model()
             .generate_visualizations(output_dir)
             .save_model())
            
            end_time = datetime.now()
            duration = end_time - start_time
            
            print("\n" + "*" * 80)
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print("*" * 80)
            print(f"Total execution time: {duration}")
            print(f"Results saved to: {output_dir or '../results'}")
            
        except Exception as e:
            print(f"\nPipeline failed with error: {str(e)}")
            raise e
        
        return self

def main():
    """
    Main function to run the ACP classification pipeline.
    """
    # Configuration
    DATA_PATH = "../data/PSD1.csv"  # Start with smaller dataset
    OUTPUT_DIR = "../results"
    FEATURE_TYPES = ['AAC', 'DPC', 'IPseAAC']  # Skip TPC for faster execution
    
    # Initialize and run pipeline
    pipeline = ACPClassificationPipeline(random_state=42)
    
    # Run complete pipeline
    pipeline.run_complete_pipeline(
        data_path=DATA_PATH,
        output_dir=OUTPUT_DIR,
        feature_types=FEATURE_TYPES,
        tune_params=False  # Set to True for hyperparameter tuning (slower)
    )
    
    # Example of predicting new sequences
    print("\n" + "="*60)
    print("EXAMPLE: PREDICTING NEW SEQUENCES")
    print("="*60)
    
    new_sequences = [
        "FLPIIAKLLSGLL",           # Known ACP
        "KWKLFKKIEKVGQNIRDGIIK",   # Potential ACP
        "AGILQTQKPMLEYQIQKQMR"     # Potential NACP
    ]
    
    try:
        predictions = pipeline.predict_new_sequences(new_sequences)
        
        print("\nPrediction Results:")
        for result in predictions:
            print(f"Sequence: {result['sequence']}")
            print(f"Prediction: {result['prediction']}")
            print(f"Confidence: {result['confidence']:.3f}")
            print(f"ACP Probability: {result['acp_probability']:.3f}")
            print("-" * 40)
            
    except Exception as e:
        print(f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    main()