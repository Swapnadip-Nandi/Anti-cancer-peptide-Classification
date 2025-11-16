"""
Ensemble classifier module for Anti-Cancer Peptides (ACP) classification.
Implements SVM, Random Forest, and Naive Bayes with majority voting.
"""

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

class EnsembleClassifier:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.classifiers = {}
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        # Initialize base classifiers
        self.base_classifiers = {
            'SVM': SVC(random_state=random_state, probability=True),
            'RandomForest': RandomForestClassifier(random_state=random_state),
            'NaiveBayes': GaussianNB()
        }
        
        # Hyperparameter grids for tuning
        self.param_grids = {
            'SVM': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                'kernel': ['rbf', 'linear']
            },
            'RandomForest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'NaiveBayes': {}  # Gaussian NB has no hyperparameters to tune
        }
    
    def tune_hyperparameters(self, X_train: np.ndarray, y_train: np.ndarray, 
                           cv_folds: int = 5, n_jobs: int = -1) -> Dict[str, Any]:
        """
        Tune hyperparameters for each classifier using grid search.
        """
        print("Tuning hyperparameters...")
        best_params = {}
        
        # Standardize features for SVM and NB
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        for name, classifier in self.base_classifiers.items():
            print(f"\nTuning {name}...")
            
            if name in ['SVM', 'NaiveBayes']:
                X_search = X_train_scaled
            else:
                X_search = X_train
            
            if self.param_grids[name]:  # Only if there are parameters to tune
                grid_search = GridSearchCV(
                    classifier, 
                    self.param_grids[name],
                    cv=cv,
                    scoring='f1',  # Use F1 score for imbalanced data
                    n_jobs=n_jobs,
                    verbose=1
                )
                
                grid_search.fit(X_search, y_train)
                best_params[name] = grid_search.best_params_
                self.classifiers[name] = grid_search.best_estimator_
                
                print(f"Best params for {name}: {grid_search.best_params_}")
                print(f"Best CV score for {name}: {grid_search.best_score_:.4f}")
            else:
                # No hyperparameters to tune
                classifier.fit(X_search, y_train)
                self.classifiers[name] = classifier
                best_params[name] = {}
        
        self.is_fitted = True
        return best_params
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray, 
            tune_params: bool = True) -> 'EnsembleClassifier':
        """
        Fit the ensemble classifier.
        """
        if tune_params:
            self.tune_hyperparameters(X_train, y_train)
        else:
            # Use default parameters
            X_train_scaled = self.scaler.fit_transform(X_train)
            
            for name, classifier in self.base_classifiers.items():
                print(f"Training {name}...")
                
                if name in ['SVM', 'NaiveBayes']:
                    classifier.fit(X_train_scaled, y_train)
                else:
                    classifier.fit(X_train, y_train)
                
                self.classifiers[name] = classifier
            
            self.is_fitted = True
        
        return self
    
    def predict_individual(self, X_test: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Get predictions from individual classifiers.
        """
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted yet. Call fit() first.")
        
        predictions = {}
        X_test_scaled = self.scaler.transform(X_test)
        
        for name, classifier in self.classifiers.items():
            if name in ['SVM', 'NaiveBayes']:
                predictions[name] = classifier.predict(X_test_scaled)
            else:
                predictions[name] = classifier.predict(X_test)
        
        return predictions
    
    def predict_proba_individual(self, X_test: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Get prediction probabilities from individual classifiers.
        """
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted yet. Call fit() first.")
        
        probabilities = {}
        X_test_scaled = self.scaler.transform(X_test)
        
        for name, classifier in self.classifiers.items():
            if name in ['SVM', 'NaiveBayes']:
                probabilities[name] = classifier.predict_proba(X_test_scaled)
            else:
                probabilities[name] = classifier.predict_proba(X_test)
        
        return probabilities
    
    def predict(self, X_test: np.ndarray, voting_method: str = 'hard') -> np.ndarray:
        """
        Make ensemble predictions using majority voting.
        
        Args:
            X_test: Test features
            voting_method: 'hard' for majority voting, 'soft' for probability averaging
        """
        if voting_method == 'hard':
            individual_preds = self.predict_individual(X_test)
            
            # Stack predictions
            pred_matrix = np.column_stack([preds for preds in individual_preds.values()])
            
            # Majority voting
            ensemble_preds = []
            for i in range(pred_matrix.shape[0]):
                vote_counts = np.bincount(pred_matrix[i])
                ensemble_preds.append(np.argmax(vote_counts))
            
            return np.array(ensemble_preds)
        
        elif voting_method == 'soft':
            individual_probas = self.predict_proba_individual(X_test)
            
            # Average probabilities
            avg_probas = np.mean([probas for probas in individual_probas.values()], axis=0)
            
            # Predict class with highest average probability
            return np.argmax(avg_probas, axis=1)
    
    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """
        Get ensemble prediction probabilities (soft voting).
        """
        individual_probas = self.predict_proba_individual(X_test)
        avg_probas = np.mean([probas for probas in individual_probas.values()], axis=0)
        return avg_probas
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict[str, float]]:
        """
        Comprehensive evaluation of individual classifiers and ensemble.
        """
        results = {}
        
        # Individual classifier results
        individual_preds = self.predict_individual(X_test)
        
        for name, preds in individual_preds.items():
            results[name] = self.calculate_metrics(y_test, preds)
        
        # Ensemble results (hard voting)
        ensemble_preds_hard = self.predict(X_test, voting_method='hard')
        results['Ensemble_Hard'] = self.calculate_metrics(y_test, ensemble_preds_hard)
        
        # Ensemble results (soft voting)
        ensemble_preds_soft = self.predict(X_test, voting_method='soft')
        results['Ensemble_Soft'] = self.calculate_metrics(y_test, ensemble_preds_soft)
        
        return results
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        """
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='binary', zero_division=0)
        recall = recall_score(y_true, y_pred, average='binary', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
        mcc = matthews_corrcoef(y_true, y_pred)
        
        # Confusion matrix for sensitivity and specificity
        cm = confusion_matrix(y_true, y_pred)
        
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # Same as recall
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        else:
            sensitivity = recall
            specificity = 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'f1_score': f1,
            'mcc': mcc
        }
    
    def plot_confusion_matrices(self, X_test: np.ndarray, y_test: np.ndarray, 
                              save_path: str = None):
        """
        Plot confusion matrices for all classifiers.
        """
        individual_preds = self.predict_individual(X_test)
        ensemble_pred = self.predict(X_test, voting_method='hard')
        
        # Add ensemble to predictions
        all_preds = individual_preds.copy()
        all_preds['Ensemble'] = ensemble_pred
        
        n_classifiers = len(all_preds)
        fig, axes = plt.subplots(1, n_classifiers, figsize=(4*n_classifiers, 4))
        
        if n_classifiers == 1:
            axes = [axes]
        
        for i, (name, preds) in enumerate(all_preds.items()):
            cm = confusion_matrix(y_test, preds)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['NACP', 'ACP'], 
                       yticklabels=['NACP', 'ACP'],
                       ax=axes[i])
            axes[i].set_title(f'{name}\nConfusion Matrix')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrices saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curves(self, X_test: np.ndarray, y_test: np.ndarray, 
                       save_path: str = None):
        """
        Plot ROC curves for all classifiers.
        """
        plt.figure(figsize=(10, 8))
        
        # Individual classifiers
        individual_probas = self.predict_proba_individual(X_test)
        
        for name, probas in individual_probas.items():
            fpr, tpr, _ = roc_curve(y_test, probas[:, 1])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})', linewidth=2)
        
        # Ensemble
        ensemble_probas = self.predict_proba(X_test)
        fpr, tpr, _ = roc_curve(y_test, ensemble_probas[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'Ensemble (AUC = {roc_auc:.3f})', 
                linewidth=3, linestyle='--', color='red')
        
        # Diagonal line
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - ACP Classification')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to {save_path}")
        
        plt.show()
    
    def print_evaluation_report(self, results: Dict[str, Dict[str, float]]):
        """
        Print a formatted evaluation report.
        """
        print("\n" + "="*80)
        print("CLASSIFICATION EVALUATION REPORT")
        print("="*80)
        
        # Create DataFrame for better formatting
        metrics = ['accuracy', 'precision', 'recall', 'sensitivity', 
                  'specificity', 'f1_score', 'mcc']
        
        report_data = []
        for classifier, scores in results.items():
            row = [classifier] + [scores.get(metric, 0) for metric in metrics]
            report_data.append(row)
        
        df = pd.DataFrame(report_data, columns=['Classifier'] + metrics)
        
        # Format to 4 decimal places
        for metric in metrics:
            df[metric] = df[metric].round(4)
        
        print(df.to_string(index=False))
        
        # Highlight best performances
        print("\n" + "="*80)
        print("BEST PERFORMANCES:")
        print("="*80)
        
        for metric in metrics:
            best_idx = df[metric].idxmax()
            best_classifier = df.iloc[best_idx]['Classifier']
            best_score = df.iloc[best_idx][metric]
            print(f"{metric.upper():>12}: {best_classifier:<15} ({best_score:.4f})")
    
    def save_model(self, filepath: str):
        """Save the trained ensemble model."""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        model_data = {
            'classifiers': self.classifiers,
            'scaler': self.scaler,
            'random_state': self.random_state,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained ensemble model."""
        model_data = joblib.load(filepath)
        
        self.classifiers = model_data['classifiers']
        self.scaler = model_data['scaler']
        self.random_state = model_data['random_state']
        self.is_fitted = model_data['is_fitted']
        
        print(f"Model loaded from {filepath}")

def test_ensemble_classifier():
    """Test the ensemble classifier functionality."""
    # Generate sample data
    np.random.seed(42)
    n_samples = 500
    n_features = 50
    
    # Create synthetic features
    X = np.random.randn(n_samples, n_features)
    
    # Create labels with some pattern
    y = ((X[:, 0] + X[:, 1] - X[:, 2]) > 0).astype(int)
    
    # Add some noise
    noise_indices = np.random.choice(n_samples, size=int(0.1 * n_samples), replace=False)
    y[noise_indices] = 1 - y[noise_indices]
    
    # Split data
    split_idx = int(0.7 * n_samples)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Positive class ratio: {np.mean(y_train):.3f}")
    
    # Create and train ensemble
    ensemble = EnsembleClassifier()
    ensemble.fit(X_train, y_train, tune_params=False)  # Skip tuning for quick test
    
    # Evaluate
    results = ensemble.evaluate(X_test, y_test)
    ensemble.print_evaluation_report(results)

if __name__ == "__main__":
    test_ensemble_classifier()