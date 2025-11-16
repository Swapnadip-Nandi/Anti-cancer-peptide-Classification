"""
Evaluation and visualization module for Anti-Cancer Peptides (ACP) classification.
Provides comprehensive performance analysis and visualization tools.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                           matthews_corrcoef, confusion_matrix, classification_report,
                           roc_curve, auc, precision_recall_curve, average_precision_score)
from sklearn.model_selection import learning_curve, validation_curve
from typing import Dict, List, Tuple, Any
import os
from datetime import datetime

class ModelEvaluator:
    def __init__(self):
        self.results_history = []
        
    def calculate_comprehensive_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                      y_pred_proba: np.ndarray = None) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics for binary classification.
        """
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='binary', zero_division=0)
        recall = recall_score(y_true, y_pred, average='binary', zero_division=0)
        sensitivity = recall  # Same as recall for binary classification
        f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
        mcc = matthews_corrcoef(y_true, y_pred)
        
        # Confusion matrix for specificity
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        else:
            specificity = 0
            
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'f1_score': f1,
            'mcc': mcc
        }
        
        # Add AUC if probabilities are provided
        if y_pred_proba is not None:
            try:
                fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
                roc_auc = auc(fpr, tpr)
                metrics['roc_auc'] = roc_auc
                
                # Precision-Recall AUC
                precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_pred_proba)
                pr_auc = auc(recall_vals, precision_vals)
                metrics['pr_auc'] = pr_auc
                
                # Average Precision Score
                ap_score = average_precision_score(y_true, y_pred_proba)
                metrics['avg_precision'] = ap_score
            except:
                # In case of any issues with AUC calculation
                pass
                
        return metrics
    
    def evaluate_ablation_study(self, classifier, feature_sets: Dict[str, np.ndarray], 
                              X_test_sets: Dict[str, np.ndarray], y_train: np.ndarray, 
                              y_test: np.ndarray) -> Dict[str, Dict[str, float]]:
        """
        Perform ablation study with different feature combinations.
        """
        print("Performing ablation study...")
        ablation_results = {}
        
        # Individual features
        for feature_name, X_train in feature_sets.items():
            print(f"Training with {feature_name} features...")
            
            # Clone classifier to avoid interference
            from sklearn.base import clone
            clf = clone(classifier)
            
            # Train and evaluate
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test_sets[feature_name])
            
            try:
                y_pred_proba = clf.predict_proba(X_test_sets[feature_name])[:, 1]
            except:
                y_pred_proba = None
                
            metrics = self.calculate_comprehensive_metrics(y_test, y_pred, y_pred_proba)
            ablation_results[feature_name] = metrics
        
        # Feature combinations
        feature_combinations = [
            (['AAC', 'DPC'], 'AAC+DPC'),
            (['AAC', 'IPseAAC'], 'AAC+IPseAAC'),
            (['DPC', 'IPseAAC'], 'DPC+IPseAAC'),
            (['AAC', 'DPC', 'IPseAAC'], 'AAC+DPC+IPseAAC')
        ]
        
        for feature_list, combo_name in feature_combinations:
            if all(feat in feature_sets for feat in feature_list):
                print(f"Training with {combo_name} features...")
                
                # Combine features
                X_train_combo = np.hstack([feature_sets[feat] for feat in feature_list])
                X_test_combo = np.hstack([X_test_sets[feat] for feat in feature_list])
                
                # Clone classifier
                from sklearn.base import clone
                clf = clone(classifier)
                
                # Train and evaluate
                clf.fit(X_train_combo, y_train)
                y_pred = clf.predict(X_test_combo)
                
                try:
                    y_pred_proba = clf.predict_proba(X_test_combo)[:, 1]
                except:
                    y_pred_proba = None
                    
                metrics = self.calculate_comprehensive_metrics(y_test, y_pred, y_pred_proba)
                ablation_results[combo_name] = metrics
        
        return ablation_results
    
    def plot_performance_comparison(self, results: Dict[str, Dict[str, float]], 
                                  save_path: str = None, title: str = "Performance Comparison"):
        """
        Plot performance comparison across different models/features.
        """
        metrics = ['accuracy', 'precision', 'recall', 'specificity', 'f1_score', 'mcc']
        
        # Prepare data
        models = list(results.keys())
        metric_values = {metric: [results[model].get(metric, 0) for model in models] 
                        for metric in metrics}
        
        # Create subplot for each metric
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(models)))
        
        for i, metric in enumerate(metrics):
            ax = axes[i]
            
            bars = ax.bar(models, metric_values[metric], color=colors, alpha=0.8)
            ax.set_title(f'{metric.upper()}', fontsize=14, fontweight='bold')
            ax.set_ylabel('Score')
            ax.set_ylim(0, 1.05)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=10)
            
            # Rotate x-axis labels if needed
            if len(max(models, key=len)) > 8:
                ax.tick_params(axis='x', rotation=45)
            
            ax.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Performance comparison saved to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix_comparison(self, y_test: np.ndarray, 
                                       predictions: Dict[str, np.ndarray], 
                                       save_path: str = None):
        """
        Plot confusion matrices for multiple models side by side.
        """
        n_models = len(predictions)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (model_name, y_pred) in enumerate(predictions.items()):
            cm = confusion_matrix(y_test, y_pred)
            
            # Calculate percentages
            cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
            
            # Create annotations with counts and percentages
            annot = np.array([[f'{cm[i,j]}\n({cm_percent[i,j]:.1f}%)' 
                             for j in range(cm.shape[1])] 
                            for i in range(cm.shape[0])])
            
            sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', 
                       xticklabels=['NACP', 'ACP'], 
                       yticklabels=['NACP', 'ACP'],
                       ax=axes[i], cbar=True)
            
            axes[i].set_title(f'{model_name}', fontsize=12, fontweight='bold')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.suptitle('Confusion Matrix Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix comparison saved to {save_path}")
        
        plt.show()
    
    def plot_roc_pr_curves(self, y_test: np.ndarray, 
                          probabilities: Dict[str, np.ndarray], 
                          save_path: str = None):
        """
        Plot ROC and Precision-Recall curves for multiple models.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(probabilities)))
        
        for i, (model_name, y_proba) in enumerate(probabilities.items()):
            # ROC Curve
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            
            ax1.plot(fpr, tpr, color=colors[i], linewidth=2,
                    label=f'{model_name} (AUC = {roc_auc:.3f})')
            
            # Precision-Recall Curve
            precision, recall, _ = precision_recall_curve(y_test, y_proba)
            pr_auc = auc(recall, precision)
            
            ax2.plot(recall, precision, color=colors[i], linewidth=2,
                    label=f'{model_name} (AUC = {pr_auc:.3f})')
        
        # ROC plot styling
        ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('ROC Curves')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # PR plot styling
        baseline = np.mean(y_test)
        ax2.axhline(y=baseline, color='k', linestyle='--', alpha=0.5, 
                   label=f'Random (AP = {baseline:.3f})')
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curves')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC and PR curves saved to {save_path}")
        
        plt.show()
    
    def plot_learning_curves(self, classifier, X: np.ndarray, y: np.ndarray,
                           cv: int = 5, save_path: str = None):
        """
        Plot learning curves to analyze model performance vs training size.
        """
        train_sizes, train_scores, val_scores = learning_curve(
            classifier, X, y, cv=cv, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='f1'
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        
        plt.plot(train_sizes, train_mean, 'o-', color='blue', 
                label='Training Score', linewidth=2)
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                        alpha=0.2, color='blue')
        
        plt.plot(train_sizes, val_mean, 'o-', color='red',
                label='Validation Score', linewidth=2)
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                        alpha=0.2, color='red')
        
        plt.xlabel('Training Set Size')
        plt.ylabel('F1 Score')
        plt.title('Learning Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Learning curves saved to {save_path}")
        
        plt.show()
    
    def generate_classification_report(self, results: Dict[str, Dict[str, float]], 
                                    save_path: str = None) -> str:
        """
        Generate a comprehensive classification report.
        """
        report = []
        report.append("=" * 80)
        report.append("ANTI-CANCER PEPTIDES (ACP) CLASSIFICATION REPORT")
        report.append("=" * 80)
        report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Performance table
        report.append("PERFORMANCE METRICS:")
        report.append("-" * 80)
        
        metrics = ['accuracy', 'precision', 'recall', 'sensitivity', 'specificity', 'f1_score', 'mcc']
        
        # Create formatted table
        header = f"{'Model':<20}"
        for metric in metrics:
            header += f"{metric.capitalize():<12}"
        report.append(header)
        report.append("-" * len(header))
        
        for model_name, scores in results.items():
            row = f"{model_name:<20}"
            for metric in metrics:
                score = scores.get(metric, 0)
                row += f"{score:<12.4f}"
            report.append(row)
        
        report.append("")
        
        # Best performances
        report.append("BEST PERFORMANCES:")
        report.append("-" * 40)
        
        for metric in metrics:
            best_model = max(results.keys(), key=lambda k: results[k].get(metric, 0))
            best_score = results[best_model].get(metric, 0)
            report.append(f"{metric.upper():<15}: {best_model:<20} ({best_score:.4f})")
        
        report.append("")
        report.append("=" * 80)
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Classification report saved to {save_path}")
        
        return report_text

    def print_evaluation_report(self, results: Dict[str, Dict[str, float]], save_path: str = None) -> str:
        """
        Generate and print a human-readable evaluation report. Optionally save to disk.
        """
        report_text = self.generate_classification_report(results, save_path)
        print(report_text)
        return report_text
    
    def save_results_to_csv(self, results: Dict[str, Dict[str, float]], 
                           save_path: str):
        """
        Save results to CSV file for further analysis.
        """
        df = pd.DataFrame(results).T
        df.index.name = 'Model'
        df.to_csv(save_path)
        print(f"Results saved to CSV: {save_path}")
    
    def create_summary_dashboard(self, results: Dict[str, Dict[str, float]], 
                               y_test: np.ndarray, predictions: Dict[str, np.ndarray],
                               probabilities: Dict[str, np.ndarray] = None,
                               save_dir: str = None):
        """
        Create a comprehensive summary dashboard with all visualizations.
        """
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # 1. Performance comparison
        perf_path = os.path.join(save_dir, 'performance_comparison.png') if save_dir else None
        self.plot_performance_comparison(results, perf_path)
        
        # 2. Confusion matrices
        cm_path = os.path.join(save_dir, 'confusion_matrices.png') if save_dir else None
        self.plot_confusion_matrix_comparison(y_test, predictions, cm_path)
        
        # 3. ROC and PR curves (if probabilities available)
        if probabilities:
            curves_path = os.path.join(save_dir, 'roc_pr_curves.png') if save_dir else None
            self.plot_roc_pr_curves(y_test, probabilities, curves_path)
        
        # 4. Save text report
        if save_dir:
            report_path = os.path.join(save_dir, 'classification_report.txt')
            self.generate_classification_report(results, report_path)
            
            csv_path = os.path.join(save_dir, 'results.csv')
            self.save_results_to_csv(results, csv_path)
        
        print(f"Summary dashboard created in: {save_dir}")

def test_evaluator():
    """Test the model evaluator functionality."""
    # Generate sample data
    np.random.seed(42)
    n_samples = 200
    
    y_test = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
    
    # Simulate predictions from different models
    predictions = {
        'SVM': np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4]),
        'Random Forest': np.random.choice([0, 1], size=n_samples, p=[0.65, 0.35]),
        'Naive Bayes': np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3]),
        'Ensemble': np.random.choice([0, 1], size=n_samples, p=[0.68, 0.32])
    }
    
    # Simulate probabilities
    probabilities = {
        'SVM': np.random.random(n_samples),
        'Random Forest': np.random.random(n_samples),
        'Naive Bayes': np.random.random(n_samples),
        'Ensemble': np.random.random(n_samples)
    }
    
    # Test evaluator
    evaluator = ModelEvaluator()
    
    # Calculate results
    results = {}
    for model_name, preds in predictions.items():
        results[model_name] = evaluator.calculate_comprehensive_metrics(
            y_test, preds, probabilities[model_name]
        )
    
    # Test visualizations
    print("Testing performance comparison...")
    evaluator.plot_performance_comparison(results)
    
    print("Testing confusion matrix comparison...")
    evaluator.plot_confusion_matrix_comparison(y_test, predictions)
    
    print("Testing ROC and PR curves...")
    evaluator.plot_roc_pr_curves(y_test, probabilities)
    
    print("Testing classification report...")
    report = evaluator.generate_classification_report(results)
    print(report)

if __name__ == "__main__":
    test_evaluator()