# Anti-Cancer Peptides (ACP) Classification Project

## Overview

This project implements an efficient machine learning-based approach for classifying anti-cancer peptides (ACPs) from non-anticancer peptides (NACPs) using ensemble learning and comprehensive feature extraction methods. The implementation is based on the research paper "To Assist Oncologists: An Efficient Machine Learning-Based Approach for Anti-Cancer Peptides Classification" by Alsanea et al. (2022).

## Features

- **Multiple Feature Extraction Methods**:
  - Amino Acid Composition (AAC)
  - Dipeptide Composition (DPC) 
  - Tripeptide Composition (TPC)
  - Improved Pseudo Amino Acid Composition (IPseAAC) with 8 physicochemical properties

- **Dimensionality Reduction**: PCA-based feature selection preserving optimal variance

- **Ensemble Classification**: 
  - Support Vector Machine (SVM) with RBF kernel
  - Random Forest Classifier
  - Naive Bayes Classifier
  - Majority voting mechanism

- **Comprehensive Evaluation**:
  - Accuracy, Sensitivity, Specificity, MCC, F1-score
  - ROC curves and AUC analysis
  - Confusion matrices and classification reports
  - Ablation studies for feature contribution analysis

## Project Structure

```
acp_classification_project/
│
├── data/                          # Dataset directory
│   ├── PSD1.csv                  # Benchmark dataset (344 sequences)
│   └── PSD2.csv                  # Main dataset (2,475 sequences)
│
├── src/                          # Source code
│   ├── data_preprocessing.py     # Data loading and preprocessing
│   ├── feature_extraction.py     # Feature extraction methods
│   ├── dimensionality_reduction.py # PCA and feature selection
│   ├── ensemble_classifier.py    # Ensemble learning implementation
│   ├── evaluation.py             # Performance evaluation and visualization
│   └── main_pipeline.py          # Main pipeline integration
│
├── results/                      # Output directory
│   ├── performance_comparison.png
│   ├── confusion_matrices.png
│   ├── roc_pr_curves.png
│   ├── classification_report.txt
│   └── acp_classifier_model.pkl
│
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

1. **Clone or download the project**:
   ```bash
   cd acp_classification_project
   ```

2. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Quick Start

Run the complete pipeline with default settings:

```bash
cd src
python main_pipeline.py
```

### Detailed Usage

#### 1. Data Preprocessing

```python
from data_preprocessing import DataProcessor

processor = DataProcessor()
X_train, X_test, y_train, y_test = processor.load_and_preprocess("../data/PSD1.csv")
```

#### 2. Feature Extraction

```python
from feature_extraction import FeatureExtractor

extractor = FeatureExtractor()
features = extractor.extract_all_features(sequences)
```

#### 3. Dimensionality Reduction

```python
from dimensionality_reduction import DimensionalityReducer

reducer = DimensionalityReducer()
reduced_train, reduced_test, pca_info = reducer.apply_pca_to_all_features(
    features_train, features_test
)
```

#### 4. Ensemble Classification

```python
from ensemble_classifier import EnsembleClassifier

classifier = EnsembleClassifier()
classifier.fit(X_train, y_train)
predictions = classifier.predict(X_test)
```

#### 5. Complete Pipeline

```python
from main_pipeline import ACPClassificationPipeline

pipeline = ACPClassificationPipeline()
pipeline.run_complete_pipeline("../data/PSD1.csv", "../results")
```

### Predicting New Sequences

```python
# After training the model
new_sequences = [
    "FLPIIAKLLSGLL",
    "KWKLFKKIEKVGQNIRDGIIK"
]

results = pipeline.predict_new_sequences(new_sequences)
for result in results:
    print(f"Sequence: {result['sequence']}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.3f}")
```

## Datasets

The project uses the AntiCP datasets from https://webs.iiitd.edu.in/raghava/anticp/datasets.php:

- **PSD1** (Benchmark): 344 sequences (138 ACPs, 206 NACPs)
- **PSD2** (Main): 2,475 sequences (225 ACPs, 2,250 NACPs)

If datasets are not available, the pipeline automatically generates sample data for demonstration.

## Configuration Options

### Feature Types
Select which features to extract:
```python
feature_types = ['AAC', 'DPC', 'IPseAAC']  # Exclude TPC for faster processing
# Or include all: ['AAC', 'DPC', 'TPC', 'IPseAAC']
```

### Hyperparameter Tuning
Enable/disable hyperparameter optimization:
```python
pipeline.run_complete_pipeline(
    data_path="data.csv",
    tune_params=True  # Set to False for faster execution
)
```

### PCA Variance Thresholds
Customize dimensionality reduction:
```python
variance_thresholds = {
    'AAC': 0.95,      # Preserve 95% variance
    'DPC': 0.90,      # Preserve 90% variance
    'IPseAAC': 0.95   # Preserve 95% variance
}
```

## Output Files

The pipeline generates comprehensive results in the `results/` directory:

1. **Performance Visualizations**:
   - `performance_comparison.png` - Metric comparison across models
   - `confusion_matrices.png` - Confusion matrices for all classifiers
   - `roc_pr_curves.png` - ROC and Precision-Recall curves

2. **Reports**:
   - `classification_report.txt` - Detailed text report
   - `results.csv` - Numerical results in CSV format

3. **Model**:
   - `acp_classifier_model.pkl` - Trained ensemble model

## Performance Metrics

The system evaluates performance using:

- **Accuracy**: Overall classification accuracy
- **Sensitivity/Recall**: True positive rate (ACP detection rate)
- **Specificity**: True negative rate (NACP detection rate)  
- **Precision**: Positive predictive value
- **F1-Score**: Harmonic mean of precision and recall
- **MCC**: Matthews Correlation Coefficient
- **ROC-AUC**: Area under ROC curve

## Key Features

### 1. Physicochemical Properties Integration
The IPseAAC method incorporates 8 physicochemical properties:
- Hydrophobicity
- Hydrophilicity  
- Charge
- Flexibility
- Polarity
- Polarizability
- Solvent accessibility
- Rigidity

### 2. Ensemble Learning
Combines three complementary classifiers:
- **SVM**: Effective for high-dimensional data
- **Random Forest**: Handles non-linear relationships
- **Naive Bayes**: Fast and probabilistic

### 3. Comprehensive Evaluation
- Individual classifier performance analysis
- Ablation studies for feature importance
- Cross-validation with stratified sampling
- Multiple evaluation metrics

## Troubleshooting

### Common Issues

1. **Memory Issues with TPC**:
   - TPC generates 8000 features, use only for small datasets
   - Exclude TPC: `feature_types = ['AAC', 'DPC', 'IPseAAC']`

2. **Long Training Time**:
   - Disable hyperparameter tuning: `tune_params=False`
   - Use smaller dataset (PSD1 instead of PSD2)

3. **Missing Dependencies**:
   ```bash
   pip install --upgrade numpy scikit-learn pandas matplotlib seaborn biopython
   ```

### Performance Optimization

1. **Parallel Processing**:
   - The ensemble uses `n_jobs=-1` for parallel training
   - Adjust based on available CPU cores

2. **Memory Management**:
   - Features are processed in batches
   - PCA reduces dimensionality significantly

## Citation

If you use this implementation, please cite the original paper:

```
Alsanea, M., Dukyil, A. S., Afnan, Riaz, B., Alebeisat, F., Islam, M., & Habib, S. (2022). 
To Assist Oncologists: An Efficient Machine Learning-Based Approach for Anti-Cancer Peptides Classification. 
Sensors, 22(11), 4005. https://doi.org/10.3390/s22114005
```

## License

This project is for educational and research purposes. Please refer to the original paper for research applications.

## Contact

For questions or issues, please create an issue in the project repository or contact the development team.

---

**Note**: This implementation provides a complete, production-ready pipeline for ACP classification with comprehensive evaluation and visualization capabilities.