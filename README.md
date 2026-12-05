# Credit Card Fraud Detection System

## Project Overview

Credit card fraud is a major challenge in digital financial transactions. Fraudulent transactions can cause financial losses for customers and financial institutions. This project develops a machine learning-based Credit Card Fraud Detection System to identify potentially fraudulent transactions.

The system uses transaction-related features and a trained Extra Trees classifier to distinguish between legitimate and fraudulent transactions. A web application built with Streamlit allows users to upload transaction data, generate predictions, and download the prediction results.


## Live Application

**Application URL:** https://card-fraud-detection-systems.streamlit.app/


## Objectives

- Analyze credit card transaction data to understand fraudulent and legitimate transaction patterns.
- Perform data cleaning, exploratory data analysis, and visualization.
- Prepare the dataset for machine learning.
- Train and compare machine learning classification models.
- Select an appropriate model using cross-validation and evaluation metrics.
- Evaluate the selected model using multiple performance metrics.
- Deploy the trained model through a Streamlit web application.

## Dataset

The project uses the Credit Card Fraud Detection dataset containing transactions made by European cardholders.

The original dataset contains anonymized numerical features and transaction information.

**Dataset characteristics:**

- Target variable: `Class`
- `Class = 0`: Legitimate transaction
- `Class = 1`: Fraudulent transaction
- `V1` to `V28`: Anonymized transaction features
- `Amount`: Transaction amount
- `Time`: Time elapsed between transactions in the original dataset

The dataset is highly imbalanced because legitimate transactions significantly outnumber fraudulent transactions.

### Additional Testing Datasets

Several modified synthetic transaction datasets were also prepared for testing the application:

- `synthetic_fraud_test_1_modified.csv`
- `synthetic_fraud_test_2_modified.csv`
- `synthetic_fraud_test_3_modified.csv`
- `synthetic_fraud_test_4_modified.csv`
- `synthetic_fraud_test_5_modified.csv`

These datasets are intended for application testing and should not be interpreted as independent real-world financial transaction records.

## Project Workflow

The project follows these stages:

1. Dataset Download and Understanding
2. Data Inspection and Cleaning
3. Exploratory Data Analysis (EDA)
4. Data Visualization
5. Feature Analysis
6. Data Preprocessing
7. Train-Test Split
8. Machine Learning Model Training
9. Cross-Validation and Model Comparison
10. Model Selection
11. Threshold Selection
12. Model Evaluation
13. Model Saving
14. Streamlit Web Application Development
15. Deployment

## Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the distribution and characteristics of the transaction data.

The analysis included:

- Class distribution analysis
- Transaction amount distribution
- Transaction time analysis
- Feature distribution analysis
- Correlation analysis
- Comparison of transaction characteristics between legitimate and fraudulent classes

### Visualizations

The project includes the following visualizations:

- Class Distribution
- Transaction Amount Distribution
- Transaction Amount and Time Boxplots
- Feature Distribution Analysis
- Correlation Heatmap
- Confusion Matrix and ROC Curve
- Precision-Recall Curve

## Machine Learning Models

Multiple classification models were considered during the model development and comparison process.

The cross-validation comparison included Random Forest, among other evaluated models.

The final selected model for the deployed system is:

**Extra Trees Classifier**

The model was selected based on the evaluation process, with particular attention to fraud detection performance and classification metrics.

## Model Evaluation

The selected Extra Trees model achieved the following results on the held-out test set:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.9631% |
| Precision | 93.2584% |
| Recall | 84.6939% |
| F1-Score | 88.7701% |
| ROC-AUC | 0.961519 |
| PR-AUC | 0.880761 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,858 | 6 |
| Actual Fraud | 15 | 83 |

The classification threshold used for the final model was approximately `0.49297`.

Since the dataset is highly imbalanced, accuracy alone is not sufficient to evaluate fraud detection performance. Precision, recall, F1-score, ROC-AUC, and PR-AUC were also considered.

## Streamlit Web Application

The trained model is integrated into a Streamlit web application.

### Application Features

- Upload transaction data through a CSV file.
- Generate fraud detection predictions.
- View prediction results.
- Download the processed prediction results as a CSV file.

### Live Application

[Credit Card Fraud Detection System](https://card-fraud-detection-systems.streamlit.app/)

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and model evaluation |
| Joblib | Saving and loading the trained model |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Web application development |
| Git and GitHub | Version control and project hosting |
| Git LFS | Managing large dataset files |
| Streamlit Community Cloud | Application deployment |

## Repository Structure

```text
Card-Fraud-Detection-System/
│
├── Dataset/
│   ├── creditcard.csv
│   ├── sample_transactions.csv
│   ├── synthetic_fraud_test_1_modified.csv
│   ├── synthetic_fraud_test_2_modified.csv
│   ├── synthetic_fraud_test_3_modified.csv
│   ├── synthetic_fraud_test_4_modified.csv
│   └── synthetic_fraud_test_5_modified.csv
│
├── figures/
│   ├── amount_distributions.png
│   ├── amount_time_boxplots.png
│   ├── amount_v1_boxplots.png
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── final_confusion_matrix_roc.png
│   ├── final_precision_recall_curve.png
│   └── selected_feature_distributions.png
│
├── app.py
├── extra_trees.joblib
├── model.pkl
├── model_metadata.json
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mehedihasanovi222/Card-Fraud-Detection-System.git
```

### 2. Navigate to the Project Directory

```bash
cd Card-Fraud-Detection-System
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will be available at the local URL provided by Streamlit.

## Requirements

The project uses the following Python packages:

```text
streamlit
pandas
numpy
scikit-learn==1.6.1
joblib
```

## Important Notes

- The trained model expects the feature structure used during model training.
- Input transaction data must contain the required model features, including `V1` to `V28` and `Amount`.
- Datasets with a different feature structure are not directly compatible with the trained model.
- The synthetic datasets are intended for application testing.
- The model's evaluation results are based on the held-out test set and do not guarantee equivalent performance on unseen real-world transactions.

## Author

**Mehedi Hasan**

Computer Science and Engineering

Southeast University

GitHub: [mehedihasanovi222](https://github.com/mehedihasanovi222)

---

## License

This project is developed for academic and educational purposes. Refer to the original dataset's terms and conditions when using or redistributing the dataset.
