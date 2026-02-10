# Product Condition Classifier (Machine Learning)

## Overview
This project implements a **machine learning classification pipeline** to predict whether an item offered in an online marketplace is **new or used**.

The workflow covers the complete data science lifecycle, including:

- Data loading and inspection  
- Data cleaning and feature engineering  
- Exploratory Data Analysis (EDA)  
- Model training, tuning, and evaluation  
- Comparative performance analysis across multiple classifiers  

The dataset used is:
MLA_100k_checked_v3.jsonlines

This file is compressed as a zip file due to its size and must be decompressed before use.

The final solution identifies **ensemble methods (Random Forest and XGBoost)** as the best-performing approaches for this task.

---

## Objective
Build a predictive model capable of determining whether a marketplace product listing corresponds to a **new** or **used** item.

---

## Dataset Description
- Source: marketplace product database  
- Records: **1,732,918 rows corresponding to 100,000 items**  
- Initial features: **74 columns**, including the target variable `condition`  
- Data types include boolean, float, integer, and object fields  

Multiple records may exist for the same product ID due to varying characteristics.

---

## Project Structure

The repository is organized to clearly separate **data processing, modeling, artifacts, and reusable utilities**, following good practices for reproducible machine learning workflows.

```text
.
├── eda.py                          # End-to-end exploratory data analysis, cleaning, and feature engineering
├── modeling.py                     # Model training, hyperparameter tuning, and evaluation pipeline
├── utils.py                        # Reusable helper functions for data processing and transformations
├── MLA_100k_checked_v3.zip         # Raw input dataset used for the project
├── README.md                       # Project documentation
├── requirements.txt                # Python dependencies for reproducibility
├── dataframes/                     # Persisted intermediate and final DataFrames generated during EDA
├── images/                         # Visual outputs from EDA and modeling (plots, metrics, comparisons)
└── models/                         # Serialized trained models and related artifacts
```

### Organizational Rationale

- **Root-level scripts** (`eda.py`, `modeling.py`) define the main analytical workflow from raw data to trained models.  
- **`utils.py`** centralizes reusable preprocessing and transformation logic, improving modularity and maintainability.  
- **Artifact directories** ensure reproducibility and traceability:
  - `dataframes/` stores processed datasets to avoid recomputation.  
  - `images/` preserves visual evidence of analysis and model performance.  
  - `models/` contains serialized estimators for reuse or deployment.  
- **Dependency management** via `requirements.txt` enables environment reconstruction and consistent execution across systems.

This structure follows common **machine learning project organization standards**, facilitating clarity, scalability, and collaboration in open-source contexts.

---

## 1. Exploratory Data Analysis (`eda.py`)

This script performs the **data preparation pipeline**.

### Data Loading
- Reads the JSON Lines dataset and converts it into a pandas DataFrame.

### Inspection
- Column type identification  
- Statistical summaries using `describe()`  
- Detection of missing and duplicated values  

### Cleaning & Feature Engineering
- Removal of irrelevant or empty columns  
- Binary encoding for sparse boolean-like features  
- Count-based aggregation for multi-value attributes  
- One-hot encoding for categorical and date-derived features  
- Text-based feature extraction from titles and warranty descriptions  
- Conversion of numeric values to integers for computational efficiency  
- Binary encoding of the target variable (`new` → 1, `used` → 0)  

After preprocessing:
- Dataset reduced to **100,000 rows and 95 columns**, including the target.

### Exploratory Analysis
- **Class balance check:** classes are approximately balanced, so no resampling is required.  
- **Feature–target correlations:** no single feature strongly predicts product condition.  
- **Feature–feature correlations:** highly correlated pairs identified and reduced.  

Final feature set:
- **85 columns** after removing redundant correlated features.

---

## 2. Modeling (`modeling.py`)

### Data Preparation
- Train/test split: **70% training, 30% testing with stratification**.  
- Duplicate removal in the training set to reduce overfitting.  
- Min–max scaling applied where required.  

### Evaluated Models
Five supervised classification algorithms were trained using **GridSearchCV (AUC, 3-fold cross-validation)**:

- Logistic Regression  
- K-Nearest Neighbors  
- Support Vector Machine (Nystroem + LinearSVC pipeline)  
- Random Forest  
- XGBoost  

### Results Summary
- **Best overall performance:** Random Forest and XGBoost (very similar metrics).  
- **Final selection:** XGBoost preferred due to **better computational efficiency**.

General observations:

- Linear models show strong recall for **class 1 (new)** but weaker performance for **class 0 (used)**.  
- KNN provides competitive and balanced performance.  
- Ensemble methods achieve the strongest global metrics.

---

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

---

## How to Run

### 1. Data Preparation
```bash
python eda.py
```

### 2. Model Training & Evaluation
Open and run:
```bash
modeling.ipynb
```
