import json
import os

notebook_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# E-Commerce Customer Churn Prediction & Anomalous Buyer Detection\n",
            "\n",
            "This notebook presents an end-to-end Data Science pipeline to solve two industry challenges:\n",
            "1. **Customer Churn Prediction**: Classifying which customers are likely to stop using the platform.\n",
            "2. **Anomalous Buyer Detection**: Identifying unusual purchasing behaviors using unsupervised machine learning."
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Importing Libraries"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "import joblib\n",
            "import warnings\n",
            "warnings.filterwarnings('ignore')\n",
            "\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.preprocessing import StandardScaler\n",
            "from sklearn.decomposition import PCA\n",
            "from sklearn.ensemble import IsolationForest, RandomForestClassifier\n",
            "from sklearn.pipeline import Pipeline\n",
            "from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay\n",
            "\n",
            "sns.set_style('whitegrid')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Data Loading & Sub-setting\n",
            "To simplify the web dashboard experience, we will be utilizing Principal Component Analysis (PCA) and Feature Selection to drop down from 18 fields to just the 6 most impactful attributes."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Load the dataset\n",
            "df = pd.read_csv('E_Commerce_Dataset.csv')\n",
            "print(f\"Raw Dataset Shape: {df.shape}\\n\")\n",
            "\n",
            "# SELECTION OF 6 KEY ATTRIBUTES\n",
            "selected_features = ['Tenure', 'CashbackAmount', 'OrderCount', 'SatisfactionScore', 'Complain', 'DaySinceLastOrder']\n",
            "target = 'Churn'\n",
            "\n",
            "df_selected = df[selected_features + [target]].copy()\n",
            "display(df_selected.head())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Data Preprocessing\n",
            "Handling missing figures by imputing missing numerical values with their medians."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Preprocess missing values in the new subset\n",
            "num_cols = df_selected.select_dtypes(include=['int64', 'float64']).columns\n",
            "df_selected[num_cols] = df_selected[num_cols].fillna(df_selected[num_cols].median())\n",
            "\n",
            "# Verify no missing values\n",
            "print(\"Missing values after imputation:\", df_selected.isnull().sum().sum())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Exploratory Data Analysis (EDA)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(6,4))\n",
            "sns.countplot(data=df_selected, x='Churn', hue='Churn', palette='Set2')\n",
            "plt.title('Distribution of Customer Churn')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Correlation Matrix for Numerical Features\n",
            "plt.figure(figsize=(8,6))\n",
            "corr = df_selected[num_cols].corr()\n",
            "sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=\".2f\")\n",
            "plt.title('Correlation Matrix of Selected Attributes')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Anomalous Buyer Detection\n",
            "Using IsolationForest algorithm over the selected 6 features to flag unusual behaviour."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "X_anomaly = df_selected[selected_features]\n",
            "\n",
            "iso_forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)\n",
            "df_selected['AnomalyScore'] = iso_forest.fit_predict(X_anomaly)\n",
            "\n",
            "# Map values: -1 for anomaly, 1 for normal\n",
            "print(\"Anomalous Buyers (-1) vs Normal Buyers (1):\")\n",
            "print(df_selected['AnomalyScore'].value_counts())\n",
            "\n",
            "# Visualising anomalies\n",
            "plt.figure(figsize=(8,5))\n",
            "sns.scatterplot(data=df_selected, x='CashbackAmount', y='Tenure', hue='AnomalyScore', palette='Set1')\n",
            "plt.title('Anomalous Buyers based on Cashback and Tenure')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Preparation for Churn Modelling with PCA\n",
            "We construct an ML Pipeline that executes StandardScaling -> PCA Feature Extraction -> RandomForest Prediction."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "X = df_selected[selected_features]\n",
            "y = df_selected[target]\n",
            "\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
            "\n",
            "# Defining the ML Pipeline\n",
            "pipeline = Pipeline([\n",
            "    ('scaler', StandardScaler()),\n",
            "    ('pca', PCA(n_components=4)),\n",
            "    ('rf', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42))\n",
            "])\n",
            "\n",
            "# Save feature names for the Streamlit app later\n",
            "feature_columns = X.columns.tolist()\n",
            "joblib.dump(feature_columns, 'feature_columns.pkl')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Model Training & Evaluation"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "pipeline.fit(X_train, y_train)\n",
            "\n",
            "y_pred = pipeline.predict(X_test)\n",
            "y_prob = pipeline.predict_proba(X_test)[:, 1]\n",
            "\n",
            "print(\"Classification Report:\")\n",
            "print(classification_report(y_test, y_pred))\n",
            "\n",
            "print(f\"ROC AUC Score: {roc_auc_score(y_test, y_prob):.4f}\")"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "cm = confusion_matrix(y_test, y_pred)\n",
            "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')\n",
            "plt.title('Confusion Matrix')\n",
            "plt.ylabel('Actual')\n",
            "plt.xlabel('Predicted')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 8. Export Models for UI Integration"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Save the Churn Pipeline Model (Scaler + PCA + Algorithm)\n",
            "joblib.dump(pipeline, 'churn_pipeline_pca.pkl')\n",
            "\n",
            "# Save the Anomaly Detection Model\n",
            "joblib.dump(iso_forest, 'anomaly_model.pkl')\n",
            "\n",
            "print(\"Pipeline complete. Models exported successfully!\")"
        ]
    }
]

notebook_template = {
    "cells": notebook_cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.11.9"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open("c:/Users/karpe/OneDrive/Desktop/ADS Project/E_Commerce_Solution.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook_template, f, indent=2)

print("Notebook 'E_Commerce_Solution.ipynb' created successfully.")
