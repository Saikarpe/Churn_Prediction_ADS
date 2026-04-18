import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# 1. Load data
df = pd.read_csv('E_Commerce_Dataset.csv')

# 2. SELECTION OF TOP 6 ATTRIBUTES TO REDUCE UI OVERLOAD
selected_features = ['Tenure', 'CashbackAmount', 'OrderCount', 'SatisfactionScore', 'Complain', 'DaySinceLastOrder']
target = 'Churn'

# Fill missing values for the selected subset
df_selected = df[selected_features + [target]].copy()
num_cols = df_selected.select_dtypes(include=['int64', 'float64']).columns
df_selected[num_cols] = df_selected[num_cols].fillna(df_selected[num_cols].median())

# 3. Anomaly Model Training
iso_forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
iso_forest.fit(df_selected[selected_features])
joblib.dump(iso_forest, 'anomaly_model.pkl')

# 4. Churn Model preparation
X = df_selected[selected_features]
y = df_selected[target]

feature_columns = X.columns.tolist()
joblib.dump(feature_columns, 'feature_columns.pkl')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Creating a Pipeline: Standard Scaler -> PCA -> Random Forest
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=4)),  # Reduces down to 4 principal components conceptually
    ('rf', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42))
])

# 5. Pipeline Training
pipeline.fit(X_train, y_train)

# Save the full pipeline which contains the scaler, PCA, and model
joblib.dump(pipeline, 'churn_pipeline_pca.pkl')

print("Models with PCA feature reduction Trained and Extracted!")
