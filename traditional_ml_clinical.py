import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("Traditional ML Model for Pneumonia Detection")
print("Using 6 Clinical Attributes")
print("=" * 70)

# Generate synthetic clinical data for pneumonia detection
# 6 Clinical Attributes for Pneumonia:
# 1. Age (years) - Older patients at higher risk
# 2. Body Temperature (°F) - Fever indicator
# 3. White Blood Cell Count (x10^9/L) - Infection indicator
# 4. Cough Severity (0-10 scale) - Symptom severity
# 5. Shortness of Breath (0-10 scale) - Respiratory distress
# 6. Chest Pain Severity (0-10 scale) - Symptom severity

np.random.seed(42)
n_samples = 1000

# Generate features for pneumonia patients (label=1)
n_pneumonia = 500
age_pneumonia = np.random.normal(60, 18, n_pneumonia)
temp_pneumonia = np.random.normal(100.5, 2.0, n_pneumonia)
wbc_pneumonia = np.random.normal(12, 6, n_pneumonia)
cough_pneumonia = np.random.uniform(4, 10, n_pneumonia)
breath_pneumonia = np.random.uniform(3, 10, n_pneumonia)
pain_pneumonia = np.random.uniform(2, 9, n_pneumonia)

# Generate features for non-pneumonia patients (label=0)
n_normal = 500
age_normal = np.random.normal(50, 22, n_normal)
temp_normal = np.random.normal(99.0, 1.5, n_normal)
wbc_normal = np.random.normal(8, 4, n_normal)
cough_normal = np.random.uniform(0, 6, n_normal)
breath_normal = np.random.uniform(0, 5, n_normal)
pain_normal = np.random.uniform(0, 4, n_normal)

# Combine data
age = np.concatenate([age_pneumonia, age_normal])
temp = np.concatenate([temp_pneumonia, temp_normal])
wbc = np.concatenate([wbc_pneumonia, wbc_normal])
cough = np.concatenate([cough_pneumonia, cough_normal])
breath = np.concatenate([breath_pneumonia, breath_normal])
pain = np.concatenate([pain_pneumonia, pain_normal])
labels = np.concatenate([np.ones(n_pneumonia), np.zeros(n_normal)])

# Create DataFrame
data = pd.DataFrame({
    'Age': age,
    'Body_Temperature_F': temp,
    'WBC_Count': wbc,
    'Cough_Severity': cough,
    'Shortness_of_Breath': breath,
    'Chest_Pain_Severity': pain,
    'Pneumonia': labels
})

# Shuffle data
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print("\nDataset Statistics:")
print("=" * 70)
print(data.describe())

print("\n" + "=" * 70)
print("Feature Descriptions")
print("=" * 70)
print("1. Age: Patient's age in years (older patients at higher risk)")
print("2. Body Temperature: Body temperature in °F (fever indicator)")
print("3. WBC Count: White Blood Cell count in x10^9/L (infection indicator)")
print("4. Cough Severity: Cough severity on 0-10 scale")
print("5. Shortness of Breath: Breathing difficulty on 0-10 scale")
print("6. Chest Pain Severity: Chest pain severity on 0-10 scale")

# Split features and target
X = data.drop('Pneumonia', axis=1)
y = data['Pneumonia']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n" + "=" * 70)
print("Training Traditional ML Models")
print("=" * 70)

# Define models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'SVM': SVC(kernel='rbf', random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results[name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    }
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")

print("\n" + "=" * 70)
print("Model Comparison Summary")
print("=" * 70)

# Create comparison DataFrame
df_results = pd.DataFrame(results).T
df_results = df_results.round(4)
print(df_results)

print("\n" + "=" * 70)
print("Best Performing Model")
print("=" * 70)
best_model = df_results['F1-Score'].idxmax()
best_f1 = df_results['F1-Score'].max()
print(f"Best Model: {best_model}")
print(f"F1-Score: {best_f1:.4f}")

# Save results to CSV
df_results.to_csv(r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\clinical_ml_comparison.csv')
print(f"\nResults saved to: clinical_ml_comparison.csv")

# Save dataset to CSV
data.to_csv(r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\clinical_dataset.csv', index=False)
print(f"Clinical dataset saved to: clinical_dataset.csv")

# Save the best model (Random Forest) and scaler for web app
import pickle
best_model_name = df_results['F1-Score'].idxmax()
best_model = models[best_model_name]

# Save the model
with open(r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\clinical_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

# Save the scaler
with open(r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\clinical_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print(f"Best model ({best_model_name}) saved to: clinical_model.pkl")
print(f"Scaler saved to: clinical_scaler.pkl")
