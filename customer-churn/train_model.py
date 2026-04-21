import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("🔄 Chargement du dataset...")
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Nettoyage des données
print("🧹 Nettoyage des données...")
df.drop("customerID", axis=1, inplace=True)

# Conversion TotalCharges
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

# Target mapping
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Feature engineering
df["AvgMonthlyCharge"] = df["TotalCharges"] / (df["tenure"] + 1)  # +1 pour éviter division par 0
df["HighTenure"] = (df["tenure"] > df["tenure"].median()).astype(int)
df["HighMonthly"] = (df["MonthlyCharges"] > df["MonthlyCharges"].median()).astype(int)

# Sélection des features importantes
features = [
    "tenure", "MonthlyCharges", "TotalCharges", 
    "AvgMonthlyCharge", "HighTenure", "HighMonthly"
]

# Encoding catégorielles (garder les plus importantes)
cat_features = ["InternetService", "Contract", "PaymentMethod"]
for col in cat_features:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

features += cat_features

X = df[features].fillna(0)
y = df["Churn"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Hyperparameter tuning
print("🎛️ Optimisation des hyperparamètres...")
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5]
}
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

model = grid_search.best_estimator_
print(f"✅ Meilleurs paramètres: {grid_search.best_params_}")

# Évaluation
train_score = model.score(X_train_scaled, y_train)
test_score = model.score(X_test_scaled, y_test)
auc_score = roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:, 1])

print(f"📊 Train accuracy: {train_score:.3f}")
print(f"📊 Test accuracy: {test_score:.3f}")
print(f"📊 ROC-AUC: {auc_score:.3f}")

# Sauvegarde
joblib.dump(model, "churn_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(features, "features.pkl")
joblib.dump({'train_acc': train_score, 'test_acc': test_score, 'auc': auc_score}, "metrics.pkl")

print("✅ Modèle entraîné et sauvegardé avec succès !")