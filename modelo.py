import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)
import joblib

#Cargar y preparar datos de entrenamiento
df = pd.read_csv("FinalFia/train.csv")
df.drop(columns=["Loan_ID"], inplace=True)

# evita los warnings
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna(df[col].mode()[0])
for col in df.select_dtypes(include=["float64", "int64"]).columns:
    df[col] = df[col].fillna(df[col].mean())

# Variable objetivo 
y = df["Loan_Status"].map({"Y": 1, "N": 0})
X = df.drop(columns=["Loan_Status"])
X = pd.get_dummies(X, drop_first=True)

# validacion cruzada
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Seleccion de características con RFE
modelo_base = RandomForestClassifier(random_state=42)
scores = []
features_range = range(2, X.shape[1] + 1)
mejor_roc = 0
mejores_caracteristicas = []
mejor_n = 0

for n in features_range:
    rfe = RFE(modelo_base, n_features_to_select=n)
    rfe.fit(X_train, y_train)
    X_train_rfe = X_train.loc[:, rfe.support_]
    X_val_rfe = X_val.loc[:, rfe.support_]

    modelo_base.fit(X_train_rfe, y_train)
    y_pred_val = modelo_base.predict(X_val_rfe)

    try:
        roc_auc = roc_auc_score(y_val, y_pred_val)
    except ValueError:
        roc_auc = 0

    scores.append(roc_auc)
    if roc_auc > mejor_roc:
        mejor_roc = roc_auc
        mejores_caracteristicas = X_train_rfe.columns.tolist()
        mejor_n = n

print(f"Mejor número de características: {mejor_n}")
print("Características seleccionadas:")
for f in mejores_caracteristicas:
    print(" -", f)

#Entrenar modelo final con mejores caracteristicas
X_train_sel = X_train[mejores_caracteristicas]
X_val_sel = X_val[mejores_caracteristicas]

modelo_final = RandomForestClassifier(random_state=42)
modelo_final.fit(X_train_sel, y_train)

# evaluacion con metricas
y_pred = modelo_final.predict(X_val_sel)
accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(y_val, y_pred)
recall = recall_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred)
roc_auc = roc_auc_score(y_val, y_pred)
conf_matrix = confusion_matrix(y_val, y_pred)

print("\n=== Métricas de evaluación ===")
print(f"Exactitud (Accuracy):     {accuracy:.4f}")
print(f"Precisión (Precision):    {precision:.4f}")
print(f"Sensibilidad (Recall):    {recall:.4f}")
print(f"Puntuación F1 (F1 Score): {f1:.4f}")
print(f"ROC AUC:                  {roc_auc:.4f}")

disp = ConfusionMatrixDisplay(conf_matrix)
disp.plot(cmap=plt.cm.Blues)
plt.title("Matriz de Confusión")
plt.tight_layout()
plt.show()

#Graficas
plt.figure(figsize=(10, 6))
plt.plot(list(features_range), scores, marker='o')
plt.title("ROC AUC vs Número de características (RFE)")
plt.xlabel("Número de características")
plt.ylabel("ROC AUC (validación)")
plt.grid(True)
plt.tight_layout()
plt.show()

# Guardar modelo entrenado
joblib.dump({
    "modelo": modelo_final,
    "caracteristicas": mejores_caracteristicas
}, "modelo_prestamos_rfe.joblib")

print("\nModelo guardado como 'modelo_prestamos_rfe.joblib'")
