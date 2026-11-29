# PRACTICA KNN - ONLINE SHOPPERS PURCHASING INTENTION
# Objetivo: predecir si una sesion de navegacion termina en una compra.

# Instalar antes de ejecutar:
# pip install datasets pandas scikit-learn matplotlib seaborn joblib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

# 1. Cargar el conjunto de datos desde Hugging Face
print("Cargando dataset...")
dataset = load_dataset("jlh/uci-shopper", split="train")
df = dataset.to_pandas()

print("Registros:", len(df))
print("Columnas:", len(df.columns))
print(df.head())

# 2. Preparar los datos
df = df.drop_duplicates().copy()

X = df.drop(columns=["Revenue"])
y = df["Revenue"].astype(int)  # 0 = no compro, 1 = si compro

# Identificar columnas numericas y categoricas
columnas_numericas = X.select_dtypes(include=["number"]).columns.tolist()
columnas_categoricas = X.select_dtypes(exclude=["number"]).columns.tolist()

# 3. Dividir los datos: 80% entrenamiento y 20% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Preparar las columnas
# Numericas: reemplazar faltantes por la mediana y estandarizar.
procesamiento_numerico = Pipeline([
    ("imputar", SimpleImputer(strategy="median")),
    ("escalar", StandardScaler())
])

# Categoricas: reemplazar faltantes y convertir texto a numeros.
procesamiento_categorico = Pipeline([
    ("imputar", SimpleImputer(strategy="most_frequent")),
    ("codificar", OneHotEncoder(handle_unknown="ignore"))
])

preprocesamiento = ColumnTransformer([
    ("numericas", procesamiento_numerico, columnas_numericas),
    ("categoricas", procesamiento_categorico, columnas_categoricas)
])

# 5. Crear y entrenar el modelo KNN
# K=5 significa que se consultan los cinco vecinos mas cercanos.
modelo = Pipeline([
    ("preprocesamiento", preprocesamiento),
    ("knn", KNeighborsClassifier(n_neighbors=5, metric="euclidean"))
])

print("\nEntrenando modelo KNN...")
modelo.fit(X_train, y_train)

# 6. Realizar predicciones
y_pred = modelo.predict(X_test)

# 7. Evaluar el modelo
print("\nRESULTADOS DEL MODELO KNN")
print("Exactitud:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
print("Sensibilidad:", round(recall_score(y_test, y_pred, zero_division=0), 4))
print("F1-score:", round(f1_score(y_test, y_pred, zero_division=0), 4))

print("\nReporte de clasificacion:")
print(classification_report(
    y_test, y_pred,
    labels=[0, 1],
    target_names=["No compro", "Si compro"],
    zero_division=0
))

# 8. Mostrar la matriz de confusion
matriz = confusion_matrix(y_test, y_pred, labels=[0, 1])

sns.heatmap(
    matriz,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No compro", "Si compro"],
    yticklabels=["No compro", "Si compro"]
)
plt.title("Matriz de confusion - KNN")
plt.xlabel("Prediccion")
plt.ylabel("Valor real")
plt.tight_layout()
plt.show()

# 9. Probar una prediccion
visitante = X_test.iloc[[0]]
prediccion = int(modelo.predict(visitante)[0])

print("\nEJEMPLO DE PREDICCION")
print("Resultado:", "Si realizara una compra" if prediccion == 1 else "No realizara una compra")
print("Resultado real:", "Si compro" if int(y_test.iloc[0]) == 1 else "No compro")

# 10. Guardar el modelo entrenado
joblib.dump(modelo, "modelo_knn_shopping.joblib")
print("\nModelo guardado como modelo_knn_shopping.joblib")
