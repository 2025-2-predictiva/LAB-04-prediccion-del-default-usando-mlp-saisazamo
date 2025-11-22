# flake8: noqa: E501
#
# En este dataset se desea pronosticar el default (pago) del cliente el próximo
# mes a partir de 23 variables explicativas.
#
#   LIMIT_BAL: Monto del credito otorgado. Incluye el credito individual y el
#              credito familiar (suplementario).
#         SEX: Genero (1=male; 2=female).
#   EDUCATION: Educacion (0=N/A; 1=graduate school; 2=university; 3=high school; 4=others).
#    MARRIAGE: Estado civil (0=N/A; 1=married; 2=single; 3=others).
#         AGE: Edad (years).
#       PAY_0: Historia de pagos pasados. Estado del pago en septiembre, 2005.
#       PAY_2: Historia de pagos pasados. Estado del pago en agosto, 2005.
#       PAY_3: Historia de pagos pasados. Estado del pago en julio, 2005.
#       PAY_4: Historia de pagos pasados. Estado del pago en junio, 2005.
#       PAY_5: Historia de pagos pasados. Estado del pago en mayo, 2005.
#       PAY_6: Historia de pagos pasados. Estado del pago en abril, 2005.
#   BILL_AMT1: Historia de pagos pasados. Monto a pagar en septiembre, 2005.
#   BILL_AMT2: Historia de pagos pasados. Monto a pagar en agosto, 2005.
#   BILL_AMT3: Historia de pagos pasados. Monto a pagar en julio, 2005.
#   BILL_AMT4: Historia de pagos pasados. Monto a pagar en junio, 2005.
#   BILL_AMT5: Historia de pagos pasados. Monto a pagar en mayo, 2005.
#   BILL_AMT6: Historia de pagos pasados. Monto a pagar en abril, 2005.
#    PAY_AMT1: Historia de pagos pasados. Monto pagado en septiembre, 2005.
#    PAY_AMT2: Historia de pagos pasados. Monto pagado en agosto, 2005.
#    PAY_AMT3: Historia de pagos pasados. Monto pagado en julio, 2005.
#    PAY_AMT4: Historia de pagos pasados. Monto pagado en junio, 2005.
#    PAY_AMT5: Historia de pagos pasados. Monto pagado en mayo, 2005.
#    PAY_AMT6: Historia de pagos pasados. Monto pagado en abril, 2005.
#
# La variable "default payment next month" corresponde a la variable objetivo.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# clasificación están descritos a continuación.
#
#
# Paso 1.
# Realice la limpieza de los datasets:
# - Renombre la columna "default payment next month" a "default".
# - Remueva la columna "ID".
# - Elimine los registros con informacion no disponible.
# - Para la columna EDUCATION, valores > 4 indican niveles superiores
#   de educación, agrupe estos valores en la categoría "others".
# - Renombre la columna "default payment next month" a "default"
# - Remueva la columna "ID".
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Descompone la matriz de entrada usando componentes principales.
#   El pca usa todas las componentes.
# - Escala la matriz de entrada al intervalo [0, 1].
# - Selecciona las K columnas mas relevantes de la matrix de entrada.
# - Ajusta una red neuronal tipo MLP.
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use la función de precision
# balanceada para medir la precisión del modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas de precision, precision balanceada, recall,
# y f1-score para los conjuntos de entrenamiento y prueba.
# Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# Este diccionario tiene un campo para indicar si es el conjunto
# de entrenamiento o prueba. Por ejemplo:
#
# {'dataset': 'train', 'precision': 0.8, 'balanced_accuracy': 0.7, 'recall': 0.9, 'f1_score': 0.85}
# {'dataset': 'test', 'precision': 0.7, 'balanced_accuracy': 0.6, 'recall': 0.8, 'f1_score': 0.75}
#
#
# Paso 7.
# Calcule las matrices de confusion para los conjuntos de entrenamiento y
# prueba. Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'cm_matrix', 'dataset': 'train', 'true_0': {"predicted_0": 15562, "predicte_1": 666}, 'true_1': {"predicted_0": 3333, "predicted_1": 1444}}
# {'type': 'cm_matrix', 'dataset': 'test', 'true_0': {"predicted_0": 15562, "predicte_1": 650}, 'true_1': {"predicted_0": 2490, "predicted_1": 1420}}
#
import pandas as pd
import json
import os
import gzip
import pickle
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    balanced_accuracy_score, confusion_matrix
)


# =========================================================
# Function to package the step 1 and 2: Data Loading and Preprocessing
# =========================================================
def load_data(train_path, test_path):
    """Load and preprocess training and test data."""
    train = pd.read_csv(train_path, compression="zip")
    test = pd.read_csv(test_path, compression="zip")

    # Rename target
    train.rename(columns={"default payment next month": "default"}, inplace=True)
    test.rename(columns={"default payment next month": "default"}, inplace=True)

    # Drop ID if exists
    train.drop(columns=["ID"], inplace=True)
    test.drop(columns=["ID"], inplace=True)

    # Drop NA
    train.dropna()
    test.dropna()

    # Filter invalid categories and information that is not available
    train = train[
        (train["EDUCATION"] != 0) & (train["MARRIAGE"] != 0)
    ]
    test = test[(test["EDUCATION"] != 0) & (test["MARRIAGE"] != 0)]
    
    train["EDUCATION"] = train["EDUCATION"].apply(lambda v: 4 if v >= 4 else v)
    test["EDUCATION"] = test["EDUCATION"].apply(lambda v: 4 if v >= 4 else v)

    X_train = train.drop(columns=["default"])
    y_train = train["default"]

    X_test = test.drop(columns=["default"])
    y_test = test["default"]


    return X_train, y_train, X_test, y_test

# =========================================================
# Function to package the step 3: Pipeline Construction
# =========================================================
def build_pipeline(categorical_cols, numerical_cols):
    """Builds a preprocessing + feature selection + model pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(), categorical_cols),
            ("num", StandardScaler(), numerical_cols)
        ],
        remainder="passthrough"
    )


    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("select", SelectKBest(score_func=f_classif)),
        ('pca', PCA()),
        ("model", MLPClassifier(max_iter=15000, random_state=21))
    ])
    return pipe

# =========================================================
# Function to package the step 4: Model Training and Optimization
# =========================================================
def train_model(pipe, X_train, y_train):
    """Perform grid search and return the best estimator."""
    param_grid = {
        'select__k':[20],
        'pca__n_components':[None],
        'model__hidden_layer_sizes': [(50, 30, 40, 60)],
        'model__alpha': [0.26],
        'model__learning_rate_init': [0.001]
    }

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=10,
        scoring="balanced_accuracy",
        n_jobs=-1,
        refit=True,
        verbose=2
    )

    grid.fit(X_train, y_train)

    print("\n The Best parameters are:")
    print(grid.best_params_)
    print("The Best balanced accuracy is:", grid.best_score_)

    return grid


# =========================================================
# Function to save the model: Step 5
# =========================================================
def save_model(model, path="files/models/model.pkl.gz"):
    """Compress and save trained model."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved at: {path}")

# =========================================================
# Functions to package the metrics and evaluation
# =========================================================
def compute_metrics(y_true, y_pred, dataset_name):
    """Compute standard classification metrics."""
    return {
        "type": "metrics",
        "dataset": dataset_name,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0)
    }


def compute_conf_matrix(y_true, y_pred, dataset_name):
    """Compute confusion matrix as JSON-compatible dict."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "type": "cm_matrix",
        "dataset": dataset_name,
        "true_0": {"predicted_0": int(tn), "predicted_1": int(fp)},
        "true_1": {"predicted_0": int(fn), "predicted_1": int(tp)}
    }
    
def evaluate_model(model, X_train, y_train, X_test, y_test):
    """Generate full set of metrics and confusion matrices."""
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    metrics = [
        compute_metrics(y_train, y_train_pred, "train"),
        compute_metrics(y_test, y_test_pred, "test"),
        compute_conf_matrix(y_train, y_train_pred, "train"),
        compute_conf_matrix(y_test, y_test_pred, "test"),
    ]
    return metrics

def save_metrics(metrics, path="files/output/metrics.json"):
    """Save metrics to JSON lines format."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for m in metrics:
            f.write(json.dumps(m) + "\n")
    print(f"The Metrics saved at: {path}")
    

# =========================================================
# Orchestration of the process
# =========================================================

# =========================================================
# Main Execution
# =========================================================
def main():
    # Step 1: Load data
    X_train, y_train, X_test, y_test = load_data(
        "files/input/train_data.csv.zip",
        "files/input/test_data.csv.zip"
    )

    # Step 2: Build pipeline
    categorical_cols = ["SEX", "EDUCATION", "MARRIAGE"]
    numerical_cols = [c for c in X_train.columns if c not in categorical_cols]
    pipe = build_pipeline(categorical_cols, numerical_cols)

   ## Step 3: Train model
    grid = train_model(pipe, X_train, y_train)

   ## Step 4: Evaluate and save
    metrics = evaluate_model(grid, X_train, y_train, X_test, y_test)
    save_model(grid)
    save_metrics(metrics)

if __name__ == "__main__":
    main()