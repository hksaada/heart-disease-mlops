"""Script principal de entrenamiento para el proyecto Heart Disease."""

from pathlib import Path

import matplotlib.pyplot as plt

import pandas as pd
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    precision_score, 
    recall_score, 
    roc_auc_score, 
    make_scorer,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)


import mlflow
import mlflow.sklearn

from .config import load_config, tracking_uri, resolve_path
from .data import load_data, split_features_target
from .models import build_pipeline


def split_data(X: pd.DataFrame, y: pd.Series, cfg: dict) -> tuple:
    """Divide los datos en entrenamiento y test (80/20, estratificado)."""
    config = cfg["entrenamiento"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, 
        y, 
        test_size=config["test_size"], 
        stratify=y, 
        random_state=config["random_state"]
    )
    print(f"Filas -> train: {X_train.shape[0]}, test: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


def validar_modelo(modelo, X_train, y_train, cfg):
    """Evalúa un modelo mediante validación cruzada estratificada."""

    # Configurar validación cruzada de 5 particiones
    config = cfg["entrenamiento"]

    cv = StratifiedKFold(
        n_splits=config["cv_splits"],
        shuffle=config["cv_shuffle"],
        random_state=config["random_state"]
    )

    # Métricas de evaluación
    metricas = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    # Ejecutar validación cruzada
    scores = cross_validate(
        modelo,
        X_train,
        y_train,
        cv=cv,
        scoring=metricas,
        n_jobs=1
    )

    # Calcular la media de cada métrica
    resultados = {
        nombre: scores[f"test_{nombre}"].mean()
        for nombre in metricas
    }

    return resultados

def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series, umbral: float) -> dict:
    """Calcula métricas de evaluación dado un modelo y unos datos de test."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= umbral).astype(int)
    
    metricas = {
        "test_roc_auc": roc_auc_score(y_test, y_proba),
        "test_f1": f1_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "test_accuracy": accuracy_score(y_test, y_pred),
    }
    return metricas

def generar_graficos_evaluacion(modelo, X_test, y_test, umbral, cfg):
    """Genera la matriz de confusión y la curva ROC."""

    ruta_salida = resolve_path(cfg["rutas"]["artifacts"]) / "evaluacion"
    ruta_salida.mkdir(parents=True, exist_ok=True)

    # Obtener probabilidades y predicciones
    probabilidades = modelo.predict_proba(X_test)[:, 1]
    predicciones = (probabilidades >= umbral).astype(int)

    # Matriz de confusión
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predicciones,
        display_labels=["Clase 0", "Clase 1"],
        cmap="Blues"
    )

    plt.title("Matriz de confusión - Modelo final")
    plt.savefig(
        ruta_salida / "matriz_confusion.png",
        bbox_inches="tight"
    )
    plt.close()

    # Curva ROC
    RocCurveDisplay.from_predictions(
        y_test,
        probabilidades
    )

    plt.title("Curva ROC - Modelo final")
    plt.savefig(
        ruta_salida / "curva_roc.png",
        bbox_inches="tight"
    )
    plt.close()

    print(f"\nGráficos guardados en: {ruta_salida.resolve()}")


def log_to_mlflow(
    cfg: dict,
    nombre: str,
    params: dict,
    metricas: dict,
    modo: str = "comparacion",
    model=None,
    X_ejemplo=None,
    registrar_modelo: bool = False
):
    """Registra comparaciones y entrenamientos finales en MLflow."""

    # Validamos el modo de ejecución
    if modo not in ("comparacion", "final"):
        raise ValueError(f"Modo no soportado: {modo}")

    if registrar_modelo and modo != "final":
        raise ValueError(
            "Solo se puede registrar una versión en el modo final."
        )

    if modo == "final" and (model is None or X_ejemplo is None):
        raise ValueError(
            "El modo final requiere un modelo entrenado y X_ejemplo."
        )

    # 1. Configurar MLflow
    mlflow.set_tracking_uri(tracking_uri(cfg))

    # 2. Utilizar el único experimento definido en dev.yaml
    mlflow.set_experiment(cfg["mlflow"]["experimento"])

    # 3. Crear una ejecución
    with mlflow.start_run(run_name=f"{nombre}_{modo}") as run:

        # Registrar información del modelo
        mlflow.log_param("tipo_modelo", nombre)
        mlflow.log_param("modo", modo)
        mlflow.log_param("umbral", cfg["modelos"]["umbral"])

        # 4. Registrar hiperparámetros
        mlflow.log_params(params)

        # 5. Registrar métricas
        for metrica, valor in metricas.items():
            mlflow.log_metric(metrica, float(valor))

        # 6. Guardar configuración utilizada
        mlflow.log_dict(cfg, "config.yaml")

        version = None

        # 7. Guardar el modelo entrenado en modo final
        if modo == "final":

            # Registrar una nueva versión solo si se solicita
            nombre_registrado = (
                cfg["mlflow"]["modelo_registrado"]
                if registrar_modelo
                else None
            )

            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                input_example=X_ejemplo,
                registered_model_name=nombre_registrado,
                skops_trusted_types=[
                    "sklearn.tree._tree.Tree",
                    "numpy.dtype"
                ]
            )

            version = model_info.registered_model_version

            # 8. Guardar gráficos de evaluación
            ruta_graficos = resolve_path(cfg["rutas"]["artifacts"]) / "evaluacion"

            if ruta_graficos.exists():
                mlflow.log_artifacts(
                    str(ruta_graficos),
                    artifact_path="evaluacion"
                )

    print(f"Run registrado en MLflow: {run.info.run_id}")

    return run.info.run_id, version

def main():
    """Compara los modelos activos mediante validación cruzada."""

    print("Iniciando comparación de modelos Heart Disease...")

    # 1. Cargar configuración
    cfg = load_config()

    # 2. Obtener los modelos activos
    modelos_activos = {
        nombre: configuracion
        for nombre, configuracion in cfg["modelos"].items()
        if isinstance(configuracion, dict)
        and configuracion.get("activo", False)
    }

    if not modelos_activos:
        raise ValueError(
            "No hay modelos activos en la configuración."
        )

    print("\nModelos activos:")
    for nombre in modelos_activos:
        print(f" - {nombre}")

    # 3. Cargar los datos
    df = load_data(cfg)
    X, y = split_features_target(df, cfg)

    # 4. Separar entrenamiento y test
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)

    # 5. Evaluar cada modelo
    resultados = []

    for nombre in modelos_activos:

        print(f"\nEvaluando modelo: {nombre}")

        # Construir el pipeline correspondiente
        modelo = build_pipeline(cfg, nombre)

        # Validación cruzada
        metricas = validar_modelo(
            modelo,
            X_train,
            y_train,
            cfg
        )

        # Registrar métricas de validación cruzada
        log_to_mlflow(
            cfg=cfg,
            nombre=nombre,
            params=modelos_activos[nombre]["hiperparametros"],
            metricas={
                f"cv_{metrica}": valor
                for metrica, valor in metricas.items()
            },
            modo="comparacion"
        )

        # Guardar resultados
        resultados.append({
            "modelo": nombre,
            **metricas
        })

        # Mostrar métricas individuales
        for metrica, valor in metricas.items():
            print(f" {metrica}: {valor:.4f}")

    # 6. Crear tabla comparativa
    df_resultados = pd.DataFrame(resultados)

    print("\n=== COMPARACIÓN DE MODELOS ===")
    print(df_resultados.round(4).to_string(index=False))

    # 7. Seleccionar el mejor modelo según Recall
    mejor_modelo = df_resultados.loc[
        df_resultados["recall"].idxmax()
    ]


    print("\n=== MEJOR MODELO SEGÚN RECALL ===")
    print(f"Modelo: {mejor_modelo['modelo']}")
    print(f"Recall: {mejor_modelo['recall']:.4f}")
    print(f"F1-score: {mejor_modelo['f1']:.4f}")
    print(f"ROC-AUC: {mejor_modelo['roc_auc']:.4f}")

    # 8. Entrenar el modelo seleccionado con todo el entrenamiento
    nombre_mejor_modelo = mejor_modelo["modelo"]

    print(f"\nEntrenando modelo final: {nombre_mejor_modelo}")

    modelo_final = build_pipeline(cfg, nombre_mejor_modelo)

    modelo_final.fit(X_train, y_train)

    # 9. Evaluar el modelo final sobre test
    print("\n=== EVALUACIÓN FINAL EN TEST ===")

    umbral = cfg["modelos"]["umbral"]

    metricas_test = evaluate_model(
        modelo_final,
        X_test,
        y_test,
        umbral
    )

    for metrica, valor in metricas_test.items():
        print(f" {metrica}: {valor:.4f}")

    # 10. Generar gráficos de evaluación
    generar_graficos_evaluacion(
        modelo_final,
        X_test,
        y_test,
        umbral,
        cfg
    )

    # 11. Registrar modelo final y resultados en MLflow
    log_to_mlflow(
        cfg=cfg,
        nombre=nombre_mejor_modelo,
        params=modelos_activos[nombre_mejor_modelo]["hiperparametros"],
        metricas=metricas_test,
        modo="final",
        model=modelo_final,
        X_ejemplo=X_train.head(5),
        registrar_modelo=cfg["mlflow"]["registrar_modelo"]
    )

if __name__ == "__main__":
    main()