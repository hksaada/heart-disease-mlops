"""Construcción del pipeline de entrenamiento.

`build_estimator` es una *factory simple*: una función que construye el
clasificador indicado en la configuración y falla de forma explícita si el tipo
no está soportado. No hace falta una jerarquía de clases para esto.
"""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier

def build_pipeline(cfg: dict, nombre_modelo: str) -> Pipeline:
    """Construye un pipeline de preprocesamiento y modelo.

    Args:
        cfg: Configuración del proyecto.

    Returns:
        Pipeline: Pipeline de scikit-learn listo para entrenar.
    """
    # 1. Obtenemos las columnas desde la configuración
    cols_categoricas = cfg["datos"]["variables_categoricas"]
    cols_numericas = cfg["datos"]["variables_numericas"]

    # 2. Pipeline para variables numéricas: Imputar nulos (por si acaso) y escalar
    # Aunque en este dataset las numéricas no tienen nulos, es buena práctica.
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # 3. Pipeline para variables categóricas: Imputar nulos (ca y thal) y codificar
    # Usamos "most_frequent" para ca y thal, que son las que tienen nulos.
    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    # 4. Combinamos ambos preprocesadores
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, cols_numericas),
            ("cat", cat_transformer, cols_categoricas)
        ]
    )

    # 5. Elegimos el modelo según la configuración
    definicion = cfg["modelos"][nombre_modelo]

    tipo_modelo = definicion["tipo"]
    hiperparams = definicion["hiperparametros"]

    if tipo_modelo == "dummy":
        modelo = DummyClassifier(**hiperparams)

    elif tipo_modelo == "random_forest":
        modelo = RandomForestClassifier(**hiperparams)

    elif tipo_modelo == "logistic_regression":
        modelo = LogisticRegression(**hiperparams)

    else:
        raise ValueError(f"Modelo no soportado: {tipo_modelo}")

    # 6. Unimos todo en un único Pipeline
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", modelo)
    ])

    return pipeline

"""💡 ¿Por qué este diseño?
SimpleImputer para categóricas: Como ca y thal tienen nulos, usamos la estrategia most_frequent (la moda) para rellenarlos. Es crucial hacerlo dentro del Pipeline para que la imputación se aprenda solo con los datos de entrenamiento y no haya data leakage.

OneHotEncoder: Convierte las categorías en columnas binarias (ej. cp_1, cp_2, etc.). Esto evita que el modelo interprete que cp=4 es el doble de cp=2.

StandardScaler: Centra las numéricas en media 0 y desviación 1. Importante para que chol (que va hasta 564) no domine sobre oldpeak (que va de 0 a 6).

Copia este código en tu models.py y cuéntame si tienes alguna duda. Una vez que lo tengas, pasamos a escribir el train.py para que entrene el modelo usando este Pipeline. """