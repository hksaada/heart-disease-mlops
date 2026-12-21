# Heart Disease MLOps

**Práctica final de PONTIA**  
**Autores:** Saad Ali Hussain Kausar e Ismael Scigliano. Desarrollo y revisión compartidos.

Este repositorio reúne un pipeline reproducible de clasificación, seguimiento de experimentos con MLflow, API de inferencia, procesamiento batch por HTTP, monitorización de drift y pruebas automatizadas. **Proyecto académico; no es una herramienta de diagnóstico médico.**

## 1. Comprobación de requisitos

| Requisito de PONTIA | Dónde se implementa | Cómo comprobarlo |
|---|---|---|
| Configuración y rutas independientes del equipo | `configs/dev.yaml`, `config.py` | Revisar YAML, `load_config()` y `resolve_path()`. |
| Datos identificados | `data/alt/heart_disease.metadata.json` | Comparar el SHA-256 del CSV. |
| Baseline, comparación y selección de modelos | `models.py`, `train.py` | Ejecutar entrenamiento; revisar CV y ganador por Recall. |
| Evaluación final | `train.py` | Revisar métricas de test y gráficos. |
| Tracking y registro de modelos | MLflow, `train.py`, `predict.py` | Consultar runs, Model Registry y versión seleccionada. |
| API HTTP | `api.py`, `schemas.py` | Probar `/health`, `/docs` y `/predict`. |
| Inferencia batch | `batch.py`, `heart_test_generator.py` | Generar CSV y enviar peticiones a la API. |
| Registro de inferencias | `inference_log.py` | Revisar fecha, versión, registros y errores. |
| Drift | `drift.py` | Regenerar informe Evidently e interpretación. |
| Pruebas automatizadas | `tests/test_model.py` | Ejecutar las tres pruebas con pytest. |
| Colaboración y trazabilidad | Git, YAML, metadatos, MLflow | Revisar commits reales y relación datos-configuración-run-modelo. |

## 2. Estructura principal

```text
heart-disease-mlops/
├── configs/dev.yaml                 # Configuración del proyecto
├── data/alt/                       # Dataset, metadatos y CSV batch
├── notebooks/                       # Análisis exploratorio
├── src/heart_disease/
│   ├── config.py                    # YAML y rutas
│   ├── data.py                      # Lectura y validación
│   ├── models.py                    # Pipelines y clasificadores
│   ├── train.py                     # Comparación, evaluación y MLflow
│   ├── predict.py                   # Carga y predicción por versión
│   ├── api.py                       # FastAPI
│   ├── schemas.py                   # Validación de entrada y salida
│   ├── batch.py                     # Inferencia batch por HTTP
│   ├── inference_log.py             # Registro de ejecuciones
│   ├── heart_test_generator.py      # Datos sintéticos
│   ├── drift.py                     # Evidently
│   └── ui.py                        # Streamlit
├── tests/test_model.py
├── artifacts/                       # Informes y resultados generados localmente
├── pyproject.toml
├── uv.lock
└── README.md
```

`artifacts/`, `mlruns/` y `mlflow.db` están excluidos por el `.gitignore` actual. Los resultados se regeneran con los comandos siguientes; si se quieren publicar evidencias, habrá que seleccionar y permitir expresamente esos archivos.

## 3. Preparación del entorno (Windows / PowerShell)

Requisitos: **Python 3.12**, `uv` y Git.

```powershell
git clone https://github.com/hksaada/heart-disease-mlops.git
cd heart-disease-mlops
uv python install 3.12
uv venv .mlops --python 3.12
.\.mlops\Scripts\Activate.ps1
uv sync --active --locked
```

Sustituir `URL_DEL_REPOSITORIO` por la URL definitiva. Si no puede activarse el entorno, usar ` .\.mlops\Scripts\python.exe` en lugar de `python`. Los parámetros, rutas relativas, modelos activos, umbral, MLflow y batch se configuran en `configs/dev.yaml`.


Comparar con `csv_sha256` en `data/alt/heart_disease.metadata.json`.

## 4. Entrenamiento y MLflow

```powershell
python -m heart_disease.train
```

Se comparan **Dummy**, **Logistic Regression** y **Random Forest** mediante validación cruzada estratificada de 5 particiones sobre entrenamiento (242 registros). El ganador se elige por **Recall** y se evalúa en test (61 registros).

Resultados locales anteriores:

| Modelo | Recall CV | F1 CV | ROC-AUC CV |
|---|---:|---:|---:|
| Dummy | 0,0000 | 0,0000 | 0,5000 |
| Logistic Regression | 0,7834 | 0,8245 | 0,9025 |
| Random Forest | 0,7644 | 0,7905 | 0,8927 |

**Seleccionado:** Logistic Regression. **Test:** Recall 0,9286; F1 0,8814; ROC-AUC 0,9665.

Para consultar los experimentos:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Abrir `http://127.0.0.1:5000`.

### Atención: MLflow en una instalación nueva

Las versiones **1 (Random Forest)** y **2 (Logistic Regression)** existen en el registro **local de desarrollo**, no automáticamente en un clon de GitHub. Para probar desde cero:

1. En `configs/dev.yaml`, cambiar temporalmente `mlflow.registrar_modelo` a `true`.
2. Ejecutar `python -m heart_disease.train` **una vez**.
3. Comprobar en MLflow el número de versión realmente creado para `heart-disease-model`.
4. Poner ese número en `mlflow.version_modelo` y volver a `registrar_modelo: false`.
5. Iniciar la API. No asumir que la versión creada será la 2.

**Pendiente de validación final:** confirmar esta secuencia en un clon limpio. Cada entrenamiento crea runs nuevos; registrar con `true` puede crear otra versión.

## 5. Probar la API

Con el modelo registrado y su versión configurada:

```powershell
python -m uvicorn heart_disease.api:app --host 127.0.0.1 --port 8000
```

- `GET http://127.0.0.1:8000/health`: estado y versión.
- `http://127.0.0.1:8000/docs`: interfaz Swagger para probar `POST /predict`.
- `POST /predict`: devuelve clase, probabilidad, umbral y versión. Probar también un JSON sin una variable obligatoria para comprobar su rechazo.

La API carga el modelo al arrancar; reiniciarla después de cambiar la versión en YAML.

## 6. Batch HTTP

Con FastAPI activa, en otra terminal:

```powershell
python -m heart_disease.heart_test_generator
python -m heart_disease.batch
```

El generador crea **1.000 filas sintéticas** en `data/alt/heart_test.csv` (sobrescribe el archivo existente). `batch.py` envía cada fila a FastAPI y guarda `data/alt/resultados_predicciones.csv`. `inference_log.py` añade un registro operativo a `artifacts/inference_log.csv` **sin guardar datos clínicos**.

Ejecución local previa: **1.000 registros, 0 errores, 24,42 segundos**. La URL y el timeout se configuran en `dev.yaml`.

## 7. Data drift

```powershell
python -m heart_disease.drift
```

Genera `artifacts/drift/drift_report.html` y `artifacts/drift/interpretacion_drift.md`. Se simula un cambio de **+15 años en `age`** sobre el lote actual, con máximo 100. En la ejecución documentada se detectó drift en **5 de 13 variables (38,46 %)**.

El drift **no demuestra por sí solo** una pérdida de rendimiento ni justifica reentrenamiento automático. La interpretación escrita corresponde a las condiciones concretas de la simulación.

## 8. Pruebas automatizadas

```powershell
python -m pytest tests/test_model.py -v
```

Comprueban: **carga del modelo, predicción válida y rechazo de entrada inválida**. Última ejecución local: **3 passed**, con dos avisos de deprecación no bloqueantes. Las pruebas de carga pueden requerir un modelo registrado previamente.

## 9. Interfaz

Con la API levantada:

```powershell
python -m streamlit run src/heart_disease/ui.py
```

Streamlit consume FastAPI; no carga directamente el modelo.

## 10. Trazabilidad y limitaciones

- La identificación de los datos está en `data/alt/heart_disease.metadata.json` (versión y SHA-256).
- `dev.yaml` contiene la configuración reproducible y MLflow registra parámetros y métricas.
- **Antes de entregar**, vincular el commit real (`git rev-parse HEAD`) con la ejecución y el modelo registrados; no inventar identificadores.
- El registro MLflow es local y requiere preparación en una instalación nueva.
- El batch es sintético y el drift es simulado; ninguno valida uso clínico.

**Verificación final pendiente:** probar instalación, registro, API, batch, drift y tests desde un clon limpio; sustituir la URL provisional y revisar qué evidencias se publicarán. No se afirma que esa prueba completa ya se haya realizado.
