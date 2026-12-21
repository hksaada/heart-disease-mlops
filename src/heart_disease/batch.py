"""Inferencia batch mediante peticiones HTTP a FastAPI."""

import time

import pandas as pd
import requests

from .config import load_config, resolve_path
from .inference_log import registrar_inferencia


def main():
    """Procesa un CSV y guarda las predicciones obtenidas de la API."""

    # 1. Leer el CSV de entrada
    cfg = load_config()
    ruta_test = resolve_path(cfg["batch"]["ruta_entrada"])
    df_test = pd.read_csv(ruta_test)

    # 2. Preparar los resultados
    resultados = []
    errores = 0

    print(f"Enviando {len(df_test)} peticiones a la API...")

    inicio = time.time()

    # 3. Procesar cada registro
    for index, fila in df_test.iterrows():

        payload = fila.to_dict()

        try:
            response = requests.post(
                cfg["batch"]["api_url"],
                json=payload,
                timeout=cfg["batch"]["timeout"]
            )

            response.raise_for_status()

            resultado = response.json()
            resultado["id_paciente"] = index

            resultados.append(resultado)

        except requests.exceptions.RequestException as e:
            errores += 1
            print(f"Error en la fila {index}: {e}")

    fin = time.time()

    print(
        f"{len(resultados)} peticiones completadas "
        f"en {fin - inicio:.2f} segundos"
    )

    # 4. Convertir resultados a DataFrame
    df_resultados = pd.DataFrame(resultados)

    # 5. Guardar resultados
    ruta_resultados = resolve_path(
        cfg["batch"]["ruta_salida"]
    )

    df_resultados.to_csv(
        ruta_resultados,
        index=False
    )

    print(f"Resultados guardados en: {ruta_resultados}")

    # 6. Identificar la versión utilizada
    if resultados:

        versiones = {
            str(r["model_version"])
            for r in resultados
        }

        if len(versiones) != 1:
            raise ValueError(
                "Se han utilizado varias versiones del modelo en el lote."
            )

        version_modelo = versiones.pop()

    else:
        version_modelo = "sin_predicciones"

    # 7. Registrar la ejecución
    registrar_inferencia(
        model_version=version_modelo,
        registros_procesados=len(df_test),
        errores=errores
    )

    # 8. Mostrar resumen
    print("\nResumen de predicciones:")
    print(f"Errores: {errores}")

    if not df_resultados.empty:
        print(
            f"Enfermos (1): "
            f"{(df_resultados['enfermedad'] == 1).sum()}"
        )

        print(
            f"Sanos (0): "
            f"{(df_resultados['enfermedad'] == 0).sum()}"
        )

        print(
            f"Probabilidad media: "
            f"{df_resultados['probabilidad'].mean():.4f}"
        )


if __name__ == "__main__":
    main()