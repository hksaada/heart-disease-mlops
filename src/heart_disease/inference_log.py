"""Registro básico de ejecuciones de inferencia."""

import csv
from datetime import datetime, timezone

from .config import load_config, resolve_path


def registrar_inferencia(
    model_version: str,
    registros_procesados: int,
    errores: int
):
    """Registra una ejecución sin almacenar datos clínicos."""

    cfg = load_config()

    ruta = resolve_path(cfg["rutas"]["artifacts"]) / "inference_log.csv"
    ruta.parent.mkdir(parents=True, exist_ok=True)

    columnas = [
        "fecha",
        "model_version",
        "registros_procesados",
        "errores"
    ]

    registro = {
        "fecha": datetime.now(timezone.utc).isoformat(),
        "model_version": str(model_version),
        "registros_procesados": registros_procesados,
        "errores": errores
    }

    archivo_nuevo = not ruta.exists() or ruta.stat().st_size == 0

    with open(ruta, "a", newline="", encoding="utf-8") as archivo:
        writer = csv.DictWriter(archivo, fieldnames=columnas)

        if archivo_nuevo:
            writer.writeheader()

        writer.writerow(registro)

    print(f"Registro de inferencia guardado en: {ruta}")