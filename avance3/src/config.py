"""Configuración central (entrega final): rutas, semilla e hiperparámetros."""
import os
from pathlib import Path

SEED = 42
SEMILLAS = (1, 2, 42)  # la GPU no es determinista: se informa media y dispersión

RAIZ = Path(__file__).resolve().parents[1]
# Por defecto, avance3/datos/ (ahí deja las imágenes la descarga). La variable de entorno
# NEUMONIA_DATOS permite usar otra carpeta con la misma estructura (kaggle/chest_xray/...).
DIR_DATOS = Path(os.environ.get("NEUMONIA_DATOS", RAIZ / "datos"))
CSV_PARTICION = RAIZ / "datos" / "particion.csv"  # versionada; no depende de NEUMONIA_DATOS
DIR_RESULTADOS = RAIZ / "resultados"
DIR_MODELOS = DIR_RESULTADOS / "modelos"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"
DIR_LOGS = DIR_RESULTADOS / "logs"

CLASES = ["NORMAL", "PNEUMONIA"]
CODIGOS = {nombre: indice for indice, nombre in enumerate(CLASES)}  # positiva = 1

# Mismos valores que en el Avance 1
TAM_BASELINE = (64, 64)
TAM_CNN = (128, 128)
BATCH = 32
LR = 1e-3
UMBRAL = 0.5

# Avance 2
EPOCAS = 60
PACIENCIA = 10
TAM_TL = (224, 224)

# Entrega final: elección congelada con validación antes de usar el conjunto de prueba
ARCHIVO_CONGELADO = DIR_RESULTADOS / "congelado.json"
SENSIBILIDAD_MINIMA = 0.95
