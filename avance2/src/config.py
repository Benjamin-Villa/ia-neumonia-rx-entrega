"""Configuración central del Avance 2: rutas, semilla e hiperparámetros."""
from pathlib import Path

SEED = 42
SEMILLAS = (1, 2, 42)  # la GPU no es determinista: se informa media y dispersión

RAIZ = Path(__file__).resolve().parents[1]
DIR_AVANCE1 = RAIZ.parent / "avance1"
DIR_DATOS = DIR_AVANCE1 / "datos"  # se reutilizan las imágenes; no se copian
CSV_PARTICION = DIR_DATOS / "particion.csv"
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
