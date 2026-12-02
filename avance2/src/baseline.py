"""Baseline 1: regresión logística sobre píxeles (misma configuración del Avance 1)."""
from sklearn.linear_model import LogisticRegression

from src import config


def a_vectores(x):
    """(n, alto, ancho, 1) uint8 -> (n, alto*ancho) en [0, 1]."""
    return x.reshape(len(x), -1).astype("float32") / 255


def entrenar(x, y):
    modelo = LogisticRegression(
        solver="liblinear", C=1.0, max_iter=1000, random_state=config.SEED
    )
    return modelo.fit(a_vectores(x), y)
