"""Carga de imágenes y aumento de datos.

Las imágenes se guardan en memoria como uint8 (0-255) en grises. Cada red incluye
su propia normalización, así que la app y el entrenamiento preprocesan igual.
"""
import numpy as np
import pandas as pd
from PIL import Image

from src import config


def cargar_particion(conjunto):
    """Filas de particion.csv para "train", "val" o "test"."""
    particion = pd.read_csv(config.CSV_PARTICION)
    particion["ruta"] = particion.ruta.str.removeprefix("datos/")
    filas = particion.loc[particion.conjunto == conjunto].reset_index(drop=True)
    if set(filas.etiqueta) != set(config.CLASES):
        raise ValueError(f"{conjunto!r} debe contener {config.CLASES}.")
    return filas


def preparar_imagen(imagen, tam):
    """PIL -> matriz uint8 (alto, ancho) en escala de grises."""
    ancho_alto = (tam[1], tam[0])
    return np.asarray(imagen.convert("L").resize(ancho_alto, Image.Resampling.BILINEAR))


def cargar_imagenes(conjunto, tam):
    """Devuelve x con forma (n, alto, ancho, 1) en uint8 e y en {0, 1}."""
    filas = cargar_particion(conjunto)
    x = np.empty((len(filas), *tam, 1), dtype=np.uint8)
    for indice, ruta in enumerate(filas.ruta):
        with Image.open(config.DIR_DATOS / ruta) as imagen:
            x[indice, ..., 0] = preparar_imagen(imagen, tam)
    y = filas.etiqueta.map(config.CODIGOS).to_numpy(dtype=np.int32)
    return x, y


def pesos_de_clase(y):
    """Peso inverso a la frecuencia: n / (2 * n_clase). Solo se usa al entrenar."""
    conteo = np.bincount(y, minlength=2)
    return {clase: len(y) / (2 * int(n)) for clase, n in enumerate(conteo)}


def capas_aumento(semilla):
    """Transformaciones leves; Keras solo las aplica durante el entrenamiento.

    Sin volteo horizontal: cambiaría el lado del corazón.
    """
    from keras import layers

    return [
        layers.RandomRotation(0.02, fill_mode="constant", seed=semilla),  # ±7,2 grados
        layers.RandomTranslation(0.05, 0.05, fill_mode="constant", seed=semilla + 1),
        layers.RandomZoom(0.08, fill_mode="constant", seed=semilla + 2),
        layers.RandomContrast(0.1, seed=semilla + 3),
    ]
