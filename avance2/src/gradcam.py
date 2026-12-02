"""Grad-CAM: mapa de activación que muestra en qué zonas se apoyó la predicción.

Requiere KERAS_BACKEND=tensorflow. Referencia: Selvaraju et al. 2017, "Grad-CAM".
"""
import keras
import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image


def ultima_capa_conv(modelo):
    """Mapas que entran al promedio global, justo antes de la cabeza."""
    for capa in modelo.layers:
        if isinstance(capa, keras.layers.GlobalAveragePooling2D):
            return capa.input
    raise ValueError("El modelo no tiene GlobalAveragePooling2D.")


def calcular_mapa(modelo, imagen):
    """imagen: (alto, ancho, 1) en 0-255. Devuelve el mapa en [0, 1].

    Se deriva el logit (antes de la sigmoide), que no se satura cuando p es casi 0 o 1.
    El mapa siempre se refiere a la clase NEUMONÍA.
    """
    densa = modelo.get_layer("p_neumonia")
    intermedio = keras.Model(modelo.input, [ultima_capa_conv(modelo), densa.input])
    lote = tf.convert_to_tensor(imagen[None], dtype=tf.float32)
    with tf.GradientTape() as cinta:
        mapas, vector = intermedio(lote, training=False)
        cinta.watch(mapas)
        # La cabeza se recalcula a partir de `mapas`, para poder derivar respecto de ellos
        vector = tf.reduce_mean(mapas, axis=(1, 2))
        logit = tf.matmul(vector, densa.kernel) + densa.bias
    gradientes = cinta.gradient(logit, mapas)
    pesos = tf.reduce_mean(gradientes, axis=(1, 2), keepdims=True)
    mapa = tf.nn.relu(tf.reduce_sum(pesos * mapas, axis=-1))[0].numpy()
    maximo = mapa.max()
    return mapa / maximo if maximo > 0 else mapa


def superponer(imagen_original, mapa, alfa=0.4):
    """Redimensiona el mapa a la imagen PIL y lo superpone con un colormap."""
    gris = imagen_original.convert("RGB")
    calor = Image.fromarray(np.uint8(mapa * 255)).resize(gris.size, Image.Resampling.BILINEAR)
    color = matplotlib.colormaps["jet"](np.asarray(calor) / 255)[..., :3]
    mezcla = (1 - alfa) * np.asarray(gris) + alfa * color * 255
    return Image.fromarray(np.uint8(mezcla))
