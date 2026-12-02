"""Transfer learning con MobileNetV2 preentrenada en ImageNet.

Produce DOS modelos distintos para la tabla comparativa:
  - baseline 2: base congelada, solo se entrena la capa final (sin ajuste fino)
  - modelo principal: con ajuste fino (se descongela el último bloque)
"""
import keras
from keras import layers

from src import cnn_propia, config, datos

LR_AJUSTE_FINO = 1e-5
PRIMERA_CAPA_A_DESCONGELAR = "block_16_expand"  # último bloque residual invertido


def construir_modelo(semilla=config.SEED):
    """Base congelada + cabeza propia. Entrada: grises 0-255, un canal."""
    entrada = keras.Input(shape=(*config.TAM_TL, 1), name="radiografia")
    x = entrada
    for capa in datos.capas_aumento(semilla):
        x = capa(x)
    x = layers.Concatenate(name="gris_a_3_canales")([x, x, x])
    # Equivale a mobilenet_v2.preprocess_input: lleva 0-255 a [-1, 1]
    x = layers.Rescaling(1 / 127.5, offset=-1, name="preproceso_mobilenet")(x)
    # input_tensor deja las capas de la base en el mismo grafo: Grad-CAM accede a ellas
    base = keras.applications.MobileNetV2(
        input_tensor=x, input_shape=(*config.TAM_TL, 3), include_top=False, weights="imagenet"
    )
    for capa in base.layers:
        capa.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.25)(x)
    salida = layers.Dense(1, activation="sigmoid", name="p_neumonia")(x)
    return keras.Model(entrada, salida, name="mobilenetv2")


def entrenar_capa_final(modelo, train, val, nombre, pesos=None):
    """Fase 1 / baseline 2: entrena solo la cabeza con la base congelada."""
    cnn_propia.compilar(modelo, config.LR)
    return cnn_propia.entrenar(modelo, train, val, nombre, epocas=20, pesos=pesos, paciencia=5)


def ajuste_fino(modelo, train, val, nombre, pesos=None):
    """Fase 2: descongela el último bloque y reentrena con LR bajo.

    BatchNorm sigue congelada (usa las estadísticas de ImageNet).
    Se recompila porque Keras solo aplica los cambios de `trainable` al compilar.
    """
    descongelar = False
    for capa in modelo.layers:
        descongelar = descongelar or capa.name == PRIMERA_CAPA_A_DESCONGELAR
        if descongelar:
            capa.trainable = not isinstance(capa, layers.BatchNormalization)
    cnn_propia.compilar(modelo, LR_AJUSTE_FINO)
    return cnn_propia.entrenar(modelo, train, val, nombre, epocas=30, pesos=pesos, paciencia=5)
