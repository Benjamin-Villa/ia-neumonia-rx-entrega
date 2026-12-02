"""CNN propia y rutina de entrenamiento compartida con transfer learning."""
import keras
from keras import layers

from src import config, datos


def compilar(modelo, lr):
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.AUC(name="auc"), keras.metrics.Recall(name="sensibilidad")],
    )
    return modelo


def construir_modelo(aumentar=False, semilla=config.SEED):
    """Arquitectura del Avance 1; opcionalmente con aumento de datos al inicio."""
    entrada = keras.Input(shape=(*config.TAM_CNN, 1), name="radiografia")
    x = entrada
    if aumentar:
        for capa in datos.capas_aumento(semilla):
            x = capa(x)
    x = layers.Rescaling(1 / 255)(x)
    for filtros in (16, 32, 64):
        x = layers.Conv2D(filtros, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    salida = layers.Dense(1, activation="sigmoid", name="p_neumonia")(x)
    return compilar(keras.Model(entrada, salida, name="cnn_propia"), config.LR)


def entrenar(modelo, train, val, nombre, epocas=config.EPOCAS, pesos=None,
             paciencia=config.PACIENCIA):
    """Entrena, conserva la mejor época según val_auc y guarda modelo y registro."""
    config.DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    config.DIR_LOGS.mkdir(parents=True, exist_ok=True)
    historial = modelo.fit(
        *train,
        validation_data=val,
        epochs=epocas,
        batch_size=config.BATCH,
        class_weight=pesos,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_auc", mode="max", patience=paciencia, restore_best_weights=True
            ),
            keras.callbacks.CSVLogger(str(config.DIR_LOGS / f"{nombre}.csv")),
        ],
    )
    modelo.save(config.DIR_MODELOS / f"{nombre}.keras")
    return historial.history
