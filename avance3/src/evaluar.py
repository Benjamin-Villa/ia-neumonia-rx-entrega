"""Evaluación unificada: TODOS los modelos (baselines incluidos) pasan por aquí.

Así la tabla comparativa usa exactamente el mismo criterio y la misma partición.
Validación ("val") para elegir; prueba ("test") una sola vez, en el notebook 07.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve

from src import baseline, config, datos


def predecir(modelo, x):
    """Probabilidad de neumonía para una red Keras o un modelo de scikit-learn."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(baseline.a_vectores(x))[:, 1]
    return np.asarray(modelo.predict(x, batch_size=config.BATCH, verbose=0)).ravel()


def predecir_probabilidades(modelo, conjunto, tam):
    """Devuelve (y_real, p_neumonia) para "val" o "test"."""
    x, y = datos.cargar_imagenes(conjunto, tam)
    return y, predecir(modelo, x)


def calcular_metricas(y_real, p_neumonia, umbral=config.UMBRAL):
    """Clase positiva = neumonía. Devuelve un dict serializable."""
    y_pred = np.asarray(p_neumonia) >= umbral
    tn, fp, fn, tp = map(int, confusion_matrix(y_real, y_pred, labels=[0, 1]).ravel())
    return {
        "umbral": float(umbral),
        "auc": float(roc_auc_score(y_real, p_neumonia)),
        "sensibilidad": tp / (tp + fn),
        "especificidad": tn / (tn + fp),
        "vp": tp, "fn": fn, "vn": tn, "fp": fp,
    }


def elegir_umbral(y_real, p_neumonia, sensibilidad_minima=0.95):
    """Mayor umbral que cumple la sensibilidad mínima (maximiza la especificidad).

    Debe llamarse solo con validación.
    """
    _, sensibilidad, umbrales = roc_curve(y_real, p_neumonia, drop_intermediate=False)
    return float(umbrales[np.argmax(sensibilidad >= sensibilidad_minima)])


def graficar_matriz_confusion(y_real, p_neumonia, umbral, ruta_salida, titulo=""):
    matriz = confusion_matrix(y_real, np.asarray(p_neumonia) >= umbral, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ConfusionMatrixDisplay(matriz, display_labels=config.CLASES).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set(xlabel="Predicción", ylabel="Etiqueta real", title=titulo)
    fig.savefig(ruta_salida, dpi=150)
    return fig


def graficar_roc(resultados_por_modelo, ruta_salida, titulo="Curvas ROC · Validación"):
    """resultados_por_modelo: {nombre: (y_real, p_neumonia)}."""
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    for nombre, (y_real, p) in resultados_por_modelo.items():
        fpr, tpr, _ = roc_curve(y_real, p)
        ax.plot(fpr, tpr, label=f"{nombre} (AUC {roc_auc_score(y_real, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set(xlabel="1 − especificidad", ylabel="Sensibilidad", title=titulo)
    ax.legend(fontsize=8)
    fig.savefig(ruta_salida, dpi=150)
    return fig


def tabla_comparativa(metricas_por_modelo, ruta_csv):
    """Una fila por modelo."""
    tabla = pd.DataFrame.from_dict(metricas_por_modelo, orient="index").rename_axis("modelo")
    tabla.to_csv(ruta_csv)
    return tabla
