"""Interfaz Streamlit. Ejecutar desde avance3/ con:  streamlit run app/app.py"""
import json
import os
import sys
from pathlib import Path

# Grad-CAM usa tf.GradientTape: el backend se fija antes de importar keras
os.environ["KERAS_BACKEND"] = "tensorflow"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import keras
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src import config, datos, evaluar, gradcam

st.set_page_config(page_title="Detección de neumonía — Proyecto IA", layout="wide")
st.title("Detección de neumonía en radiografías de tórax")
st.warning(
    "**No es una herramienta de diagnóstico.** Prototipo académico; "
    "no reemplaza la decisión de un profesional de la salud."
)


@st.cache_resource
def cargar_modelo(ruta):
    return keras.models.load_model(ruta, compile=False)


rutas = {ruta.stem: ruta for ruta in sorted(config.DIR_MODELOS.glob("*.keras"))}
if not rutas:
    st.error("No hay modelos en resultados/modelos/. Ejecuta los notebooks 04 y 05.")
    st.stop()

# Modelo y umbral por defecto: la elección congelada con validación (notebook 06 §7)
congelado = json.loads(config.ARCHIVO_CONGELADO.read_text(encoding="utf-8"))
umbrales = {Path(m["archivo"]).stem: m["umbral"] for m in congelado["modelos"].values() if m["archivo"]}
principal = Path(congelado["modelos"][congelado["modelo_principal"]]["archivo"]).stem

nombres = list(rutas)
preferido = nombres.index(principal) if principal in nombres else 0
nombre = st.sidebar.selectbox("Modelo", nombres, index=preferido)
umbral_congelado = round(umbrales.get(nombre, config.UMBRAL), 3)
umbral = st.sidebar.slider("Umbral de decisión", 0.05, 0.95, umbral_congelado, 0.005, key=f"umbral_{nombre}")
st.sidebar.caption(
    f"Umbral elegido en validación para este modelo: {umbral_congelado:.3f}"
    if nombre in umbrales else "Este modelo no tiene umbral congelado; se usa 0,5."
)

analizar, acerca = st.tabs(["Analizar radiografía", "Acerca del proyecto"])

with acerca:
    st.markdown(
        "- **Datos:** Chest X-Ray Images (Pneumonia), Kermany et al. 2018, CC BY 4.0. "
        "Pacientes pediátricos de un solo centro.\n"
        "- **Limitación:** los resultados pueden no servir para adultos u otros hospitales.\n"
        "- **Grad-CAM** muestra en qué se apoyó el modelo; no señala lesiones confirmadas.\n"
        "- La probabilidad del modelo no está calibrada clínicamente."
    )
    tabla = config.DIR_RESULTADOS / "tabla_final.csv"
    if tabla.is_file():
        st.subheader("Métricas en el conjunto de prueba (umbral congelado)")
        st.dataframe(pd.read_csv(tabla).round(3), hide_index=True)

with analizar:
    archivo = st.file_uploader("Radiografía de tórax (JPG o PNG)", type=["jpg", "jpeg", "png"])
    if archivo is not None:
        try:
            imagen = Image.open(archivo).convert("L")
        except (UnidentifiedImageError, OSError):
            st.error("No se pudo leer el archivo como imagen.")
            st.stop()
        modelo = cargar_modelo(rutas[nombre])
        tam = modelo.input_shape[1:3]
        entrada = datos.preparar_imagen(imagen, tam)[..., None]
        probabilidad = float(evaluar.predecir(modelo, entrada[None])[0])
        mapa = gradcam.calcular_mapa(modelo, entrada)

        etiqueta = "hallazgos de neumonía" if probabilidad >= umbral else "normal"
        st.metric("Probabilidad de neumonía según el modelo", f"{probabilidad:.1%}")
        st.write(f"Clasificación con umbral {umbral:.2f}: **{etiqueta}**")
        izquierda, derecha = st.columns(2)
        izquierda.image(imagen, caption="Radiografía original")
        if mapa.max() > 0:
            derecha.image(
                gradcam.superponer(imagen, mapa),
                caption="Grad-CAM: zonas que aumentan el puntaje de neumonía",
            )
        else:
            derecha.info("Ninguna zona aumenta el puntaje de neumonía en esta imagen.")
        st.caption(
            "El modelo siempre entrega un resultado, incluso si la imagen no es una radiografía de tórax."
        )
