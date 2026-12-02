# Detección de neumonía en radiografías de tórax

Proyecto semestral de Inteligencia Artificial 2026-2 · Tema 6 · Equipo 2
**Integrantes:** Ariel Tobar · Bastián Mardones · Benjamín Villa

> Proyecto académico. **No es una herramienta de diagnóstico** y no reemplaza la decisión de un profesional de la salud.

Clasificador binario NORMAL / NEUMONÍA sobre el dataset *Chest X-Ray Images (Pneumonia)*
(Kermany et al., 2018; [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), licencia CC BY 4.0).
Se comparan una regresión logística, una CNN propia y MobileNetV2 con transfer learning, con una partición
agrupada por paciente y una interfaz Streamlit con Grad-CAM.

## Estructura

| Carpeta | Contenido |
|---|---|
| [`avance1/`](avance1) | Exploración de datos, partición sin fuga por paciente, baseline de regresión logística y CNN preliminar (notebooks 01–03). |
| [`avance2/`](avance2) | Cuatro configuraciones de la CNN propia (aumento × pesos de clase, 3 semillas), transfer learning, tabla comparativa en validación, Grad-CAM y primera versión de la interfaz (notebooks 04–06). |
| [`avance3/`](avance3) | Entrega final: elección congelada con validación, evaluación única en prueba, análisis de sesgo y de errores, e interfaz (notebooks 04–08). Ver su [README](avance3/README.md) para ejecutarlo desde cero. |

Cada carpeta corresponde a lo entregado en ese hito y se ejecuta por separado.
`avance2/` reutiliza las imágenes descargadas en `avance1/datos/`.

## Resultados finales (conjunto de prueba, 624 imágenes)

Umbral elegido en validación: el mayor que mantiene sensibilidad ≥ 0,95.

| Modelo | Umbral | AUC | Sensibilidad | Especificidad |
|---|---|---|---|---|
| Regresión logística (baseline 1) | 0,734 | 0,899 | 0,979 | 0,423 |
| MobileNetV2, solo capa final (baseline 2) | 0,703 | 0,954 | 0,967 | 0,731 |
| CNN propia D (media de 3 semillas) | — | 0,926 | 0,966 | 0,523 |
| **MobileNetV2 con ajuste fino** | **0,825** | **0,964** | **0,979** | **0,756** |

## Modelos entrenados

Los archivos `.keras` no se versionan. Están en la [release `modelos`](https://github.com/Benjamin-Villa/ia-neumonia-rx-entrega/releases/tag/modelos):
descomprimir `modelos.zip` en `avance2/resultados/modelos/` y en `avance3/resultados/modelos/`.
