# Avance 3 · Entrega final

> Proyecto académico. **No es una herramienta de diagnóstico** y no reemplaza la decisión de un profesional de la salud.

Todos los comandos se ejecutan desde esta carpeta (`avance3/`).

## 1. Requisitos

- Python 3.12. Probado en WSL2 (Ubuntu 24.04).
- GPU NVIDIA opcional: solo para reentrenar (notebooks 04 y 05). La evaluación y la app corren en CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Para entrenar con GPU: `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`.

## 2. Datos

Dataset *Chest X-Ray Images (Pneumonia)* (Kermany et al., 2018), [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), licencia CC BY 4.0.
Las imágenes no se versionan (más de 1 GB). Se descargan con `kagglehub` (pide credenciales de Kaggle si no hay sesión):

```bash
python -c "import kagglehub; kagglehub.dataset_download('paultimothymooney/chest-xray-pneumonia', output_dir='datos/kaggle')"
```

La partición agrupada por paciente está versionada en `datos/particion.csv` (se generó en `avance1/notebooks/01_eda.ipynb`
con semilla 42). Para usar imágenes que ya están en otra carpeta: `export NEUMONIA_DATOS=/ruta/a/datos`.

## 3. Modelos

Descargar `modelos.zip` de la [release `modelos`](https://github.com/Benjamin-Villa/ia-neumonia-rx-entrega/releases/tag/modelos) y descomprimirlo en `resultados/modelos/`.
Para reentrenarlos, ejecutar los notebooks 04 y 05 (GPU).

## 4. Notebooks

| Notebook | Qué hace | Corre en |
|---|---|---|
| `04_cnn_configuraciones` | CNN propia: 4 configuraciones × 3 semillas | GPU |
| `05_transfer_learning` | MobileNetV2: solo capa final y ajuste fino | GPU |
| `06_comparacion` | Tabla comparativa en validación, Grad-CAM y congelamiento de modelos y umbrales (`resultados/congelado.json`) | CPU |
| `07_evaluacion_final` | Evaluación única en el conjunto de prueba | CPU |
| `08_sesgo_y_errores` | Subgrupos, atajos (tamaño, color, bordes) y revisión de errores con Grad-CAM | CPU |

Tablas en `resultados/*.csv`, figuras en `resultados/figuras/`.

## 5. Interfaz

```bash
streamlit run app/app.py
```

Permite elegir el modelo y el umbral. El umbral congelado del modelo principal (MobileNetV2 con ajuste fino) es 0,825.

## 6. Reproducibilidad

- Semilla 42 en partición, entrenamiento y aumento de datos. La CNN propia se entrenó con las semillas 1, 2 y 42
  porque el entrenamiento en GPU no es determinista; se informa la media.
- Versiones fijadas en `requirements.txt`.
- Modelos y umbrales se eligieron solo con validación y se versionaron antes de abrir el conjunto de prueba.
