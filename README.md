# Predicción del nivel de rendimiento académico (Bajo, Medio, Alto)

Trabajo Final del curso **Taller de Desarrollo de Aplicaciones con Machine Learning** (SENATI, 2026).
Autor: **Jesus Carlos Cumpally Alanoca** · Instructor: Yolfer Carrasco Rosales.

- **App publicada:** https://rendimiento-academico-jcumpally.streamlit.app
- **Notebook en Google Colab:** [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Juxz7/prediccion-rendimiento-academico/blob/main/notebook/TrabajoFinal_RendimientoAcademico_JesusCumpally.ipynb)

Aplicación Streamlit que usa un modelo de clasificación supervisada (Árbol de Decisión, scikit-learn) para estimar
si un estudiante terminará el curso con rendimiento **Bajo**, **Medio** o **Alto**, y así priorizar el seguimiento
pedagógico. La app carga el modelo entrenado (`modelo/modelo_rendimiento.joblib`) y usa `predict()` y
`predict_proba()`; no asigna niveles con reglas escritas a mano.

| Métrica (79 estudiantes de prueba, no vistos) | Valor |
| --- | --- |
| Accuracy | 0.886 |
| F1-macro | 0.892 |
| Recall de la clase Bajo | 0.885 (23 de 26) |

## Contenido

```
app.py                         Aplicación Streamlit
requirements.txt               Librerías para ejecutar o publicar la app
entrenar_modelo.py             Regenera el modelo si tu versión de scikit-learn es distinta
modelo/modelo_rendimiento.joblib   Pipeline entrenado (Árbol de Decisión)
modelo/metadata.json           Variables, métricas y comparación de los 4 algoritmos
datos/student-mat.csv          Archivo del curso (UCI Student Performance, Matemáticas)
datos/dataset_procesado.csv    Dataset preparado (13 variables + objetivo, IDs anónimos)
datos/estudiantes_prueba.csv   79 estudiantes que el modelo no vio al entrenar
datos/ejemplo_carga_masiva.csv Ejemplo para la pestaña "Carga masiva"
figuras/                       Matrices de confusión
notebook/                      Notebook de Colab con todo el proceso
.streamlit/config.toml         Tema visual de la app
```

## Ejecutar en tu computadora

Requiere Python 3.11, 3.12 o 3.13.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Se abre en `http://localhost:8501`.

## Publicar en Streamlit Community Cloud (gratis)

1. En GitHub, crea un repositorio **público** (por ejemplo, `app-rendimiento-academico`).
2. Sube todos los archivos de esta carpeta con **Add file → Upload files**, respetando las carpetas
   (`modelo/`, `datos/`, `figuras/`, `notebook/`). La carpeta `.streamlit/` es opcional: solo cambia el color.
3. Entra a [share.streamlit.io](https://share.streamlit.io) con tu cuenta de GitHub y pulsa **Create app**.
4. Elige tu repositorio, la rama `main` y el archivo `app.py`. En **Advanced settings** selecciona **Python 3.12**.
5. Pulsa **Deploy**. En unos minutos tendrás un enlace como `https://<tu-app>.streamlit.app`.

Si al abrir la app aparece un error al cargar el modelo, ejecuta `python entrenar_modelo.py`, sube el nuevo
`modelo/modelo_rendimiento.joblib` y reinicia la app.

## Datos

`datos/student-mat.csv` es el archivo proporcionado en el curso. Fuente original:
Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5TG7T — licencia CC BY 4.0. Son datos de dos colegios de Portugal y se usan con fines
didácticos; para un uso real hay que reentrenar el modelo con datos de la propia institución.

## Uso responsable

La predicción es una herramienta de apoyo para el seguimiento pedagógico. No es un diagnóstico ni un mecanismo de
sanción o exclusión: la decisión final es del docente. Los estudiantes se identifican con códigos anónimos.
