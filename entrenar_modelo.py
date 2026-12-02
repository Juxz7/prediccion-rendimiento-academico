"""Vuelve a entrenar el modelo elegido y lo guarda en modelo/modelo_rendimiento.joblib.

Úsalo solo si la app no puede cargar el modelo (por ejemplo, si tu versión de scikit-learn
es distinta a la del entrenamiento). Repite la misma preparación de datos, la misma división
80/20 estratificada (semilla 42) y los hiperparámetros elegidos en el notebook.

    python entrenar_modelo.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).parent
SEMILLA = 42
MAPEO = {
    "G1": "nota_periodo1", "G2": "nota_periodo2", "failures": "cursos_desaprobados",
    "absences": "inasistencias", "studytime": "horas_estudio", "age": "edad",
    "schoolsup": "apoyo_escolar", "famsup": "apoyo_familiar", "paid": "clases_particulares",
    "activities": "actividades_extra", "higher": "aspira_superior",
    "freetime": "tiempo_libre", "goout": "salidas_amigos",
}
BINARIAS = ["apoyo_escolar", "apoyo_familiar", "clases_particulares", "actividades_extra", "aspira_superior"]

df = pd.read_csv(BASE / "datos" / "student-mat.csv", sep=None, engine="python")
df["nivel_rendimiento"] = pd.cut(df["G3"], bins=[-1, 9, 13, 20], labels=["Bajo", "Medio", "Alto"]).astype(str)
datos = df.rename(columns=MAPEO)
for col in BINARIAS:
    datos[col] = datos[col].map({"yes": 1, "no": 0})

variables = list(MAPEO.values())
X_train, X_test, y_train, y_test = train_test_split(
    datos[variables], datos["nivel_rendimiento"], test_size=0.20,
    stratify=datos["nivel_rendimiento"], random_state=SEMILLA)

ruta_meta = BASE / "modelo" / "metadata.json"
meta = json.loads(ruta_meta.read_text(encoding="utf-8"))
modelo = Pipeline([("modelo", DecisionTreeClassifier(random_state=SEMILLA, **meta["hiperparametros"]))])
modelo.fit(X_train, y_train)

pred = modelo.predict(X_test)
print(f"Accuracy {accuracy_score(y_test, pred):.3f} | F1-macro {f1_score(y_test, pred, average='macro'):.3f} | "
      f"Recall Bajo {recall_score(y_test, pred, labels=['Bajo'], average='macro'):.3f}")

joblib.dump(modelo, BASE / "modelo" / "modelo_rendimiento.joblib")
meta["version_sklearn"] = sklearn.__version__
ruta_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print("Modelo guardado con scikit-learn", sklearn.__version__)
