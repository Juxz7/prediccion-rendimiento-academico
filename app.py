"""Sistema de alerta de rendimiento académico (Bajo, Medio, Alto).

Trabajo Final - Taller de Desarrollo de Aplicaciones con Machine Learning (SENATI, 2026)
Autor: Jesus Carlos Cumpally Alanoca

La aplicación carga el modelo entrenado en el notebook (modelo/modelo_rendimiento.joblib)
y clasifica con predict() y predict_proba() de scikit-learn. No usa reglas escritas a mano
para asignar el nivel.
"""
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
RUTA_MODELO = BASE / "modelo" / "modelo_rendimiento.joblib"
RUTA_METADATA = BASE / "modelo" / "metadata.json"
RUTA_PRUEBA = BASE / "datos" / "estudiantes_prueba.csv"
RUTA_PLANTILLA = BASE / "datos" / "ejemplo_carga_masiva.csv"
RUTA_MATRICES = BASE / "figuras" / "07_matrices_confusion.png"

NIVELES = ["Bajo", "Medio", "Alto"]
ESTILO = {
    "Bajo": {"color": "#c62828", "fondo": "#fdecec", "icono": "⚠️", "accion": "Requiere acompañamiento"},
    "Medio": {"color": "#8a5a00", "fondo": "#fff4d6", "icono": "🔎", "accion": "Requiere seguimiento"},
    "Alto": {"color": "#1b7a2c", "fondo": "#e8f6eb", "icono": "✅", "accion": "Desempeño satisfactorio"},
}
ETIQUETAS = {
    "nota_periodo1": "Nota del periodo 1",
    "nota_periodo2": "Nota del periodo 2",
    "cursos_desaprobados": "Cursos desaprobados antes",
    "inasistencias": "Inasistencias en el año",
    "horas_estudio": "Horas de estudio por semana",
    "edad": "Edad",
    "apoyo_escolar": "Apoyo educativo extra del colegio",
    "apoyo_familiar": "Apoyo educativo de la familia",
    "clases_particulares": "Clases particulares pagadas",
    "actividades_extra": "Actividades extracurriculares",
    "aspira_superior": "Quiere seguir estudios superiores",
    "tiempo_libre": "Tiempo libre después de clases",
    "salidas_amigos": "Salidas con amigos",
}
RANGOS = {
    "nota_periodo1": (0, 20), "nota_periodo2": (0, 20), "cursos_desaprobados": (0, 3),
    "inasistencias": (0, 93), "horas_estudio": (1, 4), "edad": (15, 22), "apoyo_escolar": (0, 1),
    "apoyo_familiar": (0, 1), "clases_particulares": (0, 1), "actividades_extra": (0, 1),
    "aspira_superior": (0, 1), "tiempo_libre": (1, 5), "salidas_amigos": (1, 5),
}
OPC_CURSOS = {0: "Ninguno", 1: "1", 2: "2", 3: "3 o más"}
OPC_HORAS = {1: "Menos de 2 h", 2: "De 2 a 5 h", 3: "De 5 a 10 h", 4: "Más de 10 h"}
OPC_ESCALA = {1: "1 · Muy poco", 2: "2 · Poco", 3: "3 · Regular", 4: "4 · Bastante", 5: "5 · Mucho"}
SI_NO = {0: "No", 1: "Sí"}
BINARIAS = ["apoyo_escolar", "apoyo_familiar", "clases_particulares", "actividades_extra", "aspira_superior"]

st.set_page_config(page_title="Alerta de rendimiento académico", page_icon="🎓", layout="wide")


# ------------------------------------------------------------------ carga de recursos
@st.cache_resource
def cargar_modelo():
    return joblib.load(RUTA_MODELO)


@st.cache_data
def cargar_metadata():
    return json.loads(RUTA_METADATA.read_text(encoding="utf-8"))


@st.cache_data
def cargar_csv(ruta):
    return pd.read_csv(ruta)


try:
    modelo = cargar_modelo()
    meta = cargar_metadata()
except Exception as error:  # el modelo no existe o se guardó con otra versión de scikit-learn
    st.error(
        "No se pudo cargar el modelo entrenado. Ejecuta `python entrenar_modelo.py` para "
        f"regenerarlo con tu versión de scikit-learn.\n\nDetalle: {error}"
    )
    st.stop()

VARIABLES = meta["variables"]
METRICAS = meta["metricas_prueba"]


# ------------------------------------------------------------------ funciones de apoyo
def predecir(X: pd.DataFrame) -> pd.DataFrame:
    """Usa el modelo entrenado: predict() para el nivel y predict_proba() para las probabilidades."""
    probabilidades = modelo.predict_proba(X[VARIABLES])
    salida = pd.DataFrame(probabilidades, columns=[f"prob_{c.lower()}" for c in modelo.classes_], index=X.index)
    salida = salida[[f"prob_{n.lower()}" for n in NIVELES]]        # orden: Bajo, Medio, Alto
    salida.insert(0, "nivel_predicho", modelo.predict(X[VARIABLES]))
    return salida


def formatear_valor(variable, valor):
    if variable in BINARIAS:
        return SI_NO[int(valor)]
    if variable == "horas_estudio":
        return OPC_HORAS[int(valor)]
    if variable == "cursos_desaprobados":
        return OPC_CURSOS[int(valor)]
    return f"{valor:g}" if isinstance(valor, float) else str(valor)


def ruta_del_arbol(fila: pd.DataFrame):
    """Lee el camino que siguió el árbol entrenado para este estudiante (solo para explicar)."""
    estimador = modelo.steps[-1][1]
    if not hasattr(estimador, "tree_") or len(modelo.steps) > 1:
        return []
    arbol = estimador.tree_
    pasos = []
    for nodo in estimador.decision_path(fila[VARIABLES]).indices:
        if arbol.children_left[nodo] == -1:  # hoja
            continue
        variable = VARIABLES[arbol.feature[nodo]]
        umbral = arbol.threshold[nodo]
        valor = fila.iloc[0][variable]
        comparacion = "≤" if valor <= umbral else ">"
        pasos.append(f"**{ETIQUETAS[variable]}** = {formatear_valor(variable, valor)} ({comparacion} {umbral:g})")
    return pasos


def recomendaciones(nivel, fila):
    base = {
        "Bajo": [
            "Priorizar al estudiante en el plan de tutoría o reforzamiento del curso.",
            "Conversar con él sobre su organización y hábitos de estudio, y acordar metas cortas.",
            "Informar a la familia para trabajar en conjunto y volver a consultar después de la siguiente evaluación.",
        ],
        "Medio": [
            "Hacer seguimiento a las notas de la próxima evaluación.",
            "Reforzar los temas con más dificultad y los hábitos de estudio.",
        ],
        "Alto": [
            "Mantener el acompañamiento habitual y reconocer su avance.",
            "Puede apoyar a compañeros como tutor par.",
        ],
    }[nivel]
    if nivel != "Alto":
        f = fila.iloc[0]
        if f["cursos_desaprobados"] >= 1:
            base.append("Tiene cursos desaprobados antes: en los datos históricos, el porcentaje en nivel Bajo "
                        "sube de 25 % (sin cursos desaprobados) a 52 % con uno y 82 % con dos.")
        if f["horas_estudio"] == 1:
            base.append("Estudia menos de 2 horas por semana: en los datos, quienes estudian menos de 5 horas "
                        "terminan más en nivel Bajo (35 % frente a 25 %).")
        if f["aspira_superior"] == 0:
            base.append("No planea seguir estudios superiores: en los datos, el 65 % de ese grupo terminó en nivel Bajo. "
                        "Conviene conversar sobre su proyecto de vida.")
    return base


def tarjeta_nivel(nivel, probabilidad, nivel_real=None):
    e = ESTILO[nivel]
    extra = f" · nivel real: <b>{nivel_real}</b>" if nivel_real else ""
    st.markdown(
        f"""<div style="border-left:6px solid {e['color']};background:{e['fondo']};padding:14px 18px;border-radius:8px;margin-bottom:8px">
        <div style="font-size:0.85rem;color:#444">Nivel de rendimiento estimado</div>
        <div style="font-size:1.7rem;font-weight:700;color:{e['color']}">{e['icono']} {nivel.upper()}</div>
        <div style="font-size:0.95rem;color:#222">{e['accion']} · probabilidad del modelo: <b>{probabilidad:.0%}</b>{extra}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def mostrar_resultado(fila: pd.DataFrame, nivel_real=None):
    resultado = predecir(fila).iloc[0]
    nivel = resultado["nivel_predicho"]
    tarjeta_nivel(nivel, resultado[f"prob_{nivel.lower()}"], nivel_real)

    st.markdown("**Probabilidad por nivel** (`predict_proba`)")
    for clase in NIVELES:
        p = float(resultado[f"prob_{clase.lower()}"])
        st.progress(p, text=f"{clase}: {p:.0%}")

    pasos = ruta_del_arbol(fila)
    if pasos:
        with st.expander("¿Por qué este resultado? Ruta que siguió el árbol entrenado", expanded=True):
            for i, paso in enumerate(pasos, start=1):
                st.markdown(f"{i}. {paso}")
            st.caption("Los cortes los aprendió el modelo con datos históricos. Las variables que no aparecen "
                       "no cambiaron esta predicción.")

    st.markdown("**Sugerencias de seguimiento**")
    for texto in recomendaciones(nivel, fila):
        st.markdown(f"- {texto}")


def validar_lote(datos: pd.DataFrame):
    """Devuelve las filas válidas (numéricas y dentro de rango) y el número de filas descartadas."""
    X = datos[VARIABLES].apply(pd.to_numeric, errors="coerce")
    validas = X.notna().all(axis=1)
    for variable, (minimo, maximo) in RANGOS.items():
        validas &= X[variable].between(minimo, maximo)
    return X[validas], int((~validas).sum())


def grafico_niveles(niveles_predichos: pd.Series):
    """Barras horizontales con la cantidad de estudiantes por nivel estimado."""
    conteo = niveles_predichos.value_counts().reindex(NIVELES, fill_value=0)
    datos = pd.DataFrame({"Nivel": NIVELES, "Estudiantes": conteo.values})
    base = alt.Chart(datos).encode(
        y=alt.Y("Nivel:N", sort=NIVELES, title=None),
        x=alt.X("Estudiantes:Q", title="Estudiantes", axis=alt.Axis(tickMinStep=1, tickCount=6)),
    )
    barras = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("Nivel:N", scale=alt.Scale(domain=NIVELES, range=["#dc3c3d", "#f2a600", "#2e9e44"]),
                        legend=None),
        tooltip=["Nivel", "Estudiantes"],
    )
    etiquetas = base.mark_text(align="left", dx=6, fontSize=13).encode(text="Estudiantes:Q")
    st.altair_chart((barras + etiquetas).properties(height=130).configure_scale(bandPaddingInner=0.35))


# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.markdown("### 🎓 Sistema de alerta de rendimiento")
    st.markdown(f"**Modelo:** {meta['modelo']}")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{METRICAS['Accuracy']:.1%}")
    c2.metric("Recall Bajo", f"{METRICAS['Recall Bajo']:.1%}")
    st.caption(f"Entrenado con {meta['n_entrenamiento']} estudiantes y evaluado con {meta['n_prueba']} que no vio. "
               "Datos: UCI Student Performance (Matemáticas).")
    st.info("La predicción es un **apoyo** para el seguimiento pedagógico. No es un diagnóstico ni un motivo de "
            "sanción o exclusión: la decisión final es del docente.")
    st.caption("🔒 Los estudiantes se identifican con códigos anónimos; la app no guarda los datos que ingresas.")
    st.caption("Jesus Carlos Cumpally Alanoca · SENATI · 2026")

st.title("Predicción del nivel de rendimiento académico")
st.caption("Ingresa los datos de un estudiante, revisa a los estudiantes de prueba o sube una lista en CSV. "
           "El modelo estima si su rendimiento final será **Bajo**, **Medio** o **Alto**.")

tab_individual, tab_prueba, tab_lote, tab_modelo = st.tabs(
    ["Predicción individual", "Estudiantes de prueba (no vistos)", "Carga masiva (CSV)", "Acerca del modelo"])

# ------------------------------------------------------------------ 1. predicción individual
with tab_individual:
    col_form, col_res = st.columns([1.15, 1], gap="large")
    with col_form:
        with st.form("ficha_estudiante"):
            st.markdown("**Notas y antecedentes**")
            a1, a2 = st.columns(2)
            nota1 = a1.slider(ETIQUETAS["nota_periodo1"], 0, 20, 11, help="Escala de 0 a 20")
            nota2 = a2.slider(ETIQUETAS["nota_periodo2"], 0, 20, 11, help="Escala de 0 a 20")
            a3, a4, a5 = st.columns(3)
            cursos = a3.selectbox(ETIQUETAS["cursos_desaprobados"], list(OPC_CURSOS), format_func=OPC_CURSOS.get)
            inasistencias = a4.number_input(ETIQUETAS["inasistencias"], 0, 93, 4, step=1)
            edad = a5.number_input(ETIQUETAS["edad"], 15, 22, 17, step=1)
            horas = st.select_slider(ETIQUETAS["horas_estudio"], options=list(OPC_HORAS), value=2,
                                     format_func=OPC_HORAS.get)

            st.markdown("**Apoyo y participación**")
            b1, b2, b3 = st.columns(3)
            apoyo_escolar = b1.radio(ETIQUETAS["apoyo_escolar"], [0, 1], format_func=SI_NO.get, horizontal=True)
            apoyo_familiar = b2.radio(ETIQUETAS["apoyo_familiar"], [0, 1], index=1, format_func=SI_NO.get,
                                      horizontal=True)
            particulares = b3.radio(ETIQUETAS["clases_particulares"], [0, 1], format_func=SI_NO.get, horizontal=True)
            b4, b5 = st.columns(2)
            actividades = b4.radio(ETIQUETAS["actividades_extra"], [0, 1], format_func=SI_NO.get, horizontal=True)
            aspira = b5.radio(ETIQUETAS["aspira_superior"], [0, 1], index=1, format_func=SI_NO.get, horizontal=True)

            st.markdown("**Hábitos fuera de clase**")
            c1, c2 = st.columns(2)
            libre = c1.select_slider(ETIQUETAS["tiempo_libre"], options=list(OPC_ESCALA), value=3,
                                     format_func=OPC_ESCALA.get)
            salidas = c2.select_slider(ETIQUETAS["salidas_amigos"], options=list(OPC_ESCALA), value=3,
                                       format_func=OPC_ESCALA.get)
            enviado = st.form_submit_button("Predecir nivel de rendimiento", type="primary")

    ficha = pd.DataFrame([{
        "nota_periodo1": nota1, "nota_periodo2": nota2, "cursos_desaprobados": cursos,
        "inasistencias": inasistencias, "horas_estudio": horas, "edad": edad,
        "apoyo_escolar": apoyo_escolar, "apoyo_familiar": apoyo_familiar, "clases_particulares": particulares,
        "actividades_extra": actividades, "aspira_superior": aspira, "tiempo_libre": libre,
        "salidas_amigos": salidas,
    }])[VARIABLES]

    with col_res:
        if enviado:
            mostrar_resultado(ficha)
        else:
            st.info("Completa la ficha y pulsa **Predecir nivel de rendimiento**. La nota del periodo 2 es la "
                    "variable que más pesa en el modelo.")

# ------------------------------------------------------------------ 2. estudiantes de prueba
with tab_prueba:
    prueba = cargar_csv(RUTA_PRUEBA)
    pred = predecir(prueba)
    tabla = pd.concat([prueba[["id_estudiante", "nota_periodo1", "nota_periodo2"]], pred, prueba[["nivel_real"]]],
                      axis=1)
    tabla["acierto"] = tabla["nivel_predicho"] == tabla["nivel_real"]

    bajos_reales = tabla["nivel_real"] == "Bajo"
    m1, m2, m3 = st.columns(3)
    m1.metric("Aciertos del modelo", f"{tabla['acierto'].sum()} de {len(tabla)}",
              help=f"{tabla['acierto'].mean():.1%} de los estudiantes de prueba")
    m2.metric("Nivel Bajo detectado", f"{(tabla.loc[bajos_reales, 'nivel_predicho'] == 'Bajo').sum()} de "
              f"{bajos_reales.sum()}", help="Recall de la clase Bajo")
    m3.metric("Requieren acompañamiento", int((tabla["nivel_predicho"] == "Bajo").sum()),
              help="Estudiantes con nivel estimado Bajo")
    st.caption("Estos 79 estudiantes se separaron antes de entrenar: el modelo nunca los vio. "
               "Sirven para comprobar cómo predice con registros nuevos.")

    izquierda, derecha = st.columns([1.6, 1], gap="large")
    with izquierda:
        filtro = st.radio("Mostrar", ["Todos", "Bajo", "Medio", "Alto"], horizontal=True,
                          help="Filtra por nivel estimado por el modelo")
        vista = tabla if filtro == "Todos" else tabla[tabla["nivel_predicho"] == filtro]
        st.dataframe(
            vista.sort_values("prob_bajo", ascending=False),
            hide_index=True,
            column_config={
                "id_estudiante": "ID",
                "nota_periodo1": "Nota P1", "nota_periodo2": "Nota P2",
                "nivel_predicho": "Nivel estimado",
                "prob_bajo": st.column_config.ProgressColumn("Prob. Bajo", format="percent", min_value=0, max_value=1),
                "prob_medio": None, "prob_alto": None,
                "nivel_real": "Nivel real", "acierto": st.column_config.CheckboxColumn("¿Acertó?"),
            },
        )
    with derecha:
        st.markdown("**Estudiantes por nivel estimado**")
        grafico_niveles(tabla["nivel_predicho"])
        st.markdown("**Ver el detalle de un estudiante**")
        elegido = st.selectbox("ID del estudiante", tabla.sort_values("prob_bajo", ascending=False)["id_estudiante"])
        fila = prueba.loc[prueba["id_estudiante"] == elegido, VARIABLES].reset_index(drop=True)
        real = prueba.loc[prueba["id_estudiante"] == elegido, "nivel_real"].iloc[0]
        mostrar_resultado(fila, nivel_real=real)

# ------------------------------------------------------------------ 3. carga masiva
with tab_lote:
    st.markdown("Sube un archivo CSV con una fila por estudiante y las 13 columnas del modelo. "
                "Puede tener además una columna `id_estudiante`.")
    st.code(", ".join(VARIABLES), language=None, wrap_lines=True)
    plantilla = cargar_csv(RUTA_PLANTILLA)
    d1, d2 = st.columns([1, 1])
    d1.download_button("Descargar CSV de ejemplo", plantilla.to_csv(index=False).encode("utf-8"),
                       file_name="ejemplo_carga_masiva.csv", mime="text/csv")
    usar_ejemplo = d2.toggle("Probar con el CSV de ejemplo")
    archivo = st.file_uploader("Archivo CSV", type=["csv"])

    lote = None
    if archivo is not None:
        lote = pd.read_csv(archivo, sep=None, engine="python")
    elif usar_ejemplo:
        lote = plantilla.copy()

    if lote is not None:
        faltantes = [v for v in VARIABLES if v not in lote.columns]
        if faltantes:
            st.error("Al archivo le faltan estas columnas: " + ", ".join(faltantes))
        else:
            X, descartadas = validar_lote(lote)
            if descartadas:
                st.warning(f"{descartadas} fila(s) tienen datos vacíos, no numéricos o fuera de rango y no se evaluaron.")
            if len(X):
                ids = (lote.loc[X.index, "id_estudiante"] if "id_estudiante" in lote.columns
                       else pd.Series([f"Fila {i + 1}" for i in X.index], index=X.index))
                resultado = pd.concat([ids.rename("id_estudiante"), predecir(X), X], axis=1)
                resultado = resultado.sort_values("prob_bajo", ascending=False)
                st.markdown(f"**{len(resultado)} estudiantes evaluados**, ordenados por probabilidad de nivel Bajo:")
                grafico_niveles(resultado["nivel_predicho"])
                st.dataframe(
                    resultado, hide_index=True,
                    column_config={
                        "id_estudiante": "ID", "nivel_predicho": "Nivel estimado",
                        "prob_bajo": st.column_config.ProgressColumn("Prob. Bajo", format="percent",
                                                                     min_value=0, max_value=1),
                        "prob_medio": st.column_config.NumberColumn("Prob. Medio", format="percent"),
                        "prob_alto": st.column_config.NumberColumn("Prob. Alto", format="percent"),
                    },
                )
                st.download_button("Descargar resultados (CSV)", resultado.to_csv(index=False).encode("utf-8"),
                                   file_name="predicciones_rendimiento.csv", mime="text/csv")

# ------------------------------------------------------------------ 4. acerca del modelo
with tab_modelo:
    st.markdown(f"### Modelo seleccionado: {meta['modelo']}")
    st.markdown(
        "Se entrenaron y compararon cuatro algoritmos con validación cruzada estratificada de 5 particiones. "
        "Ganó el de mayor F1-macro en prueba; como el Árbol de Decisión y Random Forest quedaron a menos de 0.02, "
        "se eligió el de mayor **Recall de la clase Bajo**, porque lo más importante es no dejar sin apoyo a un "
        "estudiante en riesgo."
    )
    comparacion = pd.DataFrame(meta["comparacion"]).set_index("modelo")
    st.dataframe(comparacion[["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "Recall Bajo",
                              "F1-macro CV (media)"]].style.format("{:.3f}"))
    if RUTA_MATRICES.exists():
        st.image(str(RUTA_MATRICES), caption="Matrices de confusión con los 79 estudiantes de prueba", width=720)
    st.markdown(
        "**Cómo se definió el nivel:** Bajo = nota final de 0 a 9, Medio = de 10 a 13, Alto = de 14 a 20 "
        "(escala de 0 a 20). La nota final no se usa como entrada para evitar fuga de información.\n\n"
        "**Datos:** UCI Student Performance, curso de Matemáticas (Cortez y Silva, 2008; licencia CC BY 4.0): "
        "395 estudiantes de dos colegios de Portugal. Sirven con fines didácticos; para uso real habría que "
        "reentrenar con datos de la propia institución.\n\n"
        f"**Hiperparámetros:** {meta['hiperparametros']} · scikit-learn {meta['version_sklearn']}"
    )
