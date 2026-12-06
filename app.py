"""App web: predice si una persona ahorra al final del mes y recupera guías con TF-IDF."""
import joblib
import pandas as pd
import streamlit as st

from rag import Buscador

# Porcentaje máximo recomendado de cada gasto sobre el ingreso (referencia de los documentos)
LIMITES = {
    "arriendo": 0.30,
    "comida": 0.20,
    "transporte": 0.10,
    "servicios": 0.08,
    "ocio": 0.10,
    "deudas": 0.20,
}
PALABRAS_CLAVE = {
    "arriendo": "arriendo vivienda",
    "comida": "comida mercado domicilios",
    "transporte": "transporte carro pasajes",
    "servicios": "servicios luz agua",
    "ocio": "ocio salidas entretenimiento",
    "deudas": "deudas cuotas tarjetas credito",
}

st.set_page_config(page_title="¿Ahorro este mes?", page_icon="💰")


@st.cache_resource
def cargar_recursos():
    return joblib.load("modelo.pkl"), Buscador()


modelo, buscador = cargar_recursos()

st.title("¿Voy a ahorrar este mes?")
st.write(
    "Ingresa tu ingreso y tus gastos mensuales. Un modelo de Machine Learning predice si "
    "lograrás ahorrar y el módulo de recuperación muestra guías relevantes de educación "
    "financiera según tus rubros."
)

with st.form("datos"):
    ingreso = st.number_input("Ingreso mensual (COP)", min_value=0, value=2_500_000, step=50_000)
    col1, col2 = st.columns(2)
    arriendo = col1.number_input("Arriendo / vivienda", min_value=0, value=900_000, step=50_000)
    comida = col2.number_input("Comida / mercado", min_value=0, value=600_000, step=50_000)
    transporte = col1.number_input("Transporte", min_value=0, value=250_000, step=10_000)
    servicios = col2.number_input("Servicios públicos", min_value=0, value=180_000, step=10_000)
    ocio = col1.number_input("Ocio / salidas", min_value=0, value=300_000, step=10_000)
    deudas = col2.number_input("Cuotas de deudas", min_value=0, value=200_000, step=10_000)
    personas_hogar = col1.number_input("Personas en el hogar", min_value=1, max_value=10, value=2)
    estrato = col2.selectbox("Estrato", [1, 2, 3, 4, 5, 6], index=2)
    enviado = st.form_submit_button("Analizar", type="primary")

if enviado:
    if ingreso <= 0:
        st.error("El ingreso debe ser mayor a 0.")
        st.stop()

    gastos = {
        "arriendo": arriendo,
        "comida": comida,
        "transporte": transporte,
        "servicios": servicios,
        "ocio": ocio,
        "deudas": deudas,
    }
    persona = pd.DataFrame([
        {"ingreso": ingreso, **gastos, "personas_hogar": personas_hogar, "estrato": estrato}
    ])

    # 1. Predicción con el modelo de ML
    prob_ahorro = modelo.predict_proba(persona)[0][1]
    st.subheader("1. Predicción del modelo")
    if prob_ahorro >= 0.5:
        st.success(f"✅ Probablemente **SÍ** ahorrarás este mes (probabilidad: {prob_ahorro:.0%})")
    else:
        st.error(f"❌ Probablemente **NO** ahorrarás este mes (probabilidad de ahorrar: {prob_ahorro:.0%})")
    st.progress(float(prob_ahorro))

    # 2. Gastos que superan lo recomendado
    porcentajes = {g: v / ingreso for g, v in gastos.items()}
    altos = [g for g, p in porcentajes.items() if p > LIMITES[g]]
    tabla = pd.DataFrame(
        {
            "% de tu ingreso": [f"{p:.0%}" for p in porcentajes.values()],
            "Recomendado (máx.)": [f"{LIMITES[g]:.0%}" for g in gastos],
            "Estado": ["⚠️ Alto" if g in altos else "✔️ Bien" for g in gastos],
        },
        index=[g.capitalize() for g in gastos],
    )
    st.subheader("2. ¿En qué se va tu dinero?")
    st.table(tabla)

    # 3. Recuperación de guías desde docs/
    st.subheader("3. Guías recomendadas")
    consulta = "ahorro presupuesto " + " ".join(PALABRAS_CLAVE[g] for g in altos)
    fragmentos = buscador.buscar(consulta, k=4)

    for f in fragmentos:
        st.markdown(f"**{f['fuente']}** (similitud {f['similitud']})")
        st.write(f["texto"])

st.divider()