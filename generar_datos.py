"""
Genera un dataset sintetico de personas en Colombia con su ingreso mensual
y sus gastos por categoria. La variable objetivo 'ahorra' indica si al final
del mes le sobro dinero.

Nota: incluimos 'imprevistos' (gastos inesperados) en el calculo del ahorro,
pero NO como columna del dataset. Asi el modelo no puede "hacer la resta"
y tiene que aprender patrones, como pasa en la vida real.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 1000

estrato = np.random.choice([1, 2, 3, 4, 5, 6], size=N, p=[0.20, 0.30, 0.25, 0.13, 0.07, 0.05])
personas_hogar = np.random.randint(1, 6, size=N)

# Ingreso mensual en pesos: crece con el estrato, minimo ~1.4 millones
ingreso_base = {1: 1_600_000, 2: 2_200_000, 3: 3_200_000, 4: 5_000_000, 5: 7_500_000, 6: 10_000_000}
ingreso = np.array([np.random.normal(ingreso_base[e], ingreso_base[e] * 0.35) for e in estrato])
ingreso = np.clip(ingreso, 1_400_000, 20_000_000)

def porcentaje(media, desviacion):
    """Porcentaje aleatorio del ingreso (nunca negativo)."""
    return np.clip(np.random.normal(media, desviacion, N), 0.01, None)

arriendo = ingreso * porcentaje(0.32, 0.10)
comida = ingreso * porcentaje(0.20, 0.05) * (1 + 0.08 * (personas_hogar - 1))
transporte = ingreso * porcentaje(0.09, 0.04)
servicios = ingreso * porcentaje(0.07, 0.02)
ocio = ingreso * porcentaje(0.12, 0.07)
deudas = ingreso * porcentaje(0.15, 0.10) * np.random.binomial(1, 0.6, N)  # 60% tiene deudas

# Gastos inesperados (no observados por el modelo)
imprevistos = ingreso * np.clip(np.random.normal(0.05, 0.06, N), 0, None)

gasto_total = arriendo + comida + transporte + servicios + ocio + deudas + imprevistos
ahorra = (ingreso - gasto_total > 0).astype(int)

df = pd.DataFrame({
    "ingreso": ingreso, "arriendo": arriendo, "comida": comida,
    "transporte": transporte, "servicios": servicios, "ocio": ocio,
    "deudas": deudas, "personas_hogar": personas_hogar, "estrato": estrato,
    "ahorra": ahorra,
})
cols_dinero = ["ingreso", "arriendo", "comida", "transporte", "servicios", "ocio", "deudas"]
df[cols_dinero] = ((df[cols_dinero] / 1000).round() * 1000).astype(int)  # redondear a miles

df.to_csv("datos.csv", index=False)
print(f"Dataset guardado: {len(df)} filas")
print(df["ahorra"].value_counts(normalize=True).rename("proporcion"))
