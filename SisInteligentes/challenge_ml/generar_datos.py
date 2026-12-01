import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n_muestras = 900
por_clase = n_muestras // 3

# 4 variables de telemetría:
# - temperatura_c (°C)
# - vibracion_mm_s (mm/s)
# - presion_bar (bar)
# - corriente_a (Amperes)

normal = pd.DataFrame({
    "temperatura_c": rng.normal(62, 5, por_clase).clip(45, 75),
    "vibracion_mm_s": rng.normal(2.2, 0.5, por_clase).clip(0.8, 3.5),
    "presion_bar": rng.normal(6.5, 0.4, por_clase).clip(5.5, 7.5),
    "corriente_a": rng.normal(14.0, 1.5, por_clase).clip(10.0, 18.0),
    "severidad": "Normal",
})

preventivo = pd.DataFrame({
    "temperatura_c": rng.normal(81, 4, por_clase).clip(72, 92),
    "vibracion_mm_s": rng.normal(4.8, 0.7, por_clase).clip(3.4, 6.5),
    "presion_bar": rng.normal(8.2, 0.5, por_clase).clip(7.0, 9.5),
    "corriente_a": rng.normal(19.5, 1.8, por_clase).clip(16.0, 24.0),
    "severidad": "Preventivo",
})

critico = pd.DataFrame({
    "temperatura_c": rng.normal(98, 5, por_clase).clip(88, 115),
    "vibracion_mm_s": rng.normal(8.2, 1.2, por_clase).clip(6.0, 12.0),
    "presion_bar": rng.normal(10.2, 0.7, por_clase).clip(8.8, 12.5),
    "corriente_a": rng.normal(26.5, 2.2, por_clase).clip(22.0, 34.0),
    "severidad": "Critico",
})

df = pd.concat([normal, preventivo, critico], ignore_index=True)
df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
df.to_csv("datos_telemetria.csv", index=False)

print(f"Listo: 'datos_telemetria.csv' creado con {len(df)} filas.")
