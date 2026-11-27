import joblib
import pandas as pd
import os
import sys

print("=== INICIO DE PRUEBAS DE LA MATRIZ DE ESTRÉS ===")

# Cargar modelo exportado
modelo = joblib.load("modelo_mantenimiento.pkl")
print("✅ Modelo cargado correctamente desde 'modelo_mantenimiento.pkl'")

# Caso 1: Operación Estable
# Temp: 60°C, Vib: 1.5, Horas: 300, Presión: 92
df1 = pd.DataFrame([{'temperatura_c': 60.0, 'vibracion_mms': 1.5, 'horas_operacion': 300, 'presion_psi': 92.0}])
pred1 = modelo.predict(df1)[0]
prob1 = modelo.predict_proba(df1)[0]
print(f"Caso 1 (Operación Estable): Estado predicho = {pred1} (Esperado: 0), Probabilidad = {prob1[pred1]*100:.1f}%")
assert pred1 == 0, f"Error en Caso 1: esperado 0, obtenido {pred1}"

# Caso 2: Desgaste Preventivo
# Temp: 80°C, Vib: 4.5, Horas: 2000, Presión: 116
df2 = pd.DataFrame([{'temperatura_c': 80.0, 'vibracion_mms': 4.5, 'horas_operacion': 2000, 'presion_psi': 116.0}])
pred2 = modelo.predict(df2)[0]
prob2 = modelo.predict_proba(df2)[0]
print(f"Caso 2 (Desgaste Preventivo): Estado predicho = {pred2} (Esperado: 1), Probabilidad = {prob2[pred2]*100:.1f}%")
assert pred2 == 1, f"Error en Caso 2: esperado 1, obtenido {pred2}"

# Caso 3: Sobrecarga Crítica
# Temp: 98°C, Vib: 8.8, Horas: 4000, Presión: 146
df3 = pd.DataFrame([{'temperatura_c': 98.0, 'vibracion_mms': 8.8, 'horas_operacion': 4000, 'presion_psi': 146.0}])
pred3 = modelo.predict(df3)[0]
prob3 = modelo.predict_proba(df3)[0]
print(f"Caso 3 (Sobrecarga Crítica): Estado predicho = {pred3} (Esperado: 2), Probabilidad = {prob3[pred3]*100:.1f}%")
assert pred3 == 2, f"Error en Caso 3: esperado 2, obtenido {pred3}"

# Caso 4: Desacoplamiento (renombrar sensores_planta.csv temporalmente)
os.rename("sensores_planta.csv", "sensores_planta_temp.csv")
try:
    # Simular ejecución donde solo existe el modelo pkl
    modelo_desacoplado = joblib.load("modelo_mantenimiento.pkl")
    test_pred = modelo_desacoplado.predict(df1)[0]
    print(f"✅ Caso 4 (Desacoplamiento): El modelo funciona de forma 100% independiente de sensores_planta.csv (Predicción: {test_pred})")
finally:
    os.rename("sensores_planta_temp.csv", "sensores_planta.csv")

# Caso 5: Resiliencia de API (Groq con clave inválida)
from app import procesar_con_groq
res, error = procesar_con_groq("CLAVE_INVALIDA_DE_PRUEBA", 1, {'temperatura_c': 80, 'vibracion_mms': 4.5, 'horas_operacion': 2000, 'presion_psi': 116}, 95.0)
print(f"✅ Caso 5 (Resiliencia de API): Capturó error sin colapsar. Resultado: {res}, Error capturado: {error[:60]}...")
assert res is None and error is not None, "Error en Caso 5: no capturó la excepción de API"

print("\n🎉 ¡TODOS LOS 5 CASOS DE PRUEBA DE LA MATRIZ DE ESTRÉS FUERON SUPERADOS CON ÉXITO!")
