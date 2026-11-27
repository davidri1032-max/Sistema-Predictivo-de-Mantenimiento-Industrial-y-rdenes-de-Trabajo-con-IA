import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def entrenar_modelo():
    print("--- INICIANDO PIPELINE DE ENTRENAMIENTO ---")
    
    # 1. Cargar el dataset y limpiar valores nulos
    ruta_csv = "sensores_planta.csv"
    df = pd.read_csv(ruta_csv)
    df = df.dropna()
    print(f"Dataset cargado con éxito. Total de registros válidos: {len(df)}")
    
    # 2. Separar características (X) y variable objetivo (y)
    caracteristicas = ['temperatura_c', 'vibracion_mms', 'horas_operacion', 'presion_psi']
    X = df[caracteristicas]
    y = df['estado']
    
    # 3. División estratificada 80% entrenamiento y 20% prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # 4. Entrenar el clasificador RandomForest
    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)
    
    # 5. Evaluación de precisión en el conjunto de prueba
    y_pred = modelo.predict(X_test)
    precision = accuracy_score(y_test, y_pred)
    print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")
    print("\nReporte de Clasificación:\n", classification_report(y_test, y_pred))
    
    # 6. Exportar el modelo entrenado con joblib
    ruta_modelo = "modelo_mantenimiento.pkl"
    joblib.dump(modelo, ruta_modelo)
    print(f"Modelo exportado exitosamente como '{ruta_modelo}'.")

if __name__ == "__main__":
    entrenar_modelo()
