# 🏭 Sistema Híbrido de Mantenimiento Predictivo Industrial con Machine Learning y Groq AI

Proyecto desarrollado para el **Challenge Lab de Inteligencia Artificial & Machine Learning (ISOF CLASS)**.
- **Docente:** Dra. Aiblis Susej Herrera Palafox.
- **Arquitectura:** Telemetría de sensores + Clasificación multiclase con Scikit-Learn (`RandomForestClassifier`) + Generación automática de Órdenes de Trabajo técnicas mediante LLM con **Groq API** + Dashboard interactivo en **Streamlit**.

---

## 📋 Estructura del Repositorio

```text
├── sensores_planta.csv            # Dataset base ampliado con 33 registros (>=30)
├── entrenar.py                    # Script de entrenamiento y exportación del modelo ML
├── modelo_mantenimiento.pkl       # Modelo RandomForest serializado con joblib
├── app.py                         # Aplicación interactiva Streamlit con integración Groq
├── requirements.txt               # Dependencias del proyecto para despliegue
├── .gitignore                     # Exclusión de secretos (.streamlit/secrets.toml) y cache
├── test_matriz.py                 # Validación automatizada de los 5 casos de prueba de estrés
└── .streamlit/
    └── secrets.toml.example       # Plantilla de configuración de la clave de Groq
```

---

## 🎯 Especificaciones Técnicas y Cumplimiento

### 1. Dataset de Sensores (`sensores_planta.csv`)
- **Variables de Entrada:**
  - `temperatura_c`: Temperatura de operación en °C.
  - `vibracion_mms`: Velocidad de vibración en mm/s.
  - `horas_operacion`: Horas de servicio acumuladas.
  - `presion_psi`: Presión hidráulica en PSI.
- **Variable Objetivo (`estado`):**
  - `0`: Operación Normal (verde).
  - `1`: Mantenimiento Preventivo (amarillo).
  - `2`: Fallo Crítico (rojo).
- **Ampliación:** Dataset inicial de 24 registros expandido a **33 registros coherentes**, balanceando los 3 estados operativos.

### 2. Pipeline de Machine Learning (`entrenar.py`)
- Lectura de datos y depuración de nulos con `pandas.dropna()`.
- División estratificada 80/20 mediante `train_test_split(..., stratify=y, random_state=42)`.
- Algoritmo: `RandomForestClassifier(n_estimators=100, random_state=42)`.
- **Métrica de Evaluación:** `accuracy_score >= 80%` (obtenido: **100.00%**).
- Exportación del modelo como `modelo_mantenimiento.pkl` con `joblib`.

### 3. Dashboard Web (`app.py`)
- Carga desacoplada del modelo serializado mediante `@st.cache_resource`.
- 4 controles interactivos en la barra lateral con selector rápido de escenarios de prueba.
- 4 tarjetas métricas visuales con `st.metric`.
- Banners diferenciados por severidad (`st.success`, `st.warning`, `st.error`) y visualización de probabilidades multiclase mediante `predict_proba()`.

### 4. Integración con Groq API
- **Detección dinámica de modelos:** Inspección de modelos activos mediante `client.models.list().data` descartando modelos no conversacionales (whisper, guard, embed).
- **System Prompt:** Rol de *Jefe de Mantenimiento Industrial* con más de 20 años de experiencia.
- **Salida Condicional:**
  - Si `estado == 0`: Dictamen conciso de monitoreo preventivo de rutina.
  - Si `estado == 1` o `2`: **Orden de Trabajo Técnico Oficial** con Folio, Nivel de Prioridad, Diagnóstico Técnico, 3 Acciones Inmediatas y Equipo de Protección Personal (EPP).
- **Resiliencia ante fallos (Edge Case 5):** Bloque `try/except` que atrapa errores de API o cuota sin colapsar el diagnóstico de Machine Learning.

---

## 🧪 Matriz de Validación de Estrés

| # | Escenario | Valores de Entrada | Resultado Obtenido | Estatus |
|---|---|---|---|---|
| **1** | **Operación Estable** | Temp: 60°C, Vib: 1.5, Horas: 300, Presión: 92 | Estado 0 (Normal), Confianza 100%, Dictamen de monitoreo | ✅ Superado |
| **2** | **Desgaste Preventivo** | Temp: 80°C, Vib: 4.5, Horas: 2000, Presión: 116 | Estado 1 (Preventivo), Confianza 100%, Orden de trabajo preventiva | ✅ Superado |
| **3** | **Sobrecarga Crítica** | Temp: 98°C, Vib: 8.8, Horas: 4000, Presión: 146 | Estado 2 (Crítico), Confianza 100%, Orden de trabajo urgente con EPP | ✅ Superado |
| **4** | **Desacoplamiento** | Renombrar `sensores_planta.csv` | La app funciona sin depender del `.csv` original | ✅ Superado |
| **5** | **Resiliencia de API** | Clave Groq inválida o sin red | Se captura la excepción sin interrumpir el clasificador ML | ✅ Superado |

Para ejecutar las pruebas automatizadas:
```bash
python test_matriz.py
```

---

## 🚀 Guía de Despliegue y Ejecución Local

### 1. Clonar o descargar el repositorio
```bash
cd C:\Users\david\Desktop\Protecto
```

### 2. Instalar dependencias
```bash
python -m pip install -r requirements.txt
```

### 3. Entrenar el modelo
```bash
python entrenar.py
```

### 4. Configurar Groq API Key
Crea el archivo `.streamlit/secrets.toml` con tu clave de Groq:
```toml
GROQ_API_KEY = "gsk_tu_clave_de_groq_aqui"
```
*(También puedes ingresar tu clave en la caja de texto segura dentro del dashboard).*

### 5. Iniciar la aplicación Streamlit
```bash
streamlit run app.py
```

---

## ☁️ Despliegue en Streamlit Community Cloud

1. Sube este repositorio a **GitHub**.
2. Ingresa a [share.streamlit.io](https://share.streamlit.io) y conecta tu cuenta de GitHub.
3. Selecciona tu repositorio, rama (`main`) y archivo principal (`app.py`).
4. En **Advanced Settings > Secrets**, agrega tu API Key de Groq:
   ```toml
   GROQ_API_KEY = "gsk_tu_clave_de_groq"
   ```
5. Haz clic en **Deploy**.
