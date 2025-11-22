# 🚀 LSTM Inventory Forecasting API

API de predicción de demanda de inventario usando redes neuronales LSTM (Long Short-Term Memory) con arquitectura de dos flujos.

## 📋 Descripción

Esta aplicación predice la demanda de productos en diferentes bodegas basándose en:
- **Histórico de 6 meses** de stock solicitado
- **Características categóricas**: bodega, producto, calificación ABC

## 🛠️ Tecnologías

- **FastAPI**: Framework web moderno y rápido
- **TensorFlow/Keras**: Red neuronal LSTM
- **Scikit-learn**: Preprocesamiento de datos
- **Uvicorn**: Servidor ASGI

## 📦 Instalación Local

### Requisitos previos
- Python 3.11+
- pip

### Pasos

```bash
# Clonar repositorio
git clone <tu-repositorio>
cd entregafinalDeeplerning

# Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt

# Entrenar y guardar el modelo (primera vez)
python train_and_save.py

# Iniciar servidor
uvicorn app:app --reload --port 8000
```

La API estará disponible en `http://localhost:8000`

## 📚 Uso de la API

### Documentación interactiva
Una vez iniciado el servidor, visita:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Endpoints principales

#### 1. Health Check
```bash
GET /health
```

**Respuesta:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2025-11-21T19:00:00"
}
```

#### 2. Predicción Individual
```bash
POST /predict
Content-Type: application/json

{
  "producto": "P9933",
  "bodega": "BDG-18JWG",
  "calificacion_abc": "A",
  "historico": [10.0, 12.0, 15.0, 14.0, 16.0, 18.0]
}
```

**Respuesta:**
```json
{
  "producto": "P9933",
  "bodega": "BDG-18JWG",
  "prediccion": 19.5,
  "unidad": "unidades",
  "confianza": "media",
  "timestamp": "2025-11-21T19:00:00"
}
```

#### 3. Predicción en Batch
```bash
POST /predict_batch
Content-Type: application/json

{
  "requests": [
    {
      "producto": "P9933",
      "bodega": "BDG-18JWG",
      "calificacion_abc": "A",
      "historico": [10.0, 12.0, 15.0, 14.0, 16.0, 18.0]
    },
    {
      "producto": "P2417",
      "bodega": "BDG-18JWG",
      "calificacion_abc": "B",
      "historico": [5.0, 6.0, 7.0, 6.5, 8.0, 9.0]
    }
  ]
}
```

#### 4. Información del Modelo
```bash
GET /model_info
```

**Respuesta:**
```json
{
  "model_type": "Two-Stream LSTM",
  "ventana": 6,
  "horizonte": 1,
  "productos_soportados": ["P9933", "P2417"],
  "bodegas_soportadas": ["BDG-18JWG", "BDG-DEMO"]
}
```

## 🔧 Ejemplo con cURL

```bash
# Predicción individual
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "producto": "P9933",
    "bodega": "BDG-18JWG",
    "calificacion_abc": "A",
    "historico": [10.0, 12.0, 15.0, 14.0, 16.0, 18.0]
  }'
```

## 🚀 Despliegue en Render

### Opción 1: Desde el Dashboard de Render (Recomendado)

1. **Crear cuenta** en [Render.com](https://render.com)

2. **Conectar repositorio Git:**
   - Ve a Dashboard → New → Web Service
   - Conecta tu cuenta de GitHub/GitLab
   - Selecciona el repositorio

3. **Configuración automática:**
   - Render detectará `render.yaml` automáticamente
   - Nombre: `lstm-inventory-api`
   - Environment: `Python`
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT`

4. **Desplegar:**
   - Click en "Create Web Service"
   - Espera 5-10 minutos para el despliegue

5. **Verificar:**
   - Visita la URL proporcionada (ej: `https://lstm-inventory-api.onrender.com`)
   - Prueba: `https://tu-app.onrender.com/health`

### Opción 2: Desde la CLI de Render

```bash
# Instalar Render CLI
npm install -g render

# Autenticar
render login

# Desplegar
render up
```

### Variables de Entorno (Opcional)

Si necesitas configurar variables de entorno:
- `PYTHON_VERSION`: 3.11.0
- `PORT`: 10000 (auto-configurado por Render)

## 📁 Estructura del Proyecto

```
entregafinalDeeplerning/
├── app.py                      # FastAPI application
├── model_handler.py            # Model management
├── train_and_save.py          # Training script
├── requirements.txt           # Dependencies
├── render.yaml               # Render configuration
├── .gitignore                # Git ignore rules
├── README.md                 # This file
├── models/                   # Model artifacts (gitignored)
│   ├── best_model.keras
│   ├── encoders.pkl
│   ├── scalers.pkl
│   └── model_metadata.json
├── fase_final_revisar.py     # Original training notebook
└── processed_Base_filtrada.csv
```

## 🔄 Actualizar el Modelo

Para re-entrenar el modelo con nuevos datos:

```bash
# Localmente
python train_and_save.py

# Commit y push
git add models/
git commit -m "Update model with new data"
git push origin main

# Render re-desplegará automáticamente
```

## ⚠️ Limitaciones

- **Free Tier de Render**: 512 MB RAM, puede ser lento en arranque inicial
- **Modelo en memoria**: El modelo se carga en RAM, limita el tamaño
- **Sin GPU**: Predicciones en CPU (suficiente para este caso)

## 🐛 Troubleshooting

### Error: "Modelo no cargado"
- Verifica que el directorio `models/` exista
- Ejecuta `python train_and_save.py` primero
- Revisa los logs de Render

### Error 503: Service Unavailable
- Render está iniciando (puede tomar 30-60 segundos en Free Tier)
- Espera y reinténtalo

### Predicciones incorrectas
- Verifica que los códigos de producto/bodega sean correctos
- Asegura que el histórico tenga exactamente 6 valores
- Revisa que la calificación ABC sea A, B, C o D

## 📊 Métricas del Modelo

El modelo actual tiene:
- **MAE en test**: ~0.08 (escalado)
- **WMAPE**: ~12%
- **Arquitectura**: Two-Stream LSTM
- **Ventana**: 6 meses
- **Horizonte**: 1 mes

## 📝 Licencia

Este proyecto es de uso educativo.

## 👥 Autores

Proyecto desarrollado para pronóstico de inventario usando Deep Learning.

---

**¿Preguntas?** Abre un issue en GitHub o contacta al equipo de desarrollo.
