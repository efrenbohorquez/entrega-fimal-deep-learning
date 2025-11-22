"""
FastAPI Application for LSTM Inventory Forecasting
Serves predictions for stock demand based on historical data
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import List, Optional
import numpy as np
from datetime import datetime
import logging

from model_handler import ModelHandler

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="LSTM Inventory Forecasting API",
    description="API para predicción de demanda de inventario usando LSTM",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize model handler
model_handler = ModelHandler()


# Request/Response Models
class PredictionRequest(BaseModel):
    producto: str = Field(..., description="Código del producto (ej: P9933)")
    bodega: str = Field(..., description="Código de bodega (ej: BDG-18JWG)")
    calificacion_abc: str = Field(..., description="Calificación ABC (A, B, C, o D)")
    historico: List[float] = Field(..., description="Últimos 6 meses de stock solicitado")
    
    @validator('historico')
    def validate_historico(cls, v):
        if len(v) != 6:
            raise ValueError('historico debe contener exactamente 6 valores')
        if any(x < 0 for x in v):
            raise ValueError('Los valores de historico no pueden ser negativos')
        return v
    
    @validator('calificacion_abc')
    def validate_calificacion(cls, v):
        if v.upper() not in ['A', 'B', 'C', 'D']:
            raise ValueError('calificacion_abc debe ser A, B, C o D')
        return v.upper()


class PredictionResponse(BaseModel):
    producto: str
    bodega: str
    prediccion: float
    unidad: str = "unidades"
    confianza: str = "media"
    timestamp: str


class BatchPredictionRequest(BaseModel):
    requests: List[PredictionRequest]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str


class ModelInfoResponse(BaseModel):
    model_type: str
    ventana: int
    horizonte: int
    productos_soportados: List[str]
    bodegas_soportadas: List[str]


# Endpoints
@app.get("/", tags=["General"])
async def root():
    """Endpoint raíz con información básica"""
    return {
        "message": "LSTM Inventory Forecasting API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint para Render"""
    return {
        "status": "healthy" if model_handler.is_loaded else "unhealthy",
        "model_loaded": model_handler.is_loaded,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/model_info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info():
    """Obtiene información sobre el modelo cargado"""
    if not model_handler.is_loaded:
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    
    info = model_handler.get_model_info()
    return info


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict(request: PredictionRequest):
    """
    Realiza una predicción de demanda para el próximo mes
    
    - **producto**: Código del producto
    - **bodega**: Código de la bodega
    - **calificacion_abc**: Calificación ABC del producto
    - **historico**: Lista de 6 valores de stock histórico
    """
    try:
        if not model_handler.is_loaded:
            raise HTTPException(status_code=503, detail="Modelo no cargado")
        
        # Realizar predicción
        prediccion = model_handler.predict(
            producto=request.producto,
            bodega=request.bodega,
            calificacion_abc=request.calificacion_abc,
            historico=request.historico
        )
        
        logger.info(f"Predicción exitosa para {request.producto} en {request.bodega}: {prediccion:.2f}")
        
        return {
            "producto": request.producto,
            "bodega": request.bodega,
            "prediccion": round(prediccion, 2),
            "unidad": "unidades",
            "confianza": "media",
            "timestamp": datetime.now().isoformat()
        }
    
    except ValueError as e:
        logger.error(f"Error de validación: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error en predicción: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error en predicción: {str(e)}")


@app.post("/predict_batch", tags=["Predictions"])
async def predict_batch(batch_request: BatchPredictionRequest):
    """
    Realiza múltiples predicciones en batch
    """
    try:
        if not model_handler.is_loaded:
            raise HTTPException(status_code=503, detail="Modelo no cargado")
        
        results = []
        for req in batch_request.requests:
            try:
                prediccion = model_handler.predict(
                    producto=req.producto,
                    bodega=req.bodega,
                    calificacion_abc=req.calificacion_abc,
                    historico=req.historico
                )
                
                results.append({
                    "producto": req.producto,
                    "bodega": req.bodega,
                    "prediccion": round(prediccion, 2),
                    "status": "success",
                    "timestamp": datetime.now().isoformat()
                })
            except Exception as e:
                results.append({
                    "producto": req.producto,
                    "bodega": req.bodega,
                    "status": "error",
                    "error": str(e)
                })
        
        return {"predictions": results, "total": len(results)}
    
    except Exception as e:
        logger.error(f"Error en batch prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error en batch prediction: {str(e)}")


@app.on_event("startup")
async def startup_event():
    """Carga el modelo al iniciar la aplicación"""
    logger.info("Iniciando aplicación...")
    try:
        model_handler.load_model()
        logger.info("Modelo cargado exitosamente")
    except Exception as e:
        logger.error(f"Error al cargar modelo: {str(e)}")
        logger.warning("La aplicación continuará sin modelo cargado")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
