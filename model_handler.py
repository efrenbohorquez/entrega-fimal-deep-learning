"""
Model Handler for LSTM Inventory Forecasting
Manages model loading, preprocessing, and predictions
"""
import numpy as np
import pickle
import json
import os
from pathlib import Path
import logging
from typing import List, Dict, Any
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

logger = logging.getLogger(__name__)


class ModelHandler:
    """Handles LSTM model operations including loading and predictions"""
    
    def __init__(self, model_dir: str = "models"):
        self.model_dir = Path(model_dir)
        self.model = None
        self.encoders = None
        self.scalers = None
        self.metadata = None
        self.is_loaded = False
        self.ventana = 6  # Default window size
        self.horizonte = 1  # Default horizon
    
    def load_model(self):
        """Load the trained model, encoders, and scalers"""
        try:
            # Import tensorflow here to avoid loading if not needed
            import tensorflow as tf
            
            # Load model
            model_path = self.model_dir / "best_model.keras"
            if not model_path.exists():
                logger.warning(f"Modelo no encontrado en {model_path}. Intentando cargar modelo de ejemplo...")
                # Para desarrollo: usar un modelo mock si no existe
                self.is_loaded = False
                return
            
            logger.info(f"Cargando modelo desde {model_path}")
            self.model = tf.keras.models.load_model(model_path)
            
            # Load encoders
            encoders_path = self.model_dir / "encoders.pkl"
            if encoders_path.exists():
                with open(encoders_path, 'rb') as f:
                    self.encoders = pickle.load(f)
                logger.info("Encoders cargados")
            else:
                logger.warning("Encoders no encontrados, usando valores por defecto")
                self._create_default_encoders()
            
            # Load scalers
            scalers_path = self.model_dir / "scalers.pkl"
            if scalers_path.exists():
                with open(scalers_path, 'rb') as f:
                    self.scalers = pickle.load(f)
                logger.info("Scalers cargados")
            else:
                logger.warning("Scalers no encontrados, usando valores por defecto")
                self._create_default_scalers()
            
            # Load metadata
            metadata_path = self.model_dir / "model_metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    self.metadata = json.load(f)
                self.ventana = self.metadata.get('ventana', 6)
                self.horizonte = self.metadata.get('horizonte', 1)
                logger.info(f"Metadata cargada: ventana={self.ventana}, horizonte={self.horizonte}")
            
            self.is_loaded = True
            logger.info("Modelo cargado exitosamente")
            
        except Exception as e:
            logger.error(f"Error cargando modelo: {str(e)}")
            self.is_loaded = False
            raise
    
    def _create_default_encoders(self):
        """Create default encoders for demo/testing"""
        self.encoders = {
            'bodega': LabelEncoder().fit(['BDG-18JWG', 'BDG-DEMO']),
            'producto': LabelEncoder().fit(['P9933', 'P2417']),
            'calificacion': LabelEncoder().fit(['A', 'B', 'C', 'D'])
        }
    
    def _create_default_scalers(self):
        """Create default scalers for demo/testing"""
        self.scalers = {
            'P9933': MinMaxScaler().fit(np.array([[0], [100]])),
            'P2417': MinMaxScaler().fit(np.array([[0], [100]]))
        }
    
    def preprocess_input(
        self, 
        producto: str, 
        bodega: str, 
        calificacion_abc: str, 
        historico: List[float]
    ) -> tuple:
        """
        Preprocess input data for model prediction
        
        Returns:
            tuple: (X_seq, X_static) ready for model input
        """
        # Encode categorical variables
        try:
            bodega_enc = int(self.encoders['bodega'].transform([bodega])[0])
        except:
            logger.warning(f"Bodega {bodega} no conocida, usando valor 0")
            bodega_enc = 0
        
        try:
            producto_enc = int(self.encoders['producto'].transform([producto])[0])
        except:
            logger.warning(f"Producto {producto} no conocido, usando valor 0")
            producto_enc = 0
        
        try:
            calif_enc = int(self.encoders['calificacion'].transform([calificacion_abc])[0])
        except:
            logger.warning(f"Calificación {calificacion_abc} no conocida, usando valor 0")
            calif_enc = 0
        
        # Scale historical data
        historico_array = np.array(historico).reshape(-1, 1)
        
        # Use product-specific scaler if available
        if producto in self.scalers:
            historico_scaled = self.scalers[producto].transform(historico_array)
        else:
            logger.warning(f"Scaler para producto {producto} no encontrado, usando normalización genérica")
            # Fallback: simple min-max normalization
            min_val = historico_array.min()
            max_val = historico_array.max()
            if max_val > min_val:
                historico_scaled = (historico_array - min_val) / (max_val - min_val)
            else:
                historico_scaled = historico_array / (max_val + 1e-8)
        
        # Prepare sequences
        X_seq = historico_scaled.reshape(1, self.ventana, 1)  # (1, ventana, 1)
        X_static = np.array([[bodega_enc, producto_enc, calif_enc]])  # (1, 3)
        
        return X_seq, X_static, producto
    
    def predict(
        self, 
        producto: str, 
        bodega: str, 
        calificacion_abc: str, 
        historico: List[float]
    ) -> float:
        """
        Make a prediction for the next period
        
        Args:
            producto: Product code
            bodega: Warehouse code
            calificacion_abc: ABC classification
            historico: List of 6 historical values
            
        Returns:
            float: Predicted demand (unscaled)
        """
        if not self.is_loaded:
            raise ValueError("Modelo no cargado. Llame a load_model() primero.")
        
        # Validate input length
        if len(historico) != self.ventana:
            raise ValueError(f"historico debe contener {self.ventana} valores")
        
        # Preprocess
        X_seq, X_static, prod_key = self.preprocess_input(
            producto, bodega, calificacion_abc, historico
        )
        
        # Predict (scaled)
        pred_scaled = self.model.predict([X_seq, X_static], verbose=0)
        
        # Inverse transform
        if prod_key in self.scalers:
            pred_unscaled = self.scalers[prod_key].inverse_transform(
                pred_scaled.reshape(-1, 1)
            )[0, 0]
        else:
            # Fallback: use same normalization as input
            historico_array = np.array(historico)
            max_val = historico_array.max()
            pred_unscaled = pred_scaled[0, 0] * max_val
        
        # Ensure non-negative prediction
        pred_unscaled = max(0, pred_unscaled)
        
        return float(pred_unscaled)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        if not self.is_loaded:
            return {"error": "Modelo no cargado"}
        
        productos = list(self.encoders['producto'].classes_) if self.encoders else []
        bodegas = list(self.encoders['bodega'].classes_) if self.encoders else []
        
        return {
            "model_type": "Two-Stream LSTM",
            "ventana": self.ventana,
            "horizonte": self.horizonte,
            "productos_soportados": productos,
            "bodegas_soportadas": bodegas
        }
