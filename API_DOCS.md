# 📡 API Documentation - LSTM Inventory Forecasting

## Base URL

- **Local**: `http://localhost:8000`
- **Production**: `https://your-app.onrender.com`

---

## Endpoints

### 1. Root Endpoint

**Request:**
```
GET /
```

**Response:**
```json
{
  "message": "LSTM Inventory Forecasting API",
  "version": "1.0.0",
  "docs": "/docs",
  "health": "/health"
}
```

---

### 2. Health Check

**Request:**
```
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2025-11-21T19:00:00.000000"
}
```

**Status Codes:**
- `200`: Service is healthy
- `503`: Service is unhealthy or model not loaded

---

### 3. Model Information

**Request:**
```
GET /model_info
```

**Response:**
```json
{
  "model_type": "Two-Stream LSTM",
  "ventana": 6,
  "horizonte": 1,
  "productos_soportados": ["P9933", "P2417"],
  "bodegas_soportadas": ["BDG-18JWG", "BDG-1KJ8Q", "..."]
}
```

**Status Codes:**
- `200`: Success
- `503`: Model not loaded

---

### 4. Single Prediction

**Request:**
```
POST /predict
Content-Type: application/json

{
  "producto": "P9933",
  "bodega": "BDG-18JWG",
  "calificacion_abc": "A",
  "historico": [10.0, 12.0, 15.0, 14.0, 16.0, 18.0]
}
```

**Parameters:**
- `producto` (string, required): Product code
- `bodega` (string, required): Warehouse code
- `calificacion_abc` (string, required): ABC classification (A, B, C, or D)
- `historico` (array of floats, required): Exactly 6 historical values

**Response:**
```json
{
  "producto": "P9933",
  "bodega": "BDG-18JWG",
  "prediccion": 19.47,
  "unidad": "unidades",
  "confianza": "media",
  "timestamp": "2025-11-21T19:00:00.000000"
}
```

**Status Codes:**
- `200`: Prediction successful
- `400`: Invalid input (validation error)
- `500`: Internal server error
- `503`: Model not loaded

**Error Response:**
```json
{
  "detail": "historico debe contener exactamente 6 valores"
}
```

---

### 5. Batch Predictions

**Request:**
```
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

**Response:**
```json
{
  "predictions": [
    {
      "producto": "P9933",
      "bodega": "BDG-18JWG",
      "prediccion": 19.47,
      "status": "success",
      "timestamp": "2025-11-21T19:00:00.000000"
    },
    {
      "producto": "P2417",
      "bodega": "BDG-18JWG",
      "prediccion": 9.82,
      "status": "success",
      "timestamp": "2025-11-21T19:00:00.000000"
    }
  ],
  "total": 2
}
```

**If an individual prediction fails:**
```json
{
  "predictions": [
    {
      "producto": "P9999",
      "bodega": "BDG-INVALID",
      "status": "error",
      "error": "Producto no conocido"
    }
  ],
  "total": 1
}
```

---

## Code Examples

### Python (requests)

```python
import requests

url = "http://localhost:8000/predict"
payload = {
    "producto": "P9933",
    "bodega": "BDG-18JWG",
    "calificacion_abc": "A",
    "historico": [10.0, 12.0, 15.0, 14.0, 16.0, 18.0]
}

response = requests.post(url, json=payload)
print(response.json())
```

### JavaScript (fetch)

```javascript
const url = "http://localhost:8000/predict";
const payload = {
  producto: "P9933",
  bodega: "BDG-18JWG",
  calificacion_abc: "A",
  historico: [10.0, 12.0, 15.0, 14.0, 16.0, 18.0]
};

fetch(url, {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify(payload),
})
.then(response => response.json())
.then(data => console.log(data));
```

### cURL

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "producto": "P9933",
    "bodega": "BDG-18JWG",
    "calificacion_abc": "A",
    "historico": [10.0, 12.0, 15.0, 14.0, 16.0, 18.0]
  }'
```

---

## Validation Rules

### `historico`
- Must be an array of exactly 6 numeric values
- All values must be non-negative (≥ 0)
- Cannot be null or empty

### `calificacion_abc`
- Must be one of: "A", "B", "C", "D"
- Case-insensitive (will be converted to uppercase)

### `producto` and `bodega`
- Must be non-empty strings
- Unknown products/warehouses will trigger a warning but won't fail (uses fallback encoding)

---

## Error Codes

| Code | Meaning | Solution |
|------|---------|----------|
| 400 | Bad Request | Check input validation errors |
| 404 | Not Found | Verify endpoint URL |
| 422 | Validation Error | Check request body format |
| 500 | Internal Server Error | Check server logs |
| 503 | Service Unavailable | Model not loaded or server starting |

---

## Rate Limiting

Currently there are **no rate limits** implemented. For production use, consider adding rate limiting middleware.

---

## Interactive Documentation

FastAPI automatically generates interactive documentation:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

Both provide a fully interactive interface to test the API directly from your browser.

---

## Support

For issues or questions, please open an issue on GitHub.
