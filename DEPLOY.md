# 🚀 Guía Rápida de Despliegue en Render

## Pasos para Desplegar

### 1️⃣ Preparar el Modelo Localmente

```bash
# Instalar dependencias
pip install -r requirements.txt

# Entrenar y guardar el modelo (obligatorio la primera vez)
python train_and_save.py
```

⏱️ **Tiempo estimado**: 10-15 minutos (dependiendo de tu máquina)

### 2️⃣ Subir a GitHub

```bash
# Inicializar repositorio (si no existe)
git init

# Agregar archivos
git add .
git commit -m "Initial commit: LSTM API ready for deployment"

# Conectar con GitHub
git remote add origin https://github.com/tu-usuario/tu-repo.git
git branch -M main
git push -u origin main
```

### 3️⃣ Desplegar en Render

1. **Crear cuenta**: https://render.com (gratis)

2. **Nuevo Web Service**:
   - Dashboard → "New +" → "Web Service"
   - Conecta tu cuenta de GitHub
   - Selecciona el repositorio

3. **Configuración Automática**: Render detectará `render.yaml` y configurará todo automáticamente

4. **Deploy**: Click en "Create Web Service"

5. **Esperar**: 5-10 minutos para el primer despliegue

6. **Verificar**: 
   ```bash
   curl https://tu-app-nombre.onrender.com/health
   ```

### 4️⃣ Probar la API

```bash
# Endpoint de prueba
curl -X POST https://tu-app-nombre.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "producto": "P9933",
    "bodega": "BDG-18JWG",
    "calificacion_abc": "A",
    "historico": [10.0, 12.0, 15.0, 14.0, 16.0, 18.0]
  }'
```

## ✅ Checklist de Verificación

- [ ] `models/` contiene los 4 archivos necesarios
- [ ] `requirements.txt` está presente
- [ ] `render.yaml` está configurado
- [ ] Código subido a GitHub
- [ ] Servicio creado en Render
- [ ] `/health` retorna `{"status": "healthy"}`
- [ ] `/predict` funciona correctamente

## ⚠️ Notas Importantes

### Archivos Críticos

El directorio `models/` debe contener:
```
models/
├── best_model.keras     (modelo entrenado)
├── encoders.pkl         (codificadores)
├── scalers.pkl          (escaladores)
└── model_metadata.json  (metadatos)
```

### Primer Despliegue

⚡ **Importante**: Render Free Tier "hiberna" después de 15 minutos de inactividad. La primera petición puede tomar 30-60 segundos.

### Actualizar el Modelo

```bash
# Re-entrenar localmente
python train_and_save.py

# Actualizar en GitHub
git add models/
git commit -m "Update model"
git push

# Render re-desplegará automáticamente
```

## 🆘 Solución de Problemas

### Error: "Modelo no cargado"
→ Asegúrate de haber ejecutado `train_and_save.py` y que los archivos estén en `models/`

### Error 503
→ El servicio está iniciando. Espera 30-60 segundos.

### Build falla en Render
→ Verifica que `requirements.txt` esté correcto
→ Revisa los logs de build en Render Dashboard

## 📊 Monitoreo

En Render Dashboard puedes ver:
- **Logs**: En tiempo real
- **Métricas**: CPU, memoria, requests
- **Deploys**: Historial de despliegues

## 💰 Costos

- **Free Tier**: $0/mes (limitado a 750 horas/mes, hiberna después de 15 min)
- **Starter**: $7/mes (sin hibernación, más memoria)

Para producción se recomienda el plan Starter.

## 🔗 Enlaces Útiles

- [Documentación de Render](https://render.com/docs)
- [Documentación de FastAPI](https://fastapi.tiangolo.com/)
- [Status de Render](https://status.render.com/)

---

¡Listo! Tu API de predicción de inventario está en producción 🎉
