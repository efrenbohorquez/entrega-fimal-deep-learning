"""
Script to train LSTM model and save artifacts for deployment
Run this locally before deploying to Render
"""
import tensorflow as tf
import numpy as np
import pandas as pd
import pickle
import json
import os
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import mean_absolute_error
from dateutil.relativedelta import relativedelta
from tensorflow import keras
from keras import layers, Input, Model
import keras_tuner as kt
import shutil

# Configuration
CONFIG = {
    "data_url": "https://github.com/OscarT231/Proyecto-deep-/raw/refs/heads/main/Base_filtrada.xlsx",
    "productos_objetivo": ["P9933", "P2417"],
    "ventana": 6,
    "horizonte": 1,
    "test_months": 2,
    "max_tuner_trials": 8,
    "batch_size": 32,
    "epochs": 40,
    "model_dir": "models"
}

print("="*60)
print("LSTM INVENTORY FORECASTING - TRAINING SCRIPT")
print("="*60)

# Create models directory
os.makedirs(CONFIG["model_dir"], exist_ok=True)

# 1. Load and prepare data
print("\n[1/6] Cargando datos...")
df = pd.read_excel(CONFIG["data_url"])
df.columns = df.columns.astype(str).str.strip()

columnas_deseadas = [
    "bodega", "producto", "calificacion_abc",
    "2024-09-01 00:00:00","2024-10-01 00:00:00","2024-11-01 00:00:00","2024-12-01 00:00:00",
    "2025-01-01 00:00:00","2025-02-01 00:00:00","2025-03-01 00:00:00","2025-04-01 00:00:00",
    "2025-05-01 00:00:00","2025-06-01 00:00:00","2025-07-01 00:00:00","2025-08-01 00:00:00"
]

df = df[[col for col in columnas_deseadas if col in df.columns]].copy()
df = df[~df["calificacion_abc"].isin(["O", "N"])].copy()

# Transform to long format
id_cols = ["bodega", "producto", "calificacion_abc"]
date_cols = [c for c in df.columns if c not in id_cols]
df_long = df.melt(id_vars=id_cols, value_vars=date_cols, var_name="fecha", value_name="stock_solicitado")
df_long['fecha'] = pd.to_datetime(df_long['fecha'].astype(str), errors='coerce')
df_long = df_long.dropna(subset=['fecha']).copy()
df_long = df_long.sort_values(["producto", "bodega", "fecha"]).reset_index(drop=True)

# Filter target products
df_long = df_long[df_long["producto"].isin(CONFIG["productos_objetivo"])].copy()
print(f"   Total registros: {len(df_long)}")

# 2. Encode and scale
print("\n[2/6] Codificando y escalando datos...")
le_bodega = LabelEncoder()
le_producto = LabelEncoder()
le_calif = LabelEncoder()

df_long["bodega_enc"] = le_bodega.fit_transform(df_long["bodega"])
df_long["producto_enc"] = le_producto.fit_transform(df_long["producto"])
df_long["calif_enc"] = le_calif.fit_transform(df_long["calificacion_abc"].astype(str))

# Scale by product
scalers = {}
for prod in df_long["producto"].unique():
    mask = df_long["producto"] == prod
    s = MinMaxScaler()
    df_long.loc[mask, "stock_solicitado_s"] = s.fit_transform(df_long.loc[mask, [("stock_solicitado"]]])
    scalers[prod] = s

print(f"   Productos: {list(le_producto.classes_)}")
print(f"   Bodegas: {len(le_bodega.classes_)}")

# 3. Create sequences
print("\n[3/6] Creando secuencias temporales...")

def crear_secuencias_por_group(group, ventana=6, horizonte=1):
    vals = group["stock_solicitado_s"].values
    bodega_enc = group["bodega_enc"].values
    producto_enc = group["producto_enc"].values
    calif_enc = group["calif_enc"].values
    fechas = group["fecha"].values

    X_seq, X_static, y, fecha_end = [], [], [], []
    n = len(group)
    for i in range(n - ventana - horizonte + 1):
        seq_vals = vals[i : i + ventana].reshape(ventana, 1)
        static = {
            "bodega_enc": int(bodega_enc[i+ventana-1]),
            "producto_enc": int(producto_enc[i+ventana-1]),
            "calif_enc": int(calif_enc[i+ventana-1])
        }
        target = vals[i + ventana : i + ventana + horizonte]
        X_seq.append(seq_vals)
        X_static.append([static["bodega_enc"], static["producto_enc"], static["calif_enc"]])
        y.append(target)
        fecha_end.append(fechas[i+ventana-1])
    
    if len(X_seq) == 0:
        return None
    
    return {
        "X_seq": np.array(X_seq),
        "X_static": np.array(X_static),
        "y": np.array(y),
        "fecha_end": np.array(fecha_end)
    }

X_seq_list, X_static_list, y_list, fecha_ends = [], [], [], []
for (prod, bod), group in df_long.groupby(["producto", "bodega"]):
    group = group.sort_values("fecha")
    out = crear_secuencias_por_group(group, ventana=CONFIG["ventana"], horizonte=CONFIG["horizonte"])
    if out is not None:
        X_seq_list.append(out["X_seq"])
        X_static_list.append(out["X_static"])
        y_list.append(out["y"])
        fecha_ends.append(out["fecha_end"])

X_seq = np.concatenate(X_seq_list, axis=0)
X_static = np.concatenate(X_static_list, axis=0)
y = np.concatenate(y_list, axis=0)
fecha_ends = np.concatenate(fecha_ends, axis=0)

print(f"   Secuencias creadas: {X_seq.shape[0]}")

# 4. Split data temporally
print("\n[4/6] Dividiendo datos (temporal split)...")
max_fecha = df_long["fecha"].max()
test_threshold = max_fecha - relativedelta(months=CONFIG["test_months"])
val_threshold = max_fecha - relativedelta(months=CONFIG["test_months"]+2)

mask_test = fecha_ends > test_threshold
mask_val = (fecha_ends > val_threshold) & (fecha_ends <= test_threshold)
mask_train = fecha_ends <= val_threshold

X_seq_train, X_seq_val, X_seq_test = X_seq[mask_train], X_seq[mask_val], X_seq[mask_test]
X_static_train, X_static_val, X_static_test = X_static[mask_train], X_static[mask_val], X_static[mask_test]
y_train, y_val, y_test = y[mask_train], y[mask_val], y[mask_test]

print(f"   Train: {X_seq_train.shape[0]}, Val: {X_seq_val.shape[0]}, Test: {X_seq_test.shape[0]}")

# 5. Build and train model
print("\n[5/6] Entrenando modelo con Keras Tuner...")

def build_model(hp):
    units = hp.Choice("lstm_units", [8, 16, 32])
    dropout = hp.Float("dropout", 0.0, 0.3, step=0.1)
    lr = hp.Choice("learning_rate", [1e-2, 1e-3, 1e-4])

    seq_in = Input(shape=(CONFIG["ventana"], 1), name="seq_input")
    static_in = Input(shape=(3,), dtype="int32", name="static_input")

    x = layers.LSTM(units, return_sequences=False)(seq_in)
    x = layers.Dropout(dropout)(x)

    bodega_in = layers.Lambda(lambda z: z[:, 0])(static_in)
    producto_in = layers.Lambda(lambda z: z[:, 1])(static_in)
    calif_in = layers.Lambda(lambda z: z[:, 2])(static_in)

    n_bodegas = int(df_long["bodega_enc"].nunique())
    n_productos = int(df_long["producto_enc"].nunique())
    n_calif = int(df_long["calif_enc"].nunique())

    emb_b = layers.Embedding(n_bodegas, min(20, max(2, n_bodegas//10)), input_length=1)(bodega_in)
    emb_p = layers.Embedding(n_productos, min(10, max(2, n_productos//10)), input_length=1)(producto_in)
    emb_c = layers.Embedding(n_calif, 2, input_length=1)(calif_in)

    emb_b = layers.Flatten()(emb_b)
    emb_p = layers.Flatten()(emb_p)
    emb_c = layers.Flatten()(emb_c)

    emb_concat = layers.Concatenate()([emb_b, emb_p, emb_c])
    emb_dense = layers.Dense(32, activation="relu")(emb_concat)
    
    fused = layers.Concatenate()([x, emb_dense])
    fused = layers.Dense(32, activation="relu")(fused)
    fused = layers.Dropout(dropout)(fused)

    out = layers.Dense(CONFIG["horizonte"], activation="linear")(fused)

    model = Model(inputs=[seq_in, static_in], outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss="mse", metrics=["mae"])
    return model

# Clear previous tuning results
shutil.rmtree('lstm_tuner', ignore_errors=True)

tuner = kt.RandomSearch(
    build_model,
    objective="val_mae",
    max_trials=CONFIG["max_tuner_trials"],
    executions_per_trial=1,
    directory="lstm_tuner",
    project_name="production_model"
)

tuner.search(
    [X_seq_train, X_static_train], y_train,
    validation_data=([X_seq_val, X_static_val], y_val),
    epochs=CONFIG["epochs"],
    batch_size=CONFIG["batch_size"],
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
    verbose=1
)

# Get best model
best_hp = tuner.get_best_hyperparameters(1)[0]
print(f"\n   Mejores hiperparámetros: {best_hp.values}")

# Retrain with train+val
best_model = tuner.hypermodel.build(best_hp)
X_seq_trainval = np.concatenate([X_seq_train, X_seq_val], axis=0)
X_static_trainval = np.concatenate([X_static_train, X_static_val], axis=0)
y_trainval = np.concatenate([y_train, y_val], axis=0)

best_model.fit(
    [X_seq_trainval, X_static_trainval], y_trainval,
    epochs=CONFIG["epochs"],
    batch_size=CONFIG["batch_size"],
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
    verbose=0
)

# Evaluate on test
pred_test = best_model.predict([X_seq_test, X_static_test], verbose=0)
mae_test = mean_absolute_error(y_test.flatten(), pred_test.flatten())
print(f"   MAE en test: {mae_test:.4f}")

# 6. Save artifacts
print("\n[6/6] Guardando artefactos...")

# Save model
model_path = Path(CONFIG["model_dir"]) / "best_model.keras"
best_model.save(model_path)
print(f"   ✓ Modelo guardado: {model_path}")

# Save encoders
encoders = {
    'bodega': le_bodega,
    'producto': le_producto,
    'calificacion': le_calif
}
encoders_path = Path(CONFIG["model_dir"]) / "encoders.pkl"
with open(encoders_path, 'wb') as f:
    pickle.dump(encoders, f)
print(f"   ✓ Encoders guardados: {encoders_path}")

# Save scalers
scalers_path = Path(CONFIG["model_dir"]) / "scalers.pkl"
with open(scalers_path, 'wb') as f:
    pickle.dump(scalers, f)
print(f"   ✓ Scalers guardados: {scalers_path}")

# Save metadata
metadata = {
    "ventana": CONFIG["ventana"],
    "horizonte": CONFIG["horizonte"],
    "productos": list(le_producto.classes_),
    "bodegas": list(le_bodega.classes_),
    "mae_test": float(mae_test),
    "best_hyperparams": best_hp.values,
    "trained_date": pd.Timestamp.now().isoformat()
}
metadata_path = Path(CONFIG["model_dir"]) / "model_metadata.json"
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"   ✓ Metadata guardada: {metadata_path}")

print("\n" + "="*60)
print("✅ ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
print("="*60)
print(f"\nArchivos generados en '{CONFIG['model_dir']}':")
print("  - best_model.keras")
print("  - encoders.pkl")
print("  - scalers.pkl") 
print("  - model_metadata.json")
print("\n💡 Próximos pasos:")
print("  1. Verificar que los archivos se generaron correctamente")
print("  2. Probar la API localmente: uvicorn app:app --reload")
print("  3. Hacer commit y push a GitHub")
print("  4. Desplegar en Render")
print("="*60)
