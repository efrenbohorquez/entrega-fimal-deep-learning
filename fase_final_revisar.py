#!/usr/bin/env python
# coding: utf-8

# In[1]:


# get_ipython().system('pip install keras_tuner')


# In[41]:


# @title 1- Cargue de libreias
import tensorflow as tf
import datetime
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import plotly.express as px
from scipy import stats
from scipy.signal import periodogram
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from scipy.stats import entropy
from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_predict

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from keras import layers
import keras_tuner as kt
import math
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from keras import Input, Model


# In[3]:


# Limpiar directorio de resultados
import shutil
shutil.rmtree('tuning_results/hyperband_tuning', ignore_errors=True)
shutil.rmtree('tuning_results/random_search_tuning', ignore_errors=True)
shutil.rmtree('tuning_results/bayesian_optimization_tuning', ignore_errors=True)
shutil.rmtree('my_dir', ignore_errors=True)
shutil.rmtree('my_dir_hyperband', ignore_errors=True)


# In[4]:


# @title 2- Cargar data set limpia
url = "https://github.com/OscarT231/Proyecto-deep-/raw/refs/heads/main/Base_filtrada.xlsx"
df = pd.read_excel(url)


# In[5]:


# @title 2.1 Eliminar columnas
df.columns = df.columns.astype(str).str.strip()
columnas_deseadas = [
    "bodega", "producto", "calificacion_abc",
    "2024-09-01 00:00:00","2024-10-01 00:00:00","2024-11-01 00:00:00","2024-12-01 00:00:00",
    "2025-01-01 00:00:00","2025-02-01 00:00:00","2025-03-01 00:00:00","2025-04-01 00:00:00",
    "2025-05-01 00:00:00","2025-06-01 00:00:00","2025-07-01 00:00:00","2025-08-01 00:00:00"
]

df_sugerido = df[[col for col in columnas_deseadas if col in df.columns]].copy()
df_sugerido = df_sugerido[~df_sugerido["calificacion_abc"].isin(["O", "N"])].copy()
df_sugerido.head()


# In[6]:


df= df_sugerido


# In[21]:


print("Shape original:", df.shape)
print("\nColumns:\n", df.columns.tolist())

# Intentar identificar columnas clave: bodega, producto, calificacion (insensible a mayúsculas)
cols_lower = [c.lower() for c in df.columns]
id_candidates = {}
for key in ["bodega", "producto", "calificacion", "calificacion abc", "calif", "abc"]:
    for orig, low in zip(df.columns, cols_lower):
        if key in low:
            id_candidates[key] = orig

# Seleccionar id_cols en orden preferido o tomar primeras 3 columnas si no se detectan
id_cols = []
for prefer in ["bodega", "producto", "calificacion", "calif", "abc", "calificacion abc"]:
    if prefer in id_candidates and id_candidates[prefer] not in id_cols:
        id_cols.append(id_candidates[prefer])

if len(id_cols) < 3:
    # fallback: tomar las primeras 3 columnas del dataframe
    id_cols = list(df.columns[:3])

print("\nColumnas identificadas como ID (usadas para melt):", id_cols)

# Columnas de fecha/mes: todas las demás
date_cols = [c for c in df.columns if c not in id_cols]
print("\nNúmero de columnas de fecha detectadas:", len(date_cols))
print("Primeras 10 columnas de fecha (ejemplo):", date_cols[:10])

# Convertir wide -> long
df_long = df.melt(id_vars=id_cols, value_vars=date_cols, var_name="fecha", value_name="stock_solicitado")

# Intentar convertir 'fecha' a datetime; si las columnas eran como '09/2024' o 'Sep-2024', lo manejamos
df_long['fecha_parsed'] = pd.to_datetime(df_long['fecha'].astype(str), dayfirst=False, errors='coerce')

# Si hay muchos NaT, intentar parseo alternativo con dayfirst=True
num_nat = df_long['fecha_parsed'].isna().sum()
if num_nat > len(df_long) * 0.1:
    df_long['fecha_parsed'] = pd.to_datetime(df_long['fecha'].astype(str), dayfirst=True, errors='coerce')

# Usar fecha_parsed y limpiar filas sin fecha o sin stock
df_long = df_long.dropna(subset=['fecha_parsed']).copy()
df_long.rename(columns={'fecha_parsed':'fecha'}, inplace=True)
df_long = df_long[[*id_cols, 'fecha', 'stock_solicitado']]

# Mostrar algunas filas y estadísticas básicas
df_preview = df_long.head(12)
df_preview


# In[23]:


import os

print("\nValores únicos por ID:")
for c in id_cols:
    print(f"  {c}: {df_long[c].nunique()} únicos")

print("\nRango de fechas:", df_long['fecha'].min(), "→", df_long['fecha'].max())
print("Total filas (long):", len(df_long))

# Guardar archivo procesado para el pipeline posterior
output_path = "processed_Base_filtrada.csv"

# Crear el directorio si no existe
if os.path.dirname(output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

df_long.to_csv(output_path, index=False)

print(f"\nArchivo procesado guardado en: {output_path}")


# In[27]:


# ---------- CONFIG ----------
data_path = "processed_Base_filtrada.csv"
productos_objetivo = ["P9933", "P2417"]   # <-- reemplaza por tus códigos reales (dos productos)
ventana = 6
horizonte = 1
test_months = 2   # últimos n meses para test
max_tuner_trials = 8
batch_size = 32
epochs = 40
# ----------------------------


# In[25]:


# 1) Carga
df = pd.read_csv(data_path, parse_dates=["fecha"])
df = df.sort_values(["producto", "bodega", "fecha"]).reset_index(drop=True)

# Filtrar solo los dos productos
df = df[df["producto"].isin(productos_objetivo)].copy()
if df.empty:
    raise ValueError("No hay filas para los productos indicados. Revisa los códigos en productos_objetivo.")



# In[26]:


# 2) Codificar categorías (label encoding)
le_bodega = LabelEncoder()
le_producto = LabelEncoder()
le_calif = LabelEncoder()

df["bodega_enc"] = le_bodega.fit_transform(df["bodega"])
df["producto_enc"] = le_producto.fit_transform(df["producto"])
df["calif_enc"] = le_calif.fit_transform(df["calificacion_abc"].astype(str))


# In[28]:


# 3) Normalizar la serie (por producto puede tener sentido)
scalers = {}
for prod in df["producto"].unique():
    mask = df["producto"] == prod
    s = MinMaxScaler()
    df.loc[mask, "stock_solicitado_s"] = s.fit_transform(df.loc[mask, ["stock_solicitado"]])
    scalers[prod] = s


# In[29]:


# 4) Crear secuencias agrupando por producto-bodega
def crear_secuencias_por_group(group, ventana=6, horizonte=2):
    # group debe estar ordenado por fecha
    vals = group["stock_solicitado_s"].values
    bodega_enc = group["bodega_enc"].values
    producto_enc = group["producto_enc"].values
    calif_enc = group["calif_enc"].values
    fechas = group["fecha"].values

    X_seq = []
    X_static = []  # static features per-sequence: bodega_enc, producto_enc, calif_enc
    y = []
    fecha_end = []

    n = len(group)
    for i in range(n - ventana - horizonte + 1):
        seq_vals = vals[i : i + ventana].reshape(ventana, 1)  # shape (ventana, 1)
        # static values (same for the sequence) - take the last timestep's encodings
        static = {
            "bodega_enc": int(bodega_enc[i+ventana-1]),
            "producto_enc": int(producto_enc[i+ventana-1]),
            "calif_enc": int(calif_enc[i+ventana-1])
        }
        target = vals[i + ventana : i + ventana + horizonte]  # scaled targets
        X_seq.append(seq_vals)
        X_static.append([static["bodega_enc"], static["producto_enc"], static["calif_enc"]])
        y.append(target)
        fecha_end.append(fechas[i+ventana-1])  # fecha asociada a la ventana
    if len(X_seq) == 0:
        return None
    return {
        "X_seq": np.array(X_seq),          # (n_samples, ventana, 1)
        "X_static": np.array(X_static),    # (n_samples, 3)
        "y": np.array(y),                  # (n_samples, horizonte)
        "fecha_end": np.array(fecha_end)
    }

X_seq_list, X_static_list, y_list, fecha_ends = [], [], [], []
for (prod, bod), group in df.groupby(["producto", "bodega"]):
    group = group.sort_values("fecha")
    out = crear_secuencias_por_group(group, ventana=ventana, horizonte=horizonte)
    if out is not None:
        X_seq_list.append(out["X_seq"])
        X_static_list.append(out["X_static"])
        y_list.append(out["y"])
        fecha_ends.append(out["fecha_end"])


# In[30]:


# Concatenar
X_seq = np.concatenate(X_seq_list, axis=0)
X_static = np.concatenate(X_static_list, axis=0)
y = np.concatenate(y_list, axis=0)
fecha_ends = np.concatenate(fecha_ends, axis=0)


# In[31]:


print("Shapes finales: X_seq", X_seq.shape, "X_static", X_static.shape, "y", y.shape)


# In[32]:


# 5) Temporal split: usar las fechas asociadas a cada muestra para definir train/val/test
max_fecha = df["fecha"].max()
# definir umbral para test: últimos test_months meses
from dateutil.relativedelta import relativedelta
test_threshold = max_fecha - relativedelta(months=test_months)
val_threshold = max_fecha - relativedelta(months=test_months+2)  # ejemplo: 2 meses val antes del test

mask_test = fecha_ends > test_threshold
mask_val = (fecha_ends > val_threshold) & (fecha_ends <= test_threshold)
mask_train = fecha_ends <= val_threshold

X_seq_train, X_seq_val, X_seq_test = X_seq[mask_train], X_seq[mask_val], X_seq[mask_test]
X_static_train, X_static_val, X_static_test = X_static[mask_train], X_static[mask_val], X_static[mask_test]
y_train, y_val, y_test = y[mask_train], y[mask_val], y[mask_test]

print("Split sizes -> train:", X_seq_train.shape[0], "val:", X_seq_val.shape[0], "test:", X_seq_test.shape[0])

#


# In[34]:


# 6) Construir Two-Stream LSTM con embeddings
def build_two_stream_model(hp):
    # Hyperparams (TUNER)
    units = hp.Choice("lstm_units", [8, 16, 32])
    dropout = hp.Float("dropout", 0.0, 0.3, step=0.1)
    lr = hp.Choice("learning_rate", [1e-2, 1e-3, 1e-4])

    # Inputs
    seq_in = Input(shape=(ventana, 1), name="seq_input")
    static_in = Input(shape=(3,), dtype="int32", name="static_input")  # bodega_enc, producto_enc, calif_enc

    # LSTM branch (small)
    x = layers.LSTM(units, return_sequences=False)(seq_in)
    x = layers.Dropout(dropout)(x)

    # Embedding branch for categorical statics
    # We'll split indices
    bodega_in = layers.Lambda(lambda z: z[:, 0])(static_in)
    producto_in = layers.Lambda(lambda z: z[:, 1])(static_in)
    calif_in = layers.Lambda(lambda z: z[:, 2])(static_in)

    # Sizes for embeddings: use min(n_unique, 50)
    n_bodegas = int(df["bodega_enc"].nunique())
    n_productos = int(df["producto_enc"].nunique())
    n_calif = int(df["calif_enc"].nunique())

    emb_b = layers.Embedding(input_dim=n_bodegas, output_dim=min(20, max(2, n_bodegas//10)), input_length=1)(bodega_in)
    emb_p = layers.Embedding(input_dim=n_productos, output_dim=min(10, max(2, n_productos//10)), input_length=1)(producto_in)
    emb_c = layers.Embedding(input_dim=n_calif, output_dim=2, input_length=1)(calif_in)

    # Flatten embeddings
    emb_b = layers.Flatten()(emb_b)
    emb_p = layers.Flatten()(emb_p)
    emb_c = layers.Flatten()(emb_c)

    emb_concat = layers.Concatenate()([emb_b, emb_p, emb_c])
    emb_dense = layers.Dense(32, activation="relu")(emb_concat)
    # Fusion
    fused = layers.Concatenate()([x, emb_dense])
    fused = layers.Dense(32, activation="relu")(fused)
    fused = layers.Dropout(dropout)(fused)

    # Output: horizon pasos (regresión)
    out = layers.Dense(horizonte, activation="linear")(fused)

    model = Model(inputs=[seq_in, static_in], outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss="mse", metrics=["mae"])
    return model


# In[35]:


# 7) Keras Tuner (minimalista)
tuner = kt.RandomSearch(
    build_two_stream_model,
    objective="val_mae",
    max_trials=max_tuner_trials,
    executions_per_trial=1,
    directory="lstm_tuner",
    project_name="two_stream_stock"
)


# In[36]:


# Nota: si las particiones val/test están muy pequeñas, reduce max_trials aún más.
# Ejecuta búsqueda (puede demorar; si prefieres, cambia epochs a 15 o max_trials a 4)
tuner.search([X_seq_train, X_static_train], y_train,
             validation_data=([X_seq_val, X_static_val], y_val),
             epochs=epochs,
             batch_size=batch_size,
             callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
             verbose=1)


# In[37]:


# 8) Mejor modelo y reentrenar con train+val
best_hp = tuner.get_best_hyperparameters(1)[0]
print("Mejores hiperparámetros:", best_hp.values)

# Paso 1: Encontrar el número óptimo de épocas usando train vs val
model_for_epochs = tuner.hypermodel.build(best_hp)
history_search = model_for_epochs.fit(
    [X_seq_train, X_static_train], y_train,
    validation_data=([X_seq_val, X_static_val], y_val),
    epochs=epochs,
    batch_size=batch_size,
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
    verbose=1
)

best_epoch = len(history_search.history['loss']) - 5  # Restar patience si se detuvo por early stopping
if best_epoch < 1: best_epoch = 1
print(f"Best epoch found: {best_epoch}")


# In[49]:


# Paso 2: Re-entrenar con train+val usando el número óptimo de épocas
best_model = tuner.hypermodel.build(best_hp)

X_seq_trainval = np.concatenate([X_seq_train, X_seq_val], axis=0)
X_static_trainval = np.concatenate([X_static_train, X_static_val], axis=0)
y_trainval = np.concatenate([y_train, y_val], axis=0)

history = best_model.fit(
    [X_seq_trainval, X_static_trainval], y_trainval,
    epochs=best_epoch,
    batch_size=batch_size,
    verbose=1
)


# In[39]:


# 9) Evaluación en test
pred_test = best_model.predict([X_seq_test, X_static_test])
# Invertir escala por producto: como los targets están escalados por producto, hay que invertir correctamente.
# Aquí aproximamos: para cada muestra en test, obtener su producto enc y usar su scaler.
def invert_scale(pred_scaled, X_static_test):
    # pred_scaled: (n_samples, horizonte)
    preds_inv = np.zeros_like(pred_scaled)
    for i in range(pred_scaled.shape[0]):
        prod_enc = int(X_static_test[i,1])  # producto_enc es la segunda columna del static
        prod_label = le_producto.inverse_transform([prod_enc])[0]
        s = scalers[prod_label]
        # s expects shape (-1,1). Invert each horizon separately.
        inv = s.inverse_transform(pred_scaled[i].reshape(-1,1)).flatten()
        preds_inv[i] = inv
    return preds_inv

def wmape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))

pred_test_inv = invert_scale(pred_test, X_static_test)
y_test_inv = invert_scale(y_test, X_static_test)

mae = mean_absolute_error(y_test_inv.flatten(), pred_test_inv.flatten())
wmape_val = wmape(y_test_inv.flatten(), pred_test_inv.flatten())

print("TEST MAE:", mae)
print("TEST WMAPE:", wmape_val)


# In[43]:


import matplotlib.pyplot as plt

def plot_training(history):
    """
    Recibe: history = objeto devuelto por model.fit()
    Muestra: curvas de entrenamiento y validación
    """

    hist = history.history
    keys = list(hist.keys())

    # Identificar métricas principales
    loss = hist['loss']
    val_loss = hist.get('val_loss', None)

    # Buscar métricas adicionales
    metricas = [k for k in keys if k not in ['loss','val_loss']]

    epochs = range(1, len(loss) + 1)

    # ----- GRÁFICA 1: LOSS -----
    plt.figure(figsize=(8,5))
    plt.plot(epochs, loss, label='loss')
    if val_loss is not None:
        plt.plot(epochs, val_loss, label='val_loss')
    plt.title("Curva de pérdida durante el entrenamiento")
    plt.xlabel("Épocas")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    # ----- GRÁFICA 2+: MÉTRICAS -----
    for m in metricas:
        if "val_" not in m:
            plt.figure(figsize=(8,5))
            plt.plot(epochs, hist[m], label=m)

            val_m = hist.get("val_" + m)
            if val_m is not None:
                plt.plot(epochs, val_m, label="val_" + m)

            plt.title(f"Curva de {m}")
            plt.xlabel("Épocas")
            plt.ylabel(m)
            plt.legend()
            plt.grid(True)
            plt.show()


# In[51]:


history = best_model.fit(
    [X_seq_train, X_static_train], y_train,
    validation_data=([X_seq_val, X_static_val], y_val),
    epochs=epochs,
    batch_size=batch_size,
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
    verbose=1
)


# In[52]:


plot_training(history)


# In[53]:


import numpy as np

def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred)**2))

def mase(y_true, y_pred, seasonal_period=1):
    """
    MASE = MAE_model / MAE_naive
    El naive es: y_t - y_(t-seasonal_period)
    Para series cortas mensuales sin estacionalidad clara deja seasonal_period=1.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # MAE del modelo
    mae_model = mae(y_true, y_pred)

    # MAE del naive
    naive_errors = np.abs(y_true[seasonal_period:] - y_true[:-seasonal_period])
    mae_naive = np.mean(naive_errors)

    return mae_model / (mae_naive + 1e-8)


def evaluar_modelo(y_true, y_pred):
    """
    Imprime MAE, RMSE y MASE de forma limpia.
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    resultado = {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MASE": mase(y_true, y_pred)
    }

    print("\n===== RESULTADOS DEL MODELO =====")
    for k, v in resultado.items():
        print(f"{k}: {v:.4f}")

    return resultado


# In[56]:


y_pred = best_model.predict([X_seq_test, X_static_test])


# In[57]:


evaluar_modelo(y_test, y_pred)


# In[58]:


import matplotlib.pyplot as plt
import numpy as np

def plot_pred_vs_real(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    plt.figure(figsize=(10,5))
    plt.plot(y_true, label="Real", linewidth=2)
    plt.plot(y_pred, label="Predicción", linestyle="--")
    plt.title("Predicciones vs Valores Reales")
    plt.xlabel("Mes")
    plt.ylabel("Stock solicitado")
    plt.grid(True)
    plt.legend()
    plt.show()


# In[59]:


def plot_errors(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    errores = y_pred - y_true

    plt.figure(figsize=(10,5))
    plt.plot(errores, marker="o")
    plt.axhline(0, color="black", linewidth=1)
    plt.title("Error por Mes (Predicción - Real)")
    plt.xlabel("Mes")
    plt.ylabel("Error")
    plt.grid(True)
    plt.show()


# In[60]:


def plot_error_hist(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    errores = y_pred - y_true

    plt.figure(figsize=(8,5))
    plt.hist(errores, bins=10, edgecolor='black')
    plt.title("Histograma de Errores")
    plt.xlabel("Error (Pred - Real)")
    plt.ylabel("Frecuencia")
    plt.grid(True)
    plt.show()


# In[63]:


plot_pred_vs_real(y_test, y_pred)
plot_errors(y_test, y_pred)
plot_error_hist(y_test, y_pred)

