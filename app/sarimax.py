import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

# =====================
# PARAMÈTRES
# =====================
years = [2023, 2024]
future_year = 2025
prediction_end = '2025-02-28'

# =====================
# CHARGEMENT ET FUSION
# =====================
dfs = []
for year in years + [future_year]:
    file_path = f'./data/conso_mix_RTE_temp_{year}.csv'
    df = pd.read_csv(file_path)
    df['Datetime'] = pd.to_datetime(df['Journee'] + ' ' + df['Heures'], dayfirst=True)
    df.set_index('Datetime', inplace=True)
    dfs.append(df)

df_full = pd.concat(dfs).sort_index()

# =====================
# SÉRIE ET EXOGÈNES
# =====================
df_full = df_full[['Consommation', 'PrevisionJ-1', 'TMoy', 'TEcartType']]
df_full = df_full.asfreq('15min').resample('h').mean()
df_full.index.freq = 'h'

# Séparer en données d'entraînement (jusqu'à fin 2024) et prédiction (janv-fév 2025)
train = df_full[df_full.index < '2025-01-01']
future = df_full[(df_full.index >= '2025-01-01') & (df_full.index <= prediction_end)]

# =====================
# CLEAN
# =====================
train_clean = train.dropna()
y_train = train_clean['Consommation']
X_train = train_clean[['PrevisionJ-1', 'TMoy', 'TEcartType']]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_future_scaled = scaler.transform(X_future)

X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_future = pd.DataFrame(X_future_scaled, columns=X_future.columns, index=X_future.index)

# =====================
# ENTRAINEMENT SARIMAX
# =====================
model = SARIMAX(y_train,
                exog=X_train,
                order=(1,1,1),
                seasonal_order=(1,1,1,24),
                enforce_stationarity=False,
                enforce_invertibility=False)

results = model.fit(disp=False, maxiter=200)

# =====================
# PREDICTION
# =====================
# Nettoyer les données futures
X_future = future[['PrevisionJ-1', 'TMoy', 'TEcartType']].dropna()
pred_index = X_future.index

forecast = results.get_forecast(steps=len(X_future), exog=X_future)
pred_mean = forecast.predicted_mean
pred_ci = forecast.conf_int()

# =====================
# ÉVALUATION (si vraies données disponibles)
# =====================
y_true = future['Consommation'].reindex(pred_index).dropna()
if not y_true.empty:
    rmse = np.sqrt(mean_squared_error(y_true, pred_mean.reindex(y_true.index)))
    print(f"✅ RMSE sur Janv-Fév 2025 : {rmse:.2f}")
else:
    print("ℹ️ Données réelles de consommation indisponibles pour la période prédite.")

# =====================
# GRAPHIQUE : Prévision vs Réalité
# =====================
plt.figure(figsize=(15,6))
plt.plot(y_true, label='Consommation Réelle', color='black', linewidth=2)
plt.plot(pred_mean, label='Prévision SARIMAX', color='blue', linestyle='--')
plt.fill_between(pred_ci.index,
                 pred_ci.iloc[:, 0],
                 pred_ci.iloc[:, 1],
                 color='blue', alpha=0.2, label='Intervalle de confiance')
plt.title("Prévision de la consommation - Janv-Fév 2025")
plt.xlabel("Date")
plt.ylabel("Consommation (MW)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
