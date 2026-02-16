import pandas as pd
import matplotlib.pyplot as plt
import pmdarima as pm
from pmdarima.arima import AutoARIMA
from sklearn.metrics import mean_absolute_error
import pickle
import os
import numpy as np

years = [2023, 2024]

for year in years:
    print(f'Year: {year}')
    file_path = f'./data/conso_mix_RTE_temp_{year}.csv'
    model_file_path = f'./models/sliding7_arima_2_0_0_{year}.pkl'

    # Vérifier si le modèle existe déjà
    if os.path.exists(model_file_path):
        # Charger le modèle depuis le fichier
        with open(model_file_path, 'rb') as file:
            modele_fit = pickle.load(file)
        print(f"Modèle pour l'année {year} chargé depuis le fichier {model_file_path}")
    else:    
        df = pd.read_csv(file_path, dayfirst=True)
        # Combine 'Journee' et 'Heures' manuellement
        df['datetime'] = pd.to_datetime(
            df['Journee'] + ' ' + df['Heures'],
            dayfirst=True,
            format="%d/%m/%Y %H:%M"
        )
        df = df.set_index('datetime').drop(columns=['Journee', 'Heures'])

        # Configuration de la fenêtre glissante
        y = df["Consommation"].asfreq("15min")  # Fréquence 15 minutes
        step_size = 24 * 4  # Avance d'un jour (96 intervalles de 15 min)
        window_size = 7 * 24 * 4  # 7 jours (672 points)

        # 3. Auto-ARIMA initial pour déterminer l'ordre optimal (une seule fois)
        initial_model = pm.auto_arima(
            y.iloc[:window_size],
            seasonal=True,
            m=96,  # Saisonnalité quotidienne (96 * 15min = 24h)
            stepwise=True,
            suppress_warnings=True,
            max_order=5,
            n_jobs=-1
        )

        # 4. Réutilisation de l'ordre optimal pour toutes les fenêtres
        order = initial_model.order
        seasonal_order = initial_model.seasonal_order

        # 5. Configuration du rolling forecast avec modèle pré-entraîné
        modele = pm.arima.ARIMA(
            order=order,
            seasonal_order=seasonal_order,
            suppress_warnings=True
        )

        # Afficher un résumé
        ar_coefs = [m.arparams()[0] for m in models]
        ma_coefs = [m.maparams()[0] for m in models]

        plt.figure(figsize=(10, 4))
        plt.plot(ar_coefs, label='AR(1)')
        plt.plot(ma_coefs, label='MA(1)')
        plt.title('Évolution des coefficients AR/MA sur les fenêtres')
        plt.xlabel('Index de la fenêtre')
        plt.ylabel('Valeur du coefficient')
        plt.legend()

        # Sauvegarder le modèle dans un fichier
        os.makedirs('./models', exist_ok=True)
        with open(model_file_path, 'wb') as file:
            pickle.dump(modele, file)
        print(f"Modèle pour l'année {year} sauvegardé dans {model_file_path}")

        cv = TimeSeriesSplit(
            n_splits=len(y) // step_size - window_size,
            max_train_size=window_size
        )

        # Exécution parallélisée des prédictions
        preds = cv.update(y, model=modele, parallel=True, n_jobs=-1)

        # Evaluation
        true_values = y.iloc[window_size + len(preds) : len(y)]
        mae = mean_absolute_error(true_values, preds)
        print(f"MAE sur les prédictions : {mae:.2f}")

        # 8. Prévision de la prochaine journée avec le dernier modèle entraîné
        last_window = y.iloc[-window_size:]  # Dernières 7 jours de données
        modele.fit(last_window)  # Réentraînement final sur la dernière fenêtre

        n_steps = 96  # 24h * 4 créneaux/h
        forecast_dates = pd.date_range(  # Génération des dates futures
            start=y.index[-1] + pd.Timedelta(minutes=15), 
            periods=n_steps, 
            freq="15T"
        )

        forecast = modele.predict(
            n_periods=n_steps,
            return_conf_int=False
        )

        # 9. Visualisation ciblée
        plt.figure(figsize=(12, 5))

        # Dernière journée réelle
        plt.plot(
            y.iloc[-n_steps:].index, 
            y.iloc[-n_steps:].values, 
            label="Consommation réelle (dernière journée)",
            marker='o',
            markersize=3,
            linestyle='-'
        )

        # Prévisions pour la prochaine journée
        plt.plot(
            forecast_dates, 
            forecast, 
            label="Prévisions ARIMA (prochaine journée)",
            color="red",
            linestyle='--',
            marker='x'
        )

        plt.title("Prévision horaire de la consommation sur 24 heures", fontsize=14)
        plt.xlabel("Date et Heure", fontsize=12)
        plt.ylabel("Consommation (MW)", fontsize=12)
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()

        # Sauvegarde du graphe
        plt.savefig("prevision_journaliere.png", dpi=300)
        plt.show()
