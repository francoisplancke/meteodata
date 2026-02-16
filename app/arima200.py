import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
import pickle
import os

years = [2023, 2024]

for year in years:
    print(f'Year: {year}')
    file_path = f'./data/conso_mix_RTE_temp_{year}.csv'
    model_file_path = f'./models/arima_2_0_0_{year}.pkl'

    # Vérifier si le modèle existe déjà
    if os.path.exists(model_file_path):
        # Charger le modèle depuis le fichier
        with open(model_file_path, 'rb') as file:
            modele_fit = pickle.load(file)
        print(f"Modèle pour l'année {year} chargé depuis le fichier.")
    else:    
        df = pd.read_csv(file_path)

        # Fusionner manuellement les colonnes Journee et Heures
        df["DateTime"] = pd.to_datetime(df["Journee"] + " " + df["Heures"], dayfirst=True)

        # Trier et mettre en index
        df.sort_values("DateTime", inplace=True)
        df.set_index("DateTime", inplace=True)

        # Renommer la colonne combinée
        # df.rename(columns={"Date_Heures": "Datetime"}, inplace=True)

        # Travailler uniquement sur la consommation
        serie = df["Consommation"].astype(float)

        
        # Afficher la série
        plt.figure(figsize=(10, 4))
        plt.plot(serie, label="Consommation")
        plt.title("Consommation électrique en 2023")
        plt.xlabel("Temps")
        plt.ylabel("MW")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        # Construire le modèle ARIMA(p, d, q)
        # Ici, on prend un modèle simple ARIMA(3,1,2) à affiner selon AIC ou BIC plus tard
        modele = ARIMA(serie, order=(2, 0, 0))
        modele_fit = modele.fit()
        # Sauvegarder le modèle dans un fichier
        os.makedirs('./models', exist_ok=True)
        with open(model_file_path, 'wb') as file:
            pickle.dump(modele_fit, file)
        print(f"Modèle pour l'année {year} sauvegardé dans {model_file_path}")

    # Afficher un résumé
    print(modele_fit.summary())

    # Prédiction des prochaines valeurs
    # Ici, on prédit les 96 prochaines valeurs (soit 1 journée si quart d'heure)
    n_steps = 96
    pred = modele_fit.forecast(steps=n_steps)

    # Afficher les prédictions
    plt.figure(figsize=(10, 4))
    plt.plot(serie[-96:], label="Derniers points réels")
    plt.plot(pred, label="Prévisions", color="red")
    plt.title("Prévision de la consommation (prochaine journée)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()