import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error
import warnings
from tbats import TBATS
from prophet import Prophet

warnings.filterwarnings("ignore", category=UserWarning)
years = [2023, 2024, 2324]

# Charger les données 2025 (3 mois)
df_2025 = pd.read_csv('./data/conso_mix_RTE_temp_2025.csv')
df_2025.dropna(subset=['Journee', 'Heures', 'PrevisionJ-1', 'Consommation'], inplace=True)
df_2025['Datetime'] = pd.to_datetime(df_2025['Journee'] + ' ' + df_2025['Heures'], dayfirst=True)
df_2025.set_index('Datetime', inplace=True)

# Séries utiles
conso_2025 = df_2025['Consommation'].asfreq('15min').resample('h').mean()
prevJ1_2025 = df_2025['PrevisionJ-1'].asfreq('15min').resample('h').mean()
conso_2025.index.freq = 'h'
prevJ1_2025.index.freq = 'h'


def main():
    for year in years:
        print(f'Year: {year}')
        file_path = f'./data/conso_mix_RTE_temp_{year}.csv'

        # 1. Charger les données
        df = pd.read_csv(file_path)
        df.dropna(subset=['Journee', 'Heures', 'PrevisionJ-1', 'Consommation'], inplace=True)  # optionnel
        df['Datetime'] = pd.to_datetime(df['Journee'] + ' ' + df['Heures'], dayfirst=True)
        df.set_index('Datetime', inplace=True)

        # 2. Séries utiles
        conso = df['Consommation'].asfreq('15min').resample('h').mean()
        prevJ1 = df['PrevisionJ-1'].asfreq('15min').resample('h').mean()
        conso.index.freq = 'h'
        prevJ1.index.freq = 'h' 

        # 3. Split
        train_size = int(len(conso) * 0.8)
        train_conso, test_conso = conso[:train_size], conso[train_size:]
        train_prevJ1, test_prevJ1 = prevJ1[:train_size], prevJ1[train_size:]

        # -----------------------------------------
        # MODELE 1 : ARIMA (sans saisonnalité, sans exogène)
        model_file_path = f'./models/arima_{year}.pkl'
        if os.path.exists(model_file_path):
            # Charger le modèle depuis le fichier
            # with open(model_file_path, 'rb') as file:
            #    modele_fit = pickle.load(file)
            print(f"Chargement de {model_file_path}")
        else:    
            print(f"Calcul de arima pour {year}")
            arima_model = SARIMAX(train_conso, order=(2,1,2), seasonal_order=(0,0,0,0))
            arima_result = arima_model.fit()
            arima_pred = arima_result.predict(start=test_conso.index[0], end=test_conso.index[-1])
            with open(model_file_path, 'wb') as file:
                pickle.dump(arima_result, file)
            print(f"{model_file_path} sauvegardé")

        # -----------------------------------------
        # MODELE 2 : SARIMA (saisonnalité, pas d’exogène)
        model_file_path = f'./models/sarima_{year}.pkl'
        if os.path.exists(model_file_path):
            # Charger le modèle depuis le fichier
            #with open(model_file_path, 'rb') as file:
            #    modele_fit = pickle.load(file)
            print(f"Chargement de {model_file_path}")
        else:    
            print(f"Calcul de sarima pour {year}")
            sarima_model = SARIMAX(train_conso, order=(1,1,1), seasonal_order=(1,1,1,24))
            sarima_result = sarima_model.fit()
            sarima_pred = sarima_result.predict(start=test_conso.index[0], end=test_conso.index[-1])
            with open(model_file_path, 'wb') as file:
                pickle.dump(sarima_result, file)
            print(f"{model_file_path} sauvegardé")

        # -----------------------------------------
        # MODELE 3 : SARIMAX (saisonnalité + exogène)
        model_file_path = f'./models/sarimax_{year}.pkl'
        if os.path.exists(model_file_path):
            # Charger le modèle depuis le fichier
            # with open(model_file_path, 'rb') as file:
            #    modele_fit = pickle.load(file)
            print(f"Chargement de {model_file_path}")
        else:    
            print(f"Calcul de sarimax pour {year}")
            # Nettoyage
            # Concaténer consommation avec exogènes météos
            train_df = pd.concat([train_conso, df['TMoy'], df['TMin'], df['TMax']], axis=1).dropna()
            test_df = pd.concat([test_conso, df['TMoy'], df['TMin'], df['TMax']], axis=1).dropna()

            # Colonnes
            train_conso_clean = train_df.iloc[:, 0]
            train_exog_clean = train_df.iloc[:, 1:]
            test_conso_clean = test_df.iloc[:, 0]
            test_exog_clean = test_df.iloc[:, 1:]
            # SARIMAX
            sarimax_model = SARIMAX(train_conso_clean, exog=train_exog_clean, order=(1,1,1), seasonal_order=(1,1,1,24))
            sarimax_result = sarimax_model.fit()
            n_train = len(train_conso_clean)
            n_test = len(test_conso_clean)
            with open(model_file_path, 'wb') as file:
                pickle.dump(sarimax_result, file)
            print(f"{model_file_path} sauvegardé")

            sarimax_pred = sarimax_result.predict( start=test_conso_clean.index[0], end=test_conso_clean.index[-1], exog=test_exog_clean )
            
        # -----------------------------------------
        # MODELE 4 : TBATS (double saisonnalité)
        model_file_path = f'./models/tbats_{year}.pkl'
        if os.path.exists(model_file_path):
            # Charger le modèle depuis le fichier
            # with open(model_file_path, 'rb') as file:
            #    modele_fit = pickle.load(file)
            print(f"Chargement de {model_file_path}")
        else:    
            print(f"Calcul de tbats pour {year}")
            # Entraînement TBATS avec deux saisons : journalière (24h) et hebdomadaire (24*7=168h)
            train_conso = train_conso.dropna()
            estimator = TBATS(seasonal_periods=[24, 168])
            tbats_model = estimator.fit(train_conso)
            with open(model_file_path, 'wb') as file:
                pickle.dump(tbats_model, file)
            print(f"{model_file_path} sauvegardé")        

        # -----------------------------------------
        # MODELE 5 : Prophet (Facebook)
        model_file_path = f'./models/prophet_{year}.pkl'
        if os.path.exists(model_file_path):
            print(f"Chargement de {model_file_path}")
        else:
            print(f"Calcul de prophet pour {year}")
            prophet_df = train_conso.reset_index().dropna()
            prophet_df.columns = ['ds', 'y']
            
            prophet_model = Prophet(daily_seasonality=True, weekly_seasonality=True)
            prophet_model.fit(prophet_df)
            
            with open(model_file_path, 'wb') as file:
                pickle.dump(prophet_model, file)
            print(f"{model_file_path} sauvegardé")

        # -----------------------------------------
        # MODELE 6 : Prophet avec variables exogènes (TMoy, TMin, TMax)
        model_file_path = f'./models/prophetTemp_{year}.pkl'
        if os.path.exists(model_file_path):
            print(f"Chargement de {model_file_path}")
        else:
            print(f"Calcul de prophet pour {year}")
            
            # Charger les données météo
            prophet_df = df[['Consommation', 'TMoy', 'TMin', 'TMax']].resample('h').mean().dropna()
            prophet_df = prophet_df.reset_index()
            prophet_df.columns = ['ds', 'y', 'TMoy', 'TMin', 'TMax']

            # Initialiser le modèle
            prophet_model = Prophet(daily_seasonality=True, weekly_seasonality=True)
            prophet_model.add_regressor('TMoy')
            prophet_model.add_regressor('TMin')
            prophet_model.add_regressor('TMax')

            # Entraîner
            prophet_model.fit(prophet_df)

            # Sauvegarde
            with open(model_file_path, 'wb') as file:
                pickle.dump(prophet_model, file)
            print(f"{model_file_path} sauvegardé")


    print("\n### ÉVALUATION DES MODÈLES SUR 2025 ###")

    results_2025 = {}

    for year in years:
        print(f"\n--- Évaluation des modèles entraînés sur {year} ---")
        
        try:
            # Préparation des données de 2025
            df_2025 = pd.read_csv('./data/conso_mix_RTE_temp_2025.csv')
            df_2025.dropna(subset=['Journee', 'Heures', 'Consommation', 'TMoy', 'TMin', 'TMax', 'PrevisionJ-1'], inplace=True)
            df_2025['Datetime'] = pd.to_datetime(df_2025['Journee'] + ' ' + df_2025['Heures'], dayfirst=True)
            df_2025.set_index('Datetime', inplace=True)

            conso_2025 = df_2025['Consommation'].asfreq('15min').resample('h').mean()
            prevJ1_2025 = df_2025['PrevisionJ-1'].asfreq('15min').resample('h').mean()
            exog_2025 = df_2025[['TMoy', 'TMin', 'TMax']].asfreq('15min').resample('h').mean()

            # Nettoyage
            df_2025_clean = pd.concat([conso_2025, prevJ1_2025, exog_2025], axis=1).dropna()
            conso_2025_clean = df_2025_clean.iloc[:, 0]
            prevJ1_2025_clean = df_2025_clean.iloc[:, 1]
            exog_2025_clean = df_2025_clean.iloc[:, 2:]

            steps = len(conso_2025_clean)

            # ----- ARIMA -----
            with open(f'./models/arima_{year}.pkl', 'rb') as file:
                arima_model = pickle.load(file)

            pred_arima = arima_model.forecast(steps=steps)
            pred_arima.index = conso_2025_clean.index
            rmse_arima = np.sqrt(mean_squared_error(conso_2025_clean, pred_arima))
            print(f"RMSE 2025 (ARIMA {year}): {rmse_arima:.2f}")

            # ----- SARIMA -----
            with open(f'./models/sarima_{year}.pkl', 'rb') as file:
                sarima_model = pickle.load(file)

            pred_sarima = sarima_model.forecast(steps=steps)
            pred_sarima.index = conso_2025_clean.index
            rmse_sarima = np.sqrt(mean_squared_error(conso_2025_clean, pred_sarima))
            print(f"RMSE 2025 (SARIMA {year}): {rmse_sarima:.2f}")

            # ----- SARIMAX -----
            with open(f'./models/sarimax_{year}.pkl', 'rb') as file:
                sarimax_model = pickle.load(file)

            pred_sarimax = sarimax_model.forecast(steps=steps, exog=exog_2025_clean)
            pred_sarimax.index = conso_2025_clean.index
            rmse_sarimax = np.sqrt(mean_squared_error(conso_2025_clean, pred_sarimax))
            print(f"RMSE 2025 (SARIMAX {year}): {rmse_sarimax:.2f}")
            
            # ----- TBATS -----
            with open(f'./models/tbats_{year}.pkl', 'rb') as file:
                tbats_model = pickle.load(file)
            steps = len(conso_2025_hourly)
            pred_tbats = tbats_model.forecast(steps=steps)
            pred_tbats = pd.Series(pred_tbats, index=conso_2025_hourly.index)
            rmse_tbats = np.sqrt(mean_squared_error(conso_2025_hourly, tbats_forecast))
            
            # ----- Prophet -----
            with open(f'./models/prophet_{year}.pkl', 'rb') as file:
                prophet_model = pickle.load(file)

            future = pd.DataFrame({'ds': conso_2025_clean.index})
            forecast_prophet = prophet_model.predict(future)
            pred_prophet = forecast_prophet['yhat']
            pred_prophet.index = conso_2025_clean.index
            rmse_prophet = np.sqrt(mean_squared_error(conso_2025_clean, pred_prophet))
            print(f"RMSE 2025 (Prophet {year}): {rmse_prophet:.2f}")            

            # ----- Prophet with T° -----
            with open(f'./models/prophetTemp_{year}.pkl', 'rb') as file:
                prophet_modeltemp = pickle.load(file)

            # Préparation des features d'exogènes pour 2025
            future = pd.DataFrame({
                'ds': conso_2025_clean.index,
                'TMoy': exog_2025_clean['TMoy'].values,
                'TMin': exog_2025_clean['TMin'].values,
                'TMax': exog_2025_clean['TMax'].values
            })

            forecast_prophet = prophettemp_model.predict(future)
            pred_prophettemp = forecast_prophet['yhat']
            pred_prophettemp.index = conso_2025_clean.index

            rmse_prophettemp = np.sqrt(mean_squared_error(conso_2025_clean, pred_prophettemp))
            print(f"RMSE 2025 (Prophet with t° {year}): {rmse_prophettemp:.2f}")

            # Enregistrement des résultats
            results_2025[year] = {
                "ARIMA": (conso_2025_clean, pred_arima, rmse_arima),
                "SARIMA": (conso_2025_clean, pred_sarima, rmse_sarima),
                "SARIMAX": (conso_2025_clean, pred_sarimax, rmse_sarimax),
                "TBATS": (conso_2025_clean, pred_tbats, rmse_tbats),
                "PROPHET": (conso_2025_clean, pred_prophet, rmse_prophet),
                "PROPHETTEMP": (conso_2025_clean, pred_prophettemp, rmse_prophettemp)
            }

            # Tracé pour les modèles
            for model_name, (real, pred, rmse) in results_2025[year].items():
                plt.figure(figsize=(14, 5))
                plt.plot(real, label='Consommation réelle 2025', linewidth=2)
                plt.plot(pred, label=f'{model_name} {year} (RMSE: {rmse:.1f})')
                plt.title(f"Prévision consommation 2025 avec modèle {model_name} entraîné sur {year}")
                plt.legend()
                plt.tight_layout()
                plt.show()

        except Exception as e:
            print(f"Erreur lors de l'évaluation des modèles pour {year} : {e}")


if __name__ == "__main__":
    main()    
