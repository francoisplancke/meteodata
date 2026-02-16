import pandas as pd

# Chemin vers le fichier CSV d'entrée
input_file_path = './data/temperature-quotidienne-departementale.csv'

# Lire le fichier CSV
data = pd.read_csv(input_file_path, delimiter=';')

# Convertir la colonne 'Date' en type datetime
data['Date'] = pd.to_datetime(data['Date'])

# Filtrer les données pour les années 2023, 2024 et 2025
years = [2023, 2024, 2025]

for year in years:
    # Filtrer les données pour l'année en cours
    year_data = data[data['Date'].dt.year == year]

    # Grouper par date et calculer les températures min, max et moyenne pour chaque jour
    daily_summary = year_data.groupby('Date').agg(
        TMin=('TMin (°C)', 'min'),
        TMax=('TMax (°C)', 'max'),
        TMoy=('TMoy (°C)', 'mean'),
        TEcartType=('TMoy (°C)', 'std')         
    ).reset_index()

    # Arrondir la colonne TMoy à une décimale
    daily_summary['TMoy'] = daily_summary['TMoy'].round(1)
    daily_summary['TEcartType'] = daily_summary['TEcartType'].round(1)

    # Chemin vers le fichier CSV de sortie pour l'année en cours
    output_file_path = f'./data/temperatures_{year}.csv'

    # Sauvegarder le DataFrame dans un fichier CSV
    daily_summary.to_csv(output_file_path, index=False)

    print(f"Le fichier pour l'année {year} a été sauvegardé sous le nom : {output_file_path}")

for year in years:
    # Chemin vers les fichiers CSV d'entrée
    conso_file_path = './data/conso_mix_RTE_'+str(year)+'_patched.csv'
    temp_file_path = f'./data/temperatures_{year}.csv'

    # Lire le fichier CSV des consommations RTE
    conso_data = pd.read_csv(conso_file_path, delimiter=',', encoding='ISO-8859-1')

    # Lire le fichier CSV des températures
    temp_data = pd.read_csv(temp_file_path, delimiter=',')

    # Convertir les colonnes de date en type datetime
    conso_data['Date'] = pd.to_datetime(conso_data['Journee'], format='%d/%m/%Y')
    temp_data['Date'] = pd.to_datetime(temp_data['Date'])

    # Fusionner les deux DataFrames sur la colonne de date
    merged_data = pd.merge(conso_data, temp_data, on='Date', how='left')

    # Chemin vers le fichier CSV de sortie
    output_file_path = f'./data/conso_mix_RTE_temp_{year}.csv'

    # Sauvegarder le DataFrame fusionné dans un fichier CSV
    merged_data.to_csv(output_file_path, index=False)

    print(f"Le fichier fusionné a été sauvegardé sous le nom : {output_file_path}")