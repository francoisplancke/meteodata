import pandas as pd

# Chemin vers le fichier CSV
file_path = './data/conso_mix_RTE_2025.csv'

# Liste pour stocker les lignes modifiées
modified_rows = []
current_date = None

# Lire le fichier CSV avec l'encodage approprié et le bon délimiteur
data = pd.read_csv(file_path, encoding='latin-1', sep='\t', on_bad_lines='warn')

# Lire le fichier CSV ligne par ligne
count = 0
with open(file_path, 'r', encoding='latin-1') as file:
    for line in file:
        line = line.strip()

        if line.startswith("Journée du "):
            # Mémoriser la date qui suit "Journée du "
            current_date = line.split(' ')[2]
        elif line.startswith("Heures"):
            # Ignorer la ligne qui commence par "Heures"
            continue
        elif line.startswith("Heures") or line.startswith("RTE"):
            # Ignorer les lignes qui commencent par "Heures" ou "RTE"
            continue
        elif line == "":
            # Ignorer les lignes vides
            continue
        elif not line.split('\t')[0].count(':') == 1:
            # Afficher la ligne si elle ne commence pas par une heure au format "99:99"
            print(f"Unexpected : {line}")
        else:
            # Ajouter la date en première colonne, puis les données de la ligne courante
            modified_line = f"{current_date}\t{line}"
            modified_rows.append(modified_line)
            count += 1

# Convertir les lignes modifiées en un DataFrame
columns = ["Journée", "Heures", "PrévisionJ-1", "PrévisionJ", "Consommation"]
df = pd.DataFrame([row.split('\t') for row in modified_rows], columns=columns)

# Chemin vers le fichier CSV de sortie
file_path = './data/conso_mix_RTE_2025_patched.csv'

# Sauvegarder le DataFrame dans un fichier CSV
df.to_csv(file_path, index=False)

print(f"Le fichier modifié a été sauvegardé, "+str(count)+" lignes ajoutées")