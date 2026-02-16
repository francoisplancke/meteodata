import angr
import angrutils

# Charger le binaire dans Angr
project = angr.Project("./ex1.exe", auto_load_libs=False)

# Analyse CFGEmulated
print("[INFO] Analyse CFG en cours...")
cfg = project.analyses.CFGEmulated()

# Analyse Identifier
print("[INFO] Analyse Identifier en cours...")
identifier = project.analyses.Identifier()

# Afficher les principales caractéristiques des fonctions présentes dans le binaire
print("[INFO] Caractéristiques des fonctions détectées dans le binaire :\n")
for func_addr, func in project.kb.functions.items():
    print(f"Adresse : 0x{func_addr:x}")
    print(f"Nom : {func.name}")
    print(f"Taille : {func.size} octets")
    print(f"Nombre de blocs : {len(func.blocks)}")
    print(f"Est une fonction PLT : {func.is_plt}")
    print(f"Est une fonction simulée : {func.is_simprocedure}")
    print("-" * 40)

# Utiliser angrutils pour afficher le Control Flow Graph de la fonction main
main_function = project.kb.functions['main']
print("[INFO] Affichage du Control Flow Graph de la fonction main...")
cfg_plot = angrutils.plot_cfg(cfg, main_function.addr, asmin_address=main_function.addr, asmax_address=main_function.addr + main_function.size)
cfg_plot.render().view()