"""Annule un redémarrage par erreur (--depart) du protocole Elo : remet la population archivée et nettoie la base.
Usage (dans ~/Projets/Yavalath, run arrêté) : python restaurer_elo.py AI/elo/population_AAAAMMJJ_HHMM.pt"""
import os, shutil, sqlite3, sys, datetime, torch
archive = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else "AI/elo.db"
dossier = os.path.dirname(archive)
d = torch.load(archive, weights_only=False)
nums = [j["numero"] for j in d["joueurs"]]
dernier = max(nums)
horo = f"{datetime.datetime.now():%Y%m%d_%H%M}"
shutil.copy(base, base.replace(".db", f"_avant_restauration_{horo}.db"))
db = sqlite3.connect(base)
g_arch = d["generation"]
rowid_max = db.execute("SELECT MAX(rowid) FROM generations WHERE generation = ?", (g_arch,)).fetchone()[0]
n_cl = db.execute("DELETE FROM classement WHERE numero > ?", (dernier,)).rowcount
n_lec = db.execute("DELETE FROM lectures WHERE numero > ?", (dernier,)).rowcount
n_gen = db.execute("DELETE FROM generations WHERE rowid > ?", (rowid_max,)).rowcount if rowid_max else 0
n_j = db.execute("DELETE FROM joueurs WHERE numero > ?", (dernier,)).rowcount
n_v = db.execute(f"UPDATE joueurs SET deces = NULL WHERE deces = -1 AND numero IN ({','.join('?'*len(nums))})", nums).rowcount
db.commit(); db.close()
actuelle = os.path.join(dossier, "population.pt")
if os.path.exists(actuelle):
    os.replace(actuelle, os.path.join(dossier, f"population_erreur_{horo}.pt"))
shutil.copy(archive, actuelle)
print(f"Population de la génération {g_arch} remise ({len(nums)} joueurs). Base : {n_j} joueurs, {n_cl} lignes de classement, "
      f"{n_gen} générations, {n_lec} lectures du redémarrage supprimés ; {n_v} joueurs ramenés en vie. Copie de la base avant : *_avant_restauration_{horo}.db")
