"""Fait passer la population du réseau lignes (AI/elo_lignes) au réseau lignes v2 (AI/elo_lignes2).

Chaque réseau est converti par depuis_lignes : il joue exactement comme avant (même coup dans chaque position),
mais il voit maintenant ses deux adversaires séparément, les pions des éliminés et le voyant duel / trio.
Les notes Elo sont gardées ; l'âge des réseaux repart à 0 pour que leur note se recale vite (gain 1, puis 1/2...)
si le changement de règles (réflexes retirés) les fait chuter. Les Experts gardent leur âge : l'échelle reste stable.
La population d'origine n'est pas modifiée. La nouvelle commence à la génération 0, avec sa propre base.

Lancement : python migrer_lignes2.py [--sigma variable] [--reflexes non]
Puis :      python protocole_ELO.py --modele lignes2 --generations 1
"""
import argparse
import datetime
import os

import torch

import protocole_ELO as P
from modele_lignes import YavalathLignes
from modele_lignes2 import depuis_lignes

SOURCE = "AI/elo_lignes/population.pt"


def migrer(source, sigma, reflexes):
    d = torch.load(source)
    if d.get("modele") != "lignes":
        raise SystemExit(f"{source} contient une population du modèle {d.get('modele')}, pas lignes.")
    P.choisir_modele("lignes2")
    if os.path.exists(P.FICHIER_ETAT) or os.path.exists(P.FICHIER_DB):
        raise SystemExit(f"{P.FICHIER_ETAT} ou {P.FICHIER_DB} existe déjà : rien n'est écrasé.")
    joueurs = []
    for j in d["joueurs"]:
        j = dict(j)
        if j["poids"] is not None:
            ancien = YavalathLignes(); ancien.load_state_dict(j["poids"])
            j["poids"] = depuis_lignes(ancien).state_dict()
            j["age"] = 0
        j["parents"] = f"lignes g{d['generation']} : {j['parents']}"
        j["naissance"] = 0
        joueurs.append(j)
    os.makedirs(P.DOSSIER, exist_ok=True)
    torch.save({"modele": "lignes2", "generation": 0, "compteur": d["compteur"], "sigma": sigma,
                "reflexes": reflexes, "joueurs": joueurs, "origine": f"{source}, génération {d['generation']}, "
                f"migrée le {datetime.datetime.now():%Y-%m-%d %H:%M}"}, P.FICHIER_ETAT)
    # la base : les joueurs, et leur classement de départ (génération 0) pour le tableau de bord
    etat = P.charger_etat()
    db = P.ouvrir_db(P.FICHIER_DB)
    for p in etat["population"]:
        P.inscrire(db, p)
    classement = sorted(etat["population"], key=lambda p: p.elo, reverse=True)
    db.executemany("INSERT INTO classement VALUES (?, ?, ?, ?, ?, ?)",
                   [(0, p.numero, round(p.elo, 1), r, p.age, p.parties) for r, p in enumerate(classement, start=1)])
    db.commit(); db.close()
    nb_ia = sum(j["poids"] is not None for j in joueurs)
    print(f"{nb_ia} réseaux et {len(joueurs) - nb_ia} Experts migrés de {source} (génération {d['generation']})")
    print(f"-> {P.FICHIER_ETAT} et {P.FICHIER_DB} · sigma {sigma} · réflexes {'oui' if reflexes else 'non'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Population du réseau lignes -> réseau lignes v2")
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--sigma", type=P.parse_sigma, default="variable", help="variable (défaut) ou un nombre")
    parser.add_argument("--reflexes", choices=["oui", "non"], default="non", help="non par défaut")
    args = parser.parse_args()
    migrer(args.source, args.sigma, args.reflexes == "oui")
