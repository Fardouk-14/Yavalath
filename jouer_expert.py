"""Jouer contre l'ExpertPlayer et suivre son « Elo humain » sur l'échelle du protocole Elo.

Niveaux 1 à 11 : niveau 1 = Expert à erreur 1,0 (il joue un coup sûr au hasard), niveau 11 = erreur 0,0
(il ne laisse rien passer). L'Expert réfléchit 0,05 s par coup, comme dans le tournoi du protocole Elo.

Chaque partie est enregistrée dans AI/elo_humain.db. La note du joueur est calculée sur toutes ses parties,
contre les notes des Experts lues dans AI/elo.db (dernière génération) : c'est la même échelle que celle des
réseaux. Comme les notes des Experts y sont fixes, la note humaine est celle qui explique le mieux tous les
résultats (pas de dépendance à l'ordre des parties).

Mode apprentissage : l'adversaire est l'Expert le moins bien noté parmi ceux qui sont au-dessus du joueur.

Lancement : python jouer_expert.py [--joueur Lucas]
"""
import argparse
import datetime
import math
import os
import random
import sqlite3

from Yavalath import Yavalath, human_player
from ExpertPlayer import ExpertPlayer

FICHIER_DB = "AI/elo_humain.db"
FICHIER_ELO = "AI/elo.db"
TEMPS_EXPERT = 0.05
NIVEAUX = range(1, 12)
# Si AI/elo.db n'existe pas : notes de secours, proches de celles du run du 2026-12-14
NOTES_SECOURS = {round(e / 10, 1): 1700 - 50 * e for e in range(11)}
NOTE_A_PRIORI = 1500     # 3 parties nulles fictives contre un adversaire à 1500 : évitent une note infinie
PARTIES_A_PRIORI = 3     # après 2 victoires sur 2 et un saut de 200 points après une seule victoire ;
                         # elles pèsent de moins en moins quand les parties s'accumulent


def erreur_du_niveau(niveau):
    return round((11 - niveau) / 10, 1)


def notes_des_experts():
    """{erreur: note} à la dernière génération du protocole Elo, et la génération (None si notes de secours)."""
    if os.path.exists(FICHIER_ELO):
        db = sqlite3.connect(f"file:{FICHIER_ELO}?mode=ro", uri=True)
        try:
            g = db.execute("SELECT MAX(generation) FROM classement").fetchone()[0]
            lignes = db.execute("""SELECT j.erreur, c.elo FROM classement c JOIN joueurs j USING(numero)
                                   WHERE j.nature = 'expert' AND c.generation = ?""", (g,)).fetchall()
            if g is not None and len(lignes) == 11:
                return {round(e, 1): n for e, n in lignes}, g
        except sqlite3.Error:
            pass
        finally:
            db.close()
    return dict(NOTES_SECOURS), None


def ouvrir_db():
    os.makedirs(os.path.dirname(FICHIER_DB), exist_ok=True)
    db = sqlite3.connect(FICHIER_DB)
    db.execute("""CREATE TABLE IF NOT EXISTS parties (
        id INTEGER PRIMARY KEY,
        horodatage TEXT,
        joueur TEXT,
        niveau INTEGER,          -- 1 (erreur 1,0) à 11 (erreur 0,0)
        erreur REAL,
        elo_expert REAL,         -- note de l'Expert au moment de la partie (AI/elo.db)
        generation_elo INTEGER,  -- génération du protocole Elo d'où vient cette note (NULL : note de secours)
        humain_commence INTEGER, -- 1 si le joueur a joué le premier coup
        hasard INTEGER,          -- 1 si le niveau a été tiré au hasard (et caché pendant la partie)
        resultat REAL,           -- 1 victoire, 0,5 nul (plateau plein), 0 défaite
        nb_coups INTEGER)""")
    if "mode" not in [c[1] for c in db.execute("PRAGMA table_info(parties)")]:
        db.execute("ALTER TABLE parties ADD COLUMN mode TEXT")   # 'choix', 'hasard' ou 'apprentissage'
    return db


def note_humaine(parties):
    """Note la plus vraisemblable du joueur, et son incertitude (un écart type), à partir de
    [(note de l'adversaire, résultat)]. Méthode de Newton sur la vraisemblance Elo."""
    donnees = list(parties) + [(NOTE_A_PRIORI, 0.5)] * PARTIES_A_PRIORI
    note = 1500.0
    for _ in range(50):
        ecart = info = 0.0
        for adversaire, resultat in donnees:
            attendu = 1 / (1 + 10 ** ((adversaire - note) / 400))
            ecart += resultat - attendu
            info += attendu * (1 - attendu)
        pas = (400 / math.log(10)) * ecart / info
        note += max(-200, min(200, pas))
        if abs(pas) < 0.01:
            break
    incertitude = (400 / math.log(10)) / math.sqrt(info)
    return note, incertitude


def jouer_partie(niveau, humain_commence, humain=None, affichage=True):
    """Une partie. Renvoie (résultat pour l'humain, nombre de coups)."""
    plateau = Yavalath()
    humain = humain or human_player(1, "blue")
    expert = ExpertPlayer(id=2, color="#00b500", temps=TEMPS_EXPERT, erreur=erreur_du_niveau(niveau))
    ordre = [humain, expert] if humain_commence else [expert, humain]
    gagnant, perdants, nuls = plateau.new_game(ordre, parties=1, display=affichage)
    resultat = 1.0 if gagnant is humain else (0.5 if humain in nuls else 0.0)
    return resultat, plateau.coups


def enregistrer(db, joueur, niveau, humain_commence, hasard, resultat, nb_coups, mode="choix"):
    notes, generation = notes_des_experts()
    erreur = erreur_du_niveau(niveau)
    db.execute("INSERT INTO parties (horodatage, joueur, niveau, erreur, elo_expert, generation_elo, "
               "humain_commence, hasard, resultat, nb_coups, mode) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
               (datetime.datetime.now().isoformat(timespec="seconds"), joueur, niveau, erreur,
                round(notes[erreur], 1), generation, int(humain_commence), int(hasard), resultat, nb_coups, mode))
    db.commit()


def afficher_classement(db, joueur):
    parties = db.execute("SELECT niveau, elo_expert, resultat FROM parties WHERE joueur = ?", (joueur,)).fetchall()
    notes, generation = notes_des_experts()
    print(f"\n=== {joueur} : {len(parties)} partie(s) ===")
    if not parties:
        print("Pas encore de partie.")
        return
    # on recalcule avec les notes ACTUELLES des Experts : l'échelle est celle de la dernière génération
    note, incertitude = note_humaine((notes[erreur_du_niveau(n)], r) for n, _, r in parties)
    print(f"Note : {note:.0f} ± {incertitude:.0f}"
          + (f"  (échelle du protocole Elo, génération {generation})" if generation else "  (notes de secours)"))
    devant = [e for e, n in notes.items() if n < note]
    print(f"Devant {len(devant)} Expert(s) sur 11"
          + (f" : jusqu'au niveau {max(11 - round(e * 10) for e in devant)}" if devant else ""))
    print("Niveau | parties | score")
    for niveau in NIVEAUX:
        res = [r for n, _, r in parties if n == niveau]
        if res:
            print(f"  {niveau:>2}   |   {len(res):>3}   | {sum(res):g} / {len(res)}")
    # place parmi les réseaux de la dernière génération
    if generation and os.path.exists(FICHIER_ELO):
        db_elo = sqlite3.connect(f"file:{FICHIER_ELO}?mode=ro", uri=True)
        reseaux = [n for (n,) in db_elo.execute("""SELECT c.elo FROM classement c JOIN joueurs j USING(numero)
                   WHERE j.nature = 'ia' AND c.generation = ?""", (generation,))]
        db_elo.close()
        if reseaux:
            print(f"Devant {sum(1 for n in reseaux if n < note)} réseau(x) sur {len(reseaux)} "
                  f"(meilleur réseau : {max(reseaux):.0f})")


def niveau_apprentissage(db, joueur):
    """Le niveau de l'Expert le moins bien noté parmi ceux qui sont au-dessus du joueur
    (sans partie : au-dessus de 1500 ; au-dessus de tous : niveau 11). Renvoie (niveau, note du joueur, note de l'Expert)."""
    notes, _ = notes_des_experts()
    parties = db.execute("SELECT niveau, resultat FROM parties WHERE joueur = ?", (joueur,)).fetchall()
    note = note_humaine((notes[erreur_du_niveau(n)], r) for n, r in parties)[0] if parties else NOTE_A_PRIORI
    dessus = [(n, e) for e, n in notes.items() if n > note]
    if not dessus:
        return 11, note, notes[0.0]
    note_expert, erreur = min(dessus)
    return 11 - round(erreur * 10), note, note_expert


def demander(question, choix):
    while True:
        r = input(question).strip().lower()
        if r in choix:
            return r
        print("Réponse non reconnue.")


def menu(joueur):
    db = ouvrir_db()
    while True:
        print(f"\n=== YAVALATH contre l'Expert ({joueur}) ===")
        print("1. Choisir le niveau (1 = nul ... 11 = overkill)")
        print("2. Niveau au hasard (révélé à la fin)")
        print("3. Apprentissage (l'Expert juste au-dessus de moi au classement)")
        print("4. Mon classement")
        print("5. Quitter")
        choix = demander("Votre choix : ", {"1", "2", "3", "4", "5"})
        if choix == "5":
            break
        if choix == "4":
            afficher_classement(db, joueur)
            continue
        hasard = choix == "2"
        mode = {"1": "choix", "2": "hasard", "3": "apprentissage"}[choix]
        if hasard:
            niveau = random.choice(list(NIVEAUX))
        elif choix == "3":
            niveau, ma_note, note_expert = niveau_apprentissage(db, joueur)
            print(f"\nApprentissage : votre note {ma_note:.0f}, adversaire : Expert de niveau {niveau} ({note_expert:.0f})."
                  + (" Vous êtes devant tous les Experts : niveau 11." if note_expert <= ma_note else ""))
        else:
            niveau = int(demander("Niveau (1 à 11) : ", {str(n) for n in NIVEAUX}))
        qui = demander("Qui commence ? (m = moi, e = l'Expert, h = au hasard) : ", {"m", "e", "h"})
        humain_commence = qui == "m" or (qui == "h" and random.random() < 0.5)
        print(f"\nVous êtes Bleu, l'Expert est Vert"
              + ("" if hasard else f" (niveau {niveau})")
              + (". Vous commencez." if humain_commence else ". L'Expert commence."))
        resultat, nb_coups = jouer_partie(niveau, humain_commence)
        texte = {1.0: "Victoire !", 0.5: "Nul (plateau plein).", 0.0: "Défaite."}[resultat]
        print(f"\n{texte} ({nb_coups} coups)" + (f" — l'Expert était de niveau {niveau}." if hasard else ""))
        enregistrer(db, joueur, niveau, humain_commence, hasard, resultat, nb_coups, mode)
        afficher_classement(db, joueur)
    db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jouer contre l'ExpertPlayer et suivre son Elo")
    parser.add_argument("--joueur", default="Lucas", help="Nom du joueur dans la base (Lucas par défaut)")
    args = parser.parse_args()
    menu(args.joueur)
