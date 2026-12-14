"""Protocole Elo : une population qui persiste d'une génération à l'autre, notée en Elo.

Population : 100 joueurs, dont 11 ExpertPlayers permanents (erreur 0,0 à 1,0 par pas de 0,1) et 89 réseaux.
À chaque génération :
  1. tournoi complet (chaque paire joue 7 parties : 2 duels, 2 duels à ouverture au hasard, 3 trios avec
     un troisième joueur tiré au hasard, noté lui aussi) ;
  2. mise à jour des notes Elo, en bloc, avec les notes du début de génération (l'ordre des parties ne compte pas) ;
  3. éjection (jamais les Experts) : le quart des réseaux le moins bien noté part d'office ; entre ce quart et
     la médiane, un réseau a 5 générations pour passer au-dessus, sinon il part aussi ;
  4. les éjectés sont remplacés par autant de nouveaux : 45 % de mutants et 45 % d'enfants des 10 réseaux
     les mieux notés, 10 % de réseaux au hasard.
Les Experts ne sont pas figés : leur note bouge comme les autres, et leur rang dit où en sont les réseaux.
Les parties avec un Expert pèsent de x8 (Experts encore devant) à x3 (Expert 0,0 dépassé par 50 réseaux).
Après chaque mise à jour, toutes les notes sont décalées d'autant pour que la moyenne des Experts reste à 1500 :
l'échelle ne dérive pas quand les réseaux vont et viennent.
Tous les 10 générations, le réseau n°1 passe l'examen de lecture (graines fixes, examen.py).

Règles de résultat :
  - victoire = 1, défaite (éliminé) = 0 ;
  - plateau plein sans vainqueur : les survivants se partagent le point (0,5 chacun à deux, 1/3 à trois),
    les éliminés ont 0 ; en duel, c'est le nul habituel à 0,5 ;
  - à trois, le score attendu est la chance de gagner : 10^(R/400) / somme des 10^(R/400) des trois
    (à deux, c'est la formule Elo habituelle) ;
  - BAREME : un duel pèse 4, un duel à ouverture au hasard 2, un trio 1.

Options (gardées à la reprise) :
  --sigma 0.1 ou --sigma variable : force des mutations ; « variable » la tire pour chaque mutant et chaque
    enfant (voir tirer_sigma : le plus souvent faible, parfois forte) ;
  --reflexes non : les réseaux jouent sans leurs réflexes (coups_reflexes) ; ils doivent tout apprendre seuls.
  --modele lignes2 : le réseau lignes qui distingue ses adversaires (modele_lignes2.py) ; sa population
    vient de celle du réseau lignes (migrer_lignes2.py).

Lancement :
  python protocole_ELO.py --depart AI/pantheon/*.pth --heure_arret 7     (nouvelle population)
  python protocole_ELO.py --heure_arret 7                                  (reprend AI/elo/population.pt)
"""
import argparse
import datetime
import glob
import math
import multiprocessing as mp
import os
import random
import sqlite3
import time

import torch

from Yavalath import Yavalath
from ExpertPlayer import ExpertPlayer
from modele import YavalathNN, AI_Player, muter, croiser
from modele_lignes import YavalathLignes
from modele_lignes2 import YavalathLignes2
from examen import EXAMEN_GRAINES, EXAMEN_CONFIG, passer_examen, init_worker

TAILLE = 100
ERREURS_EXPERTS = [round(k / 10, 1) for k in range(11)]   # 0.0, 0.1, ..., 1.0 : 11 Experts permanents
# Éjection (règle de Lucas du 2026-12-14) : on vire vite ce qui ne marche pas, on renouvelle à partir de ce qui marche.
PART_EJECTION_DURE = 0.25    # le quart le moins bien noté des réseaux : éjecté d'office
PART_ZONE_ESSAI = 0.50       # entre ce quart et la médiane : période d'essai...
AGE_ESSAI = 5                # ... un réseau qui y est encore après 5 générations jouées est éjecté
PART_PARENTS = 0.10          # les 10 mieux notés (sur 100 joueurs) sont les parents des remplaçants
PART_MUTANTS = 0.45          # remplaçants (autant que d'éjectés) : 45 % de mutants,
PART_ENFANTS = 0.45          # 45 % d'enfants, le reste (10 %) de réseaux au hasard
BAREME = {"duel": 4.0, "duel_hasard": 2.0, "trio": 1.0}
ELO_DEPART = 1500.0
# Poids des parties où joue au moins un Expert : POIDS_EXPERT_MIN + (MAX - MIN) x p, où p est la part des
# NB_REPERE meilleurs réseaux encore classés derrière l'Expert 0,0 (classement du début de génération).
# Tant que les Experts sont plus forts, ils pèsent lourd (x8 : autant que toute la population) ; une fois
# dépassés, les réseaux se battent surtout entre eux, et les Experts gardent environ un quart de la note (x3).
POIDS_EXPERT_MIN, POIDS_EXPERT_MAX, NB_REPERE = 3.0, 8.0, 50
# Mise à jour : pas de Newton sur la vraisemblance des résultats de la génération, multiplié par un gain.
# Gain 1 la première génération d'un joueur (il prend d'un coup la note qui explique ses résultats),
# puis 1/2, 1/3... jusqu'à GAIN_MIN : la note d'un ancien est une moyenne de plus en plus longue, mais
# suit encore une population qui progresse.
GAIN_MIN = 0.2
PAS_MAX = 400.0              # un joueur ne bouge pas de plus de 400 points en une génération
SIGMA_DEFAUT = 0.1           # force des mutations (x écart type de la couche)
# --sigma variable : sigma = 1 - log(R) / log(100), R tiré entre 1 et 100 (idée de Lucas, 2026-12-14) ;
# le plus souvent faible (médiane 0,15), parfois fort : 24 % au-dessus de 0,3, 9 % au-dessus de 0,5, 1 % au-dessus de 0,9
SIGMA_PLANCHER = 0.02        # jamais de mutant presque identique à son parent
RATE_MIN, RATE_MAX = 0.02, 0.5   # part des poids touchés, tirée pour chaque enfant
LECTURE_TOUS = 10            # examen de lecture du n°1 toutes les 10 générations
# Deux réseaux possibles (--modele) ; chacun a sa population et sa base, qu'on ne mélange jamais
MODELES = {"nn": (YavalathNN, "AI/elo", "AI/elo.db"),                       # réseau entièrement connecté
           "lignes": (YavalathLignes, "AI/elo_lignes", "AI/elo_lignes.db"),  # réseau qui lit les segments de 4
           "lignes2": (YavalathLignes2, "AI/elo_lignes2", "AI/elo_lignes2.db")}  # ... et distingue ses adversaires
NOM_MODELE = "nn"
CLASSE_MODELE, DOSSIER, FICHIER_DB = MODELES[NOM_MODELE]
FICHIER_ETAT = f"{DOSSIER}/population.pt"


def choisir_modele(nom):
    global NOM_MODELE, CLASSE_MODELE, DOSSIER, FICHIER_DB, FICHIER_ETAT
    NOM_MODELE = nom
    CLASSE_MODELE, DOSSIER, FICHIER_DB = MODELES[nom]
    FICHIER_ETAT = f"{DOSSIER}/population.pt"
_POPULATION = None           # rempli juste avant de créer le pool ; les workers en héritent (fork)


# --- Joueurs ---

def nouvelle_ia(etat, model, elo, parents=""):
    p = AI_Player(model=model, train_mode=False, reflexes=etat.get("reflexes", True))
    p.numero = etat["compteur"]; etat["compteur"] += 1
    p.elo, p.age, p.parties, p.parents, p.naissance = elo, 0, 0, parents, etat["generation"]
    p.reset()
    return p

def nouvel_expert(etat, erreur, elo=ELO_DEPART):
    p = ExpertPlayer(id=9_000_000 + round(erreur * 10), color="green", temps=0.05, erreur=erreur)
    p.numero = etat["compteur"]; etat["compteur"] += 1
    p.elo, p.age, p.parties, p.parents, p.naissance = elo, 0, 0, "", etat["generation"]
    p.reset()
    return p

def nom(p):
    return f"Expert {p.erreur:.1f}" if isinstance(p, ExpertPlayer) else f"#{p.numero}"

def taux_mutation():
    return math.exp(random.uniform(math.log(RATE_MIN), math.log(RATE_MAX)))

def tirer_sigma(etat):
    """La force de mutation d'un nouveau réseau : fixe, ou tirée au sort si --sigma variable."""
    if etat["sigma"] != "variable":
        return etat["sigma"]
    r = random.uniform(1, 100)
    return max(SIGMA_PLANCHER, 1 - math.log(r) / math.log(100))

def parse_sigma(texte):
    return "variable" if texte == "variable" else float(texte)


# --- Sauvegarde : la population entière (poids, notes, âges) et l'historique SQLite ---

def sauver_etat(etat):
    os.makedirs(DOSSIER, exist_ok=True)
    joueurs = []
    for p in etat["population"]:
        joueurs.append({"numero": p.numero, "elo": p.elo, "age": p.age, "parties": p.parties,
                        "parents": p.parents, "naissance": p.naissance,
                        "erreur": p.erreur if isinstance(p, ExpertPlayer) else None,
                        "poids": p.model.state_dict() if isinstance(p, AI_Player) else None})
    tmp = FICHIER_ETAT + ".tmp"
    torch.save({"modele": NOM_MODELE, "generation": etat["generation"], "compteur": etat["compteur"], "sigma": etat["sigma"],
                "reflexes": etat.get("reflexes", True), "joueurs": joueurs}, tmp)
    os.replace(tmp, FICHIER_ETAT)   # écriture atomique : un Ctrl+C ne laisse jamais un fichier à moitié écrit

def charger_etat():
    d = torch.load(FICHIER_ETAT)
    if d.get("modele", "nn") != NOM_MODELE:
        raise SystemExit(f"{FICHIER_ETAT} contient une population du modèle {d.get('modele', 'nn')}, pas {NOM_MODELE}.")
    etat = {"generation": d["generation"], "compteur": d["compteur"], "sigma": d["sigma"],
            "reflexes": d.get("reflexes", True), "population": []}
    for j in d["joueurs"]:
        if j["erreur"] is not None:
            p = ExpertPlayer(id=9_000_000 + round(j["erreur"] * 10), color="green", temps=0.05, erreur=j["erreur"])
        else:
            m = CLASSE_MODELE(); m.load_state_dict(j["poids"]); m.eval()
            p = AI_Player(model=m, train_mode=False, reflexes=etat["reflexes"])
        p.numero, p.elo, p.age, p.parties = j["numero"], j["elo"], j["age"], j["parties"]
        p.parents, p.naissance = j["parents"], j["naissance"]
        p.reset()
        etat["population"].append(p)
    return etat

def ouvrir_db(chemin=FICHIER_DB):
    db = sqlite3.connect(chemin)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS joueurs (
            numero INTEGER PRIMARY KEY,
            nature TEXT,          -- 'ia' ou 'expert'
            erreur REAL,          -- Experts seulement
            naissance INTEGER,    -- génération d'arrivée
            parents TEXT,         -- 'mutant de 12', 'enfant de 12 x 40', 'hasard', 'départ : fichier'
            deces INTEGER);       -- génération où il a été retiré (NULL : encore là)
        CREATE TABLE IF NOT EXISTS classement (
            generation INTEGER, numero INTEGER, elo REAL, rang INTEGER, age INTEGER, parties INTEGER);
        CREATE TABLE IF NOT EXISTS generations (
            generation INTEGER, poids_expert REAL, part_derriere_expert_0 REAL);
        CREATE TABLE IF NOT EXISTS lectures (
            generation INTEGER, numero INTEGER, elo REAL, score REAL, examen TEXT, horodatage TEXT);
    """)
    colonnes = [c[1] for c in db.execute("PRAGMA table_info(generations)")]
    for col in ("ejectes", "ejectes_essai"):
        if col not in colonnes:
            db.execute(f"ALTER TABLE generations ADD COLUMN {col} INTEGER")
    return db

def inscrire(db, p):
    db.execute("INSERT OR REPLACE INTO joueurs VALUES (?, ?, ?, ?, ?, NULL)",
               (p.numero, "expert" if isinstance(p, ExpertPlayer) else "ia",
                getattr(p, "erreur", None) if isinstance(p, ExpertPlayer) else None, p.naissance, p.parents))


# --- Tournoi ---

def _init_worker_elo():
    init_worker()
    for p in _POPULATION:    # sinon chaque worker hérite du MÊME générateur de l'Expert, et rejoue les mêmes hasards
        if isinstance(p, ExpertPlayer):
            p.rng = random.Random(random.getrandbits(64))

def jouer_match_elo(indices):
    """Les 7 parties d'un match. Renvoie [(type, indices des joueurs, vainqueur ou None, survivants)]."""
    i1, i2, i3 = indices
    plateau = Yavalath()
    parties = [((i1, i2), 0, "duel"), ((i2, i1), 0, "duel"),
               ((i1, i2), 4, "duel_hasard"), ((i2, i1), 4, "duel_hasard"),
               ((i1, i2, i3), 0, "trio"), ((i3, i1, i2), 0, "trio"), ((i2, i3, i1), 0, "trio")]
    resultats = []
    for idx, hasard, type_partie in parties:
        ordre = [_POPULATION[i] for i in idx]
        w, l, d = plateau.new_game(ordre, parties=1, display=False, coups_aleatoires=hasard)
        gagnant = next((i for i, p in zip(idx, ordre) if p is w), None)
        survivants = tuple(i for i, p in zip(idx, ordre) if p in d)
        resultats.append((type_partie, idx, gagnant, survivants))
    return resultats

def poids_des_experts(population):
    """Poids des parties avec un Expert, d'après le classement actuel (voir POIDS_EXPERT_MIN)."""
    experts = [p for p in population if isinstance(p, ExpertPlayer)]
    if not experts:
        return 1.0, 0.0
    expert_0 = min(experts, key=lambda p: p.erreur)
    reseaux = sorted((p for p in population if isinstance(p, AI_Player)), key=lambda p: p.elo, reverse=True)[:NB_REPERE]
    part = sum(1 for p in reseaux if p.elo <= expert_0.elo) / max(1, len(reseaux))   # à égalité (départ) : derrière
    return POIDS_EXPERT_MIN + (POIDS_EXPERT_MAX - POIDS_EXPERT_MIN) * part, part

def mettre_a_jour_elo(population, resultats, poids_expert=1.0):
    """Corrige toutes les notes en une fois, avec les notes du début de génération."""
    notes = [p.elo for p in population]
    est_expert = [isinstance(p, ExpertPlayer) for p in population]
    n = len(population)
    ecart, info, nb = [0.0] * n, [0.0] * n, [0] * n
    for type_partie, idx, gagnant, survivants in resultats:
        if gagnant is None and not survivants:
            continue                                  # aucun point à partager (ne devrait pas arriver)
        poids = BAREME[type_partie] * (poids_expert if any(est_expert[i] for i in idx) else 1.0)
        forces = [10 ** (notes[i] / 400) for i in idx]
        total = sum(forces)
        for i, f in zip(idx, forces):
            attendu = f / total                       # chance de gagner selon les notes
            if gagnant is not None:
                obtenu = 1.0 if i == gagnant else 0.0
            else:                                     # plateau plein : les survivants se partagent le point
                obtenu = 1 / len(survivants) if i in survivants else 0.0
            ecart[i] += poids * (obtenu - attendu)
            info[i] += poids * attendu * (1 - attendu)
            nb[i] += 1
    for i, p in enumerate(population):
        if info[i] > 0:
            gain = max(GAIN_MIN, 1 / (1 + p.age))
            pas = gain * (400 / math.log(10)) * ecart[i] / info[i]
            p.elo += max(-PAS_MAX, min(PAS_MAX, pas))
        p.parties += nb[i]
        p.age += 1
    # Recentrage : on décale toutes les notes d'autant pour que la moyenne des Experts reste à ELO_DEPART.
    # Les scores attendus et le classement ne changent pas (seuls les écarts comptent) ; les Experts bougent
    # encore entre eux, mais l'échelle ne glisse plus : 1 700 veut dire « 200 au-dessus de l'Expert moyen »
    # à la génération 10 comme à la génération 500.
    experts = [p.elo for p in population if isinstance(p, ExpertPlayer)]
    if experts:
        decalage = ELO_DEPART - sum(experts) / len(experts)
        for p in population:
            p.elo += decalage

def jouer_generation(etat, db):
    global _POPULATION
    etat["generation"] += 1
    g = etat["generation"]
    debut = time.time()
    pop = etat["population"]
    n = len(pop)
    taches = [(i, j, random.choice([k for k in range(n) if k != i and k != j]))
              for i in range(n) for j in range(i + 1, n)]
    # les matchs avec les Experts les plus forts d'abord : ce sont les plus longs
    taches.sort(key=lambda t: min((pop[x].erreur for x in t if isinstance(pop[x], ExpertPlayer)), default=2))
    poids_expert, part = poids_des_experts(pop)     # avec les notes du début de génération
    db.execute("INSERT INTO generations (generation, poids_expert, part_derriere_expert_0) VALUES (?, ?, ?)", (g, round(poids_expert, 2), round(part, 2)))
    _POPULATION = pop
    resultats = []
    nb_workers = max(1, (os.cpu_count() or 2) - 2)
    with mp.get_context("fork").Pool(nb_workers, initializer=_init_worker_elo) as pool:
        for r in pool.imap_unordered(jouer_match_elo, taches, chunksize=4):
            resultats.extend(r)
    mettre_a_jour_elo(pop, resultats, poids_expert)

    classement = sorted(pop, key=lambda p: p.elo, reverse=True)
    rang = {p.numero: r for r, p in enumerate(classement, start=1)}
    db.executemany("INSERT INTO classement VALUES (?, ?, ?, ?, ?, ?)",
                   [(g, p.numero, round(p.elo, 1), rang[p.numero], p.age, p.parties) for p in classement])

    # sélection : le quart du bas part d'office ; entre ce quart et la médiane, ceux qui ont déjà joué
    # AGE_ESSAI générations partent aussi ; les mieux notés font les remplaçants
    ias = [p for p in classement if isinstance(p, AI_Player)]
    taille, n_ia = len(pop), len(ias)
    nb_dur = round(PART_EJECTION_DURE * n_ia)
    debut_essai = n_ia - round(PART_ZONE_ESSAI * n_ia)          # premier rang sous la médiane
    zone_essai = ias[debut_essai:n_ia - nb_dur]
    retires_essai = [p for p in zone_essai if p.age >= AGE_ESSAI]
    retires = ias[n_ia - nb_dur:] + retires_essai
    nb_retires = len(retires)
    nb_mutants, nb_enfants = round(PART_MUTANTS * nb_retires), round(PART_ENFANTS * nb_retires)
    parents = ias[:round(PART_PARENTS * taille)]
    for p in retires:
        db.execute("UPDATE joueurs SET deces = ? WHERE numero = ?", (g, p.numero))
    elo_min = min(p.elo for p in pop)
    nouveaux = []
    for _ in range(nb_mutants):
        a = random.choice(parents)
        sigma = tirer_sigma(etat)
        nouveaux.append(nouvelle_ia(etat, muter(a.model, sigma, taux_mutation()), a.elo,
                                    f"mutant de {a.numero} (σ {sigma:.2f})"))
    for _ in range(nb_enfants):
        a, b = random.sample(parents, 2)
        sigma = tirer_sigma(etat)
        enfant = muter(croiser(a.model, b.model), sigma, taux_mutation())
        nouveaux.append(nouvelle_ia(etat, enfant, (a.elo + b.elo) / 2,
                                    f"enfant de {a.numero} x {b.numero} (σ {sigma:.2f})"))
    while len(nouveaux) < nb_retires:
        nouveaux.append(nouvelle_ia(etat, CLASSE_MODELE(), elo_min, "hasard"))
    for p in nouveaux:
        inscrire(db, p)
    db.execute("UPDATE generations SET ejectes = ?, ejectes_essai = ? WHERE generation = ?",
               (nb_retires, len(retires_essai), g))
    sortants = {p.numero for p in retires}
    etat["population"] = [p for p in pop if p.numero not in sortants] + nouveaux

    # affichage
    duree = time.time() - debut
    print(f"--- Génération {g} --- ({int(duree // 60)} min {int(duree % 60)} s)")
    print("    Top 5   : " + ", ".join(f"{nom(p)} {p.elo:.0f} (âge {p.age})" for p in classement[:5]))
    experts = sorted((p for p in pop if isinstance(p, ExpertPlayer)), key=lambda p: p.erreur)
    print(f"    Poids des parties avec un Expert : x{poids_expert:.1f} "
          f"({part:.0%} des {NB_REPERE} meilleurs réseaux derrière l'Expert 0.0)")
    print("    Experts : " + " · ".join(f"{p.erreur:.1f} → {p.elo:.0f} ({rang[p.numero]}e)" for p in experts))
    n1 = ias[0]
    devant = sum(1 for p in experts if p.elo < n1.elo)
    jeunes = sum(1 for p in retires if p.age == 1)
    print(f"    Meilleur réseau : {nom(n1)}, {n1.elo:.0f}, {rang[n1.numero]}e, devant {devant} Expert(s) sur {len(experts)}"
          f" | éjectés : {len(retires)} ({nb_dur} du quart du bas, {len(retires_essai)} après {AGE_ESSAI} générations d'essai ;"
          f" {jeunes} ne jouaient que leur première génération)")

    if g % LECTURE_TOUS == 0:
        [score] = passer_examen([n1.model], range(EXAMEN_GRAINES), reflexes=etat.get("reflexes", True))
        db.execute("INSERT INTO lectures VALUES (?, ?, ?, ?, ?, ?)",
                   (g, n1.numero, round(n1.elo, 1), score,
                    EXAMEN_CONFIG + ("" if etat.get("reflexes", True) else ";reflexes=non"),
                    datetime.datetime.now().isoformat(timespec="seconds")))
        n1.model.save_model(f"{DOSSIER}/n1_g{g}_{n1.numero}.pth")
        print(f"    Lecture du meilleur réseau (graines fixes) : {score:.2f} %")
    db.commit()
    sauver_etat(etat)
    return n1


def population_de_depart(fichiers, sigma, taille, reflexes=True):
    """Les fichiers tels quels, complétés par leurs mutants (à tour de rôle), plus les 11 Experts."""
    etat = {"generation": 0, "compteur": 1, "sigma": sigma, "reflexes": reflexes, "population": []}
    nb_ias = taille - len(ERREURS_EXPERTS)
    modeles = []
    for f in fichiers:
        m = CLASSE_MODELE(); m.load_model(f)
        modeles.append((f, m))
        etat["population"].append(nouvelle_ia(etat, m, ELO_DEPART, f"départ : {f}"))
    k = 0
    while len(etat["population"]) < nb_ias:
        f, m = modeles[k % len(modeles)] if modeles else ("hasard", CLASSE_MODELE())
        enfant = muter(m, tirer_sigma(etat), taux_mutation()) if modeles else m
        etat["population"].append(nouvelle_ia(etat, enfant, ELO_DEPART, f"mutant de départ : {f}"))
        k += 1
    for e in ERREURS_EXPERTS:
        etat["population"].append(nouvel_expert(etat, e))
    return etat


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Protocole Elo (voir l'en-tête du fichier)")
    parser.add_argument("--depart", nargs="+", help="Fichiers .pth de départ : nouvelle population "
                        "(l'ancienne est archivée). Sans cette option, on reprend AI/elo/population.pt, "
                        "ou à défaut on part de AI/pantheon/*.pth")
    parser.add_argument("--sigma", type=parse_sigma,
                        help=f"Force des mutations : un nombre ({SIGMA_DEFAUT} par défaut) ou « variable » ; gardée à la reprise")
    parser.add_argument("--reflexes", choices=["oui", "non"],
                        help="Réflexes des réseaux (oui par défaut ; gardé à la reprise)")
    parser.add_argument("--heure_arret", type=int, default=7, help="Heure d'arrêt (0-23)")
    parser.add_argument("--minute_arret", type=int, default=0, help="Minute d'arrêt (0-59)")
    parser.add_argument("--generations", type=int, help="Nombre de générations (au lieu d'une heure d'arrêt)")
    parser.add_argument("--modele", choices=sorted(MODELES), default="nn",
                        help="nn : réseau entièrement connecté (AI/elo) ; lignes : réseau qui lit les lignes (AI/elo_lignes) ; "
                             "lignes2 : réseau lignes qui distingue ses adversaires (AI/elo_lignes2)")
    parser.add_argument("--taille", type=int, default=TAILLE, help="Taille de la population (100 ; plus petit pour tester)")
    args = parser.parse_args()
    choisir_modele(args.modele)
    print(f"Modèle : {NOM_MODELE} ({CLASSE_MODELE.__name__}) · population {FICHIER_ETAT} · base {FICHIER_DB}")

    os.makedirs(DOSSIER, exist_ok=True)
    db = ouvrir_db(FICHIER_DB)
    if args.depart or not os.path.exists(FICHIER_ETAT):
        if os.path.exists(FICHIER_ETAT):
            archive = f"{DOSSIER}/population_{datetime.datetime.now():%Y%m%d_%H%M}.pt"
            os.replace(FICHIER_ETAT, archive)
            print(f"Ancienne population archivée dans {archive}")
        # sans --depart : le panthéon pour le réseau entièrement connecté, des réseaux au hasard pour les autres
        fichiers = args.depart or (sorted(glob.glob("AI/pantheon/*.pth")) if NOM_MODELE == "nn" else [])
        etat = population_de_depart(fichiers, args.sigma or SIGMA_DEFAUT, args.taille, args.reflexes != "non")
        # une nouvelle population repart de zéro dans l'historique : ses numéros suivent les anciens
        dernier = db.execute("SELECT MAX(numero) FROM joueurs").fetchone()[0] or 0
        for p in etat["population"]:
            p.numero += dernier
        etat["compteur"] += dernier
        db.execute("UPDATE joueurs SET deces = -1 WHERE deces IS NULL")   # -1 : fin d'une ancienne population
        for p in etat["population"]:
            inscrire(db, p)
        db.commit()
        print(f"Nouvelle population : {len(fichiers)} fichier(s) de départ, "
              f"{sum(isinstance(p, AI_Player) for p in etat['population'])} réseaux, {len(ERREURS_EXPERTS)} Experts")
    else:
        etat = charger_etat()
        if args.sigma is not None:
            etat["sigma"] = args.sigma
        if args.reflexes is not None:
            etat["reflexes"] = args.reflexes == "oui"
            for p in etat["population"]:
                if isinstance(p, AI_Player):
                    p.reflexes = etat["reflexes"]
        print(f"Reprise à la génération {etat['generation']} ({len(etat['population'])} joueurs)")
    print(f"Sigma : {etat['sigma']} · réflexes : {'oui' if etat.get('reflexes', True) else 'non'}")

    if args.generations:
        continuer = lambda fait: fait < args.generations
        print(f"--> {args.generations} génération(s)")
    else:
        arret = datetime.datetime.now().replace(hour=args.heure_arret, minute=args.minute_arret, second=0, microsecond=0)
        if arret < datetime.datetime.now():
            arret += datetime.timedelta(days=1)
        continuer = lambda fait: datetime.datetime.now() < arret
        print(f"--> Arrêt programmé pour {arret:%d/%m à %H:%M} (la génération en cours se termine)")

    fait, n1 = 0, None
    try:
        while continuer(fait):
            n1 = jouer_generation(etat, db)
            fait += 1
    except KeyboardInterrupt:
        print("\nEntraînement interrompu : la population est celle de la dernière génération terminée.")
    if n1 is not None:
        n1.model.save_model(f"{DOSSIER}/champion.pth")
    print(f"Total : {fait} génération(s).")
    db.close()
