"""Ancien protocole : à chaque génération, tournoi complet noté au ratio, 10 % d'élites,
mutants et croisements, records (examen boss), panthéon, instantanés, Experts et réseaux au hasard."""
import math
import random
import os
import time
import datetime
import torch
import multiprocessing as mp
import json
import sqlite3
from Yavalath import Yavalath
from SmartPlayer import SmartPlayer
from ExpertPlayer import ExpertPlayer
from modele import YavalathNN, AI_Player, muter, croiser
from examen import (EXAMEN_GRAINES, EXAMEN_CONFIG, passer_examen,
                    reseau_vers_blob, blob_vers_reseau, init_worker as _init_worker)

PARAM_FILE = "AI/param.json"
DOSSIER_PANTHEON = "AI/pantheon"
DOSSIER_INSTANTANES = "trainning"
SIGMA_0, SIGMA_MIN, TAU = 0.3, 0.02, 200   # sigma : 30 % au départ, jamais moins de 2 %
RATE_MIN, RATE_MAX = 0.02, 0.5             # part des poids touchés, tirée pour chaque enfant
BAREME = {"duel": 4.0, "duel_hasard": 2.0, "trio": 1.0}
POIDS_EXPERT = 3.0   # une partie contre un ExpertPlayer compte 3 fois plus
_POPULATION = None  # rempli juste avant de créer le pool ; les workers en héritent (fork)

# --- Records : examen fixe contre l'Expert, historique SQLite et panthéon mobile ---
FICHIER_RECORDS = "AI/records.db"
NB_RECORDS = 5                         # réseaux gardés (blob) et réinjectés dans chaque génération
NB_CANDIDATS = 3                       # les 3 premiers nouveaux réseaux du tournoi passent l'examen boss

def ouvrir_records(chemin=FICHIER_RECORDS):
    db = sqlite3.connect(chemin)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS reseaux (
            id INTEGER PRIMARY KEY,
            horodatage TEXT,      -- date et heure du premier examen
            generation INTEGER,   -- génération du run (repart de 0 avec --checkpoint)
            joueur TEXT,          -- adresse mémoire du joueur, en hexadécimal
            reseau BLOB);         -- poids ; gardés pour les NB_RECORDS records seulement
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY,
            reseau_id INTEGER REFERENCES reseaux(id),
            horodatage TEXT,
            generation INTEGER,
            type TEXT,            -- 'boss' (graines au hasard, choisit) ou 'lecture' (graines fixes, mesure)
            score REAL,           -- en %
            examen TEXT);         -- EXAMEN_CONFIG : les notes ne se comparent qu'à configuration égale
    """)
    if "reseau" in [c[1] for c in db.execute("PRAGMA table_info(examens)")]:
        # ancienne base (une seule table, graines fixes) : ses notes deviennent des notes de lecture
        anciens = db.execute("SELECT horodatage, generation, joueur, score, examen, reseau "
                             "FROM examens ORDER BY id").fetchall()
        for h, g, j, s, ex, blob in anciens:
            rid = db.execute("INSERT INTO reseaux (horodatage, generation, joueur, reseau) VALUES (?, ?, ?, ?)",
                             (h, g, j, blob)).lastrowid
            db.execute("INSERT INTO notes (reseau_id, horodatage, generation, type, score, examen) "
                       "VALUES (?, ?, ?, 'lecture', ?, ?)", (rid, h, g, s, ex))
        db.execute("ALTER TABLE examens RENAME TO examens_ancien")
        db.execute("UPDATE examens_ancien SET reseau = NULL")   # les poids sont maintenant dans reseaux
        db.commit()
        db.execute("VACUUM")
        print(f"Base des records convertie : {len(anciens)} anciens examens repris en notes de lecture.")
    return db

def classer_records(db, nombre=NB_RECORDS):
    """Les réseaux gardés, classés à la moyenne de leurs examens boss : [(id, moyenne, nb d'examens, génération)].
    Un réseau pas encore passé à l'examen boss (moyenne None) vient en dernier."""
    return db.execute("""SELECT r.id, ROUND(AVG(n.score), 2), COUNT(n.id), r.generation FROM reseaux r
                         LEFT JOIN notes n ON n.reseau_id = r.id AND n.type = 'boss' AND n.examen = ?
                         WHERE r.reseau IS NOT NULL GROUP BY r.id
                         ORDER BY AVG(n.score) IS NULL, AVG(n.score) DESC LIMIT ?""",
                      (EXAMEN_CONFIG, nombre)).fetchall()

def charger_records(db, nombre=NB_RECORDS):
    """Les records avec leurs poids : [(id, moyenne, nb d'examens, génération, modèle)]."""
    records = []
    for i, m, n, g in classer_records(db, nombre):
        (blob,) = db.execute("SELECT reseau FROM reseaux WHERE id = ?", (i,)).fetchone()
        records.append((i, m, n, g, blob_vers_reseau(blob)))
    return records

def afficher_records(db):
    return ", ".join(f"{m:.2f} (x{n})" if m is not None else "à examiner" for _, m, n, _ in classer_records(db))

def exporter_records(dossier="AI/records"):
    """Écrit les records gardés en .pth (pour banc.py ou Play.py)."""
    os.makedirs(dossier, exist_ok=True)
    db = ouvrir_records()
    for rang, (i, m, n, g, modele) in enumerate(charger_records(db), start=1):
        note = f"{m:.1f}" if m is not None else "nc"
        modele.save_model(f"{dossier}/{rang}_reseau{i}_g{g}_{note}.pth")
    db.close()




def jouer_match(indices):
    """Joue les 7 parties d'un match et RENVOIE les points de p1 et p2 (p3 n'est pas noté)."""
    i1, i2, i3 = indices
    p1, p2, p3 = _POPULATION[i1], _POPULATION[i2], _POPULATION[i3]
    plateau = Yavalath()
    pts = {p.id: {"win": 0, "loss": 0, "draw": 0} for p in (p1, p2)}
    parties = [([p1, p2], 0, "duel"), ([p2, p1], 0, "duel"),
               ([p1, p2], 4, "duel_hasard"), ([p2, p1], 4, "duel_hasard"),
               ([p1, p2, p3], 0, "trio"), ([p3, p1, p2], 0, "trio"), ([p2, p3, p1], 0, "trio")]
    for ordre, hasard, type_partie in parties:
        w, l, d = plateau.new_game(ordre, parties=1, display=False, coups_aleatoires=hasard)
        score = BAREME[type_partie]
        if w is not None and w.id in pts:
            pts[w.id]["win"] += score *(POIDS_EXPERT if any(isinstance(j, ExpertPlayer) for j in ordre) else 1)
        for p in l:
            if p.id in pts: pts[p.id]["loss"] += score
        for p in d:
            if type_partie == "trio" and p.id in pts:
                pts[p.id]["win"] += (score/2) * (POIDS_EXPERT if any(isinstance(j, ExpertPlayer) for j in ordre) else 1)
            if p.id in pts: pts[p.id]["draw"] += score
    return pts
class EvolutionTrainer:
    def __init__(self, population_size=10, mutation_rate=0.02, sigma=0.1, autorate=False):
        self.population_size = population_size
        self.mutation_rate = mutation_rate # Probabilité qu'un poids mute
        self.sigma = sigma # Force de la mutation
        self.generation = 0
        self.population = []
        self.scores={}
        self.best_model = None
        self.autorate = autorate
        self.sigma_0 = SIGMA_0     # départ du calendrier de sigma ; --sigma le baisse pour affiner un réseau entraîné
        self.db = ouvrir_records()
        if classer_records(self.db):
            print("Records (moyenne boss, nb d'examens) : " + afficher_records(self.db))

    def examiner(self, classement):
        """Examen boss (graines au hasard) des meilleurs nouveaux réseaux ET des records gardés : un record
        est réexaminé à chaque génération, sa note est la moyenne de tous ses examens (un coup de chance
        au tirage ne dure pas). Les NB_RECORDS meilleures moyennes gardent leurs poids.
        Puis examen de lecture (graines fixes) du n°1, quand il change : c'est la courbe de progrès."""
        nouveaux = [p for p in classement
                    if isinstance(p, AI_Player) and not getattr(p, "origine", None)
                    and not getattr(p, "examine", False)][:NB_CANDIDATS]
        gardes = self.db.execute("SELECT id, reseau FROM reseaux WHERE reseau IS NOT NULL").fetchall()
        modeles = [p.model for p in nouveaux] + [blob_vers_reseau(b) for _, b in gardes]
        if not modeles:
            return
        ancien_n1 = classer_records(self.db, 1)
        graines = [random.randrange(1000, 2**31) for _ in range(EXAMEN_GRAINES)]   # jamais celles de la lecture
        pourcents = passer_examen(modeles, graines)
        maintenant = datetime.datetime.now().isoformat(timespec="seconds")
        ids = []
        for p in nouveaux:
            p.examine = True                      # un élite gardé n'est pas réexaminé comme nouveau
            p.record_id = self.db.execute(
                "INSERT INTO reseaux (horodatage, generation, joueur, reseau) VALUES (?, ?, ?, ?)",
                (maintenant, self.generation, f"{p.id:x}", reseau_vers_blob(p.model))).lastrowid
            ids.append(p.record_id)
        ids += [i for i, _ in gardes]
        for rid, score in zip(ids, pourcents):
            self.db.execute("INSERT INTO notes (reseau_id, horodatage, generation, type, score, examen) "
                            "VALUES (?, ?, ?, 'boss', ?, ?)", (rid, maintenant, self.generation, score, EXAMEN_CONFIG))
        # on ne garde les poids que des NB_RECORDS meilleures moyennes
        gardes_ids = [i for i, _, _, _ in classer_records(self.db)]
        self.db.execute(f"UPDATE reseaux SET reseau = NULL WHERE reseau IS NOT NULL "
                        f"AND id NOT IN ({','.join('?' * len(gardes_ids))})", gardes_ids)
        self.db.commit()
        print("    Examen boss : " + ", ".join(f"{x:.2f}" for x in pourcents[:len(nouveaux)])
              + " (nouveaux) | records : " + afficher_records(self.db))
        n1 = classer_records(self.db, 1)[0]
        if not ancien_n1 or n1[0] != ancien_n1[0][0]:
            print(f"    * Nouveau n°1 : réseau {n1[0]} (gén. {n1[3]}), {n1[1]:.2f} % de moyenne sur {n1[2]} examen(s)")
        deja_lu = self.db.execute("SELECT score FROM notes WHERE reseau_id = ? AND type = 'lecture' AND examen = ?",
                                  (n1[0], EXAMEN_CONFIG)).fetchone()
        if deja_lu is None:
            (blob,) = self.db.execute("SELECT reseau FROM reseaux WHERE id = ?", (n1[0],)).fetchone()
            [lecture] = passer_examen([blob_vers_reseau(blob)], range(EXAMEN_GRAINES))
            self.db.execute("INSERT INTO notes (reseau_id, horodatage, generation, type, score, examen) "
                            "VALUES (?, ?, ?, 'lecture', ?, ?)", (n1[0], maintenant, self.generation, lecture, EXAMEN_CONFIG))
            self.db.commit()
            print(f"    Lecture du n°1 (graines fixes) : {lecture:.2f} %")

    def sauver_etat(self, chemin_modele):
        etat = {
            "generation": self.generation,
            "modele": chemin_modele,
            "autorate": self.autorate,
            "mutation_rate": self.mutation_rate,
            "sigma": self.sigma,
            "sigma_0": self.sigma_0,
            "population_size": self.population_size,
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        tmp = PARAM_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(etat, f, indent=2)
        os.replace(tmp, PARAM_FILE)  # écriture atomique : un Ctrl+C ne laisse jamais un fichier à moitié écrit

    def charger_etat(self):
        if not os.path.exists(PARAM_FILE):
            return None
        with open(PARAM_FILE) as f:
            etat = json.load(f)
        self.generation = etat["generation"]
        self.autorate = etat["autorate"]
        self.mutation_rate = etat["mutation_rate"]
        self.sigma = etat["sigma"]
        self.sigma_0 = etat.get("sigma_0", SIGMA_0)
        print(f"Reprise à la génération {self.generation} (état du {etat['date']})")
        return etat["modele"]
    
    def initialize_population(self, checkpoint="AI/best.pth", reprendre=True):
        """Crée une population. Si un checkpoint existe, on part de lui."""
        if reprendre:
            modele = self.charger_etat()
            if modele:
                checkpoint = modele
        self.population = []
        
        start_model = YavalathNN()
        
        if os.path.exists(checkpoint):
            print(f"Reprise de l'entraînement depuis {checkpoint}...")
            start_model.load_model(checkpoint)
            # Le premier de la liste est le champion exact
            self.population.append(start_model)
            
            # Les autres sont des variants mutés de ce champion
            # Cela permet de continuer à explorer autour de la meilleure solution connue
            print(f"Génération de {self.population_size - 1} variants...")
            for _ in range(self.population_size - 1):
                mutant = self.mutate(start_model)
                self.population.append(mutant)
        else:
            print(f"Aucun checkpoint trouvé. Initialisation aléatoire de {self.population_size} IA...")
            self.population.append(start_model) # Le premier est aléatoire
            for _ in range(self.population_size - 1):
                model = YavalathNN()
                self.population.append(model)
        self.players = [AI_Player(model=model, train_mode=False) for model in self.population]
        for player in self.players:
            player.reset()
            

    def mutate(self, model):
        """Crée une copie mutée d'un modèle"""
        if self.autorate:
            g = self.generation
            self.sigma = SIGMA_MIN + (self.sigma_0 - SIGMA_MIN) * math.exp(-g / TAU)
            self.mutation_rate = math.exp(random.uniform(math.log(RATE_MIN), math.log(RATE_MAX)))
        return muter(model, self.sigma, self.mutation_rate)

    def make_child(self, model1, model2):
        """Crée un enfant à partir de deux modèles parents"""
        return self.mutate(croiser(model1, model2))

    def run_generation(self, plateau_cls):
        """Fait jouer la population en tournoi"""
        self.generation += 1
        print(f"--- Génération {self.generation} ---")
        
        random.shuffle(self.players)
        self.scores = {}
        for player in self.players:
            self.scores[player.id] = {}  
            self.scores[player.id]["win"] = 0
            self.scores[player.id]["loss"] = 0
            self.scores[player.id]["draw"] = 0
            self.scores[player.id]["total"] = 0
        
        # Tournoi : on prend les IA par paires
        # on fait jouer chaque IA contre toutes les autres
        global _POPULATION
        _POPULATION = self.players
        n = len(self.players)
        taches = []
        for i in range(n):
            for j in range(i + 1, n):
                k = random.choice([x for x in range(n) if x != i and x != j])
                taches.append((i, j, k))
        # les matchs avec un SmartPlayer de haut niveau d'abord : ce sont les plus longs
        taches.sort(key=lambda t: -max(getattr(self.players[x], "difficulty", 0) for x in t))
        nb_workers = max(1, (os.cpu_count() or 2) - 2)
        with mp.get_context("fork").Pool(nb_workers, initializer=_init_worker) as pool:
            for pts in pool.imap_unordered(jouer_match, taches, chunksize=1):
                for pid, s in pts.items():
                    
                    for cle in ("win", "loss", "draw"):
                        self.scores[pid][cle] += s[cle]
        for p in self.players:
            s = self.scores[p.id]
            s["total"] = (s["win"] ) / max(1, s["loss"] + s["draw"]/2)
                
        # 2.5 on filtre les joueurs qui sont des SmartPlayer (si on en a ajouté pour remplir la population) pour ne pas les sélectionner
        for player in self.players:
            if not isinstance(player, AI_Player):
                self.scores[player.id]["total"] = -999999999 # On les met en bas du classement pour ne pas les sélectionner
                
                #player.wins = -1   # ancienne implémentation
        
        # Sélection des meilleurs
        num_selected = max(2, int(self.population_size*0.1)) # On garde au moins 2
        # récupérations des meilleurs players selon les id du scores_board
        classement = sorted(self.players, key=lambda p: self.scores[p.id]["total"], reverse=True)
        selected_models = classement[:num_selected]
        #ajoutés à la prochaine génération
        next_gen = list(selected_models)
        # Sauvegarde du meilleur modèle
        self.best_model = next_gen[0].model
        self.best_model.save_model(f"AI/best.pth")
        self.sauver_etat("AI/best.pth")
        print(f"Meilleur score cette génération : {self.scores[next_gen[0].id]['total']} points.")
        self.examiner(classement)
        # Réinitialisation des scores des joueurs sélectionnés et génération suivante

        for player in next_gen:
            player.reset() # Réinitialisation des scores

        # Records : parents au même titre que les élites, et adversaires fixes.
        # Un record déjà élite n'est pas rechargé (il serait deux fois parent et deux fois adversaire).
        deja_elites = {getattr(p, "record_id", None) for p in selected_models}
        records = []
        for rid, moyenne, nb, gen_record, modele in charger_records(self.db):
            if rid in deja_elites:
                continue
            joueur_record = AI_Player(train_mode=False, model=modele)
            joueur_record.origine, joueur_record.record_id = "record", rid
            joueur_record.reset()
            records.append(joueur_record)
        parents = selected_models + records

        # Génération de mutants pour remplir 1/5 de la population
        while len(next_gen) < int(self.population_size*.35):
            parent = random.choice(parents)
            child = self.mutate(parent.model)
            joueur_child = AI_Player(model=child, train_mode=False)
            joueur_child.reset()
            next_gen.append(joueur_child)
        while len(next_gen) < int(self.population_size*0.6):
            parent1, parent2 = random.sample(parents, 2)
            child = self.make_child(parent1.model, parent2.model)
            joueur_child = AI_Player(model=child, train_mode=False)
            joueur_child.reset()
            next_gen.append(joueur_child)
        # ajout de la génération 40 des instantanés DOSSIER_INSTANTANES/40.pth si disponible
        for joueur_record in records:   # panthéon mobile
            if len(next_gen) >= int(self.population_size*0.8):
                break
            next_gen.append(joueur_record)
        # fichiers déjà présents (un réseau du panthéon ou un instantané resté élite) : pas de doublon
        sources = {getattr(p, "source", None) for p in next_gen}
        pantheon = [f for f in os.listdir(DOSSIER_PANTHEON) if f.endswith(".pth")]
        if pantheon:
            # on trie les modèles entraînés par ordre antérieur (les plus anciens en premier) par rapport à la date de modification, le plus récent en premier
            pantheon.sort(key=lambda f: os.path.getmtime(f"{DOSSIER_PANTHEON}/{f}"), reverse=True)
            while (len(next_gen) < int(self.population_size*0.8)) and pantheon:
                model_file = pantheon.pop(0)
                if f"{DOSSIER_PANTHEON}/{model_file}" in sources:
                    continue
                joueur_nouveau = AI_Player(train_mode=False, model=YavalathNN())
                joueur_nouveau.model.load_model(f"{DOSSIER_PANTHEON}/{model_file}")
                joueur_nouveau.origine = "pantheon"
                joueur_nouveau.source = f"{DOSSIER_PANTHEON}/{model_file}"
                joueur_nouveau.reset()
                next_gen.append(joueur_nouveau)
        # On ajoute un ExpertPlayer pour diversifier la population
        expert_count = max(1,int(.1*self.population_size))
        for i in range(expert_count):
            bot = ExpertPlayer(id=99*self.population_size+i, color="green", temps=0.05, erreur=i/expert_count)
            bot.reset()
            next_gen.append(bot)
            
        # Hall of Fame : on remplit avec des modèles entraînés précédemment si disponibles
        trained_models = [f for f in os.listdir(DOSSIER_INSTANTANES) if f.endswith(".pth")]
        if trained_models:
            # on trie les modèles entraînés par ordre antérieur (les plus anciens en premier) par rapport à la date de modification, le plus récent en premier
            trained_models.sort(key=lambda f: os.path.getmtime(f"{DOSSIER_INSTANTANES}/{f}"), reverse=True)
            while (len(next_gen) < int(self.population_size*0.85)) and trained_models:
                model_file = trained_models.pop(0)
                if f"{DOSSIER_INSTANTANES}/{model_file}" in sources:
                    continue
                joueur_nouveau = AI_Player(train_mode=False, model=YavalathNN())
                joueur_nouveau.model.load_model(f"{DOSSIER_INSTANTANES}/{model_file}")
                joueur_nouveau.origine = "instantane"
                joueur_nouveau.source = f"{DOSSIER_INSTANTANES}/{model_file}"
                joueur_nouveau.reset()
                next_gen.append(joueur_nouveau)
        
        # Remplissage aléatoire pour le reste
        while len(next_gen) < int(self.population_size):
            joueur_nouveau = AI_Player(train_mode=False,model=YavalathNN())
            joueur_nouveau.reset()
            next_gen.append(joueur_nouveau)
            
        # Mise à jour de la population
        self.players = next_gen[:self.population_size] # On s'assure de garder la taille fixe
        #destruction des joueurs temporaires
        # Sauvegarde du "champion" temporaire (le premier de la liste par exemple)

# --- Modification nécessaire dans votre classe Yavalath.py ---
# Il faut que new_game puisse s'exécuter sans intervention humaine (pas de input())
# et qu'elle soit rapide (pas de plt.pause trop longs si on veut entraîner vite).

if __name__ == "__main__":
    from Yavalath import Yavalath
    # récupérer l'heure d'arrêt de la ligne de commande si fournie
    # --- CONFIGURATION DE L'HEURE DE FIN ---
    HEURE_ARRET = 0     # Heure (0-23)
    MINUTE_ARRET = 0   # Minutes (0-59)
    Mycheckpoint = None

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--heure_arret", type=int, help="Heure d'arrêt (0-23)")
    parser.add_argument("--minute_arret", type=int, help="Minute d'arrêt (0-59)")
    parser.add_argument("--checkpoint", type=str, help="Chemin vers le checkpoint pour initialiser la population")
    parser.add_argument("--sigma", type=float, help="Sigma de départ (0.3 par défaut) ; plus bas, ex. 0.05, pour affiner un réseau déjà entraîné")
    parser.add_argument("--exporter_records", action="store_true", help="Écrit les records de AI/records.db en .pth dans AI/records/, puis s'arrête")
    args = parser.parse_args()
    if args.exporter_records:
        exporter_records()
        raise SystemExit
    if args.heure_arret is not None:
        HEURE_ARRET = args.heure_arret
    if args.minute_arret is not None:
        MINUTE_ARRET = args.minute_arret
    if args.checkpoint is not None:
        Mycheckpoint = args.checkpoint

    auto=False  # Mettre à False pour voir les démonstrations
    Ennemies=[SmartPlayer(id=0, color="blue", difficulty=0), SmartPlayer(id=1, color="red", difficulty=1),
              SmartPlayer(id=2, color="green", difficulty=2),SmartPlayer(id=3, color="yellow", difficulty=3),
              SmartPlayer(id=4, color="purple", difficulty=4),SmartPlayer(id=5, color="orange", difficulty=5)]                    
    print("Démarrage de l'entraînement...")
    
    # 1. Configuration de l'entraîneur
    # population_size=20 : 20 IA différentes vont s'affronter
    # mutation_rate=0.05 : 5% de chance qu'un poids change lors d'une mutation
    trainer = EvolutionTrainer(population_size=100, mutation_rate=0.05, sigma=0.1, autorate=True)
    if args.sigma is not None:
        trainer.sigma_0 = args.sigma
    
    # 2. Création de la première génération (aléatoire)
    if Mycheckpoint is not None:
        trainer.initialize_population(checkpoint=Mycheckpoint,reprendre=False)
    else:
        trainer.initialize_population()
    # ---------------------------------------
    
    now = datetime.datetime.now()
    stop_time = now.replace(hour=HEURE_ARRET, minute=MINUTE_ARRET, second=0, microsecond=0)

    # Si l'heure cible est déjà passée aujourd'hui (ex: il est 23h, on veut arrêter à 7h), c'est pour demain
    if stop_time < now:
        stop_time += datetime.timedelta(days=1)

    print(f"--> Objectif : Arrêt programmé pour {stop_time.strftime('%d/%m à %H:%M')}")
    print("    (Le script finira la génération en cours avant de couper)")
    gen = 0
    start_global = time.time()
    
    # 3. Boucle d'entraînement
    try:
        # On lance 50 générations (vous pouvez augmenter ce chiffre)
        while datetime.datetime.now() < stop_time:
            trainer.run_generation(Yavalath)
            gen += 1
            
            # Affichage du temps restant estimé
            remaining = stop_time - datetime.datetime.now()
            # On formate proprement le timedelta (enlève les microsecondes)
            remaining_str = str(remaining).split('.')[0] 
            print(f"    [Temps restant avant arrêt : {remaining_str}]")
            
            # --- Sauvegarde régulière de sécurité ---
            if trainer.generation % 5 == 0:
                trainer.best_model.save_model(f"{DOSSIER_INSTANTANES}/{trainer.generation}.pth")

            # (Optionnel) Tous les 10 tours, on fait jouer le champion contre un random pour voir
            if (trainer.generation) % 10 == 0:
                if not auto:
                    print(f"\n--- Match de démonstration (Gen {trainer.generation+1}) ---")
                    victoire = 0
                    defaite = 0
                    nul = 0
                    for bot in Ennemies:
                        champion_model = trainer.best_model
                        
                        # Le champion joue contre une IA aléatoire (fraîchement créée)
                        champ_player = AI_Player(model=champion_model, train_mode=False, player_id=1, color="red")

                        #random_player = human_player(2, "blue")
                        random_player = bot
                    
                        plateau_demo = Yavalath()
                        # On affiche ce match pour que vous puissiez voir les progrès (display=True)
                        test=plateau_demo.new_game([champ_player, random_player], parties=1, display=False)
                        if test[0] == champ_player : 
                            victoire += 1
                        elif champ_player in test[2]:
                            nul += 1
                        else :
                            defaite += 1
                        test=plateau_demo.new_game([random_player, champ_player], parties=1, display=False)
                        if test[0] == champ_player : 
                            victoire += 1
                        elif champ_player in test[2]:
                            nul += 1
                        else :
                            defaite += 1
                    print(f"Résultats : {victoire} victoires, {nul} nuls, {defaite} défaites")
                    print("--- Fin de la démonstration ---\n")

    except KeyboardInterrupt:
        print("\nEntraînement interrompu par l'utilisateur.")
        print(f"\nHeure limite atteinte ou interruption.")
    print(f"Total : {gen} générations entraînées.")
    print("Entraînement terminé.")
    # Sauvegarde finale du meilleur modèle
    if trainer.players:
        trainer.players[0].model.save_model("AI/champion_final.pth")
