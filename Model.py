import math   
import copy
import random
import os
import time
import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from Yavalath import player, Yavalath
from SmartPlayer import SmartPlayer
import multiprocessing as mp
import json
import io
import sqlite3
from ExpertPlayer import ExpertPlayer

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
NB_CANDIDATS = 3                       # les 3 premiers nouveaux réseaux du tournoi passent l'examen
EXAMEN_ERREURS = (0.9, 0.7, 0.5, 0.3)  # niveaux de l'Expert ; une partie vaut (1 - erreur)
EXAMEN_GRAINES = 25                    # 25 ouvertures x 2 côtés = 50 parties par niveau
EXAMEN_PAS = 0.02                      # pas de l'horloge fictive (0.0025 : Expert plus fort, examen 100 fois plus lent)
# les notes ne se comparent qu'entre examens identiques : on enregistre la configuration avec chaque note
EXAMEN_CONFIG = f"erreurs={','.join(map(str, EXAMEN_ERREURS))};graines={EXAMEN_GRAINES};pas={EXAMEN_PAS}"
_CANDIDATS = None                      # modèles à examiner ; les workers en héritent (fork)

class HorlogeFixe:
    """Horloge fictive : elle avance d'un pas à chaque lecture. L'Expert de l'examen réfléchit
    alors à quantité de calcul fixe, quelle que soit la charge de la machine (examen reproductible)."""
    def __init__(self, pas):
        self.t, self.pas = 0.0, pas
    def perf_counter(self):
        self.t += self.pas
        return self.t

def jouer_examen(tache):
    """Une partie d'examen. Pour une même tâche, c'est toujours la même partie (mêmes graines)."""
    i, erreur, graine, reseau_commence = tache
    import ExpertPlayer as module_expert
    module_expert.time = HorlogeFixe(EXAMEN_PAS)  # dans ce worker seulement, jamais dans le tournoi
    random.seed(graine)                           # mêmes 4 coups d'ouverture à chaque génération
    expert = ExpertPlayer(id=-1, color="green", temps=0.05, erreur=erreur)
    expert.rng = random.Random(graine)            # mêmes coups au hasard de l'Expert
    reseau = AI_Player(model=_CANDIDATS[i], train_mode=False)
    expert.reset(); reseau.reset()
    ordre = [reseau, expert] if reseau_commence else [expert, reseau]
    w, l, d = Yavalath().new_game(ordre, parties=1, display=False, coups_aleatoires=4)
    points = 1.0 if w is reseau else (0.5 if reseau in d else 0.0)
    return i, points * (1 - erreur)

def ouvrir_records(chemin=FICHIER_RECORDS):
    db = sqlite3.connect(chemin)
    db.execute("""CREATE TABLE IF NOT EXISTS examens (
        id INTEGER PRIMARY KEY,
        horodatage TEXT,      -- date et heure de l'examen
        generation INTEGER,   -- génération du run (repart de 0 avec --checkpoint)
        joueur TEXT,          -- adresse mémoire du joueur, en hexadécimal
        score REAL,           -- note d'examen en %
        examen TEXT,          -- configuration de l'examen (EXAMEN_CONFIG)
        reseau BLOB)          -- poids du réseau ; gardés pour les NB_RECORDS meilleurs seulement""")
    return db

def reseau_vers_blob(model):
    tampon = io.BytesIO()
    torch.save(model.state_dict(), tampon)
    return tampon.getvalue()

def blob_vers_reseau(blob):
    m = YavalathNN()
    m.load_state_dict(torch.load(io.BytesIO(blob)))
    m.eval()
    return m

def charger_records(db, nombre=NB_RECORDS):
    """Les meilleurs réseaux gardés, pour la configuration d'examen actuelle : [(id, score, generation, modèle)]."""
    lignes = db.execute("""SELECT id, score, generation, reseau FROM examens
                           WHERE reseau IS NOT NULL AND examen = ? ORDER BY score DESC LIMIT ?""",
                        (EXAMEN_CONFIG, nombre)).fetchall()
    return [(i, s, g, blob_vers_reseau(b)) for i, s, g, b in lignes]

def exporter_records(dossier="AI/records"):
    """Écrit les records gardés en .pth (pour banc.py ou Play.py)."""
    os.makedirs(dossier, exist_ok=True)
    db = ouvrir_records()
    for i, s, g, m in charger_records(db):
        chemin = f"{dossier}/record_{i}_g{g}_{s:.1f}.pth"
        m.save_model(chemin)
    db.close()




def _init_worker():
    """Exécuté une fois au démarrage de chaque worker."""
    torch.set_num_threads(1)  # un worker = un cœur, sinon torch se marche dessus
    graine = (os.getpid() * 1000003 + time.time_ns()) % 2**32
    random.seed(graine)       # sinon tous les workers tirent les MÊMES nombres au hasard
    torch.manual_seed(graine)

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
def symetries_plateau():
    """Les 12 symétries de l'hexagone (6 rotations, 6 réflexions), sous forme de permutations.

    Renvoie un tenseur (12, 61) : la case n° i (dans l'ordre de l'encodage) va en case n° p[g, i]
    par la symétrie g. Rotation de 60° : (q, r) -> (-r, q + r). Réflexion : (q, r) -> (r, q).
    """
    plateau = Yavalath()
    coords = [plateau.cases_by_id[i].get_coordonnées() for i in plateau.sorted_cases_id]
    numero = {c: k for k, c in enumerate(coords)}
    perms = []
    for miroir in (False, True):
        for sixiemes in range(6):
            p = []
            for q, r in coords:
                if miroir:
                    q, r = r, q
                for _ in range(sixiemes):
                    q, r = -r, q + r
                p.append(numero[(q, r)])
            perms.append(p)
    return torch.tensor(perms)

class YavalathNN(nn.Module):
    def __init__(self, input_size=61*4, output_size=61, hidden_size=128, symetrique=True):
        super(YavalathNN, self).__init__()
        # Le réseau voit le plateau sous ses 12 orientations et fait la moyenne.
        # persistent=False : ces index ne vont pas dans le .pth, et mutate/make_child ne les touchent pas.
        self.symetrique = symetrique
        p = symetries_plateau()
        self.register_buffer("sym_p", p, persistent=False)                          # case i -> case p[g, i]
        self.register_buffer("sym_inv", torch.argsort(p, dim=1), persistent=False)  # permutation inverse
        
        self.fc1 = nn.Linear(input_size, hidden_size*2)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(hidden_size*2, hidden_size)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(hidden_size, hidden_size // 2)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(0.2)
        
        self.output = nn.Linear(hidden_size // 2, output_size)
        
    def reseau(self, x):
        x = self.relu1(self.fc1(x))
        x = self.dropout1(x)
        
        x = self.relu2(self.fc2(x))
        x = self.dropout2(x)
        
        x = self.relu3(self.fc3(x))
        x = self.dropout3(x)
        
        x = self.output(x)
        return x
    def forward(self, x):
        if not self.symetrique:
            return self.reseau(x)
        n, g = x.shape[0], self.sym_p.shape[0]
        vues = x.view(n, 4, 61)[:, :, self.sym_inv]                  # les 12 plateaux transformés
        vues = vues.permute(2, 0, 1, 3).reshape(g * n, 4 * 61)       # en un seul calcul
        sorties = self.reseau(vues).view(g, n, 61)
        sorties = sorties.gather(2, self.sym_p[:, None, :].expand(g, n, 61))  # remises à l'endroit
        return sorties.mean(dim=0)
    # --- Nouvelles méthodes de gestion du modèle ---
    def save_model(self, filepath="yavalath_model.pth"):
        torch.save(self.state_dict(), filepath)
        print(f"Modèle sauvegardé dans {filepath}")

    def load_model(self, filepath="yavalath_model.pth"):
        if os.path.exists(filepath):
            self.load_state_dict(torch.load(filepath))
            print(f"Modèle chargé depuis {filepath}")
            self.eval() # Important pour désactiver le Dropout en mode jeu
        else:
            print(f"Fichier {filepath} non trouvé. Le modèle reste tel quel (aléatoire ou précédent).")


# Initialiser le modèle
model = YavalathNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

class AI_Player(player):

    def __init__(self, model_path=None, train_mode=False,model=None, player_id=None, color=None, reflexes=True):
        self.reflexes = reflexes  # True : ne joue jamais un coup fatal s'il a mieux (voir coups_reflexes)
        if not color :
            color="red"
        #génère un hash pour générer un id unique
        super().__init__(id(self), color)
        if model is not None:
            self.model = model
        elif model_path:
            self.model = YavalathNN()
            self.model.load_model(model_path)
        else:
            self.model = YavalathNN()
        #else:
            #print(f"Joueur {player_id}: Modèle initialisé aléatoirement.")

        self.train_mode = train_mode
        if self.train_mode:
            self.model.train()
        else:
            self.model.eval()

    def save(self, filename):
        self.model.save_model(filename)

    def jouer(self, plateau):
        move=self.choisir_case(plateau)
        if plateau.jouer_coup(move, self):
            self.mémoriser_case(plateau, move)
        return move
    def choisir_case(self, plateau):
        state = plateau.encoder(self)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)  # Ajouter une dimension batch
        # En mode jeu (eval), on désactive le calcul des gradients pour aller plus vite
        # En mode train, on les garde (bien que pour l'inférence simple ici ce ne soit pas critique, c'est utile pour l'apprentissage futur)
        if self.train_mode:
             output = self.model(state_tensor)
        else:
            with torch.no_grad():
                output = self.model(state_tensor)
        
        # Masquage
        # tableau des coups légaux (True légal/False illégal)
        legal_moves = plateau.legal_moves()
        #atributer -inf aux sorties correspondant aux coups illégaux
        for idx, legal in enumerate(legal_moves):
            if not legal:
                output[0][idx] = float('-inf')
        if self.reflexes:
            permis = coups_reflexes(plateau, self)
            for idx, case_id in enumerate(plateau.sorted_cases_id):
                if case_id not in permis:
                    output[0][idx] = float('-inf')
        
        

        # Exploration vs Exploitation (Epsilon-Greedy - utile pour l'entraînement)
        # Si on entraîne, parfois on joue au hasard pour découvrir de nouveaux coups
        if self.train_mode and random.random() < 0.1:
            # legal_moves est une liste de booléens
            legal_indices = [idx for idx, is_legal in enumerate(legal_moves) if is_legal]
            if legal_indices:
                action_index = random.choice(legal_indices)
            else:
                action_index = torch.argmax(output, dim=1).item()
        else:
            action_index = torch.argmax(output, dim=1).item()
            
        move = plateau.sorted_cases_id[action_index]
        return move
    
def coups_reflexes(plateau, joueur):
    """Réflexes innés (pas appris) : les cases que le joueur a le droit de jouer.
      1. s'il peut aligner 4, il ne joue que ça ;
      2. sinon il évite d'aligner exactement 3, et bloque un adversaire qui pourrait aligner 4 ;
      3. si tout est interdit (position perdue), toutes les cases libres restent permises.
    Le réseau choisit ensuite parmi ces cases : l'évolution travaille sur la stratégie, pas sur les réflexes."""
    def aligne(case_id, p, n):
        q, r = plateau.get_case_by_id(case_id).get_coordonnées()
        return SmartPlayer.creates_line(None, plateau, q, r, p, n)   # creates_line n'utilise pas self
    libres = plateau.get_empty_cases()
    gagnants = [c for c in libres if aligne(c, joueur, 4)]
    if gagnants:
        return set(gagnants)
    menaces = {c for p in plateau.players if p is not joueur and not p.has_lost
               for c in libres if aligne(c, p, 4)}
    surs = {c for c in libres if not aligne(c, joueur, 3) and (not menaces or c in menaces)}
    return surs or set(libres)
    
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
        self.db = ouvrir_records()
        records = charger_records(self.db)
        if records:
            print("Records : " + ", ".join(f"{s:.1f} % (gén. {g})" for _, s, g, _ in records))

    def examiner(self, classement):
        """Les meilleurs nouveaux réseaux passent le même examen contre l'Expert. Toutes les notes sont
        gardées dans la base ; les poids, seulement pour les NB_RECORDS meilleurs."""
        global _CANDIDATS
        candidats = [p for p in classement
                     if isinstance(p, AI_Player) and not getattr(p, "origine", None)
                     and not getattr(p, "examine", False)][:NB_CANDIDATS]
        if not candidats:
            return
        _CANDIDATS = [p.model for p in candidats]
        taches = [(i, e, g, c) for i in range(len(candidats)) for e in EXAMEN_ERREURS
                  for g in range(EXAMEN_GRAINES) for c in (True, False)]
        notes = [0.0] * len(candidats)
        nb_workers = max(1, (os.cpu_count() or 2) - 2)
        with mp.get_context("fork").Pool(nb_workers, initializer=_init_worker) as pool:
            for i, pts in pool.imap_unordered(jouer_examen, taches, chunksize=2):
                notes[i] += pts
        maximum = 2 * EXAMEN_GRAINES * sum(1 - e for e in EXAMEN_ERREURS)
        maintenant = datetime.datetime.now().isoformat(timespec="seconds")
        ancien_record = self.db.execute("SELECT MAX(score) FROM examens WHERE examen = ?",
                                        (EXAMEN_CONFIG,)).fetchone()[0]
        pourcents = [round(100 * n / maximum, 2) for n in notes]
        for p, pourcent in zip(candidats, pourcents):
            p.examine = True                      # un élite gardé n'est pas réexaminé
            self.db.execute("INSERT INTO examens (horodatage, generation, joueur, score, examen, reseau) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (maintenant, self.generation, f"{p.id:x}", pourcent,
                             EXAMEN_CONFIG, reseau_vers_blob(p.model)))
        # on ne garde les poids que des NB_RECORDS meilleurs de la configuration d'examen actuelle
        self.db.execute("""UPDATE examens SET reseau = NULL WHERE reseau IS NOT NULL AND id NOT IN
                           (SELECT id FROM examens WHERE reseau IS NOT NULL AND examen = ?
                            ORDER BY score DESC LIMIT ?)""", (EXAMEN_CONFIG, NB_RECORDS))
        self.db.commit()
        if ancien_record is None or max(pourcents) > ancien_record:
            print(f"    * Nouveau record : {max(pourcents):.2f} %")
        tops = self.db.execute("SELECT score FROM examens WHERE reseau IS NOT NULL ORDER BY score DESC").fetchall()
        print("    Examen : " + ", ".join(f"{x:.2f} %" for x in pourcents)
              + " | records : " + ", ".join(f"{s:.2f}" for (s,) in tops))

    def sauver_etat(self, chemin_modele):
        etat = {
            "generation": self.generation,
            "modele": chemin_modele,
            "autorate": self.autorate,
            "mutation_rate": self.mutation_rate,
            "sigma": self.sigma,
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
        child = copy.deepcopy(model)
        child_state = child.state_dict()
        if self.autorate:
            g = self.generation
            self.sigma = SIGMA_MIN + (SIGMA_0 - SIGMA_MIN) * math.exp(-g / TAU)
            self.mutation_rate = math.exp(random.uniform(math.log(RATE_MIN), math.log(RATE_MAX)))
        with torch.no_grad():
            for param_key, param_tensor in child_state.items():
                mask = torch.rand_like(param_tensor) < self.mutation_rate
                noise = torch.randn_like(param_tensor) * self.sigma * param_tensor.std()
                param_tensor += mask * noise
        child.load_state_dict(child_state)
        return child

    
    def make_child(self, model1, model2):
        """Crée un enfant à partir de deux modèles parents"""
        child = copy.deepcopy(model1)
        with torch.no_grad():
            for name, layer in child.named_children():
                if isinstance(layer, nn.Linear):
                    l1, l2 = getattr(model1, name), getattr(model2, name)
                    mask = torch.rand(layer.out_features) < 0.5          # un tirage par neurone
                    layer.weight.copy_(torch.where(mask[:, None], l1.weight, l2.weight))
                    layer.bias.copy_(torch.where(mask, l1.bias, l2.bias))
        return self.mutate(child)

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

        # Génération de mutants pour remplir 1/5 de la population
        while len(next_gen) < int(self.population_size*.35):
            parent = random.choice(selected_models)
            child = self.mutate(parent.model)
            joueur_child = AI_Player(model=child, train_mode=False)
            joueur_child.reset()
            next_gen.append(joueur_child)
        while len(next_gen) < int(self.population_size*0.6):
            parent1, parent2 = random.sample(selected_models, 2)
            child = self.make_child(parent1.model, parent2.model)
            joueur_child = AI_Player(model=child, train_mode=False)
            joueur_child.reset()
            next_gen.append(joueur_child)
        # ajout de la génération 40 des instantanés DOSSIER_INSTANTANES/40.pth si disponible
        for _, score, gen_record, modele in charger_records(self.db):   # panthéon mobile
            if len(next_gen) >= int(self.population_size*0.8):
                break
            joueur_nouveau = AI_Player(train_mode=False, model=modele)
            joueur_nouveau.origine = "record"
            joueur_nouveau.reset()
            next_gen.append(joueur_nouveau)
        pantheon = [f for f in os.listdir(DOSSIER_PANTHEON) if f.endswith(".pth")]
        if pantheon:
            # on trie les modèles entraînés par ordre antérieur (les plus anciens en premier) par rapport à la date de modification, le plus récent en premier
            pantheon.sort(key=lambda f: os.path.getmtime(f"{DOSSIER_PANTHEON}/{f}"), reverse=True)
            while (len(next_gen) < int(self.population_size*0.8)) and pantheon:
                model_file = pantheon.pop(0)
                joueur_nouveau = AI_Player(train_mode=False, model=YavalathNN())
                joueur_nouveau.model.load_model(f"{DOSSIER_PANTHEON}/{model_file}")
                joueur_nouveau.origine = "pantheon"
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
                joueur_nouveau = AI_Player(train_mode=False, model=YavalathNN())
                joueur_nouveau.model.load_model(f"{DOSSIER_INSTANTANES}/{model_file}")
                joueur_nouveau.origine = "instantane"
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
