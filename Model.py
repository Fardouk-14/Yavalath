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
PARAM_FILE = "AI/param.json"


SIGMA_0, SIGMA_MIN, TAU = 0.3, 0.02, 200   # sigma : 30 % au départ, jamais moins de 2 %
RATE_MIN, RATE_MAX = 0.02, 0.5             # part des poids touchés, tirée pour chaque enfant
BAREME = {"duel": 4.0, "duel_hasard": 1.0, "trio": 2.0}
_POPULATION = None  # rempli juste avant de créer le pool ; les workers en héritent (fork)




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
            pts[w.id]["win"] += score
        for p in l:
            if p.id in pts: pts[p.id]["loss"] -= score / 4
        for p in d:
            if p.id in pts: pts[p.id]["draw"] += score / 2
    return pts

class YavalathNN(nn.Module):
    def __init__(self, input_size=61*4, output_size=61, hidden_size=128):
        super(YavalathNN, self).__init__()
        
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
        
    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.dropout1(x)
        
        x = self.relu2(self.fc2(x))
        x = self.dropout2(x)
        
        x = self.relu3(self.fc3(x))
        x = self.dropout3(x)
        
        x = self.output(x)
        return x
    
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

    def __init__(self, model_path=None, train_mode=False,model=None, player_id=None, color=None):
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
            s["total"] = s["win"] + s["loss"] + s["draw"]
                
        # 2.5 on filtre les joueurs qui sont des SmartPlayer (si on en a ajouté pour remplir la population) pour ne pas les sélectionner
        for player in self.players:
            if isinstance(player, SmartPlayer):
                self.scores[player.id]["total"] = -999999999 # On les met en bas du classement pour ne pas les sélectionner
                
                #player.wins = -1   # ancienne implémentation
        # 3. Tri par score accumulé
        # self.players.sort(key=lambda p: p.wins, reverse=True) # ancienne implémentation
        # tri des ID de joueurs dans self.score selon leur score de win et récupération d'une liste triée
        #scores_board = sorted(self.scores.keys(), key=lambda id: self.scores[id]["win"], reverse=True)
        # Sélection des meilleurs
        num_selected = max(2, int(self.population_size*0.2)) # On garde au moins 2
        # récupérations des meilleurs players selon les id du scores_board
        classement = sorted(self.players, key=lambda p: self.scores[p.id]["total"], reverse=True)
        selected_models = classement[:num_selected]
        #selected_models = [p for p in self.players[:num_selected]]  # ancienne implémentation
        #ajoutés à la prochaine génération
        next_gen = list(selected_models)
        # Sauvegarde du meilleur modèle
        self.best_model = next_gen[0].model
        self.best_model.save_model(f"AI/best.pth")
        self.sauver_etat("AI/best.pth")
        print(f"Meilleur score cette génération : {self.scores[next_gen[0].id]['total']} points.")
        # Réinitialisation des scores des joueurs sélectionnés et génération suivante

        for player in next_gen:
            player.reset() # Réinitialisation des scores
        # Génération de mutants pour remplir 1/5 de la population
        while len(next_gen) < int(self.population_size*0.4):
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
        # Remplissage aléatoire pour le reste
        while len(next_gen) < int(self.population_size*0.8):
            joueur_nouveau = AI_Player(train_mode=False,model=YavalathNN())
            joueur_nouveau.reset()
            next_gen.append(joueur_nouveau)
        while len(next_gen) < self.population_size:
            bot_difficulty = random.choice([0,1,2,3,4,5,0,1,2,3,4,0,1,2,3,0,1,2,0,1,0])
            joueur_nouveau = SmartPlayer(id=len(next_gen), color="green", difficulty=bot_difficulty)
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

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--heure_arret", type=int, help="Heure d'arrêt (0-23)")
    parser.add_argument("--minute_arret", type=int, help="Minute d'arrêt (0-59)")
    args = parser.parse_args()
    if args.heure_arret is not None:
        HEURE_ARRET = args.heure_arret
    if args.minute_arret is not None:
        MINUTE_ARRET = args.minute_arret

    auto=False  # Mettre à False pour voir les démonstrations
    Ennemies=[SmartPlayer(id=0, color="blue", difficulty=0), SmartPlayer(id=1, color="red", difficulty=1),
              SmartPlayer(id=2, color="green", difficulty=2),SmartPlayer(id=3, color="yellow", difficulty=3),
              SmartPlayer(id=4, color="purple", difficulty=4),SmartPlayer(id=5, color="orange", difficulty=5)]                    
    print("Démarrage de l'entraînement...")
    
    # 1. Configuration de l'entraîneur
    # population_size=20 : 20 IA différentes vont s'affronter
    # mutation_rate=0.05 : 5% de chance qu'un poids change lors d'une mutation
    trainer = EvolutionTrainer(population_size=20, mutation_rate=0.05, sigma=0.1, autorate=True)
    
    # 2. Création de la première génération (aléatoire)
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
                trainer.best_model.save_model(f"trainning/{trainer.generation}.pth")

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
