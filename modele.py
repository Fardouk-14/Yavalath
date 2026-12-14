"""Le réseau (YavalathNN), le joueur qu'il fait jouer (AI_Player), ses réflexes innés,
et les deux opérations génétiques communes aux protocoles d'entraînement : muter et croiser."""
import copy
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from Yavalath import player, Yavalath
from SmartPlayer import SmartPlayer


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
        # un réseau qui a son propre encodage (YavalathLignes2) s'en sert ; sinon, celui du plateau
        encoder = getattr(self.model, "encoder", None)
        state = encoder(plateau, self) if encoder else plateau.encoder(self)
        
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


ECHELLE_MIN = 1e-3   # échelle minimale du bruit de mutation (couche d'un seul poids, ou toute nulle)

def muter(model, sigma, taux):
    """Copie mutée : une part `taux` des poids reçoit un bruit gaussien de sigma x l'écart type de sa couche."""
    child = copy.deepcopy(model)
    child_state = child.state_dict()
    with torch.no_grad():
        for param_key, param_tensor in child_state.items():
            mask = torch.rand_like(param_tensor) < taux
            # écart type de la couche ; une couche d'un seul poids (ou toute nulle) n'en a pas :
            # on prend alors une échelle minimale, sinon le bruit vaudrait NaN ou zéro pour toujours
            echelle = param_tensor.std() if param_tensor.numel() > 1 else param_tensor.abs().mean()
            echelle = torch.nan_to_num(echelle, nan=0.0).clamp(min=ECHELLE_MIN)
            noise = torch.randn_like(param_tensor) * sigma * echelle
            param_tensor += mask * noise
    child.load_state_dict(child_state)
    return child

def croiser(model1, model2):
    """Enfant de deux parents, neurone par neurone (une ligne de poids et son biais viennent du même parent)."""
    child = copy.deepcopy(model1)
    with torch.no_grad():
        for name, layer in child.named_children():
            if isinstance(layer, nn.Linear):
                l1, l2 = getattr(model1, name), getattr(model2, name)
                mask = torch.rand(layer.out_features) < 0.5          # un tirage par neurone
                layer.weight.copy_(torch.where(mask[:, None], l1.weight, l2.weight))
                layer.bias.copy_(torch.where(mask, l1.bias, l2.bias))
    return child
