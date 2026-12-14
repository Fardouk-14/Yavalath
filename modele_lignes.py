"""Un réseau qui lit le plateau ligne par ligne (YavalathLignes), à faire évoluer comme YavalathNN.

Pourquoi : à Yavalath, tout se joue sur des segments de 4 cases (aligner 4 gagne, en aligner exactement 3 perd).
Le réseau entièrement connecté (YavalathNN, environ 100 000 poids) doit redécouvrir chaque ligne séparément ;
celui-ci applique LES MÊMES poids à chacun des 102 segments de 4 cases du plateau (34 par direction), comme
une convolution le long des lignes. Il a environ 900 poids : beaucoup moins d'espace à explorer pour l'évolution.

Calcul, pour une position :
  1. chaque case est vue comme [libre, à moi, à un adversaire] (les deux adversaires d'un trio sont confondus) ;
  2. pour chacun des 102 segments, un petit réseau partagé (lecteur de segment) lit ses 4 cases et renvoie,
     pour chacune des 4 places, K nombres : « ce que ce segment dit de cette case » ;
     le segment est lu dans les deux sens et les deux lectures sont moyennées (pas de sens privilégié) ;
  3. chaque case additionne ce que lui disent tous les segments qui la contiennent (jusqu'à 12) :
     deux menaces qui se croisent sur une case s'additionnent, ce qui permet de repérer une fourchette ;
  4. un deuxième petit réseau partagé (juge de case) transforme ces K nombres en une note,
     plus un biais selon l'anneau de la case (centre, 1er anneau... bord).
La note sort pour les 61 cases dans l'ordre de l'encodage : AI_Player, les réflexes, muter et croiser
s'en servent sans changement (muter et croiser travaillent sur les couches nn.Linear).

Usage : from modele_lignes import YavalathLignes ; AI_Player(model=YavalathLignes())
"""
import os

import torch
import torch.nn as nn

from Yavalath import Yavalath

DIRECTIONS = [(1, 0), (0, 1), (-1, 1)]


def geometrie():
    """Segments de 4 cases (indices dans l'ordre de l'encodage) et anneau de chaque case (0 = centre ... 4 = bord)."""
    plateau = Yavalath()
    coords = [plateau.cases_by_id[i].get_coordonnées() for i in plateau.sorted_cases_id]
    indice = {c: k for k, c in enumerate(coords)}
    segments = []
    for q, r in coords:
        for dq, dr in DIRECTIONS:
            cases = [(q + dq * k, r + dr * k) for k in range(4)]
            if all(c in indice for c in cases):
                segments.append([indice[c] for c in cases])
    anneaux = [max(abs(q), abs(r), abs(q + r)) for q, r in coords]
    return torch.tensor(segments), torch.tensor(anneaux)


class YavalathLignes(nn.Module):
    def __init__(self, k=8, h_segment=16, h_case=8):
        super().__init__()
        segments, anneaux = geometrie()
        # persistent=False : la géométrie n'est pas dans le .pth, et muter / croiser ne la touchent pas
        self.register_buffer("segments", segments, persistent=False)   # (102, 4)
        self.register_buffer("anneaux", anneaux, persistent=False)     # (61,)
        self.k = k
        self.lecteur1 = nn.Linear(4 * 3, h_segment)    # lecteur de segment : 4 cases x 3 canaux
        self.lecteur2 = nn.Linear(h_segment, 4 * k)    # -> K nombres pour chacune des 4 places
        self.juge1 = nn.Linear(k, h_case)              # juge de case
        self.juge2 = nn.Linear(h_case, 1)
        self.biais_anneau = nn.Parameter(torch.randn(5) * 0.1)
        # agrégation : case <- somme des places de segments qui la contiennent, en une multiplication
        agreg = torch.zeros(61, segments.numel())
        agreg[segments.reshape(-1), torch.arange(segments.numel())] = 1.0
        self.register_buffer("agregation", agreg, persistent=False)   # (61, 408)
        self.relu = nn.ReLU()

    def lire(self, cases):
        """cases : (n, S, 4, 3) -> (n, S, 4, K)."""
        n, s = cases.shape[:2]
        h = self.relu(self.lecteur1(cases.reshape(n, s, 12)))
        return self.lecteur2(h).view(n, s, 4, self.k)

    def forward(self, x):
        n = x.shape[0]
        canaux = x.view(n, 4, 61)
        libre, moi = canaux[:, 0], canaux[:, 1]
        adverse = (canaux[:, 2] + canaux[:, 3]).clamp(max=1)            # les adversaires confondus
        plateau = torch.stack([libre, moi, adverse], dim=2)               # (n, 61, 3)
        cases = plateau[:, self.segments]                                 # (n, 102, 4, 3)
        s = self.segments.shape[0]
        deux_sens = self.lire(torch.cat([cases, cases.flip(2)], dim=1))  # une seule lecture, (n, 204, 4, K)
        lu = (deux_sens[:, :s] + deux_sens[:, s:].flip(2)) / 2            # les deux sens de lecture
        somme = self.agregation @ lu.reshape(n, s * 4, self.k)            # (n, 61, K)
        note = self.juge2(self.relu(self.juge1(somme))).squeeze(-1)      # (n, 61)
        return note + self.biais_anneau[self.anneaux]

    # mêmes méthodes que YavalathNN, pour les protocoles et Play.py
    def save_model(self, filepath="yavalath_lignes.pth"):
        torch.save(self.state_dict(), filepath)
        print(f"Modèle sauvegardé dans {filepath}")

    def load_model(self, filepath="yavalath_lignes.pth"):
        if os.path.exists(filepath):
            self.load_state_dict(torch.load(filepath))
            print(f"Modèle chargé depuis {filepath}")
            self.eval()
        else:
            print(f"Fichier {filepath} non trouvé. Le modèle reste tel quel (aléatoire ou précédent).")


if __name__ == "__main__":
    m = YavalathLignes()
    print(f"{m.segments.shape[0]} segments de 4 cases, {sum(p.numel() for p in m.parameters())} poids")
