"""Réseau qui lit les lignes, version 2 (YavalathLignes2) : il distingue ses adversaires.

Différence avec YavalathLignes (modele_lignes.py), qui confond les deux adversaires d'un trio
(J3 - J2 - libre - J3 lui paraissait une menace de 4) :
  - 5 canaux par case, vus par le joueur qui réfléchit (J1) :
      libre, moi (J1), suivant (J2), précédent (J3), pion d'un joueur éliminé ;
    J2 est le prochain joueur encore en jeu, J3 l'autre (en trio : le suivant du suivant) ;
    les pions d'un joueur éliminé vont dans le canal « éliminé » : au réseau d'apprendre qu'ils ne menacent plus ;
  - un voyant duel / trio : +1 tant que trois joueurs sont en jeu, -1 sinon (duel d'origine ou trio réduit à deux).
    Le lecteur ne voit que 4 cases : sans ce voyant, il ne saurait pas si J3 existe.
Le voyant entre dans le lecteur de segment et dans le juge de case. 990 poids.

Le réseau encode lui-même le plateau (méthode encoder) : AI_Player s'en sert à la place de Yavalath.encoder.
depuis_lignes(ancien) fabrique un YavalathLignes2 qui joue EXACTEMENT comme un YavalathLignes :
poids « adverse » recopiés dans J2, J3 et éliminé, poids du voyant à zéro.
"""
import os

import torch
import torch.nn as nn

from modele_lignes import geometrie

NB_CANAUX = 5          # libre, moi, suivant, précédent, éliminé


def adversaires_vus_par(plateau, joueur):
    """(suivant, précédent, éliminés) dans l'ordre de jeu, vus par `joueur`."""
    joueurs = plateau.players
    k = joueurs.index(joueur)
    autres = [joueurs[(k + d) % len(joueurs)] for d in range(1, len(joueurs))]   # ordre de jeu après moi
    vivants = [p for p in autres if not p.has_lost]
    eliminés = [p for p in autres if p.has_lost]
    suivant = vivants[0] if vivants else None
    precedent = vivants[1] if len(vivants) > 1 else None
    return suivant, precedent, eliminés


class YavalathLignes2(nn.Module):
    def __init__(self, k=8, h_segment=16, h_case=8):
        super().__init__()
        segments, anneaux = geometrie()
        self.register_buffer("segments", segments, persistent=False)   # (102, 4)
        self.register_buffer("anneaux", anneaux, persistent=False)     # (61,)
        self.k = k
        self.lecteur1 = nn.Linear(4 * NB_CANAUX + 1, h_segment)   # 4 cases x 5 canaux + le voyant
        self.lecteur2 = nn.Linear(h_segment, 4 * k)
        self.juge1 = nn.Linear(k + 1, h_case)                     # 8 nombres + le voyant
        self.juge2 = nn.Linear(h_case, 1)
        self.biais_anneau = nn.Parameter(torch.randn(5) * 0.1)
        agreg = torch.zeros(61, segments.numel())
        agreg[segments.reshape(-1), torch.arange(segments.numel())] = 1.0
        self.register_buffer("agregation", agreg, persistent=False)   # (61, 408)
        self.relu = nn.ReLU()

    @staticmethod
    def encoder(plateau, joueur):
        """5 x 61 valeurs (libre, moi, suivant, précédent, éliminé), puis le voyant (+1 trio, -1 duel)."""
        cases = [plateau.cases_by_id[i] for i in plateau.sorted_cases_id]
        suivant, precedent, eliminés = adversaires_vus_par(plateau, joueur)
        canaux = [plateau.legal_moves(),
                  [c.player is joueur for c in cases],
                  [suivant is not None and c.player is suivant for c in cases],
                  [precedent is not None and c.player is precedent for c in cases],
                  [c.player is not None and c.player in eliminés for c in cases]]
        voyant = 1.0 if precedent is not None else -1.0
        return [float(v) for canal in canaux for v in canal] + [voyant]

    def lire(self, cases, voyant):
        """cases : (n, S, 4, 5), voyant : (n, 1) -> (n, S, 4, K)."""
        n, s = cases.shape[:2]
        entree = torch.cat([cases.reshape(n, s, 4 * NB_CANAUX), voyant[:, None, :].expand(n, s, 1)], dim=2)
        h = self.relu(self.lecteur1(entree))
        return self.lecteur2(h).view(n, s, 4, self.k)

    def forward(self, x):
        n = x.shape[0]
        plateau = x[:, :NB_CANAUX * 61].view(n, NB_CANAUX, 61).transpose(1, 2)   # (n, 61, 5)
        voyant = x[:, NB_CANAUX * 61:]                                            # (n, 1)
        cases = plateau[:, self.segments]                                         # (n, 102, 4, 5)
        s = self.segments.shape[0]
        deux_sens = self.lire(torch.cat([cases, cases.flip(2)], dim=1), voyant)   # (n, 204, 4, K)
        lu = (deux_sens[:, :s] + deux_sens[:, s:].flip(2)) / 2
        somme = self.agregation @ lu.reshape(n, s * 4, self.k)                    # (n, 61, K)
        entree_juge = torch.cat([somme, voyant[:, None, :].expand(n, 61, 1)], dim=2)
        note = self.juge2(self.relu(self.juge1(entree_juge))).squeeze(-1)        # (n, 61)
        return note + self.biais_anneau[self.anneaux]

    def save_model(self, filepath="yavalath_lignes2.pth"):
        torch.save(self.state_dict(), filepath)
        print(f"Modèle sauvegardé dans {filepath}")

    def load_model(self, filepath="yavalath_lignes2.pth"):
        if os.path.exists(filepath):
            self.load_state_dict(torch.load(filepath))
            print(f"Modèle chargé depuis {filepath}")
            self.eval()
        else:
            print(f"Fichier {filepath} non trouvé. Le modèle reste tel quel (aléatoire ou précédent).")


def depuis_lignes(ancien):
    """Un YavalathLignes2 qui joue exactement comme `ancien` (un YavalathLignes) : un pion adverse,
    quel que soit son canal (suivant, précédent, éliminé), pèse ce que pesait « adverse » ; le voyant pèse zéro."""
    m = YavalathLignes2(k=ancien.k, h_segment=ancien.lecteur1.out_features, h_case=ancien.juge1.out_features)
    with torch.no_grad():
        w1 = ancien.lecteur1.weight                     # (h, 12) : place * 3 + canal (libre, moi, adverse)
        w2 = torch.zeros_like(m.lecteur1.weight)        # (h, 21) : place * 5 + canal, puis le voyant
        for place in range(4):
            w2[:, place * 5 + 0] = w1[:, place * 3 + 0]
            w2[:, place * 5 + 1] = w1[:, place * 3 + 1]
            for canal in (2, 3, 4):
                w2[:, place * 5 + canal] = w1[:, place * 3 + 2]
        m.lecteur1.weight.copy_(w2)
        m.lecteur1.bias.copy_(ancien.lecteur1.bias)
        m.lecteur2.load_state_dict(ancien.lecteur2.state_dict())
        j1 = torch.zeros_like(m.juge1.weight)
        j1[:, :ancien.k] = ancien.juge1.weight
        m.juge1.weight.copy_(j1)
        m.juge1.bias.copy_(ancien.juge1.bias)
        m.juge2.load_state_dict(ancien.juge2.state_dict())
        m.biais_anneau.copy_(ancien.biais_anneau)
    m.eval()
    return m


if __name__ == "__main__":
    m = YavalathLignes2()
    print(f"{m.segments.shape[0]} segments de 4 cases, {sum(p.numel() for p in m.parameters())} poids")
