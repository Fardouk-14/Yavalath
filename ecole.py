"""École : un réseau apprend à imiter un maître (ExpertPlayer ou SmartPlayer), par évolution uniquement.

Trois étapes :
  1. Leçons : deux maîtres jouent entre eux. À chaque coup, on note la position
     (plateau.encoder) et la qualité de chaque case selon le maître (son classement).
     Maître par défaut : l'ExpertPlayer (--maitre expert), qui note chaque case par une petite
     recherche alpha-bêta ; il joue avec un peu d'erreur pour varier les parties.
     Les leçons sont sauvegardées dans AI/lecons_expert.pt (ou AI/lecons_niv<N>.pt pour un
     SmartPlayer) et réutilisées ensuite.
     Avec --eleve, s'y ajoutent des leçons tirées des parties de l'ÉLÈVE contre l'Expert :
     à chaque coup de l'élève, l'Expert note toutes les cases. L'élève apprend ainsi à se tirer
     des positions qu'il crée lui-même (méthode « DAgger »). Avec --tours N, on recommence N fois :
     le diplômé du tour devient l'élève du tour suivant, et les leçons s'accumulent dans
     AI/lecons_eleve.pt.
  2. Évolution : la note d'un réseau est la qualité moyenne des coups qu'il choisit.
     Pas de partie à jouer : toutes les positions passent dans le réseau en un seul calcul.
     Sélection, mutation et croisement sont ceux de ancien_protocole.py (EvolutionTrainer).
  3. Diplôme : le meilleur réseau est sauvegardé dans AI/diplome.pth, puis il passe
     un examen contre les SmartPlayers de niveau 0 à 2, des deux côtés, et contre
     l'ExpertPlayer à plusieurs taux d'erreur.

Exemples :
  python ecole.py                       # maître Expert, 500 parties de leçons, 300 générations
  python ecole.py --maitre smart --niveau 2 --generations 1000
  python ecole.py --nouvelles-lecons    # regénère les leçons même si le fichier existe
  python ecole.py --eleve AI/diplome.pth --tours 3 --generations 150   # leçons tirées des parties de l'élève
"""
import argparse
import multiprocessing as mp
import os
import random
import time

import contextlib
import io

import torch

from modele import YavalathNN, AI_Player
from ancien_protocole import EvolutionTrainer
from SmartPlayer import SmartPlayer
from Yavalath import Yavalath
from ExpertPlayer import ExpertPlayer


# ---------------------------------------------------------------- 1. Leçons

class Maitre(SmartPlayer):
    """SmartPlayer qui note chaque position où il joue, avec la qualité de chaque case."""

    def __init__(self, id, color, difficulty):
        super().__init__(id, color, difficulty)
        self.lecons = []

    def jouer(self, plateau):
        coups = self.evaluate_best_move(plateau)          # {case_id: note}, cases libres seulement
        self.lecons.append((plateau.encoder(self), qualites(plateau, coups)))
        coup = self.choisir_coup(coups)
        if plateau.jouer_coup(coup, self):
            self.mémoriser_case(plateau, coup)
        return coup


class MaitreExpert(ExpertPlayer):
    """ExpertPlayer qui note chaque position où il joue, avec la qualité de chaque case."""

    def __init__(self, id, color, erreur, profondeur):
        super().__init__(id, color, temps=0.05, erreur=erreur)
        self.profondeur = profondeur
        self.lecons = []

    def jouer(self, plateau):
        coups = self.noter_coups(plateau, self.profondeur)    # {case_id: note}, cases libres seulement
        if len(coups) > 1:                                    # un seul coup possible : rien à apprendre
            self.lecons.append((plateau.encoder(self), qualites(plateau, coups)))
        return super().jouer(plateau)


def creer_maitre(maitre, id, color, niveau, erreur, profondeur):
    if maitre == "expert":
        return MaitreExpert(id, color, erreur, profondeur)
    return Maitre(id, color, niveau)


class EleveNote(AI_Player):
    """L'élève joue avec son réseau (et ses réflexes) ; à chacun de ses coups, l'Expert note toutes les cases."""

    def __init__(self, model, profondeur):
        super().__init__(model=model, train_mode=False)
        self.juge = ExpertPlayer(98, "white")
        self.profondeur = profondeur
        self.lecons = []

    def choisir_case(self, plateau):
        coups = self.juge.noter_coups(plateau, self.profondeur, pour=self)
        if len(coups) > 1:
            self.lecons.append((plateau.encoder(self), qualites(plateau, coups)))
        return super().choisir_case(plateau)


def qualites(plateau, coups):
    """Qualité de chaque case entre 0 et 1, d'après le CLASSEMENT du maître (pas ses notes,
    qui vont de -10000 à +10000). Meilleur coup = 1, pire = 0, égalités = même valeur.
    Les cases occupées valent 0 (le réseau ne peut pas les jouer de toute façon)."""
    q = [0.0] * 61
    notes = sorted(coups.values(), reverse=True)
    n = len(notes)
    for case_id, note in coups.items():
        meilleurs = sum(1 for x in notes if x > note)     # coups strictement meilleurs
        q[plateau.id_to_index[case_id]] = 1.0 - meilleurs / (n - 1) if n > 1 else 1.0
    return q


def _graine():
    graine = (os.getpid() * 1000003 + time.time_ns()) % 2**32
    random.seed(graine)
    torch.manual_seed(graine)


def jouer_parties_lecons(args):
    """Joue `nb` parties maître contre maître et renvoie les leçons (exécuté dans un worker)."""
    maitre, niveau, erreur, profondeur, nb = args
    lecons = []
    for _ in range(nb):
        a = creer_maitre(maitre, 1, "red", niveau, erreur, profondeur)
        b = creer_maitre(maitre, 2, "blue", niveau, erreur, profondeur)
        # ouvertures variées : sans elles, les parties entre maîtres se ressemblent toutes
        Yavalath().new_game([a, b], parties=1, display=False, coups_aleatoires=random.randint(0, 4))
        lecons += a.lecons + b.lecons
    return lecons


def jouer_parties_eleve(args):
    """Joue `nb` parties élève contre Expert (erreur tirée entre 0,3 et 0,9) et renvoie les leçons de l'élève."""
    chemin, profondeur, nb = args
    model = YavalathNN()
    with contextlib.redirect_stdout(io.StringIO()):
        model.load_model(chemin)
    lecons = []
    for _ in range(nb):
        eleve = EleveNote(model, profondeur)
        adversaire = ExpertPlayer(99, "green", temps=0.05, erreur=random.uniform(0.3, 0.9))
        ordre = [eleve, adversaire] if random.random() < 0.5 else [adversaire, eleve]
        Yavalath().new_game(ordre, parties=1, display=False, coups_aleatoires=random.randint(0, 2))
        lecons += eleve.lecons
    return lecons


def preparer_lecons_eleve(chemin_eleve, nb_parties, profondeur, nb_workers):
    t0 = time.time()
    paquets = [(chemin_eleve, profondeur, 2)] * (nb_parties // 2) + \
              ([(chemin_eleve, profondeur, 1)] if nb_parties % 2 else [])
    lecons = []
    # « spawn » et non « fork » : après l'école, torch a lancé ses threads dans ce processus, et des
    # workers créés par fork resteraient bloqués (piège connu de torch avec fork)
    with mp.get_context("spawn").Pool(nb_workers, initializer=_graine) as pool:
        for morceau in pool.imap_unordered(jouer_parties_eleve, paquets):
            lecons += morceau
    X = torch.tensor([x for x, _ in lecons], dtype=torch.float32)
    Q = torch.tensor([q for _, q in lecons], dtype=torch.float32)
    print(f"{len(lecons)} positions tirées des parties de {chemin_eleve} ({time.time() - t0:.0f} s)")
    return X, Q


def preparer_lecons(maitre, niveau, nb_parties, chemin, nb_workers, erreur=0.2, profondeur=1):
    t0 = time.time()
    taille = 2 if maitre == "expert" else 10              # petits paquets : les parties d'Expert sont longues à noter
    reglage = (maitre, niveau, erreur, profondeur)
    paquets = [reglage + (taille,)] * (nb_parties // taille)
    if nb_parties % taille:
        paquets.append(reglage + (nb_parties % taille,))
    lecons = []
    with mp.get_context("fork").Pool(nb_workers, initializer=_graine) as pool:
        for morceau in pool.imap_unordered(jouer_parties_lecons, paquets):
            lecons += morceau
    X = torch.tensor([x for x, _ in lecons], dtype=torch.float32)
    Q = torch.tensor([q for _, q in lecons], dtype=torch.float32)
    torch.save({"X": X, "Q": Q, "maitre": maitre, "niveau": niveau, "parties": nb_parties}, chemin)
    print(f"{len(lecons)} positions enregistrées dans {chemin} ({time.time() - t0:.0f} s)")
    return X, Q


# ---------------------------------------------------------------- 2. Évolution

@torch.no_grad()
def noter(model, X, Q):
    """Note d'un réseau : qualité moyenne des coups qu'il choisit, et part de coups identiques au maître."""
    model.eval()                                          # dropout désactivé, comme en jeu
    sortie = model(X)
    sortie[X[:, :61] == 0] = float("-inf")                # canal 1 de l'encodage = cases jouables
    choix = sortie.argmax(dim=1)
    q = Q.gather(1, choix[:, None]).squeeze(1)
    return q.mean().item(), (q == 1).float().mean().item()


def ecole(X, Q, generations, taille, depart, lot=2000):
    # 80 % des positions pour apprendre, 20 % pour vérifier qu'il ne fait pas que les apprendre par cœur
    ordre = torch.randperm(len(X))
    coupe = int(len(X) * 0.8)
    Xa, Qa, Xv, Qv = X[ordre[:coupe]], Q[ordre[:coupe]], X[ordre[coupe:]], Q[ordre[coupe:]]

    trainer = EvolutionTrainer(population_size=taille, autorate=True)   # mutate et make_child de ancien_protocole.py
    population = [YavalathNN() for _ in range(taille)]
    if depart and os.path.exists(depart):
        population[0].load_model(depart)
        print(f"Départ depuis {depart}")

    nb_elite = max(2, taille // 6)
    etat = {"meilleur": population[0], "note": -1.0}   # meilleur réseau rencontré, gardé même si on interrompt
    try:
        boucle_ecole(population, trainer, Xa, Qa, Xv, Qv, generations, taille, nb_elite, etat, lot)
    except KeyboardInterrupt:
        print("\nÉcole interrompue : on garde le meilleur réseau trouvé jusqu'ici.")
        global INTERROMPU
        INTERROMPU = True
    return etat["meilleur"]


INTERROMPU = False   # Ctrl+C pendant l'école : on termine le tour en cours puis on s'arrête


def boucle_ecole(population, trainer, Xa, Qa, Xv, Qv, generations, taille, nb_elite, etat, lot_max):
    t0 = time.time()
    for g in range(1, generations + 1):
        trainer.generation = g
        # un lot de positions tiré au hasard à chaque génération : le réseau symétrisé calcule 12 fois
        # plus, et changer de lot évite que la population s'adapte à un échantillon fixe
        lot = torch.randint(len(Xa), (min(lot_max, len(Xa)),))
        notes = [noter(m, Xa[lot], Qa[lot])[0] for m in population]
        classement = sorted(range(taille), key=lambda i: notes[i], reverse=True)
        elite = [population[i] for i in classement[:nb_elite]]

        # le diplômé est choisi sur la vérification (toujours les mêmes positions), pas sur le lot du jour
        qv, identiques = noter(elite[0], Xv, Qv)
        if qv > etat["note"]:
            etat["meilleur"], etat["note"] = elite[0], qv
        if g == 1 or g % 10 == 0 or g == generations:
            print(f"gén {g:4d} | note {notes[classement[0]]:.3f} (moyenne {sum(notes) / taille:.3f})"
                  f" | vérification {qv:.3f}, {identiques:.0%} de coups identiques au maître"
                  f" | {time.time() - t0:.0f} s")

        # génération suivante : élite, mutants, enfants croisés, quelques nouveaux venus
        suivante = list(elite)
        while len(suivante) < taille * 0.6:
            suivante.append(trainer.mutate(random.choice(elite)))
        while len(suivante) < taille * 0.95:
            p1, p2 = random.sample(elite, 2)
            suivante.append(trainer.make_child(p1, p2))
        while len(suivante) < taille:
            suivante.append(YavalathNN())
        population = suivante


# ---------------------------------------------------------------- 3. Examen

def examen(model, niveaux=(0, 1, 2)):
    """Le diplômé joue chaque niveau en commençant puis en second. V = victoire, N = nul, D = défaite."""
    eleve = AI_Player(model=model, train_mode=False)
    resultats = []
    for niveau in niveaux:
        bot = SmartPlayer(99, "green", niveau)
        texte = ""
        for ordre in ([eleve, bot], [bot, eleve]):
            gagnant, perdants, nuls = Yavalath().new_game(ordre, parties=1, display=False)
            texte += "V" if gagnant is eleve else ("N" if eleve in nuls else "D")
        resultats.append(f"niv{niveau} {texte}")
    print("Examen : " + "  ".join(resultats))


def examen_expert(model, erreurs=(0.9, 0.7, 0.5, 0.3, 0.0), parties=10):
    """Le diplômé contre l'ExpertPlayer à plusieurs taux d'erreur : points sur 2 × parties
    (victoire 1, nul 0,5), la moitié en commençant. Un bon repère : plus l'erreur est basse, plus c'est dur."""
    eleve = AI_Player(model=model, train_mode=False)
    resultats = []
    for erreur in erreurs:
        points = 0.0
        for k in range(2 * parties):
            bot = ExpertPlayer(99, "green", temps=0.05, erreur=erreur)
            ordre = [eleve, bot] if k % 2 == 0 else [bot, eleve]
            gagnant, perdants, nuls = Yavalath().new_game(ordre, parties=1, display=False)
            points += 1 if gagnant is eleve else (0.5 if eleve in nuls else 0)
        resultats.append(f"erreur {erreur} : {points:g}/{2 * parties}")
    print("Examen Expert : " + "  ".join(resultats))


# ---------------------------------------------------------------- Lancement

if __name__ == "__main__":
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
    parser = argparse.ArgumentParser(description="École : imiter un maître par évolution")
    parser.add_argument("--maitre", choices=("expert", "smart"), default="expert",
                        help="maître des leçons : ExpertPlayer (défaut) ou SmartPlayer")
    parser.add_argument("--niveau", type=int, default=1, help="niveau du SmartPlayer maître (défaut 1)")
    parser.add_argument("--erreur", type=float, default=0.2,
                        help="part de coups au hasard de l'Expert pendant les leçons, pour varier les parties (défaut 0.2)")
    parser.add_argument("--profondeur", type=int, default=1,
                        help="profondeur de recherche de l'Expert pour noter chaque case (défaut 1 ; 2 est 3 fois plus lent)")
    parser.add_argument("--parties", type=int, default=500, help="parties jouées pour les leçons (défaut 500)")
    parser.add_argument("--nouvelles-lecons", action="store_true", help="regénérer les leçons")
    parser.add_argument("--generations", type=int, default=300, help="générations d'école (défaut 300)")
    parser.add_argument("--population", type=int, default=60, help="taille de la population (défaut 60)")
    parser.add_argument("--depart", default=None, help="réseau de départ, par exemple AI/diplome.pth")
    parser.add_argument("--sortie", default=None,
                        help="fichier du diplômé (défaut AI/diplome.pth, ou AI/diplome_eleve.pth avec --eleve)")
    parser.add_argument("--eleve", default=None,
                        help="réseau élève : ajoute des leçons tirées de SES parties contre l'Expert (et sert de départ)")
    parser.add_argument("--parties-eleve", type=int, default=500,
                        help="parties élève contre Expert par tour (défaut 500)")
    parser.add_argument("--tours", type=int, default=1,
                        help="nombre de tours avec --eleve : le diplômé devient l'élève du tour suivant (défaut 1)")
    parser.add_argument("--lot", type=int, default=2000, help="positions notées par génération (défaut 2000)")
    args = parser.parse_args()

    os.makedirs("AI", exist_ok=True)
    chemin = "AI/lecons_expert.pt" if args.maitre == "expert" else f"AI/lecons_niv{args.niveau}.pt"
    if os.path.exists(chemin) and not args.nouvelles_lecons:
        donnees = torch.load(chemin)
        X, Q = donnees["X"], donnees["Q"]
        print(f"Leçons chargées depuis {chemin} : {len(X)} positions ({donnees['parties']} parties)")
    else:
        X, Q = preparer_lecons(args.maitre, args.niveau, args.parties, chemin, max(1, (os.cpu_count() or 2) - 2),
                               args.erreur, args.profondeur)

    nb_workers = max(1, (os.cpu_count() or 2) - 2)
    if not args.eleve:
        sortie = args.sortie or "AI/diplome.pth"
        diplome = ecole(X, Q, args.generations, args.population, args.depart, args.lot)   # Ctrl+C : garde le meilleur
        diplome.save_model(sortie)
    else:
        sortie = args.sortie or "AI/diplome_eleve.pth"
        chemin_eleve = "AI/lecons_eleve.pt"
        Xe = Qe = None
        if os.path.exists(chemin_eleve) and not args.nouvelles_lecons:
            donnees = torch.load(chemin_eleve)
            Xe, Qe = donnees["X"], donnees["Q"]
            print(f"Leçons d'élève chargées depuis {chemin_eleve} : {len(Xe)} positions")
        eleve = args.eleve
        for tour in range(1, args.tours + 1):
            print(f"\n=== Tour {tour}/{args.tours} : l'élève {eleve} joue contre l'Expert ===")
            Xn, Qn = preparer_lecons_eleve(eleve, args.parties_eleve, args.profondeur, nb_workers)
            Xe = Xn if Xe is None else torch.cat([Xe, Xn])
            Qe = Qn if Qe is None else torch.cat([Qe, Qn])
            torch.save({"X": Xe, "Q": Qe}, chemin_eleve)
            print(f"Leçons : {len(X)} du maître + {len(Xe)} tirées des parties d'élève")
            diplome = ecole(torch.cat([X, Xe]), torch.cat([Q, Qe]), args.generations, args.population,
                            args.depart if (tour == 1 and args.depart) else eleve, args.lot)
            diplome.save_model(sortie)
            examen_expert(diplome)
            if INTERROMPU:
                break
            eleve = sortie                       # le diplômé devient l'élève du tour suivant
    examen(diplome)
    if not args.eleve:
        examen_expert(diplome)
