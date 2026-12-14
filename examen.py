"""Examen contre l'ExpertPlayer à quantité de calcul fixe (horloge fictive), commun aux protocoles.
Même graine, même partie : à graines fixes, l'examen est reproductible."""
import io
import os
import random
import time
import multiprocessing as mp
import torch
from Yavalath import Yavalath
from ExpertPlayer import ExpertPlayer
from modele import YavalathNN, AI_Player

EXAMEN_ERREURS = (0.9, 0.7, 0.5, 0.3)  # niveaux de l'Expert ; une partie vaut (1 - erreur)
EXAMEN_GRAINES = 25                    # 25 ouvertures x 2 côtés = 50 parties par niveau
# Deux examens, même Expert, même nombre de parties :
#  - boss    : graines tirées au hasard à chaque fois ; choisit les records (moyenne de tous leurs examens) ;
#  - lecture : graines fixes 0..24 ; mesure le progrès, ne choisit rien (pas de surapprentissage possible).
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
    """Une partie d'examen. Même graine, même partie (ouverture et coups au hasard de l'Expert)."""
    i, erreur, graine, reseau_commence = tache
    import ExpertPlayer as module_expert
    module_expert.time = HorlogeFixe(EXAMEN_PAS)  # dans ce worker seulement, jamais dans le tournoi
    random.seed(graine)                           # les 4 coups d'ouverture
    expert = ExpertPlayer(id=-1, color="green", temps=0.05, erreur=erreur)
    expert.rng = random.Random(graine)            # les coups au hasard de l'Expert
    reseau = AI_Player(model=_CANDIDATS[i], train_mode=False, reflexes=_REFLEXES)
    expert.reset(); reseau.reset()
    ordre = [reseau, expert] if reseau_commence else [expert, reseau]
    w, l, d = Yavalath().new_game(ordre, parties=1, display=False, coups_aleatoires=4)
    points = 1.0 if w is reseau else (0.5 if reseau in d else 0.0)
    return i, points * (1 - erreur)

_REFLEXES = True

def passer_examen(modeles, graines, reflexes=True):
    """Chaque modèle joue 2 parties (un côté puis l'autre) par graine et par niveau d'Expert. Notes en %."""
    global _CANDIDATS, _REFLEXES
    _REFLEXES = reflexes                          # les réseaux jouent-ils avec leurs réflexes ?
    _CANDIDATS = modeles                          # les workers en héritent (fork)
    taches = [(i, e, g, c) for i in range(len(modeles)) for e in EXAMEN_ERREURS
              for g in graines for c in (True, False)]
    notes = [0.0] * len(modeles)
    nb_workers = max(1, (os.cpu_count() or 2) - 2)
    with mp.get_context("fork").Pool(nb_workers, initializer=init_worker) as pool:
        for i, pts in pool.imap_unordered(jouer_examen, taches, chunksize=2):
            notes[i] += pts
    maximum = 2 * len(graines) * sum(1 - e for e in EXAMEN_ERREURS)
    return [round(100 * n / maximum, 2) for n in notes]

def reseau_vers_blob(model):
    tampon = io.BytesIO()
    torch.save(model.state_dict(), tampon)
    return tampon.getvalue()

def blob_vers_reseau(blob):
    m = YavalathNN()
    m.load_state_dict(torch.load(io.BytesIO(blob)))
    m.eval()
    return m

def init_worker():
    """Exécuté une fois au démarrage de chaque worker."""
    torch.set_num_threads(1)  # un worker = un cœur, sinon torch se marche dessus
    graine = (os.getpid() * 1000003 + time.time_ns()) % 2**32
    random.seed(graine)       # sinon tous les workers tirent les MÊMES nombres au hasard
    torch.manual_seed(graine)

