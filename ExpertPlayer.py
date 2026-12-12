"""ExpertPlayer : un bot fort pour le Yavalath, à utiliser comme adversaire ou comme juge.

Même interface que SmartPlayer : ExpertPlayer(id, couleur, temps=0.5, erreur=0.0).
  temps  : secondes de réflexion par coup (même 0.005 bat tous les SmartPlayers, niveau 5 compris) ;
  erreur : probabilité de jouer un coup sûr au hasard au lieu de réfléchir (réflexes gardés),
           pour obtenir un adversaire battable à l'entraînement.

Comment il joue (à deux joueurs) :
  1. Réflexes : gagner tout de suite si possible ; sinon ne jamais aligner exactement 3,
     et bloquer une menace adverse (une case où l'adversaire alignerait 4).
  2. Victoire par menaces continues (VCF) : il cherche une suite de menaces qui force
     l'adversaire à bloquer à chaque coup, jusqu'à une fourchette (2 menaces) ou une menace
     dont la case de blocage ferait aligner 3 à l'adversaire.
  3. Sinon, recherche alpha-bêta (negamax) en approfondissement itératif, dans le temps donné,
     avec table de transposition (hachage de Zobrist), heuristique d'historique, et
     prolongation des coups forcés (un blocage obligé ne compte pas dans la profondeur).
  4. Évaluation : menaces qu'un joueur peut créer, fourchettes possibles, et surtout les
     « pièges » : une menace posée sur une case où l'adversaire ne peut pas bloquer.

À trois joueurs ou plus, il joue les réflexes puis la meilleure case selon l'évaluation (sans recherche).
Il n'utilise pas la règle d'échange (jouer sur la case adverse au 2e coup).
"""
import random
import time

from Yavalath import player, Yavalath

# ------------------------------------------------------------------ géométrie, calculée une fois

_P = Yavalath()
IDS = _P.sorted_cases_id                                     # index 0..60 -> id de case
COORDS = [_P.cases_by_id[i].get_coordonnées() for i in IDS]
INDEX = {c: k for k, c in enumerate(COORDS)}
N = len(IDS)
DIRS = [(1, 0), (0, 1), (-1, 1)]


def _rayon(q, r, dq, dr):
    cases = []
    for s in (1, 2, 3):
        c = (q + dq * s, r + dr * s)
        if c not in INDEX:
            break
        cases.append(INDEX[c])
    return tuple(cases)


# RAYS[i] : pour chaque direction, (cases devant, cases derrière), 3 au plus de chaque côté
RAYS = [tuple((_rayon(q, r, dq, dr), _rayon(q, r, -dq, -dr)) for dq, dr in DIRS) for q, r in COORDS]

# Toutes les fenêtres de 4 cases alignées, et pour chaque case les fenêtres qui la contiennent
WINDOWS = []
for q, r in COORDS:
    for dq, dr in DIRS:
        w = [(q + dq * s, r + dr * s) for s in range(4)]
        if all(c in INDEX for c in w):
            WINDOWS.append(tuple(INDEX[c] for c in w))
WIN_OF = [[w for w in WINDOWS if i in w] for i in range(N)]

# Distance au centre : petit bonus de départ pour ordonner les coups
CENTRE = [4 - max(abs(q), abs(r), abs(q + r)) for q, r in COORDS]

_rng = random.Random(12345)
ZOB = [[_rng.getrandbits(64) for _ in range(10)] for _ in range(N)]

GAGNE = 100000


def issue(board, p, i):
    """Ce que donne le pion de p en case i : 1 aligne 4 ou plus (gagne), -1 aligne exactement 3 (perd), 0 sinon."""
    perd = False
    for devant, derriere in RAYS[i]:
        n = 1
        for j in devant:
            if board[j] != p:
                break
            n += 1
        for j in derriere:
            if board[j] != p:
                break
            n += 1
        if n >= 4:
            return 1
        if n == 3:
            perd = True
    return -1 if perd else 0


class Temps(Exception):
    pass


# ------------------------------------------------------------------ évaluation

def _potentiel(board, a, b):
    """Ce que le joueur a peut construire. Renvoie (fourchettes, pièges, menaces, paires, seuls).
    fourchette : case sûre pour a qui crée 2 menaces ou plus ;
    piège      : case sûre pour a qui crée une menace sur une case où b alignerait 3 (b ne peut pas bloquer) ;
    menaces    : cases sûres qui créent au moins une menace ;
    paires / seuls : fenêtres de 4 sans pion adverse, avec 2 / 1 pions de a."""
    paires = seuls = 0
    for w in WINDOWS:
        na = 0
        for j in w:
            v = board[j]
            if v == a:
                na += 1
            elif v != 0:
                na = -9
                break
        if na == 2:
            paires += 1
        elif na == 1:
            seuls += 1
    fourch = pieges = menaces = 0
    for i in range(N):
        if board[i] != 0 or issue(board, a, i) != 0:
            continue
        board[i] = a
        crees = set()
        for w in WIN_OF[i]:
            vide = -1
            ok = True
            for j in w:
                v = board[j]
                if v == 0:
                    if vide >= 0:
                        ok = False
                        break
                    vide = j
                elif v != a:
                    ok = False
                    break
            if ok and vide >= 0:
                crees.add(vide)
        board[i] = 0
        if not crees:
            continue
        menaces += 1
        if len(crees) >= 2:
            fourch += 1
        elif issue(board, b, next(iter(crees))) == -1:
            pieges += 1
    return fourch, pieges, menaces, paires, seuls


def evaluer(board, s, o):
    """Score de la position pour s, qui a le trait."""
    fs, ps, ms, ds, us = _potentiel(board, s, o)
    fo, po, mo, do, uo = _potentiel(board, o, s)
    score = 0
    # le joueur au trait qui a une fourchette ou un piège gagne presque sûrement
    if fs or ps:
        score += 3000
    # l'adversaire, lui, gagne si on ne peut pas tout empêcher en un coup
    if fo + po >= 2:
        score -= 2000
    elif fo or po:
        score -= 400
    score += 25 * ms - 30 * mo + 6 * (ds - do) + (us - uo)
    return score


# ------------------------------------------------------------------ le joueur

class ExpertPlayer(player):
    def __init__(self, id, color, temps=0.5, vcf_profondeur=12, hasard=True, erreur=0.0):
        super().__init__(id, color)
        self.erreur = erreur                  # probabilité d'un coup sûr au hasard (niveau réglable)
        self.temps = temps                    # secondes de réflexion par coup
        self.vcf_profondeur = vcf_profondeur  # nombre de menaces enchaînées au plus
        self.hasard = hasard                  # départage au hasard les coups de même valeur
        self.rng = random.Random()
        self.tt = {}
        self.histoire = [[0] * N for _ in range(10)]
        self.dernier_score = None
        self.derniere_profondeur = 0

    # -------------------------------------------------- interface du jeu
    def _lire(self, plateau, moi=None):
        """Le plateau en tableau de 61 codes : 0 libre, 1 moi, 2.. adversaires en jeu, 9 joueurs éliminés.
        `moi` : le joueur dont on prend le point de vue (par défaut l'Expert lui-même)."""
        moi = moi or self
        board = [0] * N
        vivants = [p for p in plateau.players if not p.has_lost]
        code = {moi: 1}
        k = 2
        for p in plateau.players:
            if p is moi:
                continue
            code[p] = k if p in vivants else 9   # pions d'un joueur éliminé : de simples murs
            k += 1
        for idx, cid in enumerate(IDS):
            occ = plateau.cases_by_id[cid].player
            if occ is not None:
                board[idx] = code.get(occ, 9)
        return board, [code[p] for p in vivants if p is not moi]

    def noter_coups(self, plateau, profondeur=1, pour=None):
        """Note de chaque case libre pour ce joueur (ou pour le joueur `pour`), s'il avait le trait :
        {case_id: note}. Pour l'école : +100000 gagne, -100000 perd, entre les deux le résultat d'une
        recherche alpha-bêta à `profondeur` coups après le sien (les coups forcés ne comptent pas)."""
        board, adversaires = self._lire(plateau, pour)
        vides = [i for i in range(N) if board[i] == 0]
        notes = {}
        if len(adversaires) != 1:                   # à trois : évaluation à un coup
            for i in vides:
                a = issue(board, 1, i)
                if a:
                    notes[IDS[i]] = a * GAGNE
                    continue
                board[i] = 1
                notes[IDS[i]] = min((evaluer(board, 1, o) for o in adversaires), default=0)
                board[i] = 0
            return notes
        s, o = 1, adversaires[0]
        self.board, self.noeuds, self.limite = board, 0, float("inf")
        self.hash = 0
        for i in range(N):
            if board[i]:
                self.hash ^= ZOB[i][board[i]]
        for i in vides:
            a = issue(board, s, i)
            if a:
                notes[IDS[i]] = a * GAGNE
                continue
            self.poser(i, s)
            notes[IDS[i]] = -self.negamax(profondeur, -GAGNE - 1, GAGNE + 1, 1, o, s)
            self.retirer(i, s)
        # une victoire par menaces continues trop longue pour la recherche : son premier coup passe devant
        try:
            vcf = self.vcf(s, o, self.vcf_profondeur, time.perf_counter() + 0.2)
        except Temps:
            vcf = None
        if vcf is not None:
            notes[IDS[vcf]] = max(notes[IDS[vcf]], GAGNE - 50)
        return notes

    def jouer(self, plateau):
        board, adversaires = self._lire(plateau)
        if not adversaires:
            # play_game fait encore jouer le survivant après la défaite du dernier adversaire :
            # on joue simplement un coup qui ne fait pas aligner 3.
            vides = [i for i in range(N) if board[i] == 0]
            idx = next((i for i in vides if issue(board, 1, i) == 1),
                       next((i for i in vides if issue(board, 1, i) == 0), vides[0]))
        elif len(adversaires) == 1:
            idx = self.choisir_deux(board, 1, adversaires[0])
        else:
            idx = self.choisir_multi(board, 1, adversaires)
        cid = IDS[idx]
        if plateau.jouer_coup(cid, self):
            self.mémoriser_case(plateau, cid)
        return cid

    # -------------------------------------------------- à deux joueurs
    def choisir_deux(self, board, s, o):
        vides = [i for i in range(N) if board[i] == 0]
        gagnants = [i for i in vides if issue(board, s, i) == 1]
        if gagnants:
            return gagnants[0]
        surs = [i for i in vides if issue(board, s, i) == 0]
        menaces = [i for i in vides if issue(board, o, i) == 1]
        if menaces:
            blocs = [i for i in menaces if i in surs]
            if len(blocs) == 1 or (blocs and len(set(menaces)) >= 2):
                return blocs[0]
            if not blocs:
                return (surs or vides)[0]          # perdu de toute façon
        if not surs:
            return vides[0]                        # perdu : tous les coups alignent 3
        if len(surs) == 1:
            return surs[0]
        if self.erreur and self.rng.random() < self.erreur:
            return self.rng.choice(surs)

        self.debut = time.perf_counter()
        self.limite = self.debut + self.temps
        self.noeuds = 0
        self.board = board
        self.hash = 0
        for i in range(N):
            if board[i]:
                self.hash ^= ZOB[i][board[i]]
        if len(self.tt) > 400000:
            self.tt.clear()

        # 1. une victoire forcée par menaces continues ?
        try:
            vcf = self.vcf(s, o, self.vcf_profondeur, time.perf_counter() + self.temps * 0.3)
        except Temps:
            vcf = None
        if vcf is not None:
            self.dernier_score, self.derniere_profondeur = GAGNE, -1
            return vcf

        # 2. recherche alpha-bêta en approfondissement itératif
        racine = surs[:]
        if self.hasard:
            self.rng.shuffle(racine)
        racine.sort(key=lambda i: -(CENTRE[i] + self.histoire[s][i]))
        meilleur, meilleur_score = racine[0], None
        profondeur = 1
        while profondeur <= 40:
            try:
                score, coup = self.racine(racine, profondeur, s, o)
            except Temps:
                break
            meilleur, meilleur_score = coup, score
            self.derniere_profondeur = profondeur
            racine.remove(coup)
            racine.insert(0, coup)
            if abs(score) >= GAGNE - 100:
                break                              # issue connue : inutile de chercher plus loin
            if time.perf_counter() > self.debut + self.temps * 0.5:
                break                              # l'itération suivante ne finirait pas
            profondeur += 1
        self.dernier_score = meilleur_score
        return meilleur

    def racine(self, coups, profondeur, s, o):
        alpha, beta = -GAGNE - 1, GAGNE + 1
        meilleur = coups[0]
        egaux = []
        for i in coups:
            self.poser(i, s)
            v = -self.negamax(profondeur - 1, -beta, -alpha + (1 if self.hasard else 0), 1, o, s)
            self.retirer(i, s)
            if v > alpha:
                alpha, meilleur, egaux = v, i, [i]
            elif self.hasard and v == alpha:
                egaux.append(i)
        if self.hasard and len(egaux) > 1:
            meilleur = self.rng.choice(egaux)
        return alpha, meilleur

    def poser(self, i, p):
        self.board[i] = p
        self.hash ^= ZOB[i][p]

    def retirer(self, i, p):
        self.board[i] = 0
        self.hash ^= ZOB[i][p]

    def negamax(self, profondeur, alpha, beta, ply, s, o):
        self.noeuds += 1
        if self.noeuds & 1023 == 0 and time.perf_counter() > self.limite:
            raise Temps
        board = self.board
        surs = []
        menaces = set()
        vide = False
        for i in range(N):
            if board[i] != 0:
                continue
            vide = True
            a = issue(board, s, i)
            if a == 1:
                return GAGNE - ply
            if a == 0:
                surs.append(i)
            if issue(board, o, i) == 1:
                menaces.add(i)
        if not vide:
            return 0                                # plateau plein : nul
        if menaces:
            if len(menaces) >= 2:
                return -(GAGNE - ply - 1)           # on ne peut en bloquer qu'une
            m = next(iter(menaces))
            if m not in surs:
                return -(GAGNE - ply - 1)           # bloquer ferait aligner 3
            coups = [m]
        elif not surs:
            return -(GAGNE - ply)                   # obligé d'aligner 3
        else:
            coups = surs
        forcé = len(coups) == 1
        if profondeur <= 0 and not forcé:
            return evaluer(board, s, o)
        if ply > 60:
            return evaluer(board, s, o)

        cle = self.hash ^ s
        entree = self.tt.get(cle)
        coup_tt = None
        if entree is not None:
            p_tt, v_tt, drapeau, coup_tt = entree
            if p_tt >= profondeur:
                if drapeau == 0:
                    return v_tt
                if drapeau == 1 and v_tt >= beta:
                    return v_tt
                if drapeau == -1 and v_tt <= alpha:
                    return v_tt

        if not forcé:
            h = self.histoire[s]
            coups.sort(key=lambda i: -(h[i] + CENTRE[i] + (10 ** 6 if i == coup_tt else 0)))
        alpha0 = alpha
        meilleur_v, meilleur_c = -GAGNE - 1, coups[0]
        suivante = profondeur if forcé else profondeur - 1
        for i in coups:
            self.poser(i, s)
            v = -self.negamax(suivante, -beta, -alpha, ply + 1, o, s)
            self.retirer(i, s)
            if v > meilleur_v:
                meilleur_v, meilleur_c = v, i
            if v > alpha:
                alpha = v
            if alpha >= beta:
                self.histoire[s][i] += profondeur * profondeur
                break
        drapeau = 0 if alpha0 < meilleur_v < beta else (1 if meilleur_v >= beta else -1)
        self.tt[cle] = (profondeur, meilleur_v, drapeau, meilleur_c)
        return meilleur_v

    def vcf(self, s, o, profondeur, limite):
        """Premier coup d'une victoire par menaces continues pour s, ou None."""
        board = self.board
        vu = set()

        def cherche(prof):
            self.noeuds += 1
            if self.noeuds & 1023 == 0 and time.perf_counter() > limite:
                raise Temps
            vides = [i for i in range(N) if board[i] == 0]
            if any(issue(board, s, i) == 1 for i in vides):
                return -1                                       # s gagne tout de suite
            if prof == 0:
                return None
            cle = (tuple(board), prof)
            if cle in vu:
                return None
            vu.add(cle)
            if any(issue(board, o, i) == 1 for i in vides):
                return None                                     # o menace : ce n'est plus une course de menaces
            for m in vides:
                if issue(board, s, m) != 0:
                    continue
                board[m] = s
                crees = set()
                for w in WIN_OF[m]:
                    trou, ok = -1, True
                    for j in w:
                        v = board[j]
                        if v == 0:
                            if trou >= 0:
                                ok = False
                                break
                            trou = j
                        elif v != s:
                            ok = False
                            break
                    if ok and trou >= 0:
                        crees.add(trou)
                resultat = None
                if len(crees) >= 2:
                    resultat = m                                # fourchette
                elif len(crees) == 1:
                    t = next(iter(crees))
                    io = issue(board, o, t)
                    if io == -1:
                        resultat = m                            # o ne peut pas bloquer sans aligner 3
                    elif io == 0:
                        board[t] = o
                        if cherche(prof - 1) is not None:
                            resultat = m
                        board[t] = 0
                board[m] = 0
                if resultat is not None:
                    return resultat
            return None

        r = cherche(profondeur)
        return None if r is None or r == -1 else r

    # -------------------------------------------------- à trois joueurs ou plus
    def choisir_multi(self, board, s, adversaires):
        vides = [i for i in range(N) if board[i] == 0]
        gagnants = [i for i in vides if issue(board, s, i) == 1]
        if gagnants:
            return gagnants[0]
        surs = [i for i in vides if issue(board, s, i) == 0]
        menaces = {i for a in adversaires for i in vides if issue(board, a, i) == 1}
        if menaces:
            blocs = [i for i in surs if i in menaces]
            if blocs:
                surs = blocs
        if not surs:
            return vides[0]
        meilleur, meilleur_v = surs[0], None
        if self.hasard:
            surs = surs[:]
            self.rng.shuffle(surs)
        for i in surs:
            board[i] = s
            v = min(evaluer(board, s, a) for a in adversaires)
            board[i] = 0
            if meilleur_v is None or v > meilleur_v:
                meilleur, meilleur_v = i, v
        return meilleur
