"""Tableau de bord du protocole Elo : une page HTML autonome (aucun fichier externe, aucun accès réseau).

Lit AI/elo.db (et AI/elo_humain.db s'il existe) en lecture seule et écrit AI/elo/tableau.html.
  python tableau_elo.py                 écrit la page une fois
  python tableau_elo.py --suivre 120    la réécrit toutes les 120 s ; la page se recharge seule
  python tableau_elo.py --serveur       sert la page sur http://127.0.0.1:8050 ; elle redemande les
                                        données toutes les 60 s sans se recharger (--intervalle, --port, --hote)
Sinon, ouvrir AI/elo/tableau.html dans un navigateur.
"""
import argparse
import json
import os
import sqlite3
import statistics
import time
import datetime

FICHIER_ELO = "AI/elo.db"
FICHIER_HUMAIN = "AI/elo_humain.db"
SORTIE = "AI/elo/tableau.html"
TITRE = "Yavalath · tournoi Elo"
VUES = {"nn": ("AI/elo.db", "AI/elo/tableau.html", "Yavalath · tournoi Elo · réseau entièrement connecté"),
        "lignes": ("AI/elo_lignes.db", "AI/elo_lignes/tableau.html", "Yavalath · tournoi Elo · réseau qui lit les lignes"),
        "lignes2": ("AI/elo_lignes2.db", "AI/elo_lignes2/tableau.html",
                    "Yavalath · tournoi Elo · réseau lignes v2 (adversaires distingués)")}


def lire(chemin):
    return sqlite3.connect(f"file:{chemin}?mode=ro", uri=True)


def quantile(valeurs, q):
    v = sorted(valeurs)
    k = (len(v) - 1) * q
    i = int(k)
    return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (k - i)


def donnees():
    db = lire(FICHIER_ELO)
    lignes = db.execute("""SELECT c.generation, j.nature, j.erreur, c.elo, c.age, j.deces FROM classement c
                           JOIN joueurs j USING(numero) ORDER BY c.generation""").fetchall()
    poids = dict(db.execute("SELECT generation, poids_expert FROM generations").fetchall()) \
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='generations'").fetchone() else {}
    lectures = db.execute("SELECT generation, score FROM lectures ORDER BY generation").fetchall()
    db.close()

    par_gen = {}
    for g, nature, erreur, elo, age, deces in lignes:
        d = par_gen.setdefault(g, {"ia": [], "ages": [], "experts": {}, "ejectes": []})
        if nature == "ia":
            d["ia"].append(elo)
            d["ages"].append((elo, age))
            if deces == g:                       # retiré à la fin de cette génération
                d["ejectes"].append(elo)
        else:
            d["experts"][f"{erreur:.1f}"] = round(elo, 1)
    gens, ages_der = [], None
    for g in sorted(par_gen):
        ia = sorted(par_gen[g]["ia"], reverse=True)
        ex = par_gen[g]["experts"]
        if not ia or len(ex) < 11:
            continue
        meilleur = ia[0]
        ages = [a for _, a in par_gen[g]["ages"]]
        ages_der = {"g": g, "ages": ages, "meilleur": max(par_gen[g]["ages"])[1],
                    "membres": sorted(([a, round(e)] for e, a in par_gen[g]["ages"]), key=lambda m: -m[1])}
        gens.append({
            "g": g,
            "meilleur": round(meilleur, 1),
            "top10": round(statistics.mean(ia[:10]), 1),
            "mediane": round(statistics.median(ia), 1),
            "min": round(ia[-1], 1),
            # seuil d'éjection : le mieux noté des réseaux retirés à la fin de cette génération
            "ejection": round(max(par_gen[g]["ejectes"]), 1) if par_gen[g]["ejectes"] else None,
            "nb_ejectes": len(par_gen[g]["ejectes"]),
            "q1": round(quantile(ia, 0.25), 1),
            "q3": round(quantile(ia, 0.75), 1),
            "experts": ex,
            "devant": {e: sum(1 for x in ia if x > n) for e, n in ex.items()},
            "experts_battus": sum(1 for n in ex.values() if n < meilleur),
            "poids": poids.get(g),
            # âges (en générations vécues) des réseaux : du meilleur, du plus vieux, moyen
            "age_meilleur": ages_der["meilleur"],
            "age_max": max(ages),
            "age_moyen": round(statistics.mean(ages), 1),
        })

    humain = None
    if os.path.exists(FICHIER_HUMAIN) and gens:
        from jouer_expert import note_humaine, erreur_du_niveau   # même calcul que le jeu
        dh = lire(FICHIER_HUMAIN)
        parties = dh.execute("SELECT joueur, niveau, resultat FROM parties").fetchall()
        dh.close()
        derniers = gens[-1]["experts"]
        joueurs = {}
        for joueur, niveau, resultat in parties:
            joueurs.setdefault(joueur, []).append((derniers[f"{erreur_du_niveau(niveau):.1f}"], resultat))
        humain = [{"nom": j, "parties": len(p), "note": round(n), "incertitude": round(i)}
                  for j, p in joueurs.items() for n, i in [note_humaine(p)]]
    return {"gens": gens, "lectures": [{"g": g, "score": s} for g, s in lectures], "ages": ages_der,
            "humains": humain or [], "titre": TITRE, "maj": datetime.datetime.now().strftime("%d/%m/%Y à %H:%M")}


PAGE = r"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
__RAFRAICHIR__
<title>Yavalath · tournoi Elo</title>
<style>
.viz-root{color-scheme:light;--surface-1:#fcfcfb;--plane:#f9f9f7;--text-primary:#0b0b0b;--text-secondary:#52514e;
 --muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);
 --series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a;--band:#cde2fb;--expert:#b4b2aa;
 --max:#e34948;--moyenne:#eda100;--med:#184f95;--band-ext:#cde2fb;--band-int:#86b6ef}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#1a1a19;--plane:#0d0d0d;
 --text-primary:#f0efec;--text-secondary:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
 --series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--band:#184f95;--expert:#5c5b56;
 --max:#e66767;--moyenne:#c98500;--med:#3987e5;--band-ext:#0d366b;--band-int:#184f95}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#1a1a19;--plane:#0d0d0d;--text-primary:#f0efec;--text-secondary:#c3c2b7;
 --muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--band:#184f95;--expert:#5c5b56;
 --max:#e66767;--moyenne:#c98500;--med:#3987e5;--band-ext:#0d366b;--band-int:#184f95}
*{box-sizing:border-box}
body{margin:0}
.viz-root{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--plane);color:var(--text-primary);min-height:100vh;padding:24px}
.wrap{max-width:1100px;margin:0 auto}
h1{font-size:22px;margin:0 0 4px}
.sous{color:var(--text-secondary);font-size:14px;margin:0 0 20px}
.tuiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:20px}
.tuile,.carte{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.tuile .l{font-size:13px;color:var(--text-secondary)}
.tuile .v{font-size:28px;font-weight:600;margin:4px 0 2px}
.tuile .d{font-size:13px;color:var(--text-secondary)}
.carte{margin-bottom:16px}
.carte h2{font-size:16px;margin:0 0 2px}
.carte p.expl{font-size:13px;color:var(--text-secondary);margin:0 0 10px}
.legende{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--text-secondary);margin-bottom:6px}
.legende span{display:inline-flex;align-items:center;gap:6px}
.pastille{width:14px;height:3px;border-radius:2px;display:inline-block}
.pastille.zone{height:10px;border-radius:2px}
.graph{position:relative}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{font-size:11px;fill:var(--muted);font-variant-numeric:tabular-nums}
svg text.lab{fill:var(--text-secondary)}
.bulle{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);border-radius:8px;
 padding:8px 10px;font-size:12px;color:var(--text-primary);box-shadow:0 4px 14px rgba(0,0,0,.12);display:none;min-width:170px;z-index:2}
.bulle .t{color:var(--text-secondary);margin-bottom:4px}
.bulle .r{display:flex;justify-content:space-between;gap:12px;align-items:center}
.bulle .r b{font-variant-numeric:tabular-nums}
.bulle i{display:inline-block;width:10px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.filtres{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px}
.filtres button{font:inherit;font-size:13px;padding:4px 10px;border-radius:6px;border:1px solid var(--border);background:var(--surface-1);color:var(--text-secondary);cursor:pointer}
.filtres button[aria-pressed="true"]{color:var(--text-primary);border-color:var(--series-1);font-weight:600}
details{font-size:13px;color:var(--text-secondary)}
table{border-collapse:collapse;width:100%;margin-top:8px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:3px 8px;border-bottom:1px solid var(--grid)}
th:first-child,td:first-child{text-align:left}
.pied{font-size:12px;color:var(--muted);margin-top:8px}
</style></head>
<body><div class="viz-root"><div class="wrap">
<h1 id="titre">Yavalath · tournoi Elo</h1>
<p class="sous" id="sous"></p>
<div class="tuiles" id="tuiles"></div>

<div class="carte">
<h2>Les réseaux face à l'échelle des Experts</h2>
<p class="expl">Note Elo à chaque génération. Les aires bleues montrent la répartition des 89 réseaux : du plus faible au 1er quartile, la moitié centrale (plus foncée), puis du 3e quartile au meilleur. Les lignes grises sont les 11 Experts (de l'erreur 0,0, en haut, à 1,0) : leur force ne change pas, c'est l'échelle. Les notes sont recentrées pour que la moyenne des Experts reste à 1 500.</p>
<div class="legende" id="leg1"></div>
<div class="graph" id="g1"></div>
</div>

<div class="carte">
<h2>Âge des réseaux</h2>
<p class="expl">Âge en générations vécues depuis la naissance (ou depuis la migration). Un meilleur réseau jeune : un mutant récent vient de percer ; un meilleur réseau vieux : un champion qui tient.</p>
<div class="legende" id="leg4"></div>
<div class="graph" id="g4"></div>
</div>

<div class="carte">
<h2>Répartition des âges</h2>
<p class="expl" id="expl5">Nombre de réseaux par tranche d'âge, à la dernière génération. La barre en rouge contient le meilleur réseau.</p>
<div class="graph" id="g5"></div>
</div>

<div class="carte">
<h2>Combien de réseaux dépassent un Expert</h2>
<p class="expl">Sur 89 réseaux. Une courbe qui monte : la population progresse face à un adversaire de force fixe.</p>
<div class="filtres" id="f2"></div>
<div class="graph" id="g2"></div>
</div>

<div class="carte">
<h2>Examen de lecture du meilleur réseau</h2>
<p class="expl">Toutes les 10 générations : 200 parties à graines fixes contre l'Expert (erreur 0,9 / 0,7 / 0,5 / 0,3), en % des points possibles. Comparable avec les anciens runs.</p>
<div class="graph" id="g3"></div>
</div>

<div class="carte"><details><summary>Tableau des données</summary><div id="table"></div></details></div>
<p class="pied" id="pied"></p>
</div></div>
<script>
let D = __DONNEES__;
let G = D.gens;
const INTERVALLE = __INTERVALLE__;   // secondes entre deux mises à jour (0 : page figée)
let choix = "0.7";                  // Expert choisi dans le 2e graphique, gardé d'une mise à jour à l'autre
const fmt = n => n == null ? "–" : Math.round(n).toLocaleString("fr-FR");
const css = v => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(v).trim();
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent){ const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function txt(parent, x, y, s, attrs){ const t = el("text", Object.assign({x, y}, attrs||{}), parent); t.textContent = s; return t; }
function niceTicks(min, max, n){ const span = max - min, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1,2,2.5,5,10].map(m => m*mag).find(s => span/s <= n) || 10*mag;
  const t = []; for (let v = Math.ceil(min/step)*step; v <= max + 1e-9; v += step) t.push(v); return t; }
function legende(id, items){ const L = document.getElementById(id); L.textContent = "";
  for (const it of items){ const s = document.createElement("span"); const p = document.createElement("i");
    p.className = "pastille" + (it.zone ? " zone" : ""); p.style.background = it.couleur;
    if (it.tirets) p.style.background = `repeating-linear-gradient(90deg, ${it.couleur} 0 4px, transparent 4px 7px)`;
    s.appendChild(p); s.appendChild(document.createTextNode(it.nom)); L.appendChild(s); } }

// Graphique en lignes générique : séries {nom, x[], y[], couleur, largeur, tirets, etiquette}, zones {bas[], haut[]}
function graphique(id, opt){
  const box = document.getElementById(id); box.textContent = "";
  const W = 1000, H = opt.hauteur || 360, m = {g: 46, d: opt.margeDroite || 90, h: 12, b: 28};
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opt.titre}, box);
  const xs = opt.x, xmin = Math.min(...xs), xmax = Math.max(...xs);
  let ys = []; opt.series.forEach(s => ys = ys.concat(s.y.filter(v => v != null)));
  (opt.zones||[]).forEach(z => ys = ys.concat(z.bas, z.haut)); (opt.niveaux||[]).forEach(n => ys.push(n.y));
  let ymin = opt.ymin ?? Math.min(...ys), ymax = opt.ymax ?? Math.max(...ys); const pad = (ymax-ymin)*0.05 || 1;
  if (opt.ymin == null) ymin -= pad; if (opt.ymax == null) ymax += pad;
  const X = v => m.g + (xmax === xmin ? 0.5 : (v - xmin)/(xmax - xmin)) * (W - m.g - m.d);
  const Y = v => m.h + (1 - (v - ymin)/(ymax - ymin)) * (H - m.h - m.b);
  for (const t of niceTicks(ymin, ymax, 5)){ el("line", {x1: m.g, x2: W - m.d, y1: Y(t), y2: Y(t), stroke: css("--grid"), "stroke-width": 1}, svg);
    txt(svg, m.g - 8, Y(t) + 4, (opt.formatY || fmt)(t), {"text-anchor": "end"}); }
  el("line", {x1: m.g, x2: W - m.d, y1: H - m.b, y2: H - m.b, stroke: css("--axis"), "stroke-width": 1}, svg);
  for (const t of niceTicks(xmin, xmax, 8).filter(t => Number.isInteger(t))) txt(svg, X(t), H - m.b + 16, String(t), {"text-anchor": "middle"});
  for (const a of (opt.annotations||[])){ el("line", {x1: X(a.x), x2: X(a.x), y1: m.h, y2: H - m.b, stroke: css("--axis"), "stroke-width": 1, "stroke-dasharray": "3 3"}, svg);
    txt(svg, X(a.x) + 4, m.h + 10, a.texte, {class: "lab"}); }
  for (const z of (opt.zones||[])){ let d = ""; xs.forEach((x, i) => d += (i ? "L" : "M") + X(x) + " " + Y(z.haut[i]));
    for (let i = xs.length - 1; i >= 0; i--) d += "L" + X(xs[i]) + " " + Y(z.bas[i]); el("path", {d: d + "Z", fill: z.couleur, opacity: z.opacite || 0.55}, svg); }
  const etiquettes = [];
  for (const s of opt.series){ let d = "", debut = true;
    s.y.forEach((v, i) => { if (v == null) { debut = true; return; } d += (debut ? "M" : "L") + X(xs[i]) + " " + Y(v); debut = false; });
    el("path", Object.assign({d, fill: "none", stroke: s.couleur, "stroke-width": s.largeur || 2, "stroke-linejoin": "round", "stroke-linecap": "round"},
      s.tirets ? {"stroke-dasharray": s.tirets} : {}), svg);
    if (s.points) s.y.forEach((v, i) => { if (v != null) el("circle", {cx: X(xs[i]), cy: Y(v), r: 4, fill: s.couleur, stroke: css("--surface-1"), "stroke-width": 2}, svg); });
    if (s.etiquette){ const i = s.y.map(v => v != null).lastIndexOf(true); if (i >= 0) etiquettes.push({y: Y(s.y[i]), t: s.etiquette, fort: s.etiquetteForte}); } }
  for (const n of (opt.niveaux||[])){ el("line", {x1: m.g, x2: W - m.d, y1: Y(n.y), y2: Y(n.y), stroke: n.couleur, "stroke-width": 2, "stroke-dasharray": "6 4"}, svg);
    etiquettes.push({y: Y(n.y), t: n.etiquette, fort: true}); }
  // étiquettes à droite, écartées pour ne pas se chevaucher
  etiquettes.sort((a, b) => a.y - b.y); for (let i = 1; i < etiquettes.length; i++) if (etiquettes[i].y - etiquettes[i-1].y < 12) etiquettes[i].y = etiquettes[i-1].y + 12;
  for (const e of etiquettes) txt(svg, W - m.d + 6, e.y + 4, e.t, e.fort ? {class: "lab", "font-weight": 600} : {});
  // survol : ligne verticale + bulle avec toutes les séries à cette génération
  const ligne = el("line", {y1: m.h, y2: H - m.b, stroke: css("--muted"), "stroke-width": 1, visibility: "hidden"}, svg);
  const bulle = document.createElement("div"); bulle.className = "bulle"; box.appendChild(bulle);
  const zone = el("rect", {x: m.g, y: m.h, width: W - m.g - m.d, height: H - m.h - m.b, fill: "transparent"}, svg);
  function montrer(evt){ const r = svg.getBoundingClientRect(), px = (evt.clientX - r.left) * W / r.width;
    let i = 0, best = Infinity; xs.forEach((x, k) => { const dd = Math.abs(X(x) - px); if (dd < best) { best = dd; i = k; } });
    ligne.setAttribute("x1", X(xs[i])); ligne.setAttribute("x2", X(xs[i])); ligne.setAttribute("visibility", "visible");
    bulle.textContent = ""; const t = document.createElement("div"); t.className = "t"; t.textContent = `Génération ${xs[i]}`; bulle.appendChild(t);
    for (const rr of opt.bulle(i)){ const row = document.createElement("div"); row.className = "r"; const lab = document.createElement("span");
      if (rr.couleur){ const p = document.createElement("i"); p.style.background = rr.couleur; lab.appendChild(p); }
      lab.appendChild(document.createTextNode(rr.nom)); const v = document.createElement("b"); v.textContent = rr.valeur; row.appendChild(lab); row.appendChild(v); bulle.appendChild(row); }
    bulle.style.display = "block"; const bx = (X(xs[i]) / W) * r.width; const bw = bulle.offsetWidth;
    bulle.style.left = (bx + 14 + bw > r.width ? bx - bw - 14 : bx + 14) + "px"; bulle.style.top = "10px"; }
  zone.addEventListener("pointermove", montrer); zone.addEventListener("pointerleave", () => { ligne.setAttribute("visibility", "hidden"); bulle.style.display = "none"; });
}

// Histogramme des âges : barres par tranche, celle du meilleur réseau en couleur
function histogramme(id, A){
  const box = document.getElementById(id); box.textContent = "";
  const W = 1000, H = 220, m = {g: 46, d: 40, h: 12, b: 28};
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Répartition des âges"}, box);
  const amax = Math.max(...A.ages, 1), cible = 20;
  const largeur = [1,2,5,10,20,25,50,100,200,250,500,1000].find(w => Math.ceil((amax + 1) / w) <= cible) || 1000;
  const n = Math.floor(amax / largeur) + 1, comptes = new Array(n).fill(0);
  for (const a of A.ages) comptes[Math.floor(a / largeur)]++;
  const elos = Array.from({length: n}, () => []);   // Elo des réseaux de chaque tranche, du meilleur au moins bon
  for (const [a, e] of (A.membres || [])) elos[Math.floor(a / largeur)].push([e, a]);
  const ib = Math.floor(A.meilleur / largeur), ymax = Math.max(...comptes);
  const X = i => m.g + i * (W - m.g - m.d) / n, bw = (W - m.g - m.d) / n;
  const Y = v => m.h + (1 - v / ymax) * (H - m.h - m.b);
  for (const t of niceTicks(0, ymax, 4)){ el("line", {x1: m.g, x2: W - m.d, y1: Y(t), y2: Y(t), stroke: css("--grid"), "stroke-width": 1}, svg);
    txt(svg, m.g - 8, Y(t) + 4, fmt(t), {"text-anchor": "end"}); }
  const bulle = document.createElement("div"); bulle.className = "bulle"; box.appendChild(bulle);
  comptes.forEach((c, i) => {
    const r = el("rect", {x: X(i) + 1, y: Y(c), width: Math.max(bw - 2, 1), height: Y(0) - Y(c), rx: 2,
      fill: i === ib ? css("--max") : css("--series-1"), opacity: i === ib ? 1 : 0.75}, svg);
    const etiquette = largeur === 1 ? `${i * largeur}` : `${i * largeur} à ${(i + 1) * largeur - 1}`;
    r.addEventListener("pointermove", evt => { const R = svg.getBoundingClientRect(); bulle.textContent = "";
      const t = document.createElement("div"); t.className = "t"; t.textContent = `Âge ${etiquette}`; bulle.appendChild(t);
      const ligne = (nom, valeur, fort) => { const row = document.createElement("div"); row.className = "r";
        const l = document.createElement("span"); l.textContent = nom; const v = document.createElement("b"); v.textContent = valeur;
        if (fort) v.style.color = css("--max"); row.appendChild(l); row.appendChild(v); bulle.appendChild(row); };
      ligne(`${c} réseau(x)` + (i === ib ? " · dont le meilleur" : ""), "");
      const E = elos[i], tous = E.length <= 10, montres = tous ? E : E.slice(0, 5);
      const etq = ([e, a]) => largeur === 1 ? "Elo" : `Elo (âge ${a})`;
      montres.forEach((m, k) => ligne(etq(m), fmt(m[0]), i === ib && k === 0));
      if (!tous){ ligne(`… ${E.length - 6} autres`, ""); ligne("Médiane de la tranche", fmt(E[Math.floor(E.length / 2)][0]));
        ligne(etq(E[E.length - 1]) + " · le plus bas", fmt(E[E.length - 1][0])); }
      bulle.style.display = "block"; const bx = (X(i) + bw / 2) / W * R.width, w = bulle.offsetWidth;
      bulle.style.left = (bx + 14 + w > R.width ? bx - w - 14 : bx + 14) + "px"; bulle.style.top = "10px"; });
    r.addEventListener("pointerleave", () => bulle.style.display = "none");
  });
  el("line", {x1: m.g, x2: W - m.d, y1: H - m.b, y2: H - m.b, stroke: css("--axis"), "stroke-width": 1}, svg);
  const pas = Math.max(1, Math.ceil(n / 10));
  // tranches d'un an : l'âge sous le milieu de la barre ; sinon, les bornes des tranches
  const decal = largeur === 1 ? bw / 2 : 0;
  for (let i = 0; i <= n - (largeur === 1 ? 1 : 0); i += pas) txt(svg, X(i) + decal, H - m.b + 16, String(i * largeur), {"text-anchor": "middle"});
  txt(svg, W - m.d + 6, H - m.b + 4, "âge", {class: "lab"});
  document.getElementById("expl5").textContent = `Nombre de réseaux par tranche de ${largeur} génération(s) d'âge, à la génération ${A.g}. ` +
    `La barre rouge contient le meilleur réseau (âge ${A.meilleur}).`;
}

function rendre(){
  if (!G.length){ document.getElementById("sous").textContent = "Pas encore de génération dans AI/elo.db."; return; }
  const der = G[G.length - 1], x = G.map(d => d.g);
  const erreurs = Object.keys(der.experts).sort((a, b) => parseFloat(a) - parseFloat(b));
  const niveau = e => 11 - Math.round(parseFloat(e) * 10);
  document.getElementById("sous").textContent = `Génération ${der.g} · mise à jour le ${D.maj}`;
  if (D.titre){ document.getElementById("titre").textContent = D.titre; document.title = D.titre; }
  // tuiles
  const T = document.getElementById("tuiles"); T.textContent = "";
  const dessous = erreurs.filter(e => der.experts[e] < der.meilleur), dessus = erreurs.filter(e => der.experts[e] >= der.meilleur);
  const entre = (dessus.length ? `sous l'Expert ${dessus[dessus.length-1].replace(".", ",")}` : "au-dessus de tous les Experts");
  const lec = D.lectures.length ? D.lectures[D.lectures.length - 1] : null;
  const tuiles = [
    ["Meilleur réseau", fmt(der.meilleur), `devant ${der.experts_battus} Expert(s) sur 11, ${entre}`],
    ["Moyenne des 10 meilleurs", fmt(der.top10), `médiane des 89 réseaux : ${fmt(der.mediane)}`],
    ["Dernière lecture", lec ? lec.score.toFixed(1).replace(".", ",") + " %" : "–", lec ? `génération ${lec.g} · meilleure de ce run : ${Math.max(...D.lectures.map(l => l.score)).toFixed(1).replace(".", ",")} %` : "toutes les 10 générations"],
  ];
  for (const h of D.humains) tuiles.push([`Elo humain · ${h.nom}`, fmt(h.note), `± ${h.incertitude} · ${h.parties} partie(s)`]);
  if (der.poids != null) tuiles.push(["Poids des parties avec un Expert", "×" + der.poids.toFixed(1).replace(".", ","), "×8 tant que les Experts dominent, ×3 une fois dépassés"]);
  for (const [l, v, d] of tuiles){ const t = document.createElement("div"); t.className = "tuile";
    for (const [c, s] of [["l", l], ["v", v], ["d", d]]){ const e = document.createElement("div"); e.className = c; e.textContent = s; t.appendChild(e); } T.appendChild(t); }
  // graphique 1
  const c1 = css("--series-1"), c2 = css("--series-2"), c3 = css("--series-3"), ce = css("--expert");
  const series = erreurs.map(e => ({nom: `Expert ${e}`, y: G.map(d => d.experts[e]), couleur: ce, largeur: 1.25,
     etiquette: `Expert ${e.replace(".", ",")}`}));
  const cmax = css("--max"), cmoy = css("--moyenne"), cmed = css("--med"), cext = css("--band-ext"), cint = css("--band-int");
  const cej = css("--text-secondary");
  series.push({nom: "Seuil d'éjection", y: G.map(d => d.ejection), couleur: cej, largeur: 1.5, tirets: "6 4", etiquette: "Éjection", etiquetteForte: true});
  series.push({nom: "Médiane", y: G.map(d => d.mediane), couleur: cmed, largeur: 2, etiquette: "Médiane", etiquetteForte: true});
  series.push({nom: "Moyenne des 10 meilleurs", y: G.map(d => d.top10), couleur: cmoy, largeur: 2, etiquette: "Top 10", etiquetteForte: true});
  series.push({nom: "Max (meilleur réseau)", y: G.map(d => d.meilleur), couleur: cmax, largeur: 2, etiquette: "Max", etiquetteForte: true});
  const debutPoids = G.find(d => d.poids != null);
  const leg = [{nom: "Max (meilleur réseau)", couleur: cmax}, {nom: "Moyenne des 10 meilleurs", couleur: cmoy}, {nom: "Médiane", couleur: cmed},
               {nom: "1er → 3e quartile", couleur: cint, zone: true}, {nom: "Min → 1er quartile et 3e quartile → max", couleur: cext, zone: true},
               {nom: "Seuil d'éjection (le mieux noté des réseaux retirés)", couleur: cej, tirets: true}, {nom: "Experts (échelle fixe)", couleur: ce}];
  if (D.humains.length) leg.push({nom: "Elo humain", couleur: c3, tirets: true});
  legende("leg1", leg);
  graphique("g1", {titre: "Notes Elo par génération", x, hauteur: 420, margeDroite: 100, series,
    zones: [{bas: G.map(d => d.min), haut: G.map(d => d.q1), couleur: cext, opacite: 1},
            {bas: G.map(d => d.q3), haut: G.map(d => d.meilleur), couleur: cext, opacite: 1},
            {bas: G.map(d => d.q1), haut: G.map(d => d.q3), couleur: cint, opacite: 1}],
    niveaux: D.humains.map(h => ({y: h.note, couleur: c3, etiquette: h.nom})),
    annotations: debutPoids && debutPoids.g > G[0].g ? [{x: debutPoids.g, texte: "poids des Experts"}] : [],
    bulle: i => { const d = G[i]; const au = erreurs.filter(e => d.experts[e] >= d.meilleur);
      return [{nom: "Max (meilleur réseau)", valeur: fmt(d.meilleur), couleur: cmax}, {nom: "Moyenne des 10 meilleurs", valeur: fmt(d.top10), couleur: cmoy},
        {nom: "3e quartile", valeur: fmt(d.q3), couleur: cint}, {nom: "Médiane", valeur: fmt(d.mediane), couleur: cmed},
        {nom: "1er quartile", valeur: fmt(d.q1), couleur: cint}, {nom: `Seuil d'éjection (${d.nb_ejectes} éjectés)`, valeur: fmt(d.ejection), couleur: cej},
        {nom: "Min", valeur: fmt(d.min), couleur: cext},
        {nom: "Experts battus", valeur: `${d.experts_battus} / 11`},
        {nom: au.length ? `Expert ${au[au.length-1].replace(".", ",")} (juste devant)` : "Tous les Experts dépassés", valeur: au.length ? fmt(d.experts[au[au.length-1]]) : ""}]; } });
  // âges
  const camax = css("--series-3");
  legende("leg4", [{nom: "Âge du meilleur réseau", couleur: cmax}, {nom: "Âge du plus vieux", couleur: camax}, {nom: "Âge moyen", couleur: cmed}]);
  graphique("g4", {titre: "Âge des réseaux", x, hauteur: 240, margeDroite: 90, ymin: 0, formatY: v => String(v).replace(".", ","),
    series: [{nom: "Plus vieux", y: G.map(d => d.age_max), couleur: camax, largeur: 1.5, etiquette: "Plus vieux"},
             {nom: "Moyen", y: G.map(d => d.age_moyen), couleur: cmed, largeur: 2, etiquette: "Moyen", etiquetteForte: true},
             {nom: "Meilleur", y: G.map(d => d.age_meilleur), couleur: cmax, largeur: 2, etiquette: "Meilleur", etiquetteForte: true}],
    bulle: i => [{nom: "Âge du meilleur réseau", valeur: G[i].age_meilleur, couleur: cmax}, {nom: "Âge du plus vieux", valeur: G[i].age_max, couleur: camax},
                 {nom: "Âge moyen", valeur: String(G[i].age_moyen).replace(".", ","), couleur: cmed}] });
  if (D.ages) histogramme("g5", D.ages);
  // graphique 2 avec filtre
  const F = document.getElementById("f2"); F.textContent = "";
  function g2(){ graphique("g2", {titre: `Réseaux devant l'Expert ${choix}`, x, hauteur: 240, margeDroite: 40, ymin: 0, ymax: 89,
      series: [{nom: "Réseaux devant", y: G.map(d => d.devant[choix]), couleur: c1, largeur: 2}],
      bulle: i => [{nom: `Réseaux devant l'Expert ${choix.replace(".", ",")}`, valeur: `${G[i].devant[choix]} / 89`, couleur: c1}] });
    for (const b of F.children) b.setAttribute("aria-pressed", b.dataset.e === choix ? "true" : "false"); }
  for (const e of erreurs){ const b = document.createElement("button"); b.dataset.e = e;
    b.textContent = `Expert ${e.replace(".", ",")} (niv. ${niveau(e)})`; b.addEventListener("click", () => { choix = e; g2(); }); F.appendChild(b); }
  g2();
  // graphique 3
  if (D.lectures.length){ const xl = D.lectures.map(l => l.g);
    graphique("g3", {titre: "Examen de lecture", x: xl, hauteur: 220, margeDroite: 40, ymin: 0, ymax: Math.max(50, Math.ceil(Math.max(...D.lectures.map(l => l.score)) / 10) * 10), formatY: v => v + " %",
      series: [{nom: "Lecture", y: D.lectures.map(l => l.score), couleur: c1, largeur: 2, points: true}],
      bulle: i => [{nom: "Lecture du meilleur réseau", valeur: D.lectures[i].score.toFixed(1).replace(".", ",") + " %", couleur: c1}] }); }
  else document.getElementById("g3").textContent = "Pas encore d'examen de lecture.";
  // tableau
  const tb = document.createElement("table"), th = tb.insertRow();
  for (const h of ["Génération", "Meilleur", "Top 10", "Médiane", "Experts battus", "Devant Expert 0,7", "Éjectés", "Poids", "Lecture"]){ const c = document.createElement("th"); c.textContent = h; th.appendChild(c); }
  const lecs = Object.fromEntries(D.lectures.map(l => [l.g, l.score]));
  for (const d of [...G].reverse()){ const r = tb.insertRow();
    for (const v of [d.g, fmt(d.meilleur), fmt(d.top10), fmt(d.mediane), d.experts_battus, d.devant["0.7"], d.nb_ejectes, d.poids == null ? "–" : "×" + d.poids, lecs[d.g] == null ? "" : lecs[d.g].toFixed(1) + " %"])
      r.insertCell().textContent = v; }
  const zt = document.getElementById("table"); zt.textContent = ""; zt.appendChild(tb);
  document.getElementById("pied").textContent = "Page écrite par tableau_elo.py à partir de AI/elo.db" + (D.humains.length ? " et AI/elo_humain.db" : "") + ".";
}
rendre();
// mode serveur : on redemande les données sans recharger la page (le filtre choisi reste en place)
if (INTERVALLE > 0) setInterval(async () => {
  try { const r = await fetch("donnees.json", {cache: "no-store"}); if (!r.ok) return;
        D = await r.json(); G = D.gens; rendre(); }
  catch (e) { document.getElementById("sous").textContent += " · serveur injoignable"; }
}, INTERVALLE * 1000);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rendre);
let attente; addEventListener("resize", () => { clearTimeout(attente); attente = setTimeout(rendre, 150); });
</script></body></html>
"""


def page(d, rafraichir=None, intervalle=0):
    meta = f'<meta http-equiv="refresh" content="{rafraichir}">' if rafraichir else ""
    return (PAGE.replace("__RAFRAICHIR__", meta).replace("__INTERVALLE__", str(intervalle))
            .replace("__DONNEES__", json.dumps(d, ensure_ascii=False)))


def servir(hote, port, intervalle):
    """Petit serveur web : / donne la page, /donnees.json les données fraîches (relues au plus toutes les 5 s)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    cache = {"t": 0, "d": None}

    def frais():
        if time.time() - cache["t"] > 5:
            cache["d"], cache["t"] = donnees(), time.time()
        return cache["d"]

    class Gestion(BaseHTTPRequestHandler):
        def do_GET(self):
            chemin = self.path.split("?")[0]
            if chemin in ("/", "/index.html"):
                corps, type_ = page(frais(), intervalle=intervalle).encode(), "text/html; charset=utf-8"
            elif chemin == "/donnees.json":
                corps, type_ = json.dumps(frais(), ensure_ascii=False).encode(), "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", type_)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def log_message(self, *args):
            pass   # pas une ligne par requête dans le terminal

    serveur = ThreadingHTTPServer((hote, port), Gestion)
    return serveur


def ecrire(rafraichir=None):
    d = donnees()
    html = page(d, rafraichir)
    os.makedirs(os.path.dirname(SORTIE), exist_ok=True)
    tmp = SORTIE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(html)
    os.replace(tmp, SORTIE)
    der = d["gens"][-1]["g"] if d["gens"] else "aucune"
    print(f"{datetime.datetime.now():%H:%M:%S} · {SORTIE} écrit (génération {der})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tableau de bord du protocole Elo (page HTML autonome)")
    parser.add_argument("--suivre", type=int, metavar="SECONDES", help="Réécrire la page toutes les N secondes")
    parser.add_argument("--serveur", action="store_true", help="Servir la page sur http://127.0.0.1:8050 (mise à jour seule)")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--hote", default="127.0.0.1",
                        help="127.0.0.1 : cet ordinateur seulement (défaut) ; 0.0.0.0 : visible du réseau local (téléphone)")
    parser.add_argument("--intervalle", type=int, default=60, help="Secondes entre deux mises à jour de la page (60)")
    parser.add_argument("--modele", choices=sorted(VUES), default="nn",
                        help="nn : AI/elo.db (défaut) ; lignes : AI/elo_lignes.db, le réseau qui lit les lignes ; "
                             "lignes2 : AI/elo_lignes2.db, sa version qui distingue les adversaires")
    args = parser.parse_args()
    FICHIER_ELO, SORTIE, TITRE = VUES[args.modele]
    if args.serveur:
        serveur = servir(args.hote, args.port, args.intervalle)
        adresse = "127.0.0.1" if args.hote in ("127.0.0.1", "localhost") else args.hote
        print(f"Tableau de bord : http://{adresse}:{args.port}/  (mise à jour toutes les {args.intervalle} s, Ctrl+C pour arrêter)")
        if args.hote == "0.0.0.0":
            print("Attention : la page est visible de tout le réseau local (adresse IP de cet ordinateur, même port).")
        try:
            serveur.serve_forever()
        except KeyboardInterrupt:
            print("\nServeur arrêté.")
    elif args.suivre:
        print(f"Ouvrir {os.path.abspath(SORTIE)} ; la page se recharge toutes les {args.suivre} s (Ctrl+C pour arrêter).")
        while True:
            ecrire(args.suivre)
            time.sleep(args.suivre)
    else:
        ecrire()
        print(f"Ouvrir {os.path.abspath(SORTIE)}")
