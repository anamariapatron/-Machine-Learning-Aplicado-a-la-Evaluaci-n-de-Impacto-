"""Genera las figuras de los módulos 2, 3 y 5. Uso: python codigo/figuras.py (desde la raíz del libro)."""
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyArrowPatch, FancyBboxPatch, Rectangle
mpl.use("Agg")
V, A, T, G, C = "#0f6b66", "#d98a00", "#c2452d", "#7b8f8d", "#17292a"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9db8b5", "axes.labelcolor": C, "text.color": C, "xtick.color": "#48605f",
                     "ytick.color": "#48605f", "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left"})
def guarda(f, n): f.savefig(f"imagenes/{n}.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(f)
def limpia(a): a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
def flecha(a, p, q, c=C, r=0, **k): a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=c, lw=k.pop("lw", 1.8), connectionstyle=f"arc3,rad={r}", **k))
def caja(a, x, y, w, h, t, fc="#e2f1ee", c=C, fs=10.5, **k):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="none")); a.text(x + w/2, y + h/2, t, ha="center", va="center", color=c, fontsize=fs, **k)

# 2.1 riesgo de MCO
p = np.arange(1, 97); n = 100
f, a = plt.subplots(figsize=(7.2, 3.9)); a.plot(p/n, 1 - p/n, color=V, lw=2.5); fu = 1 + p/(n - p - 1); a.plot(p/n, fu, color=T, lw=2.5)
a.axhline(1, color=G, lw=1, ls=":"); a.set_ylim(0, 6); a.set_xlabel("Controles por observación (p/n)"); a.set_ylabel("Error cuadrático medio")
a.text(.62, 4.0, "Datos nuevos", color=T, weight="bold", ha="right"); a.text(.60, .08, "Datos de entrenamiento", color=V, weight="bold", ha="right"); a.text(.99, .72, "ruido irreducible", color="#526b69", ha="right"); guarda(f, "riesgo-mco")
# 2.1 geometría
f, ax = plt.subplots(1, 2, figsize=(8.4, 4)); bo = np.array([1.75, 1.15]); H = np.array([[1, .35], [.35, 1.3]])
xx, yy = np.meshgrid(np.linspace(-1.6, 3, 400), np.linspace(-1.6, 2.4, 400)); Z = sum(H[i, j]*(([xx, yy][i]-bo[i])*([xx, yy][j]-bo[j])) for i in (0, 1) for j in (0, 1))
for a, t, L1 in zip(ax, ("Lasso: |β₁| + |β₂| ≤ t", "Ridge: β₁² + β₂² ≤ t²"), (1, 0)):
    a.add_patch(Polygon([(1, 0), (0, 1), (-1, 0), (0, -1)], fc="#bfe0db", ec=V, lw=2) if L1 else Circle((0, 0), 1, fc="#bfe0db", ec=V, lw=2))
    m = (np.abs(xx)+np.abs(yy) <= 1) if L1 else (xx**2+yy**2 <= 1); i = np.argmin(np.where(m, Z, 9e9)); q = (xx.flat[i], yy.flat[i]); q = (1, 0) if L1 else q; z = Z.flat[i]
    a.contour(xx, yy, Z, levels=[.12, .5*z, z], colors=[G], linewidths=1.4); a.axhline(0, color=C, lw=.8); a.axvline(0, color=C, lw=.8)
    a.plot(*bo, "o", color=C, ms=7); a.text(bo[0]+.1, bo[1]+.12, "MCO"); a.plot(*q, "o", color=T, ms=10); a.annotate("solución en la esquina:\nβ₂ = 0" if L1 else "ambos se encogen,\nninguno es cero", q, (.55, -1.35), color=T, weight="bold", arrowprops=dict(arrowstyle="-", color=T)); a.set_title(t); a.set_aspect("equal"); limpia(a); a.text(2.85, .08, "β₁"); a.text(.08, 2.25, "β₂")
guarda(f, "geometria-lasso-ridge")
# 2.1 umbral
b = np.linspace(-3, 3, 400); f, a = plt.subplots(figsize=(6, 4)); a.plot(b, b, color=G, ls=":", lw=2); a.plot(b, b/1.8, color=A, lw=2.5); a.plot(b, np.sign(b)*np.maximum(abs(b)-.8, 0), color=V, lw=2.5)
a.text(1.75, 2.35, "MCO", color="#526b69", ha="right"); a.text(3.05, 1.5, "Ridge", color=A, weight="bold"); a.text(3.05, 2.1, "Lasso", color=V, weight="bold", ha="left"); a.axvspan(-.8, .8, color="#e2f1ee"); a.text(0, -2.7, "lasso = 0", ha="center", color=V); a.set_xlabel("Coeficiente de MCO"); a.set_ylabel("Coeficiente penalizado"); a.set_ylim(-3, 3); guarda(f, "umbral")
# 2.1 doble selección
f, a = plt.subplots(figsize=(6.4, 3.4)); a.set_xlim(0, 6.4); a.set_ylim(0, 3.4); limpia(a)
for x, y, t, c in ((3.2, 2.7, "X₁", A), (1, .8, "D", V), (5.4, .8, "Y", V)): a.add_patch(Circle((x, y), .42, fc=c, ec="none")); a.text(x, y, t, color="white", ha="center", va="center", weight="bold", fontsize=14)
flecha(a, (2.85, 2.45), (1.33, 1.1), A, lw=6); flecha(a, (3.55, 2.45), (5.07, 1.1), A, lw=1.6); flecha(a, (1.45, .8), (4.95, .8), V, lw=2.4)
a.text(1.75, 2.1, "fuerte", color=A, ha="right", weight="bold"); a.text(4.55, 2.1, "débil: el lasso\nde Y no la ve", color=A, weight="bold"); a.text(3.2, .45, "θ", ha="center", fontsize=14); guarda(f, "doble-seleccion")
# 2.1 árbol y bosque
from sklearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(4); fv = lambda x: np.sin(2*x) + .5*x; x = rng.uniform(0, 5, (200, 1)); y = fv(x[:, 0]) + rng.normal(0, .5, 200); u = np.linspace(0, 5, 600)[:, None]
bos = np.mean([DecisionTreeRegressor(min_samples_leaf=5, random_state=i).fit(x[(b := rng.integers(0, 200, 200))], y[b]).predict(u) for i in range(300)], 0)
f, ax = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
for a, p_, t, c in zip(ax, (DecisionTreeRegressor(max_depth=1).fit(x, y).predict(u), DecisionTreeRegressor(max_depth=15).fit(x, y).predict(u), bos), ("Árbol con 1 pregunta", "Árbol muy profundo", "Bosque: promedio de 300"), (A, T, V)):
    a.scatter(x, y, s=8, color=G, alpha=.5); a.plot(u, fv(u), color=C, ls=":", lw=1.6); a.plot(u, p_, color=c, lw=2); a.set_title(t); a.set_xticks([]); a.set_yticks([])
f.tight_layout(); guarda(f, "arbol-bosque")
# 2.2 residualizar
rng = np.random.default_rng(3); n = 260; x = rng.uniform(-2, 2, n); D = np.sin(1.4*x)*1.4 + rng.normal(0, .5, n); Y = .5*D + 2*np.sin(1.4*x) + rng.normal(0, .5, n); u = np.linspace(-2, 2, 200)
f, ax = plt.subplots(1, 3, figsize=(10.5, 3.5)); g = np.linspace(-3, 3, 2)
ax[0].scatter(D, Y, s=12, color=G, alpha=.6); s = np.polyfit(D, Y, 1); ax[0].plot(g, np.polyval(s, g), color=T, lw=2.5); ax[0].set_title(f"1. Y contra D: pendiente {s[0]:.1f}"); ax[0].set_xlabel("D"); ax[0].set_ylabel("Y")
ax[1].scatter(x, D, s=12, color=G, alpha=.6); ax[1].plot(u, 1.4*np.sin(1.4*u), color=A, lw=2.8); ax[1].set_title("2. ML predice con X y se resta"); ax[1].set_xlabel("X"); ax[1].set_ylabel("D"); ax[1].text(-1.9, 1.75, "E[D|X]", color=A, weight="bold")
rD = D - 1.4*np.sin(1.4*x); rY = Y - 2.7*np.sin(1.4*x); ax[2].scatter(rD, rY, s=12, color=G, alpha=.6); s = np.polyfit(rD, rY, 1); g = np.linspace(-1.5, 1.5, 2); ax[2].plot(g, np.polyval(s, g), color=V, lw=2.5); ax[2].set_title(f"3. Residuos: pendiente {s[0]:.1f}"); ax[2].set_xlabel("D − E[D|X]"); ax[2].set_ylabel("Y − E[Y|X]"); f.tight_layout(); guarda(f, "residualizar")
# 2.2 traslape (propensión del 401(k) con cross-fitting)
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict, KFold
k = pd.read_csv("datos/pension401k.csv"); Xk = k[["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]]
ps = cross_val_predict(RandomForestRegressor(300, min_samples_leaf=25, max_features=1/3, n_jobs=-1, random_state=1), Xk, k.e401, cv=KFold(5, shuffle=True, random_state=0))
f, a = plt.subplots(figsize=(7.2, 3.6)); bins = np.linspace(0, .9, 46)
a.hist(ps[k.e401 == 1], bins, color=V, alpha=.85); a.hist(ps[k.e401 == 0], bins, color=A, alpha=.85, weights=-np.ones((k.e401 == 0).sum())); a.axhline(0, color=C, lw=.8)
a.text(.66, 170, "Elegibles", color=V, weight="bold"); a.text(.62, -190, "No elegibles", color="#8a5800", weight="bold"); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel("Propensión estimada, P(elegible | X)"); guarda(f, "traslape")
# 2.3 ortogonalidad
d = np.linspace(-.5, .5, 200); f, a = plt.subplots(figsize=(6.6, 3.8)); a.plot(d, -d/2, color=T, lw=2.6); a.plot(d, d**2/(1+d**2), color=V, lw=2.6); a.axhline(0, color=G, lw=.8); a.axvline(0, color=G, lw=.8, ls=":")
a.text(.12, -.2, "No ortogonal:\nsesgo ∝ δ", color=T, weight="bold", ha="center"); a.text(.12, .12, "Ortogonal:\nsesgo ∝ δ²", color=V, weight="bold", ha="center"); a.set_xlabel("Error δ en las funciones de ML"); a.set_ylabel("Sesgo de θ̂"); guarda(f, "ortogonalidad")
# 2.3 cross-fitting
f, a = plt.subplots(figsize=(8, 3.6)); a.set_xlim(-1.4, 9.2); a.set_ylim(-.7, 5.2); limpia(a)
for i in range(5):
    a.text(-.15, 4.4-i+.0, f"Vuelta {i+1}", ha="right", va="center", color="#48605f")
    for j in range(5): a.add_patch(Rectangle((j, 4.05-i), .94, .7, fc=A if i == j else "#bfe0db", ec="none")); a.text(j+.47, 4.4-i, "predice" if i == j else "entrena", ha="center", va="center", fontsize=8.5, color="white" if i == j else "#2b4445", weight="bold" if i == j else "normal")
flecha(a, (5.2, 2.4), (6.1, 2.4)); caja(a, 6.2, 1.5, 2.9, 1.8, "Cada fila tiene una\npredicción de un modelo\nque nunca la vio", fs=9.5); guarda(f, "cross-fitting")
# 2.4 mapa
f, a = plt.subplots(figsize=(9.6, 3.9)); a.set_xlim(0, 9.6); a.set_ylim(0, 3.9); limpia(a)
caja(a, .05, 1.35, 2.1, 1.2, "Receta DML\n1. predecir con ML\n2. residuos o puntaje\n3. cross-fitting", V, "white", 9.5)
for y, t, q in ((2.75, "Instrumentos", "E[Y|X], E[D|X], E[Z|X]\ny regresión IV de residuos"), (1.45, "Diferencias en\ndiferencias", "E[ΔY|X, control] y P(G=1|X)\npara comparar tendencias dado X"), (.15, "Regresión discontinua", "E[Y|X] cerca del corte,\npara quitarle ruido a Y")):
    flecha(a, (2.25, 1.95), (3.15, y+.5), G); caja(a, 3.25, y, 2.4, 1.0, t, "#fbe6bd", weight="bold", fs=10); caja(a, 5.85, y, 3.65, 1.0, q, fs=9.5)
guarda(f, "mapa-aplicaciones")
# 2.4 tendencias
f, ax = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True); t = [0, 1]
for a, (c0, c1, y0, y1, ti) in zip(ax, ((1, 1.6, 2, 3.9, "X = 0: tendencia lenta"), (1.4, 2.9, 2.2, 4.7, "X = 1: tendencia rápida"))):
    a.plot(t, [c0, c1], "-o", color=G, lw=2.5); a.plot(t, [y0, y1], "-o", color=V, lw=2.5); cf = y0 + c1 - c0; a.plot(t, [y0, cf], "--", color=V, lw=2); a.plot([1.05, 1.05], [cf, y1], color=A, lw=4); a.text(1.09, (cf+y1)/2, "ATT(X)", color=A, weight="bold", va="center"); a.set_xticks(t, ["antes", "después"]); a.set_xlim(-.1, 1.4); a.set_title(ti); a.text(.3, y0+.3*(y1-y0)+.32, "tratados", color=V, ha="center"); a.text(.55, c0+.5*(c1-c0)-.45, "controles", color="#526b69"); a.set_yticks([])
ax[0].set_ylabel("Y"); f.tight_layout(); guarda(f, "tendencias-condicionales")
# 3.1 ATE vs CATE
x = np.linspace(20, 65, 200); tau = 2.6*np.sin((x-22)/14); f, a = plt.subplots(figsize=(7, 3.8)); a.fill_between(x, 0, tau, where=tau > 0, color="#bfe0db"); a.fill_between(x, 0, tau, where=tau < 0, color="#f3cfc6"); a.plot(x, tau, color=V, lw=2.8); m = tau.mean(); a.axhline(m, color=A, lw=2.4, ls="--"); a.axhline(0, color=C, lw=.8)
a.text(43.5, m-.25, "ATE: un solo número", color="#8a5800", weight="bold", ha="center"); a.text(43.5, 2.75, "CATE: una función", color=V, weight="bold", ha="center"); a.set_ylim(-.6, 3.1); a.set_xlabel("Edad"); a.set_ylabel("Efecto del programa"); guarda(f, "ate-vs-cate")
# 3.2 meta-learners
rng = np.random.default_rng(5); n1, n0 = 14, 160; x0, x1 = rng.uniform(0, 1, n0), rng.uniform(0, 1, n1); mu = lambda x: 1.2*np.sin(5*x)+1; y0, y1 = mu(x0)+rng.normal(0, .22, n0), mu(x1)+.8+rng.normal(0, .22, n1); u = np.linspace(.02, .98, 200)
f, ax = plt.subplots(1, 2, figsize=(9.6, 3.7)); a = ax[0]; a.scatter(x0, y0, s=10, color=G, alpha=.6); a.scatter(x1, y1, s=34, color=V); c1 = np.polyfit(x1, y1, 1); a.plot(u, mu(u), color=G, lw=2.6); a.plot(u, np.polyval(c1, u), color=V, lw=2.6); a.set_title("Pocos tratados: μ₁ queda muy simple"); a.set_xlabel("X"); a.set_ylabel("Y"); a.text(.55, .3, "controles", color="#526b69", ha="right"); a.text(.78, 2.55, "tratados", color=V, weight="bold")
a = ax[1]; a.plot(u, np.polyval(c1, u)-mu(u), color=T, lw=2.6); a.plot(u, np.full(200, np.mean(y1-mu(x1))), color=V, lw=2.6); a.plot(u, np.full(200, .8), color=C, lw=1.6, ls=":"); a.set_title("Efecto estimado"); a.set_xlabel("X"); a.text(.62, 1.75, "T-learner: hereda\nla forma equivocada", color=T, weight="bold", ha="center"); a.text(.03, 1.02, "X-learner", color=V, weight="bold"); a.text(.3, .5, "verdad", color=C); a.set_ylim(-.9, 2.6); f.tight_layout(); guarda(f, "t-vs-x")
# 3.3 árbol causal
f, ax = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1, 1.25]}); a = ax[0]; a.set_xlim(0, 10); a.set_ylim(0, 10)
for r, c, t in (((0, 0, 4, 10), "#dceeeb", "+0.4"), ((4, 0, 6, 5.5), "#9dcfc8", "+2.1"), ((4, 5.5, 6, 4.5), "#f3cfc6", "−0.7")): a.add_patch(Rectangle(r[:2], *r[2:], fc=c, ec="white", lw=3)); a.text(r[0]+r[2]/2, r[1]+r[3]/2, t, ha="center", va="center", fontsize=16, weight="bold")
a.set_xlabel("Ingreso"); a.set_ylabel("Edad"); a.set_xticks([4], ["s₁"]); a.set_yticks([5.5], ["s₂"]); a.set_title("Cada región tiene su efecto")
a = ax[1]; a.set_xlim(0, 8); a.set_ylim(0, 6); limpia(a); a.set_title("El mismo árbol"); caja(a, 2, 4.7, 2.6, .8, "Ingreso ≤ s₁"); caja(a, 4.3, 2.7, 2.6, .8, "Edad ≤ s₂")
for x, y, t, c in ((.4, 2.7, "+0.4", "#dceeeb"), (3.2, .6, "+2.1", "#9dcfc8"), (6.1, .6, "−0.7", "#f3cfc6")): caja(a, x, y, 1.6, .8, t, c, fs=13, weight="bold")
for p, q, t in (((2.9, 4.65), (1.3, 3.6), "sí"), ((3.8, 4.65), (5.4, 3.6), "no"), ((5.2, 2.65), (4.1, 1.5), "sí"), ((6, 2.65), (6.9, 1.5), "no")): flecha(a, p, q, G); a.text((p[0]+q[0])/2+(-.35 if t == "sí" else .3), (p[1]+q[1])/2+.15, t, color="#48605f", ha="center")
f.tight_layout(); guarda(f, "arbol-causal")
# 3.3 honestidad
f, a = plt.subplots(figsize=(8.4, 2.9)); a.set_xlim(0, 8.4); a.set_ylim(0, 2.9); limpia(a); caja(a, .1, 1, 1.5, .9, "Muestra", "#d5dedd"); caja(a, 2.5, 1.75, 2.3, .9, "Mitad A:\ndónde cortar", "#bfe0db"); caja(a, 2.5, .25, 2.3, .9, "Mitad B:\ncuánto es el efecto", "#fbe6bd"); caja(a, 5.9, 1, 2.4, .9, "Árbol honesto:\nestructura de A,\nefectos de B", V, "white", 9.5)
for p, q in (((1.7, 1.6), (2.4, 2.1)), ((1.7, 1.3), (2.4, .8)), ((4.9, 2.1), (5.8, 1.65)), ((4.9, .75), (5.8, 1.25))): flecha(a, p, q, G)
guarda(f, "honestidad")
# 3.3 pesos del bosque
rng = np.random.default_rng(9); P = rng.uniform(0, 1, (220, 2)); q = np.array([.55, .5]); w = np.zeros(220)
for _ in range(400):
    lo, hi = np.zeros(2), np.ones(2)
    for _ in range(5):
        j = 0 if rng.uniform() < .8 else 1; c = rng.uniform(lo[j]+.25*(hi[j]-lo[j]), hi[j]-.25*(hi[j]-lo[j]))
        if q[j] <= c: hi[j] = c
        else: lo[j] = c
    m = np.all((P >= lo) & (P <= hi), axis=1); w += m/max(m.sum(), 1)
f, a = plt.subplots(figsize=(6.2, 4.2)); a.scatter(*P.T, s=8+w/w.max()*420, color=V, alpha=.45, lw=0); a.plot(*q, "*", color=T, ms=20); a.text(q[0]+.03, q[1]+.04, "x", color=T, weight="bold", fontsize=15); a.set_xlabel("X₁ (cambia mucho el efecto)"); a.set_ylabel("X₂ (casi no lo cambia)"); a.set_xticks([]); a.set_yticks([]); guarda(f, "pesos-bosque")
# 3.4 TOC
q = np.linspace(.01, 1, 200); f, a = plt.subplots(figsize=(6.8, 3.8)); y = 1.6*(1-q)**1.1; a.fill_between(q, 0, y, color="#dceeeb"); a.plot(q, y, color=V, lw=2.8); a.axhline(0, color=T, lw=2.4); a.text(.33, 1.25, "Buena regla de prioridad", color=V, weight="bold"); a.text(.18, .38, "área = AUTOC", color=V); a.text(.98, -.16, "Regla al azar", color=T, weight="bold", ha="right"); a.set_ylim(-.3, 1.75); a.set_xlabel("Fracción tratada q (primero los de mayor prioridad)"); a.set_ylabel("TOC(q): ganancia\nsobre el efecto promedio"); guarda(f, "toc")
# 3.5 Job Corps en el tiempo
import statsmodels.api as sm
j = pd.read_csv("datos/job_corps.csv"); Z = sm.add_constant(np.column_stack([j.assignment, j.iloc[:, 7:]]))
r = np.array([(m.params[1], m.bse[1]) for m in (sm.OLS(j[v].to_numpy(), Z).fit(cov_type="HC1") for v in ("earnq4", "earny2", "earny3", "earny4"))])
f, a = plt.subplots(figsize=(7, 3.6)); x = np.arange(4); c = [T, G, V, V]; a.axhline(0, color=C, lw=.8); a.plot(x, r[:, 0], color=G, lw=1.4, ls=":")
a.vlines(x, r[:, 0]-1.96*r[:, 1], r[:, 0]+1.96*r[:, 1], color=c, lw=3); a.scatter(x, r[:, 0], color=c, s=60, zorder=3); a.set_xticks(x, ["Trimestre 4", "Año 2", "Año 3", "Año 4"]); a.set_xlim(-.4, 3.4)
a.set_ylabel("Dólares por semana"); a.text(.12, -17, "estudian,\nno trabajan", color=T, weight="bold"); a.text(2.88, 21, "rinde la\nformación", color=V, weight="bold", ha="right"); guarda(f, "job-corps-tiempo")
# 5.1 necesidad y beneficio
rng = np.random.default_rng(5); x, y = rng.uniform(0, 1, (2, 260)); f, ax = plt.subplots(1, 3, figsize=(10.5, 3.7), sharey=True)
for a, r, t in zip(ax, (x > .7, y > .7, x + y > 1.23), ("Por necesidad", "Por beneficio", "Por una mezcla")):
    a.scatter(x[~r], y[~r], s=16, color=G, alpha=.45, lw=0); a.scatter(x[r], y[r], s=26, color=V, lw=0); a.set_title(t); a.set_xticks([]); a.set_yticks([]); a.set_xlabel("Necesidad  →")
ax[0].set_ylabel("Beneficio del programa  →"); f.tight_layout(); guarda(f, "necesidad-beneficio")
# 5.1 cuánto vale focalizar según el costo (efectos normales con media 20 y desviación 10)
from scipy.stats import norm
c = np.linspace(0, 45, 300); z = (20-c)/10; op = (20-c)*norm.cdf(z)+10*norm.pdf(z); f, a = plt.subplots(figsize=(7.4, 3.9))
a.fill_between(c, np.maximum(20-c, 0), op, color="#dceeeb"); a.plot(c, op, color=V, lw=2.8); a.plot(c, 20-c, color=A, lw=2.4, ls="--"); a.axhline(0, color=T, lw=2.2); a.axvline(20, color=G, lw=1, ls=":"); a.set_ylim(-8, 21)
a.text(23.5, 4.3, "Tratar solo si τ(x) > costo", color=V, weight="bold"); a.text(26.5, -6.3, "Tratar a todos", color="#8a5800", weight="bold"); a.text(44.8, -1.9, "No tratar a nadie", color=T, weight="bold", ha="right"); a.text(19.4, 13, "costo = efecto\npromedio", color="#526b69", ha="right", va="center")
a.annotate("aquí focalizar\nvale más", (20, 2), (7.5, 1.5), color=V, ha="center", arrowprops=dict(arrowstyle="-|>", color=V)); a.set_xlabel("Costo por persona"); a.set_ylabel("Ganancia neta por persona"); guarda(f, "valor-focalizar")
# 5.2 valor de una política: del puntaje a la decisión
f, a = plt.subplots(figsize=(10.2, 2.7)); a.set_xlim(0, 10.2); a.set_ylim(0, 2.7); limpia(a)
caja(a, .05, .85, 1.7, 1, "Datos\nY, D, X", "#d5dedd"); caja(a, 2.4, .85, 2.1, 1, "Puntaje Γᵢ\nuna medida ruidosa\ndel efecto de cada uno", "#bfe0db", fs=9.5); caja(a, 5.15, .85, 2.0, 1, "Gᵢ = Γᵢ − costo\nganancia neta", "#fbe6bd")
caja(a, 7.95, 1.55, 2.2, .95, "EVALUAR una regla:\npromedio de π(Xᵢ)·Gᵢ", V, "white", 9.5); caja(a, 7.95, .2, 2.2, .95, "APRENDER una regla:\nla π que lo maximiza", V, "white", 9.5)
for p, q in (((1.85, 1.35), (2.3, 1.35)), ((4.6, 1.35), (5.05, 1.35)), ((7.25, 1.5), (7.85, 1.95)), ((7.25, 1.2), (7.85, .75))): flecha(a, p, q, G)
guarda(f, "puntaje-decision")
# 5.2 clasificación ponderada
rng = np.random.default_rng(12); x, y = rng.uniform(0, 1, (2, 110)); g = 3.2*(x + .8*y - .9) + rng.normal(0, 1.1, 110); f, a = plt.subplots(figsize=(6.6, 4.3))
a.fill([.9, .1, 1.05, 1.05], [0, 1.05, 1.05, 0], color="#e2f1ee", zorder=0)
for m, c_ in ((g > 0, V), (g <= 0, T)): a.scatter(x[m], y[m], s=18+90*np.abs(g[m]), color=c_, alpha=.6, lw=0)
a.plot([.9, .1], [0, 1.05], color=C, lw=2.4); a.set_xlim(-.03, 1.05); a.set_ylim(-.03, 1.05); a.set_xticks([]); a.set_yticks([]); a.set_xlabel("X₁"); a.set_ylabel("X₂"); a.set_title("Tamaño del punto = cuánto cuesta equivocarse"); a.text(.0, -.2, "● Gᵢ < 0: mejor no tratar", color=T, weight="bold", transform=a.transAxes); a.text(1, -.2, "● Gᵢ > 0: mejor tratar", color=V, weight="bold", ha="right", transform=a.transAxes); guarda(f, "clasificacion-ponderada")
# 5.3 voraz contra exacto
rng = np.random.default_rng(6); x, y = rng.uniform(-1, 1, (2, 260)); s = x*y > 0; f, ax = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
for a, t in zip(ax, ("Los datos", "Búsqueda voraz", "Búsqueda exacta")): a.scatter(x[s], y[s], s=15, color=V, lw=0); a.scatter(x[~s], y[~s], s=15, color=T, lw=0); a.set_title(t); a.set_xticks([]); a.set_yticks([]); a.set_xlim(-1, 1); a.set_ylim(-1, 1); a.set_xlabel("x₁")
ax[0].set_ylabel("x₂"); ax[1].axvline(.83, color=C, lw=2.2, ls="--"); [ax[2].fill(*q, color="#bfe0db", zorder=0) for q in (([0, 1, 1, 0], [0, 0, 1, 1]), ([-1, 0, 0, -1], [-1, -1, 0, 0]))]; ax[2].axvline(0, color=C, lw=2.2); ax[2].axhline(0, color=C, lw=2.2)
for a, t in zip(ax, ("verde: ayuda · rojo: perjudica", "ningún primer corte sirve:\ncorta en cualquier parte", "evalúa los dos cortes\na la vez y acierta")): a.text(0, -1.5, t, ha="center", color="#48605f")
f.tight_layout(); guarda(f, "voraz-exacto")
# 5.3 árbol de Job Corps
f, a = plt.subplots(figsize=(9.6, 4.1)); a.set_xlim(0, 9.6); a.set_ylim(0, 4.1); limpia(a)
caja(a, 3.4, 3.2, 2.8, .7, "¿Hogar de 3 o menos?", C, "white", 11, weight="bold"); caja(a, 1.1, 1.8, 2.6, .7, "¿Es hispano?", "#d5dedd"); caja(a, 5.9, 1.8, 2.6, .7, "¿Tiene 18 o menos?", "#d5dedd")
for x, t, si in ((0, "no ofrecer\nn = 787 · −40", 0), (2.45, "OFRECER\nn = 4500 · +21", 1), (4.95, "no ofrecer\nn = 2456 · −19", 0), (7.4, "OFRECER\nn = 1497 · +19", 1)): caja(a, x+.05, .25, 2.1, .85, t, V if si else "#f6ddd6", "white" if si else "#8c2a17", weight="bold")
for p, q, t, h in (((4.0, 3.15), (2.6, 2.6), "sí", "right"), ((5.6, 3.15), (7.0, 2.6), "no", "left"), ((1.9, 1.75), (1.2, 1.2), "sí", "right"), ((2.9, 1.75), (3.45, 1.2), "no", "left"), ((6.7, 1.75), (6.1, 1.2), "sí", "right"), ((7.7, 1.75), (8.3, 1.2), "no", "left")): flecha(a, p, q, G); a.text((p[0]+q[0])/2+(.12 if h == "left" else -.12), (p[1]+q[1])/2+.08, t, ha=h, color="#48605f")
guarda(f, "arbol-job-corps")
