# Tema 5.3. Código completo, en el orden del libro.

# %% exacto
import numpy as np, pandas as pd
# Todos los árboles de profundidad 2 a la vez. B[i, s] = 1 si la persona i cumple la pregunta s ("variable <= corte")
def preguntas(X, m=9):
    P = []
    for v in range(X.shape[1]):
        t = np.unique(np.quantile(X[:, v], np.arange(1, m + 1) / (m + 1))); P += [(v, c) for c in t if c < X[:, v].max()]
    return P

responde = lambda P, X: np.column_stack([X[:, v] <= c for v, c in P]).astype(float)

def arbol2(X, G, P=None, minimo=0.05):
    P = P or preguntas(X); B = responde(P, X); si, tot, n = B.T @ G, G.sum(), len(X)
    M = B.T @ (B * G[:, None])                             # M[r, s]: suma de G entre quienes cumplen r Y s
    N = B.T @ B; ns = np.diag(N); mi = minimo * n; hoja = lambda g: np.maximum(g, 0)   # se trata solo si la suma es positiva
    izq = hoja(M) + hoja(si[:, None] - M)                  # raíz r = sí, segunda pregunta s
    der = hoja(si[None, :] - M) + hoja(tot - si[:, None] - si[None, :] + M)
    nd = ns[None, :] - N
    izq[np.minimum(N, ns[:, None] - N) < mi] = -np.inf; der[np.minimum(nd, n - ns[:, None] - nd) < mi] = -np.inf
    izq = np.column_stack([izq, hoja(si)]); der = np.column_stack([der, hoja(tot - si)])   # última columna: no volver a preguntar
    v = izq.max(1) + der.max(1); v[np.minimum(ns, n - ns) < mi] = -np.inf
    r = int(v.argmax()); a = dict(P=P, r=r, i=int(izq[r].argmax()), d=int(der[r].argmax())); h = en_hoja(a, X)
    a["n"] = np.bincount(h, minlength=4); suma = np.bincount(h, G, 4); a["trata"], a["media"] = suma > 0, suma / np.maximum(a["n"], 1)
    return a

def en_hoja(a, X):                                         # hoja 0 a 3
    B = np.column_stack([responde(a["P"], X), np.ones(len(X))]); r = B[:, a["r"]]
    return (3 - 2 * r - np.where(r == 1, B[:, a["i"]], B[:, a["d"]])).astype(int)

decide = lambda a, X: a["trata"][en_hoja(a, X)]

def muestra(a, nombres):
    q = lambda s: "(sin pregunta)" if s == len(a["P"]) else f"¿{nombres[a['P'][s][0]]} <= {a['P'][s][1]:.1f}?"
    h = lambda k: "" if a["n"][k] == 0 else f"{'OFRECER' if a['trata'][k] else 'no ofrecer':10} (n = {a['n'][k]}, ganancia media {a['media'][k]:.1f})"
    print(q(a["r"]), "\n  sí ->", q(a["i"]), "\n        sí ->", h(0), "\n        no ->", h(1), "\n  no ->", q(a["d"]), "\n        sí ->", h(2), "\n        no ->", h(3))

# %% xor
from sklearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(96); n = 4000; X = rng.uniform(-1, 1, (n, 5))
tau = np.where(X[:, 0] * X[:, 1] > 0, 1, -1)               # ayuda si x1 y x2 tienen el mismo signo; si no, perjudica
D = rng.binomial(1, 0.5, n); G = 2 * (2 * D - 1) * (tau * D + rng.normal(size=n))
voraz = DecisionTreeRegressor(max_depth=2, min_samples_leaf=200, random_state=0).fit(X, G)
a = arbol2(X, G); muestra(a, [f"x{i}" for i in range(1, 6)])
print("Ganancia real por persona. Óptima: 0.5  Árbol voraz:", np.mean((voraz.predict(X) > 0) * tau).round(2), "  Árbol exacto:", np.mean(decide(a, X) * tau).round(2))

# %% puntajes
from econml.grf import CausalForest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
j = pd.read_csv(url + "job_corps.csv"); Y, D, n = j.earny4.to_numpy(float), j.assignment.to_numpy(float), len(j)
Xd = j.iloc[:, 7:]; X = Xd.to_numpy(float); e = j.groupby("female").assignment.transform("mean").to_numpy()
rf = lambda: RandomForestRegressor(200, min_samples_leaf=20, max_features=1/3, n_jobs=-1, random_state=1, oob_score=True)

def puntajes(i, semilla=97):                               # puntajes AIPW netos usando solo las filas i
    m1, m0 = np.zeros((2, len(i))); Xi, Yi, Di, ei = X[i], Y[i], D[i], e[i]
    for tr, te in KFold(5, shuffle=True, random_state=semilla).split(Xi):
        t1, t0 = tr[Di[tr] == 1], tr[Di[tr] == 0]
        m1[te], m0[te] = rf().fit(Xi[t1], Yi[t1]).predict(Xi[te]), rf().fit(Xi[t0], Yi[t0]).predict(Xi[te])
    return m1 - m0 + Di * (Yi - m1) / ei - (1 - Di) * (Yi - m0) / (1 - ei) - 15

G = puntajes(np.arange(n))

# %% arbol
a = arbol2(X, G); muestra(a, Xd.columns)

# %% paquete
from econml.policy import PolicyTree
pt = PolicyTree(max_depth=2, min_samples_leaf=460, honest=False, random_state=0).fit(X, np.column_stack([np.zeros(n), G]))
print("Ganancia en la muestra. PolicyTree (voraz):", np.mean((pt.predict(X) == 1) * G).round(2), "  Nuestro árbol exacto:", np.mean(decide(a, X) * G).round(2))

# %% evaluar
P2, P2s, plug = np.zeros((3, n), bool); sens = ["female", "white", "black", "hispanic", "english"]; Xs = Xd.drop(columns=sens).to_numpy(float)
for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=97).split(X)):
    h = puntajes(tr, 98 + k)                               # todo se aprende sin mirar el pliegue k
    P2[te], P2s[te] = decide(arbol2(X[tr], h), X[te]), decide(arbol2(Xs[tr], h), Xs[te])
    plug[te] = CausalForest(1000, min_samples_leaf=10, n_jobs=-1, random_state=1).fit(
        X[tr], D[tr] - e[tr], Y[tr] - rf().fit(X[tr], Y[tr]).oob_prediction_).predict(X[te])[:, 0] > 15

def valor(p):
    p = np.asarray(p, float); d = p * G - G; se = lambda v: v.std(ddof=1) / np.sqrt(n)
    return dict(pct_tratado=100 * p.mean(), ganancia=(p * G).mean(), se=se(p * G), vs_todos=d.mean(), se_dif=se(d))
print(pd.DataFrame({"todos": valor(np.ones(n)), "árbol, en su propia muestra": valor(decide(a, X)), "árbol, evaluado fuera": valor(P2),
                    "árbol sin sexo ni etnia": valor(P2s), "bosque: CATE > costo": valor(plug)}).T.round(2).to_string())

# %% repetir
P = preguntas(X); r = []
for s in range(50):                                        # otra partición cada vez
    p = np.zeros(n, bool)
    for tr, te in KFold(5, shuffle=True, random_state=s).split(X): p[te] = decide(arbol2(X[tr], G[tr], P), X[te])
    r.append(((p * G).mean(), (p * G - G).mean()))
print(pd.DataFrame(r, columns=["ganancia", "vs_todos"]).quantile([0, .1, .5, .9, 1]).round(1).to_string())

# %% estabilidad
rng = np.random.default_rng(98); P = preguntas(X); raiz, usa = [], []
for _ in range(200):
    i = rng.integers(0, n, n); b = arbol2(X[i], G[i], P)
    raiz.append(Xd.columns[P[b["r"]][0]]); usa += list({Xd.columns[P[s][0]] for s in (b["r"], b["i"], b["d"]) if s < len(P)})
print("Primera pregunta en 200 remuestreos (%):"); print((pd.Series(raiz).value_counts() / 2).round().astype(int).head(6).to_string())
print("Variables que aparecen en algún lugar del árbol (%):"); print((pd.Series(usa).value_counts() / 2).round().astype(int).head(6).to_string())

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% costos
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from econml.policy import PolicyTree
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
j = pd.read_csv(url + "job_corps.csv"); Y, D, X = j.earny4.to_numpy(float), j.assignment.to_numpy(float), j.iloc[:, 7:]
e = j.groupby("female").assignment.transform("mean").to_numpy()
m1, m0 = [LinearRegression().fit(X[D == d], Y[D == d]).predict(X) for d in (1, 0)]
G = m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)      # AIPW con regresiones: rápido, y válido por el sorteo
for k in (0, 15, 30):
    a = PolicyTree(max_depth=2, min_samples_leaf=460, honest=False, random_state=0).fit(X.to_numpy(float), np.column_stack([np.zeros(len(Y)), G - k]))
    q = sorted({X.columns[v] for v in a.tree_.feature if v >= 0}); p = a.predict(X.to_numpy(float)) == 1
    print("Costo", k, ": se ofrece al", round(100 * p.mean()), "%. Preguntas:", *q)

# %% brazos
rng = np.random.default_rng(124); n = 6000; X, W = rng.uniform(-1, 1, (n, 4)), rng.integers(0, 3, n)      # 0: nada, 1: capacitación, 2: subsidio
efecto = np.column_stack([np.zeros(n), 2 * X[:, 0], np.where(X[:, 1] > 0, 1, -1)]); Y = X[:, 2] + efecto[np.arange(n), W] + rng.normal(size=n)
G = np.column_stack([(W == w) * Y * 3 for w in range(3)])          # puntaje IPW de cada opción, con probabilidad 1/3
p = PolicyTree(max_depth=2, min_samples_leaf=100, honest=False, random_state=0).fit(X, G).predict(X)
real = lambda p: efecto[np.arange(n), p].mean()
print(pd.Series(dict(todos_capacitacion=real(np.ones(n, int)), todos_subsidio=real(np.full(n, 2)), arbol=real(p), optimo=efecto.max(1).mean())).round(2).to_string())
print("Personas por opción (nada, capacitación, subsidio):", np.bincount(p, minlength=3))
