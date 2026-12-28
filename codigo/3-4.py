# Tema 3.4. Código completo, en el orden del libro.

# %% enganoso
import numpy as np, pandas as pd
import statsmodels.api as sm
from econml.grf import CausalForest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

def rf(hoja): return RandomForestRegressor(200, min_samples_leaf=hoja, max_features=0.5, n_jobs=-1, random_state=1)

def cate_cruzado(Y, D, X, K=5, semilla=0, hoja=10):
    """CATE con bosque causal, propensión y medias; todo predicho fuera del pliegue de entrenamiento."""
    S, l, e, m1, m0 = np.zeros((5, len(Y))); pliegue = np.zeros(len(Y), int)
    for j, (tr, te) in enumerate(KFold(K, shuffle=True, random_state=semilla).split(X)):
        pliegue[te] = j; t1, t0 = tr[D[tr] == 1], tr[D[tr] == 0]
        fl, fe = rf(hoja).set_params(oob_score=True).fit(X[tr], Y[tr]), rf(hoja).set_params(oob_score=True).fit(X[tr], D[tr])
        l[te], e[te] = fl.predict(X[te]), fe.predict(X[te])
        m1[te], m0[te] = rf(hoja).fit(X[t1], Y[t1]).predict(X[te]), rf(hoja).fit(X[t0], Y[t0]).predict(X[te])
        cf = CausalForest(1000, min_samples_leaf=5, random_state=1, n_jobs=-1)
        cf.fit(X[tr], D[tr] - fe.oob_prediction_, Y[tr] - fl.oob_prediction_)   # residuos, como en DML
        S[te] = cf.predict(X[te])[:, 0]
    e = np.clip(e, 0.02, 0.98)
    psi = m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)             # puntajes AIPW
    return dict(S=S, l=l, e=e, psi=psi, pliegue=pliegue)

def calibracion(Y, D, r):
    """rY = a*rD*media(S) + b*rD*(S - media(S)); b = 0 significa que S no detecta heterogeneidad."""
    rD, mS = D - r["e"], r["S"].mean()
    m = sm.OLS(Y - r["l"], np.column_stack([rD * mS, rD * (r["S"] - mS)])).fit(cov_type="HC3")
    from scipy.stats import norm
    return pd.DataFrame(dict(coef=m.params, se=m.bse, t=m.tvalues, p_una_cola=1 - norm.cdf(m.tvalues)),
                        index=["media", "heterogeneidad"]).round(3)

rng = np.random.default_rng(70)
n = 2000; X = rng.normal(size=(n, 10)); D = rng.binomial(1, 0.5, n).astype(float)
Y0 = X[:, 0] + rng.normal(size=n)
Ya = Y0 + 0.5 * D                                    # mundo A: el efecto es 0.5 para TODOS
Yb = Y0 + (0.5 + 0.8 * X[:, 1]) * D                  # mundo B: el efecto depende de X2
ra, rb = cate_cruzado(Ya, D, X), cate_cruzado(Yb, D, X)
print(pd.DataFrame({"A: sin heterogeneidad": np.quantile(ra["S"], [.05, .5, .95]),
                    "B: con heterogeneidad": np.quantile(rb["S"], [.05, .5, .95])}, index=["5%", "50%", "95%"]).T.round(2))
print(pd.DataFrame({"A": calibracion(Ya, D, ra).loc["heterogeneidad"], "B": calibracion(Yb, D, rb).loc["heterogeneidad"]}).T)

# %% calibracion
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k = pd.read_csv(url + "pension401k.csv")
cols = ["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]
Y, D, X = k.net_tfa.to_numpy(float), k.e401.to_numpy(float), k[cols].to_numpy(float)
r = cate_cruzado(Y, D, X, semilla=72, hoja=25)
print(calibracion(Y, D, r))

# %% grupos
# Cada persona se ordena con un bosque que nunca la vio (ni a ella ni a su pliegue)
G = pd.Series(r["S"]).groupby(r["pliegue"]).transform(lambda s: np.ceil(5 * s.rank(method="first") / len(s))).astype(int)
gates = pd.Series(r["psi"]).groupby(G).agg(GATE="mean", se="sem")
gates["ic_inf"], gates["ic_sup"] = gates.GATE - 1.96 * gates.se, gates.GATE + 1.96 * gates.se
print(gates.round(0).astype(int))
d, sd = gates.GATE[5] - gates.GATE[1], np.hypot(gates.se[5], gates.se[1])
print("Q5 - Q1:", round(d), " error estándar:", round(sd), " t:", round(d / sd, 2))

# %% clan
g = k[cols]; c = pd.DataFrame(dict(Q1=g[G == 1].mean(), Q5=g[G == 5].mean()))
c["dif_estand"] = (c.Q5 - c.Q1) / g.std()
print(c.sort_values("dif_estand", key=abs, ascending=False).round(2))

# %% rate
def rate(psi, prioridad, B=500, semilla=0):          # error estándar con bootstrap de medias muestras
    def areas(psi, s):                               # áreas bajo la curva TOC
        o = psi[np.argsort(-s, kind="stable")]; n = np.arange(1, len(o) + 1); toc = np.cumsum(o) / n - o.mean()
        return toc.mean(), np.mean(toc * n / len(o))
    rng = np.random.default_rng(semilla); n = len(psi); a, q = areas(psi, prioridad)
    b = np.array([areas(psi[i], prioridad[i]) for i in (rng.choice(n, n // 2, replace=False) for _ in range(B))])
    return a, a / b[:, 0].std(), q, q / b[:, 1].std()

azar = np.random.default_rng(73).uniform(size=len(Y))
tabla = lambda r: pd.DataFrame({"bosque": rate(r["psi"], r["S"]), "ingreso": rate(r["psi"], X[:, 1]),
                                "azar": rate(r["psi"], azar)}, index=["AUTOC", "t", "Qini", "t"]).T.round(1)
print(tabla(r))

# %% colas
L = np.quantile(Y, [0.01, 0.99]); Yr = np.clip(Y, *L)                # recorta el 1% de cada extremo
print("Riqueza máxima:", Y.max(), "  después de recortar:", round(L[1]))
r2 = cate_cruzado(Yr, D, X, semilla=72, hoja=25)
print(calibracion(Yr, D, r2))
print(tabla(r2))

# %% graf
import matplotlib.pyplot as plt
psi = r2["psi"] / 1000
Gr = pd.Series(r2["S"]).groupby(r2["pliegue"]).transform(lambda s: np.ceil(5 * s.rank(method="first") / len(s))).astype(int)
g5 = pd.Series(psi).groupby(Gr).agg(["mean", "sem"])
def toc(s): o = psi[np.argsort(-s)]; return (np.cumsum(o) / np.arange(1, len(o) + 1) - o.mean())[100:]
q = np.arange(101, len(psi) + 1) / len(psi); fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
a1.errorbar(g5.index, g5["mean"], 1.96 * g5["sem"], fmt="o", color="#0f6b66", lw=2.5, ms=7); a1.axhline(psi.mean(), color="#d98a00", ls="--"); a1.axhline(0, color="black", lw=0.8)
a1.set_title("GATES"); a1.set_xlabel("Grupo por CATE predicho"); a1.set_ylabel("Efecto (miles de dólares)"); a1.set_xticks(range(1, 6))
a2.plot(q, toc(r2["S"]), color="#0f6b66", lw=2.5, label="bosque"); a2.plot(q, toc(X[:, 1]), color="#d98a00", lw=2.5, label="ingreso"); a2.axhline(0, color="black", lw=0.8)
a2.set_title("Curva TOC"); a2.set_xlabel("Fracción tratada"); a2.set_ylabel("Ganancia sobre el ATE (miles)"); a2.legend(frameon=False); fig.tight_layout()
plt.show()

# %% shap
# Valores de Shapley por simulación: ¿cuánto aporta cada variable al CATE de UNA persona?
fl, fe = [rf(25).set_params(oob_score=True).fit(X, v) for v in (Yr, D)]
modelo = CausalForest(1000, min_samples_leaf=5, random_state=75, n_jobs=-1)
modelo.fit(X, D - fe.oob_prediction_, Yr - fl.oob_prediction_)
rng = np.random.default_rng(75); fondo = X[rng.choice(len(X), 400, replace=False)]   # hogares con los que se compara

def shapley(x):
    p, m = X.shape[1], len(fondo); orden = np.array([rng.permutation(p) for _ in range(m)])
    Z = np.repeat(fondo[:, None, :], p + 1, axis=1)              # parte de un hogar al azar
    for i in range(m):
        for paso, j in enumerate(orden[i]): Z[i, paso + 1:, j] = x[j]   # y le pone las variables de x, una a una
    v = modelo.predict(Z.reshape(-1, p)).reshape(m, p + 1); phi = np.zeros(p)
    for i in range(m): phi[orden[i]] += np.diff(v[i]) / m
    return phi

casos = {"joven_ingreso_bajo": [30, 20000, 12, 3, 0, 0, 0, 0, 0], "mayor_ingreso_alto": [55, 80000, 16, 2, 1, 1, 0, 1, 1]}
sh = pd.DataFrame({n: shapley(np.array(c, float)) for n, c in casos.items()}, index=cols)
base = modelo.predict(fondo).mean()
print(pd.concat([pd.DataFrame(base, ["promedio"], sh.columns), sh, (base + sh.sum()).to_frame("= CATE").T]).round(0).astype(int))

# %% equidad
S, g = r2["S"], r2["psi"]                            # CATE fuera de su pliegue y puntajes para evaluar
inc = X[:, 1]; pobre = inc <= np.median(inc); cupo = 0.3
top = lambda s, q: s >= np.quantile(s, 1 - q)
paridad = np.zeros(len(S), bool)
for p in (pobre, ~pobre): paridad[p] = top(S[p], cupo)           # mismo cupo en cada mitad
reglas = {"mayor_efecto": top(S, cupo), "paridad": paridad, "solo_mitad_pobre": pobre & (S >= np.sort(S[pobre])[-int(cupo * len(S))]),
          "azar": np.random.default_rng(76).uniform(size=len(S)) < cupo}
print(pd.DataFrame({n: {"efecto_medio": g[q].mean(), "se": g[q].std(ddof=1) / np.sqrt(q.sum()),
                        "%tratado_mitad_pobre": 100 * q[pobre].mean(), "%tratado_mitad_rica": 100 * q[~pobre].mean()}
                    for n, q in reglas.items()}).T.round(0).astype(int))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% trampa
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
def una(i, n=1000):
    rng = np.random.default_rng(i); X, D = rng.normal(size=(n, 10)), rng.binomial(1, .5, n)
    Y = X[:, 0] + 0.5 * D + rng.normal(size=n)      # sin heterogeneidad
    psi = 2 * (2 * D - 1) * Y                       # puntaje válido con e = 1/2
    def dif(S, p): g = S > np.median(S); return p[g].mean() - p[~g].mean()
    m = lambda X, y: RandomForestRegressor(200, min_samples_leaf=10, max_features=1/3, n_jobs=-1, random_state=1).fit(X, y)
    h = n // 2
    return dif(m(X, psi).predict(X), psi), dif(m(X[:h], psi[:h]).predict(X[h:]), psi[h:])
r = np.array([una(i) for i in range(100)])
print(pd.DataFrame([r.mean(0), r.std(0)], index=["diferencia_media", "desv_est"], columns=["misma_muestra", "muestra_nueva"]).round(2))

# %% toc
def toc(psi, S): o = psi[np.argsort(-S)]; return np.cumsum(o) / np.arange(1, len(o) + 1) - o.mean()
rng = np.random.default_rng(111); n = 100_000; x = rng.uniform(size=n); psi = 2 * x + rng.normal(size=n)   # tau(x) = 2x, así que TOC(q) = 1 - q
q = np.array([.1, .25, .5, .75, 1]); t = toc(psi, x)
print(pd.DataFrame([q, t[(q * n).astype(int) - 1], 1 - q], index=["q", "estimado", "teoria"]).round(2).to_string(header=False))
print("AUTOC:", round(t.mean(), 3), " (teoría: 0.5)   Qini:", round(np.mean(t * np.arange(1, n + 1) / n), 3), " (teoría: 0.167)")
