# Tema 2.4. Código completo, en el orden del libro.

# %% base
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"

def bosque(hoja=25, jobs=-1, arboles=300):
    return RandomForestRegressor(arboles, min_samples_leaf=hoja, max_features=1/3, n_jobs=jobs, random_state=1)

# Predicciones con cross-fitting; `filas` limita con qué observaciones se entrena
def cruzar(y, X, semilla=0, K=5, filas=None, modelo=None):
    filas = np.ones(len(y), bool) if filas is None else filas
    p = np.zeros(len(y)); modelo = bosque() if modelo is None else modelo
    for tr, te in KFold(K, shuffle=True, random_state=semilla).split(X):
        tr = tr[filas[tr]]; p[te] = modelo.fit(X[tr], y[tr]).predict(X[te])
    return p

def resumen(est, se, d=3):
    return pd.Series(dict(efecto=est, error_est=se, ic_inf=est - 1.96*se, ic_sup=est + 1.96*se)).round(d).to_string()

# %% ajr
a = pd.read_csv(url + "ajr.csv")
X = a[["Latitude", "Latitude2", "Africa", "Asia", "Namer", "Samer"]].to_numpy(float)
rY, rD, rZ = [v - cruzar(v, X, semilla=30, K=10, modelo=bosque(3))
              for v in (a.GDP.to_numpy(), a.Exprop.to_numpy(), a.logMort.to_numpy())]

theta = np.sum(rZ * rY) / np.sum(rZ * rD)
se = np.sqrt(np.mean((rY - theta * rD)**2 * rZ**2) / np.mean(rZ * rD)**2 / len(rY))
print(resumen(theta, se))
pi = np.sum(rZ * rD) / np.sum(rZ**2)               # primera etapa
se1 = np.sqrt(np.sum((rD - pi * rZ)**2 * rZ**2)) / np.sum(rZ**2)
print("F robusto de la primera etapa:", round((pi / se1)**2, 1))

# %% ar
from scipy.stats import chi2
# Anderson-Rubin: si theta es el verdadero, rY - theta*rD no debe depender de rZ
def ar(t):
    u = (rY - t * rD) * rZ; return len(u) * u.mean()**2 / u.var(ddof=1)
malla = np.arange(-20, 20.005, 0.01)
acepta = np.array([ar(t) for t in malla]) < chi2.ppf(0.95, 1)
rech = malla[~acepta]
print("Porcentaje de la malla [-20, 20] que NO se rechaza:", round(100 * acepta.mean()), "%")
print("Valores rechazados:", "ninguno" if acepta.all() else f"de {rech.min():.2f} a {rech.max():.2f}")

# %% late
k = pd.read_csv(url + "pension401k.csv")
Y, D, Z = (k[c].to_numpy(float) for c in ("net_tfa", "p401", "e401"))   # participar, instrumentado con ser elegible
X = k[["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]].to_numpy(float)
e = np.clip(cruzar(Z, X), 0.01, 0.99)

def aipw(V):                                       # efecto de Z sobre V, doblemente robusto
    m1, m0 = cruzar(V, X, filas=Z == 1), cruzar(V, X, filas=Z == 0)
    return m1 - m0 + Z * (V - m1) / e - (1 - Z) * (V - m0) / (1 - e)

gY, gD = aipw(Y), aipw(D)
late = gY.mean() / gD.mean()
se = (gY - late * gD).std(ddof=1) / gD.mean() / np.sqrt(len(Y))
print("Primera etapa (elegible -> participa):", round(gD.mean(), 3))
print(resumen(late, se, 0))

# %% did_simulado
from joblib import Parallel, delayed
from scipy.special import expit

def did_dr(dY, G, X, K=5, semilla=0, modelo=None):
    mu0 = cruzar(dY, X, semilla, K, filas=G == 0, modelo=modelo)   # tendencia de los controles dado X
    e = np.clip(cruzar(G, X, semilla, K, modelo=modelo), 0.01, 0.95)
    w1 = G / G.mean(); w0 = e * (1 - G) / (1 - e); w0 = w0 / w0.mean()
    r = dY - mu0; att = np.mean((w1 - w0) * r)
    psi = w1 * (r - np.mean(w1 * r)) - w0 * (r - np.mean(w0 * r))
    return att, psi.std(ddof=1) / np.sqrt(len(dY))

fino = RandomForestRegressor(100, min_samples_leaf=8, max_features=0.8, random_state=1)

def una(i, n=2000):
    rng = np.random.default_rng(i); X = rng.uniform(-2, 2, size=(n, 5))
    G = rng.binomial(1, expit(0.6 * (X[:, 0]**2 - 1.3) + 0.4 * X[:, 1])).astype(float)
    dY = 1 * G + X[:, 0]**2 + X[:, 1] + rng.normal(size=n)         # ATT = 1; la tendencia depende de X
    lin = np.linalg.lstsq(np.column_stack([np.ones(n), G, X]), dY, rcond=None)[0][1]
    att, se = did_dr(dY, G, X, semilla=i, modelo=fino)
    return dY[G == 1].mean() - dY[G == 0].mean(), lin, att, abs(att - 1) < 1.96 * se

r = np.array(Parallel(n_jobs=-1)(delayed(una)(i) for i in range(200)), float)
print(pd.DataFrame([r[:, :3].mean(0), r[:, :3].std(0)], index=["media", "desv_est"],
                   columns=["did_simple", "controles_lineales", "did_dml"]).round(3))
print("Cobertura DML:", round(r[:, 3].mean(), 3))

# %% did_real
m = pd.read_csv(url + "salario_minimo.csv")
m = m[m["first.treat"].isin([0, 2007])]            # tratados en 2007 y nunca tratados
ancho = m.pivot(index=["countyreal", "lpop", "first.treat"], columns="year", values="lemp").reset_index()
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
# Con una sola covariable no hace falta un bosque: basta un polinomio
cubico = make_pipeline(PolynomialFeatures(3), LinearRegression())
G = (ancho["first.treat"] == 2007).to_numpy(float); X = ancho[["lpop"]].to_numpy()
print("Tratados:", int(G.sum()), " controles:", int((1 - G).sum()))
filas = {}
for t1, t0, tipo in [(2004, 2003, "placebo"), (2005, 2004, "placebo"), (2006, 2005, "placebo"), (2007, 2006, "efecto")]:
    dY = (ancho[t1] - ancho[t0]).to_numpy()
    filas[f"{t0}-{t1} ({tipo})"] = (dY[G == 1].mean() - dY[G == 0].mean(),
                                    *did_dr(dY, G, X, K=10, semilla=32, modelo=cubico))
print(pd.DataFrame(filas, index=["did_simple", "att", "se"]).T.round(3))

# %% pesos
# ¿Qué pondera la regresión con efectos fijos (TWFE)? Pesos de cada condado-año tratado
p = pd.read_csv(url + "salario_minimo.csv").rename(columns={"first.treat": "g"}); p["tr"] = ((p.g > 0) & (p.year >= p.g)).astype(float)

def pesos(d):
    r = d.tr - d.groupby("countyreal").tr.transform("mean") - d.groupby("year").tr.transform("mean") + d.tr.mean()
    w = (r / r[d.tr == 1].sum())[d.tr == 1]
    return {"twfe": (r * d.lemp).sum() / (r * d.tr).sum(), "negativos_pct": 100 * (w < 0).mean(), "suma_negativos": w[w < 0].sum()}

print(pd.DataFrame({"con_nunca_tratados": pesos(p), "solo_alguna_vez_tratados": pesos(p[p.g > 0])}).T.round(3).to_string())

# %% escalonado
a = p.pivot(index=["countyreal", "lpop", "g"], columns="year", values="lemp").reset_index()
g_, n = a.g.to_numpy(), len(a)

def att_gt(g, t):                                  # grupo g en el año t contra los nunca tratados
    b = g - 1 if t >= g else t - 1                 # base: último año sin tratar (o el año anterior, en placebos)
    i = np.isin(g_, [0, g]); G = (g_[i] == g).astype(float); X = a.loc[i, ["lpop"]].to_numpy()
    dY = (a[t] - a[b]).to_numpy()[i]
    mu0 = cruzar(dY, X, 34, 10, filas=G == 0, modelo=cubico); e = np.clip(cruzar(G, X, 34, 10, modelo=cubico), 0.01, 0.95)
    w1 = G / G.mean(); w0 = e * (1 - G) / (1 - e); w0 = w0 / w0.mean(); r = dY - mu0; att = np.mean((w1 - w0) * r)
    psi = np.zeros(n); psi[i] = n / i.sum() * (w1 * (r - np.mean(w1 * r)) - w0 * (r - np.mean(w0 * r)))
    return att, psi                                # psi: contribución de cada condado, para sumar varianzas

R_ = [(g, t - g, *att_gt(g, t)) for g in (2004, 2006, 2007) for t in range(2004, 2008)]

def agrega(L):                                     # pesa por tamaño del grupo
    w = np.array([(g_ == x[0]).sum() for x in L], float); w /= w.sum()
    return sum(wi * x[2] for wi, x in zip(w, L)), np.std(sum(wi * x[3] for wi, x in zip(w, L)), ddof=1) / np.sqrt(n)

ev = pd.DataFrame([agrega([x for x in R_ if x[1] == k]) for k in range(-3, 4)], index=[f"e = {k}" for k in range(-3, 4)], columns=["efecto", "se"])
ev["ic_inf"], ev["ic_sup"] = ev.efecto - 1.96 * ev.se, ev.efecto + 1.96 * ev.se
print(ev.round(3))
print("Promedio de todos los efectos posteriores:", *np.round(agrega([x for x in R_ if x[1] >= 0]), 3))

# %% evento
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 3.8)); x = np.arange(-3, 4); col = np.where(x < 0, "#7b8f8d", "#0f6b66")
ax.axhline(0, color="black", lw=0.8); ax.axvline(-0.5, color="#d98a00", ls="--")
ax.vlines(x, ev.ic_inf, ev.ic_sup, color=col, lw=2.5); ax.scatter(x, ev.efecto, color=col, s=45, zorder=3)
ax.set_xlabel("Años desde el aumento del salario mínimo"); ax.set_ylabel("Efecto sobre log(empleo juvenil)"); ax.set_xticks(x)
plt.show()

# %% rd
from rdrobust import rdrobust
s = pd.read_csv(url + "senado.csv")
cov = ["presdemvoteshlag1", "demvoteshlag1", "demvoteshlag2", "population", "dopen", "dmidterm", "dpresdem", "demwinprv1"]
s = s.dropna(subset=["vote", "margin"] + cov)
Y, R, X = s.vote.to_numpy(), s.margin.to_numpy(), s[cov].to_numpy(float)
base = rdrobust(Y, R)
h = 2 * base.bws.loc["h", "left"]                  # entrenar cerca del corte
w = np.maximum(1 - np.abs(R) / h, 0); eta = np.zeros(len(Y))
for tr, te in KFold(10, shuffle=True, random_state=33).split(X):
    for lado in (True, False):                     # un modelo a cada lado, sin usar R
        t = tr[(w[tr] > 0) & ((R[tr] >= 0) == lado)]
        eta[te] += bosque(5).fit(X[t], Y[t], sample_weight=w[t]).predict(X[te]) / 2

def fila(m):
    return dict(efecto=m.coef.iloc[0, 0], error_est=m.se.iloc[0, 0], ic_inf=m.ci.iloc[2, 0],
                ic_sup=m.ci.iloc[2, 1], h=m.bws.iloc[0, 0])
print(pd.DataFrame({"sin_covariables": fila(base), "covariables_lineales": fila(rdrobust(Y, R, covs=X)),
                    "ajuste_ML": fila(rdrobust(Y - eta, R))}).T.round(2))
print("n =", len(Y))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% robusto
import numpy as np, pandas as pd
from scipy.special import expit
rng = np.random.default_rng(106); n = 200_000
x = rng.uniform(-2, 2, n); p = expit(0.6 * (x**2 - 1.3)); G = rng.binomial(1, p); dY = G + x**2 + rng.normal(size=n)   # ATT = 1
def att(mu, e):
    w1 = G / G.mean(); w0 = e * (1 - G) / (1 - e); return np.mean((w1 - w0 / w0.mean()) * (dY - mu))
mal, mal_e = np.zeros(n), np.full(n, G.mean())
print(pd.Series(dict(ambas_bien=att(x**2, p), solo_tendencia_bien=att(x**2, mal_e),
                     solo_propension_bien=att(mal, p), ambas_mal=att(mal, mal_e))).round(3).to_string())

# %% rdsim
from rdrobust import rdrobust
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict
def una(i, n=1500):
    rng = np.random.default_rng(i); R, X = rng.uniform(-1, 1, n), rng.normal(size=(n, 4))
    Y = 0.5 * (R >= 0) + R + 2 * X[:, 0]**2 + X[:, 1] + rng.normal(scale=0.5, size=n)
    eta = cross_val_predict(RandomForestRegressor(200, min_samples_leaf=5, max_features=0.75, n_jobs=-1, random_state=1), X, Y, cv=5)
    g = lambda m: (m.coef.iloc[0, 0], m.se.iloc[0, 0])
    return [*g(rdrobust(Y, R)), *g(rdrobust(Y, R, covs=X)), *g(rdrobust(Y - eta, R))]
r = np.mean([una(i) for i in range(40)], axis=0).reshape(3, 2)
print(pd.DataFrame(r, index=["sin covariables", "lineales", "ajuste ML"], columns=["efecto_medio", "error_est_medio"]).round(2))
