# Tema 2.2. Código completo, en el orden del libro.

# %% simular
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor

g0 = lambda X: 2 * np.sin(X[:, 0]) + X[:, 1]**2 / 2 + X[:, 2]   # efecto de X sobre Y
m0 = lambda X: np.sin(X[:, 0]) + 0.5 * X[:, 2]                  # efecto de X sobre D

def simular(rng, n=500, p=10, theta=0.5):
    X = rng.normal(size=(n, p))
    D = m0(X) + rng.normal(size=n)
    Y = theta * D + g0(X) + rng.normal(size=n)
    return Y, D, X

Y, D, X = simular(np.random.default_rng(10))
ols = lambda *Z: sm.OLS(Y, sm.add_constant(np.column_stack(Z))).fit().params[1]
print("MCO sin controles:     ", round(ols(D), 3))
print("MCO controles lineales:", round(ols(D, X), 3))

# %% funcion
from sklearn.model_selection import KFold

def dml_plr(Y, D, X, modelo, K=5, semilla=0):
    n = len(Y); l, m = np.zeros(n), np.zeros(n)
    for tr, te in KFold(K, shuffle=True, random_state=semilla).split(X):   # 1. cross-fitting
        l[te] = clone(modelo).fit(X[tr], Y[tr]).predict(X[te])             #    E[Y|X]
        m[te] = clone(modelo).fit(X[tr], D[tr]).predict(X[te])             #    E[D|X]
    rY, rD = Y - l, D - m                                                  # 2. residuos
    theta = np.sum(rD * rY) / np.sum(rD**2)                                # 3. MCO de residuo en residuo
    psi = (rY - theta * rD) * rD                                           # 4. error estándar robusto
    se = np.sqrt(np.mean(psi**2) / np.mean(rD**2)**2 / n)
    return pd.Series(dict(efecto=theta, error_est=se, ic_inf=theta - 1.96*se, ic_sup=theta + 1.96*se))

bosque = RandomForestRegressor(100, min_samples_leaf=3, max_features=0.5, random_state=1)
print(dml_plr(Y, D, X, bosque).round(3).to_string())

# %% montecarlo
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import LassoCV
# Segundo aprendiz: lasso sobre splines de cada variable (función aditiva y suave)
spl = make_pipeline(SplineTransformer(n_knots=4, extrapolation="linear"), StandardScaler(),
                    LassoCV(cv=5, max_iter=5000))

def una(i):
    Y, D, X = simular(np.random.default_rng(i))
    # Ingenuo: estimar g(X) con ML y restarla de Y, sin ortogonalizar D
    tr, te = np.arange(250), np.arange(250, 500)
    g = clone(spl).fit(X[tr], Y[tr] - 0.5 * D[tr]).predict(X[te])          # ¡usa el theta verdadero!
    ing = np.sum(D[te] * (Y[te] - g)) / np.sum(D[te]**2)
    b, l = dml_plr(Y, D, X, bosque, semilla=i), dml_plr(Y, D, X, spl, semilla=i)
    cubre = lambda d: d.ic_inf < 0.5 < d.ic_sup
    return ing, b.efecto, l.efecto, np.nan, cubre(b), cubre(l)

r = np.array(Parallel(n_jobs=-1)(delayed(una)(i) for i in range(200)), float)
print(pd.DataFrame({"sesgo": r[:, :3].mean(0) - 0.5, "desv_est": r[:, :3].std(0), "cobertura": r[:, 3:].mean(0)},
                   index=["ingenuo (splines)", "DML (bosque)", "DML (splines)"]).round(3))

# %% datos401k
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k = pd.read_csv(url + "pension401k.csv")
controles = ["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]
Y, D, X = k.net_tfa.to_numpy(float), k.e401.to_numpy(float), k[controles].to_numpy(float)
print("n =", len(k))
print("Diferencia simple de medias:", round(Y[D == 1].mean() - Y[D == 0].mean()), "dólares")
print(k.groupby("e401")[["net_tfa", "inc", "age", "educ"]].mean().round(1))

# %% dml401k
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import PolynomialFeatures

pol = lambda g: make_pipeline(StandardScaler(), PolynomialFeatures(g, include_bias=False))
expandir = make_column_transformer((pol(4), [0]), (pol(6), [1]), (pol(3), [2]), (pol(2), [3]),
                                   remainder="passthrough")
lasso = make_pipeline(expandir, PolynomialFeatures(2, interaction_only=True, include_bias=False),
                      StandardScaler(), LassoCV(cv=5, n_jobs=-1, max_iter=5000, eps=1e-2))
bosque_g = RandomForestRegressor(300, min_samples_leaf=25, max_features=1/3, n_jobs=-1, random_state=1)

m = sm.OLS(Y, sm.add_constant(np.column_stack([D, X]))).fit()
print(pd.DataFrame({
    "MCO": [m.params[1], m.bse[1], *m.conf_int()[1]],
    "DML_lasso": dml_plr(Y, D, X, lasso).values,
    "DML_bosque": dml_plr(Y, D, X, bosque_g).values},
    index=["efecto", "error_est", "ic_inf", "ic_sup"]).T.round(0).astype(int))

# %% irm
def dml_ate(Y, D, X, modelo, K=5, recorte=0.01, semilla=0):
    n = len(Y); mu1, mu0, e = np.zeros(n), np.zeros(n), np.zeros(n)
    for tr, te in KFold(K, shuffle=True, random_state=semilla).split(X):
        t1, t0 = tr[D[tr] == 1], tr[D[tr] == 0]
        mu1[te] = clone(modelo).fit(X[t1], Y[t1]).predict(X[te])
        mu0[te] = clone(modelo).fit(X[t0], Y[t0]).predict(X[te])
        e[te]   = clone(modelo).fit(X[tr], D[tr]).predict(X[te])
    e = np.clip(e, recorte, 1 - recorte)
    G = mu1 - mu0 + D * (Y - mu1) / e - (1 - D) * (Y - mu0) / (1 - e)      # puntaje AIPW
    se = G.std(ddof=1) / np.sqrt(n)
    res = pd.Series(dict(efecto=G.mean(), error_est=se, ic_inf=G.mean() - 1.96*se, ic_sup=G.mean() + 1.96*se))
    return res, e, G, mu1, mu0

res, e, G, mu1, mu0 = dml_ate(Y, D, X, bosque_g)
print(res.round(0).astype(int).to_string())
print("Propensión estimada, cuantiles 0, 1, 50, 99 y 100%:", np.quantile(e, [0, .01, .5, .99, 1]).round(2))

# %% paquete
import doubleml as dml
from sklearn.ensemble import RandomForestClassifier
datos = dml.DoubleMLData(k, y_col="net_tfa", d_cols="e401", x_cols=controles)
bosque_c = RandomForestClassifier(300, min_samples_leaf=25, max_features=1/3, n_jobs=-1, random_state=1)
plr = dml.DoubleMLPLR(datos, ml_l=bosque_g, ml_m=bosque_c, n_folds=5).fit()
irm = dml.DoubleMLIRM(datos, ml_g=bosque_g, ml_m=bosque_c, n_folds=5).fit()
print(pd.concat([plr.summary, irm.summary], keys=["PLR", "ATE"]).droplevel(1)[["coef", "std err", "2.5 %", "97.5 %"]].round(0))

# %% balance
# Diferencia de medias estandarizada: |SMD| < 0.1 se considera buen balance
def smd(x, w):
    m = lambda g: np.average(x[D == g], weights=w[D == g])
    return (m(1) - m(0)) / np.sqrt((x[D == 1].var(ddof=1) + x[D == 0].var(ddof=1)) / 2)

w = D / e + (1 - D) / (1 - e)                                              # pesos por el inverso de la propensión
print(pd.DataFrame([(smd(x, np.ones(len(D))), smd(x, w)) for x in X.T], index=controles,
                   columns=["sin_ajustar", "con_pesos"]).round(2))

# %% estimadores
n = len(Y); s = lambda v: v.std(ddof=1) / np.sqrt(n)
fila = lambda est, se=np.nan: (est, se, est - 1.96 * se, est + 1.96 * se)
# IPW: solo usa la propensión (pesos normalizados)
w1, w0 = D / e, (1 - D) / (1 - e)
y1, y0 = np.average(Y, weights=w1), np.average(Y, weights=w0)
r = w1 * (Y - y1) / w1.mean() - w0 * (Y - y0) / w0.mean()
# TMLE: corrige mu con un solo coeficiente y luego promedia
H = w1 - w0; muD = np.where(D == 1, mu1, mu0)
eps = np.sum(H * (Y - muD)) / np.sum(H**2)
m1, m0 = mu1 + eps / e, mu0 - eps / (1 - e)
psi = m1 - m0 + H * (Y - np.where(D == 1, m1, m0))
print(pd.DataFrame({
    "diferencia_simple": fila(Y[D == 1].mean() - Y[D == 0].mean(), np.sqrt(Y[D == 1].var(ddof=1) / D.sum() + Y[D == 0].var(ddof=1) / (1 - D).sum())),
    "solo_regresion": fila(np.mean(mu1 - mu0)),                            # solo usa las predicciones de Y
    "solo_IPW": fila(y1 - y0, s(r)), "AIPW": tuple(res), "TMLE": fila(np.mean(m1 - m0), s(psi))},
    index=["efecto", "error_est", "ic_inf", "ic_sup"]).T.round(0))

# %% sensibilidad
def residuos(quitar=None):                                 # residuos de DML, dejando por fuera alguna variable
    Z = k[[c for c in controles if c != quitar]].to_numpy(float); l, m = np.zeros((2, len(Y)))
    for tr, te in KFold(5, shuffle=True, random_state=14).split(Z):
        l[te], m[te] = clone(bosque_g).fit(Z[tr], Y[tr]).predict(Z[te]), clone(bosque_g).fit(Z[tr], D[tr]).predict(Z[te])
    rY, rD = Y - l, D - m; th = rD @ rY / (rD @ rD)
    return th, np.mean((rY - th * rD)**2), np.mean(rD**2)

theta, v_eps, v_D = residuos(); S = np.sqrt(v_eps / v_D)
sesgo = lambda r2y, r2d: S * np.sqrt(r2y * r2d / (1 - r2d))    # cota del sesgo si falta un confusor
q = (theta / S)**2
print("Efecto:", round(theta), "  Valor de robustez:", round(100 * (np.sqrt(q**2 + 4*q) - q) / 2, 1), "%")
# ¿Qué tan fuerte sería un confusor "como el ingreso"? Lo quitamos y miramos cuánto explicaba
filas = {}
for v in ["inc", "age", "educ", "pira", "hown"]:
    t0, e0, d0 = residuos(v); r2y, r2d = max(1 - v_eps / e0, 0), max(1 - v_D / d0, 0)
    filas[v] = {"r2_Y_%": 100 * r2y, "r2_D_%": 100 * r2d, "sesgo_maximo": sesgo(r2y, r2d), "efecto_sin_ella": t0}
print(pd.DataFrame(filas).T.round(1))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% fwl
import numpy as np, pandas as pd
rng = np.random.default_rng(102); n = 300; X = rng.normal(size=(n, 4)); D = X[:, 0] + rng.normal(size=n)
Y = 0.5 * D + X[:, 0] - X[:, 1] + rng.normal(size=n)
Z = np.column_stack([np.ones(n), X]); res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
a = np.linalg.lstsq(np.column_stack([D, Z]), Y, rcond=None)[0][0]
b = res(D) @ res(Y) / (res(D) @ res(D))
print("Regresión larga:", a, "\nResiduos:       ", b, "\nDiferencia:     ", a - b)

# %% placebo
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from scipy.special import expit
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k = pd.read_csv(url + "pension401k.csv"); Y = k.net_tfa.to_numpy(float)
X = k[["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]].to_numpy(float)
bosque = lambda X, y: RandomForestRegressor(100, min_samples_leaf=25, max_features=1/3, n_jobs=-1, random_state=1).fit(X, y)
def dml(D):
    rY, rD = np.zeros(len(Y)), np.zeros(len(Y))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        rY[te], rD[te] = Y[te] - bosque(X[tr], Y[tr]).predict(X[te]), D[te] - bosque(X[tr], D[tr]).predict(X[te])
    th = rD @ rY / (rD @ rD); return th, np.sqrt(np.mean((rY - th * rD)**2 * rD**2) / np.mean(rD**2)**2 / len(Y))
rng = np.random.default_rng(103)
sel = expit(-1 + (k.inc - k.inc.mean()) / k.inc.std())   # los de más ingreso "reciben" más el placebo
r = []
for _ in range(10):
    D = rng.binomial(1, sel).astype(float); r.append((Y[D == 1].mean() - Y[D == 0].mean(), *dml(D)))
print(pd.DataFrame(r, columns=["dif_medias", "dml", "se_dml"]).mean().round(0).astype(int).to_string())
