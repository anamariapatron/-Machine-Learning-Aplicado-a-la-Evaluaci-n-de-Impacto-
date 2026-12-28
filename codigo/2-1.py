# Tema 2.1. Código completo, en el orden del libro.

# %% sobreajuste
import numpy as np, pandas as pd
rng = np.random.default_rng(1)
n, sigma = 100, 1.0

def riesgo(p, B=200):
    dentro, fuera = [], []
    for _ in range(B):
        X = rng.normal(size=(n, p))
        y = X[:, 0] + rng.normal(scale=sigma, size=n)      # solo X1 importa
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        Xn = rng.normal(size=(1000, p))                    # datos nuevos
        yn = Xn[:, 0] + rng.normal(scale=sigma, size=1000)
        dentro.append(np.mean((y - X @ b)**2)); fuera.append(np.mean((yn - Xn @ b)**2))
    return np.mean(dentro), np.mean(fuera)

ps = [1, 10, 25, 50, 75, 90]
tab = pd.DataFrame([(p, *riesgo(p)) for p in ps], columns=["p", "dentro", "fuera"])
print(tab.round(2).to_string(index=False))

# %% ortonormal
b = np.array([-3, -1, -0.4, 0, 0.4, 1, 3])                 # coeficientes de MCO
lam = 0.5
ridge = b / (1 + lam)
lasso = np.sign(b) * np.maximum(np.abs(b) - lam, 0)
print(pd.DataFrame({"mco": b, "ridge": ridge, "lasso": lasso}).round(2).to_string(index=False))

# %% comparar
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV
rng = np.random.default_rng(2)
n, p, s = 200, 300, 5
beta = np.r_[np.ones(s), np.zeros(p - s)]
X = rng.normal(size=(n, p));  y = X @ beta + rng.normal(size=n)
Xn = rng.normal(size=(5000, p)); yn = Xn @ beta + rng.normal(size=5000)

modelos = {"ridge": RidgeCV(alphas=np.logspace(-1, 4, 50)),
           "elastic_net": ElasticNetCV(l1_ratio=0.5, cv=10),
           "lasso": LassoCV(cv=10)}
filas = []
for nombre, m in modelos.items():
    m.fit(X, y)
    filas.append((nombre, np.mean((yn - m.predict(Xn))**2),
                  np.sum(m.coef_ != 0), np.sum(m.coef_[:s] != 0)))
print(pd.DataFrame(filas, columns=["modelo", "ecm_fuera", "seleccionadas",
                                   "de_las_5_verdaderas"]).round(2).to_string(index=False))

# %% plugin
from scipy.stats import norm
from sklearn.linear_model import Lasso

def rlasso(X, y, c=1.1, iteraciones=15):
    """Post-lasso con penalidad plug-in (errores heterocedásticos)."""
    n, p = X.shape
    mx, my = X.mean(0), y.mean(); Xc, yc = X - mx, y - my
    lam = 2 * c * np.sqrt(n) * norm.ppf(1 - (0.1 / np.log(n)) / (2 * p))
    e = yc.copy()
    for _ in range(iteraciones):
        psi = np.sqrt(np.mean(Xc**2 * e[:, None]**2, axis=0))      # pesos por variable
        m = Lasso(alpha=lam / (2 * n), fit_intercept=False, max_iter=10000).fit(Xc / psi, yc)
        S = np.flatnonzero(m.coef_)
        b = np.zeros(p)
        if len(S): b[S] = np.linalg.lstsq(Xc[:, S], yc, rcond=None)[0]   # post-lasso
        e = yc - Xc @ b
    return dict(beta=b, S=S, resid=e, predict=lambda Z: my + (Z - mx) @ b)

pi_ = rlasso(X, y)
print("Variables elegidas:", pi_["S"] + 1)
print("ECM fuera de muestra:", round(np.mean((yn - pi_["predict"](Xn))**2), 2))

# %% arbol
from sklearn.tree import DecisionTreeRegressor
rng4 = np.random.default_rng(4)
f = lambda x: np.sin(2 * x) + 0.5 * x                      # la verdad
x = rng4.uniform(0, 5, (200, 1)); yx = f(x[:, 0]) + rng4.normal(0, 0.5, 200)
xn = rng4.uniform(0, 5, (5000, 1)); yxn = f(xn[:, 0]) + rng4.normal(0, 0.5, 5000)
filas = []
for prof in (1, 2, 3, 4, 6, 10, 15):
    a = DecisionTreeRegressor(max_depth=prof, random_state=0).fit(x, yx)
    filas.append((prof, np.mean((yx - a.predict(x))**2), np.mean((yxn - a.predict(xn))**2)))
print(pd.DataFrame(filas, columns=["profundidad", "entrenamiento", "nuevos"]).round(2).to_string(index=False))
print("Mínimo posible: 0.25")

# %% carrera_ml
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k = pd.read_csv(url + "pension401k.csv")
W = k[["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]]
aprendices = {
    "MCO": LinearRegression(),
    "lasso": make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), LassoCV(cv=5, max_iter=5000)),
    "arbol": DecisionTreeRegressor(max_leaf_nodes=20, min_samples_leaf=25, random_state=0),
    "bosque": RandomForestRegressor(500, min_samples_leaf=25, max_features=1/3, n_jobs=-1, random_state=0),
    "boosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, min_samples_leaf=25, random_state=0)}

def r2(y, ap):                                             # R2 fuera de muestra
    p = cross_val_predict(ap, W, y, cv=KFold(5, shuffle=True, random_state=5))
    return 1 - np.mean((y - p)**2) / np.var(y)

print(pd.DataFrame({n: dict(riqueza=r2(k.net_tfa, a), elegible=r2(k.e401, a)) for n, a in aprendices.items()}).T.round(3))

# %% ingenuo
from joblib import Parallel, delayed

def mco(y, Z):
    Z = np.column_stack([np.ones(len(y)), Z]); return np.linalg.lstsq(Z, y, rcond=None)[0]

def una(semilla, n=100, p=200, theta=1):
    rng = np.random.default_rng(semilla)
    X = rng.normal(size=(n, p))
    D = 0.8 * X[:, 0] + rng.normal(size=n)                 # X1 explica mucho a D
    Y = theta * D + 0.3 * X[:, 0] + rng.normal(size=n)     # y un poco a Y
    # Selección simple: lasso de Y en (D, X) sin penalizar D, y luego MCO
    aux = lambda v: v - np.column_stack([np.ones(n), D]) @ mco(v, D)
    S = rlasso(np.apply_along_axis(aux, 0, X), aux(Y))["S"]
    simple = mco(Y, np.column_stack([D, X[:, S]]))[1]
    # Doble selección: unión de lo que explica a Y y lo que explica a D
    U = np.union1d(rlasso(X, Y)["S"], rlasso(X, D)["S"]).astype(int)
    return simple, mco(Y, np.column_stack([D, X[:, U]]))[1]

r = np.array(Parallel(n_jobs=-1)(delayed(una)(i) for i in range(500)))
print(pd.DataFrame({"media": r.mean(0), "sesgo": r.mean(0) - 1, "desv_est": r.std(0)},
                   index=["simple", "doble"]).round(3))

# %% crecimiento
import statsmodels.api as sm
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
cr = pd.read_csv(url + "crecimiento.csv")
Y, D = cr["Outcome"].to_numpy(), cr["gdpsh465"].to_numpy()
X = cr.drop(columns=["Outcome", "intercept", "gdpsh465"]).to_numpy(float)
print("n =", X.shape[0], " controles =", X.shape[1])

m = sm.OLS(Y, sm.add_constant(np.column_stack([D, X]))).fit()
fila = {"MCO": (m.params[1], m.bse[1])}
sY, sD = rlasso(X, Y), rlasso(X, D)
U = np.union1d(sY["S"], sD["S"]).astype(int)
m = sm.OLS(Y, sm.add_constant(np.column_stack([D, X[:, U]]))).fit(cov_type="HC1")
fila["doble_seleccion"] = (m.params[1], m.bse[1])
m = sm.OLS(sY["resid"], sD["resid"]).fit(cov_type="HC1")
fila["partialling_out"] = (m.params[0], m.bse[0])
tab = pd.DataFrame(fila, index=["efecto", "error_est"]).T
tab["ic_inf"] = tab.efecto - 1.96 * tab.error_est; tab["ic_sup"] = tab.efecto + 1.96 * tab.error_est
print(tab.round(3))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% ruido
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Lasso, LassoCV

def rlasso_S(X, y, c=1.1):                          # variables que elige el lasso plug-in
    n, p = X.shape; X = X - X.mean(0); y = y - y.mean(); e = y
    lam = 2 * c * np.sqrt(n) * norm.ppf(1 - (0.1 / np.log(n)) / (2 * p))
    for _ in range(15):
        psi = np.sqrt(np.mean(X**2 * e[:, None]**2, axis=0))
        S = np.flatnonzero(Lasso(alpha=lam / (2 * n), fit_intercept=False).fit(X / psi, y).coef_)
        e = y - X[:, S] @ np.linalg.lstsq(X[:, S], y, rcond=None)[0] if len(S) else y
    return S

rng = np.random.default_rng(101); r = []
for _ in range(50):
    X, y = rng.normal(size=(100, 200)), rng.normal(size=100)                    # y no depende de X
    r.append((np.sum(LassoCV(cv=10).fit(X, y).coef_ != 0), len(rlasso_S(X, y))))
r = np.array(r)
print(pd.DataFrame([r.mean(0), (r > 0).mean(0)], columns=["cv", "plugin"], index=["promedio_elegidas", "veces_que_elige_alguna"]))

# %% fuerza
def coefD(Y, *Z): return np.linalg.lstsq(np.column_stack([np.ones(len(Y)), *Z]), Y, rcond=None)[0][1]

def una(b, n=100, p=200):
    X = rng.normal(size=(n, p)); D = 0.8 * X[:, 0] + rng.normal(size=n); Y = D + b * X[:, 0] + rng.normal(size=n)
    W = np.column_stack([np.ones(n), D]); res = lambda v: v - W @ np.linalg.lstsq(W, v, rcond=None)[0]
    U = np.union1d(rlasso_S(X, Y), rlasso_S(X, D)).astype(int)
    return coefD(Y, D, X[:, rlasso_S(res(X), res(Y))]) - 1, coefD(Y, D, X[:, U]) - 1

print(pd.DataFrame([(b, *np.mean([una(b) for _ in range(100)], axis=0)) for b in (0, 0.2, 0.4, 0.8, 1.6)],
                   columns=["coef_X1", "simple", "doble"]).round(3).to_string(index=False))
