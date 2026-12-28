# Tema 3.2. Código completo, en el orden del libro.

# %% base
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

def bosque(X, y, Xn, w=None):                       # aprendiz base; cámbialo por el que quieras
    return RandomForestRegressor(150, max_features=0.5, min_samples_leaf=10, n_jobs=1,
                                 random_state=1).fit(X, y, sample_weight=w).predict(Xn)

# %% st
con = lambda X, d: np.column_stack([X, np.full(len(X), d) if np.isscalar(d) else d])

def s_learner(Y, D, X, Xn):
    m = RandomForestRegressor(150, max_features=0.5, min_samples_leaf=10, random_state=1).fit(con(X, D), Y)
    return m.predict(con(Xn, 1)) - m.predict(con(Xn, 0))

def t_learner(Y, D, X, Xn):
    return bosque(X[D == 1], Y[D == 1], Xn) - bosque(X[D == 0], Y[D == 0], Xn)

# %% x
def x_learner(Y, D, X, Xn):
    X1, X0 = X[D == 1], X[D == 0]
    d1 = Y[D == 1] - bosque(X0, Y[D == 0], X1)      # efecto imputado a los tratados
    d0 = bosque(X1, Y[D == 1], X0) - Y[D == 0]      # efecto imputado a los controles
    e = bosque(X, D, Xn)
    return e * bosque(X0, d0, Xn) + (1 - e) * bosque(X1, d1, Xn)

# %% rdr
def nuisance(Y, D, X, K=5):                         # cross-fitting de todas las piezas
    l, e, m1, m0 = np.zeros((4, len(Y)))
    for tr, te in KFold(K, shuffle=True, random_state=0).split(X):
        t1, t0 = tr[D[tr] == 1], tr[D[tr] == 0]
        l[te], e[te] = bosque(X[tr], Y[tr], X[te]), bosque(X[tr], D[tr], X[te])
        m1[te], m0[te] = bosque(X[t1], Y[t1], X[te]), bosque(X[t0], Y[t0], X[te])
    return l, np.clip(e, 0.02, 0.98), m1, m0

def r_learner(Y, D, X, Xn, h=None):
    l, e, _, _ = h or nuisance(Y, D, X); rD = D - e
    return bosque(X, (Y - l) / rD, Xn, w=rD**2)     # mínimos cuadrados ponderados

def dr_learner(Y, D, X, Xn, h=None):
    _, e, m1, m0 = h or nuisance(Y, D, X)
    G = m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)
    return bosque(X, G, Xn)

# %% carrera
from joblib import Parallel, delayed
from scipy.special import expit
cte = lambda c: (lambda X: np.full(len(X), c))
base = lambda X: 3 * np.sin(2 * X[:, 0]) + 2 * np.abs(X[:, 1])
mundos = {                                          # propensión, mu0, tau
    "A. Efecto simple, base compleja": (cte(0.5), base, cte(0.5)),
    "B. Pocos tratados": (cte(0.08), base, lambda X: 1 + X[:, 0]),
    "C. Confusión fuerte": (lambda X: expit(2 * np.sin(2 * X[:, 0])),
                            lambda X: 3 * np.sin(2 * X[:, 0]) + X[:, 1], lambda X: 1 + 0.5 * X[:, 2]),
    "D. Superficies distintas": (cte(0.5), lambda X: 2 * X[:, 0], lambda X: 3 * np.sin(2 * X[:, 1]) - 2 * X[:, 0])}

def una(i, M, n=2000):
    e, mu0, tau = mundos[M]; rng = np.random.default_rng(i)
    X, Xn = rng.normal(size=(n, 6)), rng.normal(size=(1000, 6))
    D = rng.binomial(1, e(X)); Y = mu0(X) + D * tau(X) + rng.normal(size=n); h = nuisance(Y, D, X)
    return [np.mean((t - tau(Xn))**2) for t in (s_learner(Y, D, X, Xn), t_learner(Y, D, X, Xn),
            x_learner(Y, D, X, Xn), r_learner(Y, D, X, Xn, h), dr_learner(Y, D, X, Xn, h))]

print("Raíz del error cuadrático medio del CATE (menos es mejor)")
print(pd.DataFrame({M: np.sqrt(np.mean(Parallel(n_jobs=-1)(delayed(una)(i, M) for i in range(25)), axis=0))
                    for M in mundos}, index=["S", "T", "X", "R", "DR"]).T.round(2))

# %% k401
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k = pd.read_csv(url + "pension401k.csv")
Y, D = k.net_tfa.to_numpy(float), k.e401.to_numpy()
X = k[["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]].to_numpy(float)
h = nuisance(Y, D, X)
cate = pd.DataFrame(dict(S=s_learner(Y, D, X, X), T=t_learner(Y, D, X, X), X=x_learner(Y, D, X, X),
                         R=r_learner(Y, D, X, X, h), DR=dr_learner(Y, D, X, X, h)))
print(cate.agg(["mean", "std", lambda t: t.quantile(.1), lambda t: t.quantile(.9)])
          .set_axis(["media", "desv_est", "p10", "p90"]).round(0).astype(int))
print("Correlación entre métodos:"); print(cate.corr().round(2))

# %% graf
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
colores = dict(S="#7b8f8d", T="#d98a00", X="#0f6b66", R="#c2452d", DR="#5b4b9a")
u = np.linspace(-20, 50, 300); fig, ax = plt.subplots(figsize=(7, 3.8))
for l in cate: v = cate[l] / 1000; ax.plot(u, gaussian_kde(v, 1.5 / v.std())(u), color=colores[l], lw=2.2, label=l)
ax.axvline(0, color="black", ls=":"); ax.set_xlabel("CATE estimado (miles de dólares)"); ax.set_ylabel("Densidad"); ax.legend(frameon=False)
plt.show()

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% base
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV
rf = lambda X, y, Xn: RandomForestRegressor(200, max_features=0.5, min_samples_leaf=10, random_state=1).fit(X, y).predict(Xn)
la = lambda X, y, Xn: LassoCV(cv=5).fit(X, y).predict(Xn)
def una(i, n=1000):
    rng = np.random.default_rng(i); X, Xn, D = rng.normal(size=(n, 6)), rng.normal(size=(1000, 6)), rng.binomial(1, .5, n)
    out = []
    for tau in (lambda X: 1 + X[:, 0], lambda X: 2.0 * (X[:, 0] > 0)):
        Y = X[:, 1] + D * tau(X) + rng.normal(size=n)
        out.append([np.sqrt(np.mean((m(X[D == 1], Y[D == 1], Xn) - m(X[D == 0], Y[D == 0], Xn) - tau(Xn))**2)) for m in (rf, la)])
    return np.array(out).T
print(pd.DataFrame(np.mean(Parallel(n_jobs=-1)(delayed(una)(i) for i in range(30)), axis=0),
                   index=["T-learner con bosque", "T-learner con lasso"], columns=["tau lineal", "tau escalón"]).round(2))

# %% encoge
rng = np.random.default_rng(109); n = 1000
def una_s(theta):
    X, D = rng.normal(size=(n, 10)), rng.binomial(1, .5, n); Y = 3 * X[:, 0] + 2 * X[:, 1] + theta * D + rng.normal(size=n)
    m = RandomForestRegressor(200, max_features=1/3, min_samples_leaf=10, n_jobs=-1, random_state=1).fit(np.column_stack([X, D]), Y)
    return np.mean(m.predict(np.column_stack([X, np.ones(n)])) - m.predict(np.column_stack([X, np.zeros(n)])))
print(pd.DataFrame([(t, np.mean([una_s(t) for _ in range(10)])) for t in (0.25, 0.5, 1, 2, 4)],
                   columns=["efecto_verdadero", "s_learner"]).round(2).to_string(index=False))
