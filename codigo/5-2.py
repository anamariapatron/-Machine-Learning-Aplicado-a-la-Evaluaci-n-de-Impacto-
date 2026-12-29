# Tema 5.2. Código completo, en el orden del libro.

# %% evaluar
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

def una(i, n=1000):
    rng = np.random.default_rng(i); X = rng.normal(size=(n, 4)); D = rng.binomial(1, expit(X[:, 0]))
    Y = 2 * X[:, 0] + X[:, 2]**2 + D * X[:, 1] + rng.normal(size=n)      # el efecto es X2
    p = (X[:, 1] > 0).astype(float)                       # política a evaluar; ganancia verdadera = 0.399
    rf = lambda: RandomForestRegressor(100, min_samples_leaf=5, max_features=0.75, random_state=1); m1, m0, e = np.zeros((3, n))
    for tr, te in KFold(5, shuffle=True, random_state=i).split(X):
        t1, t0 = tr[D[tr] == 1], tr[D[tr] == 0]
        m1[te], m0[te], e[te] = rf().fit(X[t1], Y[t1]).predict(X[te]), rf().fit(X[t0], Y[t0]).predict(X[te]), rf().set_params(min_samples_leaf=30).fit(X[tr], D[tr]).predict(X[te])
    e = np.clip(e, 0.02, 0.98); ipw = p * (D * Y / e - (1 - D) * Y / (1 - e))
    aipw = p * (m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e))
    cubre = lambda v: abs(v.mean() - norm.pdf(0)) < 1.96 * v.std() / np.sqrt(n)
    return p.mean() * (Y[(D == 1) & (p == 1)].mean() - Y[(D == 0) & (p == 1)].mean()), ipw.mean(), aipw.mean(), np.nan, cubre(ipw), cubre(aipw)

r = np.array(Parallel(n_jobs=-1)(delayed(una)(i) for i in range(200)), float)
print(pd.DataFrame(dict(media=r[:, :3].mean(0), sesgo=r[:, :3].mean(0) - norm.pdf(0), desv_est=r[:, :3].std(0), cobertura=r[:, 3:].mean(0)),
                   index=["ingenuo", "IPW", "AIPW"]).round(3))

# %% optimismo
def aprende(X, g):                                        # mejor regla de la forma "X_j > t" o "X_j <= t"
    val, v, t, s = max((np.mean((s * X[:, v] > s * t) * g), v, t, s) for v in range(X.shape[1])
                       for t in np.quantile(X[:, v], np.arange(1, 10) / 10) for s in (1, -1))
    return val, lambda Z: s * Z[:, v] > s * t

def una2(n, rng, p=10):
    X, D = rng.normal(size=(n, p)), rng.binomial(1, 0.5, n); tau = lambda X: np.where(X[:, 0] > 0, 0.3, -0.3)
    Y = tau(X) * D + rng.normal(size=n); val, regla = aprende(X, 2 * (2 * D - 1) * Y)    # puntaje válido con propensión 1/2
    Z = rng.normal(size=(20000, p)); return val, np.mean(regla(Z) * tau(Z))

rng = np.random.default_rng(94)
filas = [(n, *np.mean([una2(n, rng) for _ in range(100)], axis=0)) for n in (100, 300, 1000, 3000)]
t = pd.DataFrame(filas, columns=["n", "valor_aparente", "valor_real"]); t["optimo"] = 0.15; t["arrepentimiento"] = 0.15 - t.valor_real
print(t.round(3).to_string(index=False))

# %% puntajes
from econml.grf import CausalForest
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
j = pd.read_csv(url + "job_corps.csv")
Y, D, Xd, n = j.earny4.to_numpy(float), j.assignment.to_numpy(float), j.iloc[:, 7:], len(j); X = Xd.to_numpy(float)
e = j.groupby("female").assignment.transform("mean").to_numpy()
rf = lambda: RandomForestRegressor(300, min_samples_leaf=20, max_features=1/3, n_jobs=-1, random_state=1, oob_score=True)
S, m1, m0 = np.zeros((3, n)); f = np.zeros(n, int)
for q, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=95).split(X)):
    f[te] = q; t1, t0 = tr[D[tr] == 1], tr[D[tr] == 0]; fl = rf().fit(X[tr], Y[tr])
    S[te] = CausalForest(1000, min_samples_leaf=10, n_jobs=-1, random_state=1).fit(X[tr], D[tr] - e[tr], Y[tr] - fl.oob_prediction_).predict(X[te])[:, 0]
    m1[te], m0[te] = rf().fit(X[t1], Y[t1]).predict(X[te]), rf().fit(X[t0], Y[t0]).predict(X[te])
G = m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e) - 15      # beneficio NETO de ofrecer el programa, con costo de 15

# %% comparar
def valor(p):
    p = np.asarray(p, float); d = p * G - G; se = lambda v: v.std(ddof=1) / np.sqrt(n)
    return dict(pct_tratado=100 * p.mean(), ganancia=(p * G).mean(), se=se(p * G), vs_todos=d.mean(), se_dif=se(d))
politicas = {"nadie": np.zeros(n), "todos": np.ones(n), "20 años o más": j.age >= 20, "CATE > costo": S > 15}
print(pd.DataFrame({k: valor(p) for k, p in politicas.items()}).T.round(2).to_string())

# %% clasificar
from sklearn.linear_model import LogisticRegression
lineal = np.zeros(n); Xs = (X - X.mean(0)) / X.std(0)
for k in range(5):                                        # aprende en 4 pliegues y decide en el quinto
    tr = f != k; m = LogisticRegression(C=1e6, max_iter=2000).fit(Xs[tr], G[tr] > 0, sample_weight=np.abs(G[tr]) / np.abs(G).mean())
    lineal[~tr] = m.predict(Xs[~tr])
print(pd.DataFrame({"regla_lineal": valor(lineal)}).T.round(2).to_string())
print(pd.Series(m.coef_[0], Xd.columns).sort_values(key=abs, ascending=False).head(5).round(2).to_string())

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% robusto
import numpy as np, pandas as pd
from scipy.special import expit
rng = np.random.default_rng(122); n = 1_000_000; x = rng.normal(size=n); e = expit(x); D = rng.binomial(1, e); tau = x
Y = 1 + 2 * x + D * tau + rng.normal(size=n); p = x > 0       # ganancia verdadera: 0.399
v = lambda m1, m0, e: np.mean(p * (m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)))
m0 = 1 + 2 * x; m1 = m0 + tau
print(pd.Series(dict(ambas_bien=v(m1, m0, e), solo_mu_bien=v(m1, m0, 0.5), solo_e_bien=v(0, 0, e), ambas_mal=v(0, 0, 0.5))).round(3).to_string())

# %% maldicion
rng = np.random.default_rng(123); n = 1000
def una(K):
    g, g2 = rng.normal(0, 2, (2, n)); P = rng.binomial(1, 0.5, (n, K)); v = P.T @ g / n; m = v.argmax()   # el programa no sirve: ganancia 0 para todos
    return v[m], np.mean(P[:, m] * g2), v[m] / ((P[:, m] * g).std() / np.sqrt(n))
filas = []
for K in (1, 5, 20, 100, 500):
    z = np.array([una(K) for _ in range(300)]); filas.append((K, *z.mean(0), 100 * np.mean(z[:, 2] > 1.96)))
print(pd.DataFrame(filas, columns=["politicas_probadas", "aparente", "muestra_nueva", "t", "significativa_pct"]).round(3).to_string(index=False))
