# Tema 2.3. Código completo, en el orden del libro.

# %% perturbar
import numpy as np, pandas as pd
rng = np.random.default_rng(20)
n, theta = 1_000_000, 0.0
X = rng.normal(size=n); m0 = X; g0 = X           # E[D|X] = X,  g(X) = X
D = m0 + rng.normal(size=n); Y = theta * D + g0 + rng.normal(size=n)
l0 = theta * m0 + g0                             # E[Y|X]
filas = []
for d in [0, 0.05, 0.1, 0.2, 0.4]:
    err = d * X                                  # nos equivocamos en d*X en cada función
    no_orto = np.sum(D * (Y - (g0 + err))) / np.sum(D**2)
    rD, rY = D - (m0 + err), Y - (l0 + err)
    filas.append((d, no_orto - theta, np.sum(rD * rY) / np.sum(rD**2) - theta))
print(pd.DataFrame(filas, columns=["delta", "sesgo_no_ortogonal", "sesgo_ortogonal"]).round(3).to_string(index=False))

# %% tres
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from joblib import Parallel, delayed
from scipy.special import expit

def simular(rng, n=500, p=20):
    X = rng.normal(size=(n, p))
    m = 0.5 * expit(2 * X[:, 0]);  g = expit(2 * X[:, 0]) + 0.25 * X[:, 2]
    D = m + rng.normal(size=n);  return 0.5 * D + g + rng.normal(size=n), D, X

def bosque_hoja(hoja): return lambda X, y: RandomForestRegressor(
    100, min_samples_leaf=hoja, max_features=1/3, random_state=0).fit(X, y)
# Cada función se calibra aparte: la de Y quedó sobreajustada (hojas chicas) y la de D no
fY, fD = bosque_hoja(1), bosque_hoja(30)
rr = lambda rY, rD: np.sum(rD * rY) / np.sum(rD**2)

def una(i):
    Y, D, X = simular(np.random.default_rng(i)); n = len(Y)
    # (a) ortogonal pero SIN dividir la muestra: predice las mismas filas con que entrenó
    sin = rr(Y - fY(X, Y).predict(X), D - fD(X, D).predict(X))
    # (b) ortogonal CON cross-fitting
    rY, rD = np.zeros(n), np.zeros(n)
    for tr, te in KFold(5, shuffle=True, random_state=i).split(X):
        rY[te] = Y[te] - fY(X[tr], Y[tr]).predict(X[te])
        rD[te] = D[te] - fD(X[tr], D[tr]).predict(X[te])
    th = rr(rY, rD); se = np.sqrt(np.mean((rY - th * rD)**2 * rD**2) / np.mean(rD**2)**2 / n)
    return sin, th, se

r = np.array(Parallel(n_jobs=-1)(delayed(una)(i) for i in range(200)))
print(pd.DataFrame({"sin_dividir": [r[:, 0].mean() - 0.5, r[:, 0].std()],
                    "cross_fitting": [r[:, 1].mean() - 0.5, r[:, 1].std()]}, index=["sesgo", "desv_est"]).round(3))
print("Cobertura con cross-fitting:", round(np.mean(np.abs(r[:, 1] - 0.5) < 1.96 * r[:, 2]), 3))

# %% pliegues
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k = pd.read_csv(url + "pension401k.csv")
Y, D = k.net_tfa.to_numpy(float), k.e401.to_numpy(float)
X = k[["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]].to_numpy(float)
bosque = lambda X, y: RandomForestRegressor(150, min_samples_leaf=25, max_features=1/3, n_jobs=-1, random_state=0).fit(X, y)

def dml(K, semilla):
    rY, rD = np.zeros(len(Y)), np.zeros(len(Y))
    for tr, te in KFold(K, shuffle=True, random_state=semilla).split(X):
        rY[te] = Y[te] - bosque(X[tr], Y[tr]).predict(X[te])
        rD[te] = D[te] - bosque(X[tr], D[tr]).predict(X[te])
    th = rr(rY, rD)
    return th, np.sqrt(np.mean((rY - th * rD)**2 * rD**2) / np.mean(rD**2)**2 / len(Y))

print(pd.DataFrame([dml(K, 21) for K in (2, 5, 10)], index=["K2", "K5", "K10"],
                   columns=["efecto", "error_est"]).round(0).astype(int))

# %% repetir
S = np.array([dml(5, s) for s in range(20)])     # 20 particiones distintas
print("Efecto en cada partición: de", round(S[:, 0].min()), "a", round(S[:, 0].max()))
med = np.median(S[:, 0])
se_med = np.sqrt(np.median(S[:, 1]**2 + (S[:, 0] - med)**2))   # suma la variación entre particiones
print("Mediana:", round(med), "  error estándar:", round(se_med))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% producto
import numpy as np, pandas as pd
rng = np.random.default_rng(104); n = 1_000_000
X = rng.normal(size=n); D = X + rng.normal(size=n); Y = 0 * D + X + rng.normal(size=n)      # theta = 0
def est(dl, dm):
    rD, rY = D - (1 + dm) * X, Y - (1 + dl) * X; return rD @ rY / (rD @ rD)
print(pd.Series(dict(solo_l_mal=est(0.4, 0), solo_m_mal=est(0, 0.4), ambas_mal=est(0.4, 0.4))).round(3).to_string())

# %% aipw
from scipy.special import expit
rng = np.random.default_rng(105); X = rng.normal(size=n); D = rng.binomial(1, expit(X / 2)); Y = 1 * D + X + rng.normal(size=n)
def ate(d):
    m1, m0, e = 1 + X + d * X + d * X**2 / 2, X - d * X - d * X**2 / 2, expit((0.5 + d) * X)
    return d, np.mean(m1 - m0) - 1, np.mean(m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)) - 1
print(pd.DataFrame([ate(d) for d in (0, 0.05, 0.1, 0.2, 0.4)], columns=["d", "regresion", "aipw"]).round(3).to_string(index=False))
