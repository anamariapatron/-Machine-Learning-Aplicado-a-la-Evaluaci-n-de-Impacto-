# Tema 3.3. Código completo, en el orden del libro.

# %% corte
import numpy as np, pandas as pd
rng = np.random.default_rng(60)
n = 2000; X = rng.normal(size=(n, 4)); D = rng.binomial(1, 0.5, n)
Y = 3 * X[:, 0] + D * 2 * (X[:, 1] > 0) + rng.normal(size=n)   # X1 mueve el nivel; X2 mueve el EFECTO
dif = lambda i: Y[i & (D == 1)].mean() - Y[i & (D == 0)].mean()

def mejor(criterio):
    op = [(criterio(X[:, v] <= c, np.mean(X[:, v] <= c)), v, c)
          for v in range(4) for c in np.quantile(X[:, v], np.arange(0.1, 0.91, 0.05))]
    return max(op)[1:]

pred = mejor(lambda L, p: p * (1 - p) * (Y[L].mean() - Y[~L].mean())**2)   # árbol de predicción
causal = mejor(lambda L, p: p * (1 - p) * (dif(L) - dif(~L))**2)           # árbol causal
print(f"Corte predictivo: X{pred[0] + 1} <= {pred[1]:.2f}")
print(f"Corte causal:     X{causal[0] + 1} <= {causal[1]:.2f}")
L = X[:, causal[0]] <= causal[1]
print("Efecto a la izquierda:", round(dif(L), 2), "  a la derecha:", round(dif(~L), 2))

# %% honesto
from joblib import Parallel, delayed

def una(i, n=400, p=10):                             # el efecto verdadero es CERO para todos
    rng = np.random.default_rng(i)
    X, D, Y = rng.normal(size=(n, p)), rng.binomial(1, 0.5, n), rng.normal(size=n)
    def ef(i):
        a, b = Y[i & (D == 1)], Y[i & (D == 0)]
        return a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    def buscar(m):                                   # hoja con el mayor efecto usando las filas m
        _, v, c, s = max((ef(m & (s * X[:, v] <= s * c))[0], v, c, s) for v in range(p)
                         for c in np.quantile(X[m, v], np.arange(0.2, 0.81, 0.1)) for s in (-1, 1))
        return lambda filas: ef(filas & (s * X[:, v] <= s * c))
    todo = np.ones(n, bool); A = np.arange(n) < n / 2
    ad = buscar(todo)(todo)                          # adaptativo: busca y estima con lo mismo
    ho = buscar(A)(~A)                               # honesto: busca con A, estima con B
    return ad[0], abs(ad[0]) < 1.96 * ad[1], ho[0], abs(ho[0]) < 1.96 * ho[1]

r = np.mean(Parallel(n_jobs=-1)(delayed(una)(i) for i in range(400)), axis=0)
print(pd.DataFrame([r[:2], r[2:]], index=["adaptativo", "honesto"], columns=["efecto_medio", "cobertura"]).round(3))

# %% bosque
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from scipy.special import expit

def simular(rng, n, p=10):
    X = rng.normal(size=(n, p)); D = rng.binomial(1, expit(0.5 * X[:, 0]))
    tau = 1 + 2 * expit(4 * X[:, 1])                 # sube de 1 a 3 con X2
    return X, D, tau, X[:, 0] + X[:, 2]**2 + D * tau + rng.normal(size=n)

def bosque_causal(hoja_n=20, semilla=61):
    return CausalForestDML(model_y=RandomForestRegressor(300, min_samples_leaf=hoja_n, max_features=0.5, n_jobs=-1, random_state=1),
                           model_t=RandomForestClassifier(300, min_samples_leaf=hoja_n, max_features=0.5, n_jobs=-1, random_state=1),
                           discrete_treatment=True, n_estimators=2000, min_samples_leaf=5, cv=5, random_state=semilla)

X, D, tau, Y = simular(np.random.default_rng(61), 4000)
cf = bosque_causal().fit(Y, D, X=X)
Xt = np.zeros((5, 10)); Xt[:, 1] = [-1.5, -0.75, 0, 0.75, 1.5]
lo, hi = cf.effect_interval(Xt, alpha=0.05)
print(pd.DataFrame(dict(x2=Xt[:, 1], verdadero=1 + 2 * expit(4 * Xt[:, 1]), estimado=cf.effect(Xt),
                        ic_inf=lo, ic_sup=hi)).round(2).to_string(index=False))
print("ATE doblemente robusto:", np.round(cf.ate_, 3), " error estándar:", np.round(cf.ate_stderr_, 3))
print("ATE verdadero en la muestra:", round(tau.mean(), 3))

# %% k401
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k = pd.read_csv(url + "pension401k.csv")
cols = ["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]
Y, D, X = k.net_tfa.to_numpy(float), k.e401.to_numpy(), k[cols]
cf = bosque_causal(25, 62).fit(Y, D, X=X)
print("ATE:", np.round(cf.ate_), " error estándar:", np.round(cf.ate_stderr_))
print("ATT:", np.round(cf.att_(T=1)), " error estándar:", np.round(cf.att_stderr_(T=1)))
tau = cf.effect(X)
print("Cuantiles del CATE:", np.quantile(tau, [.05, .25, .5, .75, .95]).round())

# %% importancia
print(pd.Series(cf.feature_importances_, cols).sort_values(ascending=False).round(2).to_string())

# %% perfiles
pf = pd.DataFrame(dict(age=[30, 45, 60], inc=[20000, 45000, 90000], educ=[12, 14, 16], fsize=3,
                       marr=[0, 1, 1], twoearn=[0, 1, 1], db=0, pira=[0, 0, 1], hown=[0, 1, 1]))[cols]
lo, hi = cf.effect_interval(pf, alpha=0.05)
print(pf[["age", "inc"]].assign(cate=cf.effect(pf), ic_inf=lo, ic_sup=hi).round(0).astype(int).to_string(index=False))

# %% graf
import matplotlib.pyplot as plt
malla = pd.DataFrame(np.tile(X.median().to_numpy(), (40, 1)), columns=cols)                 # hogar "típico"
malla["inc"] = np.linspace(X.inc.quantile(.05), X.inc.quantile(.95), 40)                    # solo cambia el ingreso
lo, hi = cf.effect_interval(malla, alpha=0.05); m = malla.inc / 1000
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.fill_between(m, lo / 1000, hi / 1000, color="#0f6b66", alpha=0.18)
ax.plot(m, cf.effect(malla) / 1000, color="#0f6b66", lw=3); ax.axhline(0, color="black", lw=0.8)
ax.axhline(float(np.ravel(cf.ate_)[0]) / 1000, color="#d98a00", ls="--"); ax.text(m.min(), float(np.ravel(cf.ate_)[0]) / 1000 + 0.6, "ATE", color="#8a5800")
ax.set_xlabel("Ingreso (miles de dólares)"); ax.set_ylabel("CATE (miles de dólares)")
plt.show()

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% variables
import numpy as np, pandas as pd
rng = np.random.default_rng(110)
def una(p, n=400):                                  # efecto verdadero cero; busca la mejor hoja en p variables
    X, D, Y = rng.normal(size=(n, p)), rng.binomial(1, .5, n), rng.normal(size=n)
    ef = lambda i: Y[i & (D == 1)].mean() - Y[i & (D == 0)].mean()
    return max(max(ef(x > 0), ef(x <= 0)) for x in X.T)
print(pd.DataFrame([(p, np.mean([una(p) for _ in range(200)])) for p in (1, 5, 20, 80)],
                   columns=["p", "mayor_efecto_hallado"]).round(2).to_string(index=False))

# %% centrar
from econml.grf import CausalForest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict
from scipy.special import expit
rf = RandomForestRegressor(200, min_samples_leaf=10, max_features=0.5, n_jobs=-1, random_state=1)
def una_c(i, n=2000):
    rng = np.random.default_rng(i); X = rng.normal(size=(n, 6)); D = rng.binomial(1, expit(2 * X[:, 0]))
    Y = 4 * X[:, 0] + D * 1 + rng.normal(size=n)    # efecto constante = 1, mucha confusión por X1
    cf = lambda d, y: CausalForest(1000, min_samples_leaf=5, n_jobs=-1, random_state=1).fit(X, d, y).oob_predict(X)[:, 0]
    a = cf(D - D.mean(), Y - Y.mean()); b = cf(D - cross_val_predict(rf, X, D, cv=5), Y - cross_val_predict(rf, X, Y, cv=5))
    return a.mean(), b.mean(), np.sqrt(np.mean((a - 1)**2)), np.sqrt(np.mean((b - 1)**2))
print(pd.Series(np.mean([una_c(i) for i in range(10)], axis=0), ["sin_centrar", "centrado", "ecm_sin", "ecm_centrado"]).round(2).to_string())
