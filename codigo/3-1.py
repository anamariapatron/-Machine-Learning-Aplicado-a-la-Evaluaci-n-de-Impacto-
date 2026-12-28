# Tema 3.1. Código completo, en el orden del libro.

# %% simular
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
rng = np.random.default_rng(40)
n = 4000
edad, mujer = rng.uniform(20, 60, n), rng.binomial(1, 0.5, n)
tau = 2 + 1.5 * mujer - 0.05 * (edad - 40)         # CATE verdadero
D = rng.binomial(1, 0.5, n)                        # experimento
Y = 10 + 0.1 * edad + rng.normal(size=n) + D * tau
d = pd.DataFrame(dict(Y=Y, D=D, tau=tau, edad=edad - 40, mujer=mujer))
print("ATE verdadero:", round(tau.mean(), 2), "  diferencia de medias:", round(Y[D == 1].mean() - Y[D == 0].mean(), 2))
d["grupo"] = np.where(mujer == 1, "mujer", "hombre") + np.where(edad <= 40, " 20-40", " 40-60").astype(object)
print(pd.DataFrame({g: dict(estimado=x.Y[x.D == 1].mean() - x.Y[x.D == 0].mean(), verdadero=x.tau.mean(), n=len(x))
                    for g, x in d.groupby("grupo")}).T.round(2))

# %% interaccion
m = smf.ols("Y ~ D * (edad + mujer)", d).fit(cov_type="HC1")
print(pd.DataFrame({"coef": m.params, "se": m.bse}).filter(regex="^D", axis=0).round(3))

# %% multiples
from statsmodels.stats.multitest import multipletests
rng = np.random.default_rng(41)

def una(n=1000, G=20):                             # efecto CERO en todos los grupos
    D, Y = rng.binomial(1, 0.5, n), rng.normal(size=n)
    p = []
    for _ in range(G):                             # 20 características binarias
        z = rng.binomial(1, 0.5, n)
        p.append(smf.ols("Y ~ D * z", dict(Y=Y, D=D, z=z)).fit().pvalues["D:z"])
    return [min(p) < 0.05] + [multipletests(p, method=m)[0].any() for m in ("bonferroni", "holm")]

print("Probabilidad de 'descubrir' heterogeneidad que no existe:")
print(pd.Series(np.mean([una() for _ in range(300)], axis=0), index=["sin_ajuste", "bonferroni", "holm"]).round(3).to_string())

# %% puntajes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k = pd.read_csv(url + "pension401k.csv")
cols = ["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]
Y, D, X = k.net_tfa.to_numpy(float), k.e401.to_numpy(float), k[cols].to_numpy(float)
bosque = lambda X, y: RandomForestRegressor(300, min_samples_leaf=25, max_features=1/3, n_jobs=-1, random_state=1).fit(X, y)

def aipw(Y, D, X, K=5, semilla=42):                # la misma receta del tema 2.2
    m1, m0, e = np.zeros((3, len(Y)))
    for tr, te in KFold(K, shuffle=True, random_state=semilla).split(X):
        t1, t0 = tr[D[tr] == 1], tr[D[tr] == 0]
        m1[te], m0[te] = bosque(X[t1], Y[t1]).predict(X[te]), bosque(X[t0], Y[t0]).predict(X[te])
        e[te] = bosque(X[tr], D[tr]).predict(X[te])
    e = np.clip(e, 0.01, 0.99)
    return m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)

G = aipw(Y, D, X)
print("ATE:", round(G.mean()), " error estándar:", round(G.std(ddof=1) / np.sqrt(len(G))))

# %% gate
from scipy.stats import norm
quintil = pd.qcut(k.inc, 5, labels=[f"Q{i}" for i in range(1, 6)])
gate = pd.Series(G).groupby(quintil, observed=True).agg(GATE="mean", se="sem")
z = norm.ppf(1 - 0.05 / (2 * 5))                   # Bonferroni para 5 intervalos
gate["ic_inf"], gate["ic_sup"] = gate.GATE - z * gate.se, gate.GATE + z * gate.se
print(gate.round(0).astype(int))

# %% blp
import statsmodels.api as sm
Xs = pd.DataFrame((X - X.mean(0)) / X.std(0, ddof=1), columns=cols)   # en desviaciones estándar
b = sm.OLS(G, sm.add_constant(Xs)).fit(cov_type="HC1")
print(pd.DataFrame({"coef": b.params, "se": b.bse, "t": b.tvalues}).round(1))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% att
import numpy as np, pandas as pd
rng = np.random.default_rng(107); n = 100_000; x = rng.uniform(size=n); e = 0.1 + 0.8 * x; D = rng.binomial(1, e); tau = 2 * x
Y = 1 + x + D * tau + rng.normal(size=n); m0 = 1 + x; m1 = m0 + tau
ate = m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)
att = (D * (Y - m0) - (1 - D) * e / (1 - e) * (Y - m0)) / D.mean()
atu = ((1 - D) * (m1 - Y) + D * (1 - e) / e * (Y - m1)) / (1 - D).mean()
print(pd.DataFrame([[ate.mean(), att.mean(), atu.mean()], [1, tau[D == 1].mean(), tau[D == 0].mean()]],
                   index=["estimado", "verdadero"], columns=["ATE", "ATT", "ATU"]).round(3))

# %% potencia
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
rng = np.random.default_rng(108); R = {m: [] for m in ("ninguno", "bonferroni", "holm", "fdr_bh")}
for _ in range(1000):
    p = 2 * norm.sf(np.abs(rng.normal(size=20) + np.r_[np.full(5, 3), np.zeros(15)]))      # 5 grupos sí difieren
    for m in R:
        s = p < 0.05 if m == "ninguno" else multipletests(p, method=m)[0]
        R[m].append((s[:5].sum(), s[5:].sum(), s[5:].any()))
print(pd.DataFrame({m: np.mean(v, axis=0) for m, v in R.items()}, index=["detectados", "falsos", "algun_falso"]).round(2))
