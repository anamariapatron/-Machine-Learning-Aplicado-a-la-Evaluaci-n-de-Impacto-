# Tema 3.5. Código completo, en el orden del libro.

# %% datos
import pandas as pd
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
h = pd.read_csv(url + "transferencias.csv")
print(h.head(4).to_string())
print(h.groupby("inscrito")[["asistencia", "puntaje", "ingreso", "hijos", "jefa_mujer", "rural"]].mean().round(2).to_string())

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% partea
import numpy as np, pandas as pd, statsmodels.api as sm
from econml.grf import CausalForest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from scipy.stats import norm
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
h = pd.read_csv(url + "transferencias.csv"); Xd = h.drop(columns=["asistencia", "inscrito"])
Y, D, X, n = h.asistencia.to_numpy(float), h.inscrito.to_numpy(float), Xd.to_numpy(float), len(h)
rf = lambda: RandomForestRegressor(300, min_samples_leaf=10, max_features=0.5, oob_score=True, n_jobs=-1, random_state=1)
S, l, e, m1, m0 = np.zeros((5, n)); f = np.zeros(n, int)
for j, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=90).split(X)):          # cada pliegue se predice sin verse
    f[te] = j; t1, t0 = tr[D[tr] == 1], tr[D[tr] == 0]; fl, fe = rf().fit(X[tr], Y[tr]), rf().fit(X[tr], D[tr])
    l[te], e[te] = fl.predict(X[te]), fe.predict(X[te])
    m1[te], m0[te] = rf().fit(X[t1], Y[t1]).predict(X[te]), rf().fit(X[t0], Y[t0]).predict(X[te])
    S[te] = CausalForest(1000, min_samples_leaf=5, n_jobs=-1, random_state=1).fit(
        X[tr], D[tr] - fe.oob_prediction_, Y[tr] - fl.oob_prediction_).predict(X[te])[:, 0]
print("Propensión estimada: de", e.min().round(2), "a", e.max().round(2)); e = np.clip(e, 0.02, 0.98)
psi = m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)
m = sm.OLS(Y, sm.add_constant(np.column_stack([D, X]))).fit()
y1, y0 = np.average(Y, weights=D / e), np.average(Y, weights=(1 - D) / (1 - e))
r = D * (Y - y1) / e - (1 - D) * (Y - y0) / (1 - e)
rY, rD = Y - l, D - e; th = rD @ rY / (rD @ rD)
print(pd.DataFrame({"diferencia_simple": (Y[D == 1].mean() - Y[D == 0].mean(), np.sqrt(Y[D == 1].var(ddof=1) / D.sum() + Y[D == 0].var(ddof=1) / (1 - D).sum())),
    "MCO": (m.params[1], m.bse[1]), "IPW": (y1 - y0, r.std() / np.sqrt(n)),
    "DML_PLR": (th, np.sqrt(np.mean((rY - th * rD)**2 * rD**2) / np.mean(rD**2)**2 / n)),
    "AIPW": (psi.mean(), psi.std() / np.sqrt(n))}, index=["efecto", "error_est"]).T.round(2))

# %% parteb
c = sm.OLS(rY, np.column_stack([rD * S.mean(), rD * (S - S.mean())])).fit(cov_type="HC3")
print(pd.DataFrame(dict(coef=c.params, se=c.bse, p_una_cola=norm.sf(c.tvalues)), index=["media", "heterogeneidad"]).round(3))
q = pd.Series(S).groupby(f).transform(lambda s: np.ceil(5 * s.rank(method="first") / len(s))).astype(int)
print(pd.Series(psi).groupby(q).agg(GATE="mean", se="sem").round(2))
t = pd.DataFrame(dict(Q1=Xd[q == 1].mean(), Q5=Xd[q == 5].mean())); t["dif"] = (t.Q5 - t.Q1) / Xd.std(); print(t.round(2))

# %% partec
rng = np.random.default_rng(91); top = lambda s: np.argsort(np.argsort(-s)) < 0.4 * n
reglas = dict(bosque=top(S), puntaje=top(-h.puntaje.to_numpy()), pobre_y_adolescente=top(100.0 * (h.edad_hijo >= 12).to_numpy() - h.puntaje.to_numpy()),
              azar=top(rng.uniform(size=n)))
print(pd.DataFrame({k: {"efecto": psi[r].mean(), "se": psi[r].std() / np.sqrt(r.sum()), "ganancia": psi[r].mean() - psi.mean(),
      "pct_rural": 100 * h.rural[r].mean(), "pct_jefa": 100 * h.jefa_mujer[r].mean()} for k, r in reglas.items()}).T.round(2).to_string())
