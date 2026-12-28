# Tema 3.5. Código completo, en el orden del libro.

# %% datos
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from econml.grf import CausalForest
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
j = pd.read_csv(url + "job_corps.csv")
D = j.assignment.to_numpy(float)                     # 1 = ganó el sorteo
Xd = j.iloc[:, 7:]; X = Xd.to_numpy(float)           # características ANTES del sorteo
print("Jóvenes:", len(j), "  asignados al programa:", round(100 * D.mean()), "%")
smd = (Xd[D == 1].mean() - Xd[D == 0].mean()) / Xd.std()
print("Mayor diferencia de medias estandarizada:", round(smd.abs().max(), 3), "en", smd.abs().idxmax())
print("Se capacitó en el primer año: asignados", round(j.trainy1[D == 1].mean(), 2), "  no asignados", round(j.trainy1[D == 0].mean(), 2))

# %% balance
# En un sorteo de 9240 personas, 0.15 no es azar. ¿La probabilidad de ganar era igual para todos?
print(j.groupby(j.female.map({0: "hombres", 1: "mujeres"})).assignment.mean().round(3).to_string())
largo = sm.OLS(D, sm.add_constant(X)).fit(); corto = sm.OLS(D, sm.add_constant(j.female.to_numpy(float))).fit()
print("¿Queda desbalance dentro de cada sexo? Valor p de la prueba F:", round(largo.compare_f_test(corto)[1], 2))
e = j.groupby("female").assignment.transform("mean").to_numpy()   # propensión: conocida salvo por la tasa de cada sexo

# %% tiempo
def itt(y):
    m = sm.OLS(y, sm.add_constant(np.column_stack([D, X]))).fit(cov_type="HC1"); return m.params[1], m.bse[1]
filas = {}
for nombre, v in {"trimestre 4": "earnq4", "año 2": "earny2", "año 3": "earny3", "año 4": "earny4"}.items():
    b, s = itt(j[v].to_numpy()); filas[nombre] = dict(media_control=j[v][D == 0].mean(), efecto=b, se=s, ic_inf=b - 1.96 * s, ic_sup=b + 1.96 * s)
print(pd.DataFrame(filas).T.round(1))

# %% ajuste
Y, n = j.earny4.to_numpy(float), len(j)               # no hay que estimar la propensión: fue un sorteo
rf = lambda: RandomForestRegressor(300, min_samples_leaf=20, max_features=1/3, n_jobs=-1, random_state=1, oob_score=True)
def puntajes(V, semilla=80):                          # AIPW con propensión conocida y cross-fitting
    m1, m0 = np.zeros((2, n))
    for tr, te in KFold(5, shuffle=True, random_state=semilla).split(X):
        t1, t0 = tr[D[tr] == 1], tr[D[tr] == 0]
        m1[te], m0[te] = rf().fit(X[t1], V[t1]).predict(X[te]), rf().fit(X[t0], V[t0]).predict(X[te])
    return m1 - m0 + D * (V - m1) / e - (1 - D) * (V - m0) / (1 - e)
psi = puntajes(Y); ee = lambda v: v.std(ddof=1) / np.sqrt(len(v))
print(pd.DataFrame({"diferencia_medias": (Y[D == 1].mean() - Y[D == 0].mean(), np.sqrt(ee(Y[D == 1])**2 + ee(Y[D == 0])**2)),
                    "regresion": itt(Y), "AIPW_bosque": (psi.mean(), ee(psi))}, index=["efecto", "se"]).T.round(2))
g1 = puntajes(j.trainy1.to_numpy(float), 81).mean()
print("El sorteo sube la capacitación en", round(100 * g1), "puntos. Efecto de capacitarse (LATE):", round(psi.mean() / g1, 1), "dólares por semana")

# %% subgrupos
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
G = {"hombre": j.female == 0, "mujer": j.female == 1, "16-17 años": j.age <= 17, "18-19 años": j.age.isin([18, 19]), "20-24 años": j.age >= 20,
     "hispano": j.hispanic == 1, "no hispano": j.hispanic == 0, "con hijos": j.haschild == 1, "sin hijos": j.haschild == 0}
print(pd.DataFrame({k: dict(n=i.sum(), GATE=psi[i].mean(), se=ee(psi[i])) for k, i in G.items()}).T.round(1))
dif = lambda a, b: 2 * norm.sf(abs(psi[G[a]].mean() - psi[G[b]].mean()) / np.hypot(ee(psi[G[a]]), ee(psi[G[b]])))
p = {"sexo": dif("hombre", "mujer"), "edad": dif("20-24 años", "16-17 años"), "hispano": dif("no hispano", "hispano"), "hijos": dif("sin hijos", "con hijos")}
print(pd.DataFrame([list(p.values()), multipletests(list(p.values()), method="holm")[1]], index=["p_sin_ajustar", "p_holm"], columns=p).round(3))

# %% ml
S, l, f = np.zeros(n), np.zeros(n), np.zeros(n, int)
for q, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=82).split(X)):
    f[te] = q; fl = rf().fit(X[tr], Y[tr]); l[te] = fl.predict(X[te])
    S[te] = CausalForest(1000, min_samples_leaf=10, n_jobs=-1, random_state=1).fit(X[tr], D[tr] - e[tr], Y[tr] - fl.oob_prediction_).predict(X[te])[:, 0]
rD = D - e; c = sm.OLS(Y - l, np.column_stack([rD * S.mean(), rD * (S - S.mean())])).fit(cov_type="HC3")
print(pd.DataFrame(dict(coef=c.params, se=c.bse, p_una_cola=norm.sf(c.tvalues)), index=["media", "heterogeneidad"]).round(3))
q = pd.Series(S).groupby(f).transform(lambda s: np.ceil(5 * s.rank(method="first") / len(s))).astype(int)
print(pd.Series(psi).groupby(q).agg(GATE="mean", se="sem").T.round(1))

# %% potencia
s = psi.std(ddof=1); em = lambda m: s / np.sqrt(m)
print("Efecto mínimo detectable (80% de potencia):\n  promedio, toda la muestra:", round(2.8 * em(n), 1),
      "\n  diferencia entre dos mitades:", round(2.8 * np.sqrt(2) * em(n / 2), 1))
print("Muestra para detectar una diferencia entre mitades igual a la mitad del ATE:", f"{round(4 * (2.8 * s / (psi.mean() / 2))**2, -3):,.0f}".replace(",", " "))
