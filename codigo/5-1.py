# Tema 5.1. Código completo, en el orden del libro.

# %% datos
import numpy as np, pandas as pd
from econml.grf import CausalForest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
url = "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
j = pd.read_csv(url + "job_corps.csv")
Y, D, Xd, n = j.earny4.to_numpy(float), j.assignment.to_numpy(float), j.iloc[:, 7:], len(j); X = Xd.to_numpy(float)
e = j.groupby("female").assignment.transform("mean").to_numpy()   # propensión del sorteo (distinta por sexo, ver 3.5)
rf = lambda: RandomForestRegressor(300, min_samples_leaf=20, max_features=1/3, n_jobs=-1, random_state=1, oob_score=True)
S, m1, m0 = np.zeros((3, n))
for tr, te in KFold(5, shuffle=True, random_state=92).split(X):
    t1, t0 = tr[D[tr] == 1], tr[D[tr] == 0]; fl = rf().fit(X[tr], Y[tr])
    S[te] = CausalForest(1000, min_samples_leaf=10, n_jobs=-1, random_state=1).fit(   # beneficio: CATE, sin haber visto a la persona
        X[tr], D[tr] - e[tr], Y[tr] - fl.oob_prediction_).predict(X[te])[:, 0]
    m1[te], m0[te] = rf().fit(X[t1], Y[t1]).predict(X[te]), rf().fit(X[t0], Y[t0]).predict(X[te])   # m0: salario SIN el programa
psi = m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)                      # puntajes AIPW, para evaluar
print("Salario semanal predicho sin programa, cuantiles 10, 50 y 90%:", np.quantile(m0, [.1, .5, .9]).round())
print("Correlación entre necesidad (-salario) y beneficio (CATE):", np.corrcoef(-m0, S)[0, 1].round(2))

# %% reglas
rango = lambda s: np.argsort(np.argsort(s, kind="stable"))
top = lambda s, q=0.3: rango(-s) < int(q * n)
def fila(r):
    return dict(efecto=psi[r].mean(), se=psi[r].std(ddof=1) / np.sqrt(r.sum()), salario_sin_prog=m0[r].mean(),
                pct_mujer=100 * j.female[r].mean(), pct_20_o_mas=100 * (j.age[r] >= 20).mean())
reglas = dict(mayor_necesidad=top(-m0), mayor_beneficio=top(S), promedio_de_rangos=top(rango(-m0) + rango(S)),
              azar=top(np.random.default_rng(93).uniform(size=n)))
print(pd.DataFrame({k: fila(r) for k, r in reglas.items()}).T.round(1).to_string())

# %% costo
filas = []
for k in (0, 10, 20, 30, 40):
    g, r = psi - k, S > k                            # g: beneficio neto; r: tratar si el CATE supera el costo
    d = r * g - g                                    # regla menos "tratar a todos"
    filas.append(dict(costo=k, pct_tratado=100 * r.mean(), todos=g.mean(), regla=(r * g).mean(), diferencia=d.mean(), se_dif=d.std(ddof=1) / np.sqrt(n)))
print(pd.DataFrame(filas).round(1).to_string(index=False))

# %% bienestar
filas = []
for eta in (0, 1, 2, 4):
    w = (m0.mean() / m0)**eta; b = fila(top(w * S)); b.pop("pct_20_o_mas")          # w: peso social de un dólar
    filas.append(dict(eta=eta, peso_p10=np.quantile(w, .9), peso_p90=np.quantile(w, .1), **b))
print(pd.DataFrame(filas).round(1).to_string(index=False))

# %% graf
import matplotlib.pyplot as plt
q = np.arange(1, n + 1) / n; curva = lambda s, k: np.cumsum((psi - k)[np.argsort(-s)]) / n
fig, ax = plt.subplots(figsize=(7.2, 3.9)); ax.axhline(0, color="black", lw=0.8)
ax.plot(q, curva(S, 15), color="#0f6b66", lw=2.5, label="por beneficio"); ax.plot(q, curva(-m0, 15), color="#c2452d", lw=2.5, label="por necesidad")
ax.plot([0, 1], [0, psi.mean() - 15], color="#d98a00", ls="--", lw=2, label="al azar")
ax.set_xlabel("Fracción de jóvenes con oferta"); ax.set_ylabel("Ganancia neta por joven\n(dólares por semana)"); ax.legend(frameon=False, loc="upper left")
plt.show()

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% razon
import numpy as np, pandas as pd
rng = np.random.default_rng(120); n = 20_000; x = rng.uniform(size=n); tau, costo = 5 + 10 * x, 20 + 180 * x**2   # quien más gana cuesta mucho más
presupuesto = 0.2 * costo.sum()
def gasta(prioridad):
    o = np.argsort(-prioridad); s = np.cumsum(costo[o]) <= presupuesto
    return dict(personas=s.sum(), efecto_por_persona=tau[o][s].mean(), efecto_total=tau[o][s].sum())
print(pd.DataFrame({"por_efecto": gasta(tau), "por_efecto_sobre_costo": gasta(tau / costo), "azar": gasta(rng.uniform(size=n))}).T.round(1).to_string())

# %% ruido
rng = np.random.default_rng(121); n = 100_000; tau = rng.normal(20, 10, n)                 # efectos verdaderos; costo 15
f = lambda s: np.mean((tau + rng.normal(0, 1, n) * s > 15) * (tau - 15))                   # CATE estimado con error s
print(pd.DataFrame([(s, f(s), np.mean(tau - 15)) for s in (0, 5, 10, 20, 40)], columns=["error_del_CATE", "regla", "todos"]).round(2).to_string(index=False))
