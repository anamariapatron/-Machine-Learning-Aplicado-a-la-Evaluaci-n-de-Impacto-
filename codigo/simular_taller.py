"""Genera datos/transferencias.csv, los datos SIMULADOS del taller del Módulo 3. Uso: python codigo/simular_taller.py"""
import numpy as np, pandas as pd
rng = np.random.default_rng(2027); n = 6000; logis = lambda z: 1 / (1 + np.exp(-z))
rural = rng.binomial(1, 0.35, n)
puntaje = np.clip(rng.normal(45 - 14 * rural, 16, n), 1, 99)              # menor puntaje = más pobreza
educ_jefe = np.clip(np.round(rng.normal(4 + 0.1 * puntaje, 2.5)), 0, 18)
ingreso = np.round(np.exp(12.7 + 0.018 * puntaje + 0.03 * educ_jefe + rng.normal(0, 0.35, n)), -3)
hijos = 1 + rng.poisson(1.1, n); jefa_mujer = rng.binomial(1, 0.42, n); edad_hijo = rng.integers(6, 18, n)
distancia = np.round(rng.gamma(2, 1 + 2.2 * rural), 1)                    # km a la escuela
# La inscripción depende solo de lo observado: más pobres, más hijos y jefas mujeres se inscriben más
prop = np.clip(logis(1.1 - 0.05 * puntaje + 0.25 * hijos + 0.3 * jefa_mujer - 0.04 * distancia), 0.03, 0.97)
D = rng.binomial(1, prop)
# Efecto verdadero (puntos porcentuales de asistencia): mayor en adolescentes y hogares pobres
tau = 1 + 9 * logis((40 - puntaje) / 6) * (0.3 + 0.7 * (edad_hijo >= 12))
base = 69 + 0.22 * puntaje - 0.9 * np.maximum(edad_hijo - 11, 0) - 0.8 * distancia + 0.4 * educ_jefe
y = np.clip(base + tau * D + rng.normal(0, 7, n), 0, 100)
pd.DataFrame(dict(asistencia=y.round(1), inscrito=D, puntaje=puntaje.round(1), ingreso=ingreso.astype(int), hijos=hijos, edad_hijo=edad_hijo,
                  educ_jefe=educ_jefe.astype(int), jefa_mujer=jefa_mujer, rural=rural, distancia=distancia)).to_csv("datos/transferencias.csv", index=False)
print("ATE", tau.mean().round(2), "ATT", tau[D == 1].mean().round(2), "ATU", tau[D == 0].mean().round(2), "tope en 100:", (y == 100).mean().round(3), "inscritos", D.mean().round(2), "prop", np.quantile(prop, [0, .5, 1]).round(2))
o = np.argsort(-tau); print("top 40%", tau[o[:2400]].mean().round(2), " 40% más pobre", tau[np.argsort(puntaje)[:2400]].mean().round(2))
