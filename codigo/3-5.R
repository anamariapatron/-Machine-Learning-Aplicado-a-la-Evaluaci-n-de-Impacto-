# Tema 3.5. Código completo, en el orden del libro.

# %% datos
library(grf); library(sandwich)
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
j <- read.csv(paste0(url, "job_corps.csv"))
D <- j$assignment                                   # 1 = ganó el sorteo
X <- j[, 8:ncol(j)]                                 # características ANTES del sorteo
cat("Jóvenes:", nrow(j), "  asignados al programa:", round(100 * mean(D)), "%\n")
smd <- sapply(X, function(x) (mean(x[D == 1]) - mean(x[D == 0])) / sd(x))
cat("Mayor diferencia de medias estandarizada:", round(max(abs(smd)), 3), "en", names(which.max(abs(smd))), "\n")
cat("Se capacitó en el primer año: asignados", round(mean(j$trainy1[D == 1]), 2), "  no asignados", round(mean(j$trainy1[D == 0]), 2), "\n")

# %% balance
# En un sorteo de 9240 personas, 0.15 no es azar. ¿La probabilidad de ganar era igual para todos?
print(round(tapply(D, ifelse(X$female == 1, "mujeres", "hombres"), mean), 3))
largo <- lm(D ~ ., data.frame(D, X)); corto <- lm(D ~ female, X)
cat("¿Queda desbalance dentro de cada sexo? Valor p de la prueba F:", round(anova(corto, largo)$`Pr(>F)`[2], 2), "\n")
e <- ave(D, X$female)                               # propensión: conocida salvo por la tasa de cada sexo

# %% tiempo
itt <- function(y) { m <- lm(y ~ D + as.matrix(X)); c(efecto = coef(m)[["D"]], se = sqrt(vcovHC(m, "HC1")["D", "D"])) }
ys <- c(`trimestre 4` = "earnq4", `año 2` = "earny2", `año 3` = "earny3", `año 4` = "earny4")
r <- t(sapply(ys, function(v) c(media_control = mean(j[[v]][D == 0]), itt(j[[v]]))))
print(round(cbind(r, ic_inf = r[, 2] - 1.96 * r[, 3], ic_sup = r[, 2] + 1.96 * r[, 3]), 1))

# %% ajuste
Y <- j$earny4; n <- length(Y)
simple <- c(mean(Y[D == 1]) - mean(Y[D == 0]), sqrt(var(Y[D == 1]) / sum(D) + var(Y[D == 0]) / sum(1 - D)))
cf <- causal_forest(X, Y, D, W.hat = e, num.trees = 2000, seed = 80)      # no hay que estimar la propensión: fue un sorteo
print(round(rbind(diferencia_medias = simple, regresion = itt(Y), AIPW_bosque = average_treatment_effect(cf)), 2))
g1 <- average_treatment_effect(causal_forest(X, j$trainy1, D, W.hat = e, num.trees = 1000, seed = 81))
cat("El sorteo sube la capacitación en", round(100 * g1[1]), "puntos. Efecto de capacitarse (LATE):", round(average_treatment_effect(cf)[1] / g1[1], 1), "dólares por semana\n")

# %% subgrupos
psi <- get_scores(cf)
G <- list(hombre = X$female == 0, mujer = X$female == 1, `16-17 años` = X$age <= 17, `18-19 años` = X$age %in% 18:19, `20-24 años` = X$age >= 20,
          hispano = X$hispanic == 1, `no hispano` = X$hispanic == 0, `con hijos` = X$haschild == 1, `sin hijos` = X$haschild == 0)
print(round(t(sapply(G, function(i) c(n = sum(i), GATE = mean(psi[i]), se = sd(psi[i]) / sqrt(sum(i))))), 1))
dif <- function(a, b) { d <- mean(psi[a]) - mean(psi[b]); 2 * pnorm(-abs(d / sqrt(var(psi[a]) / sum(a) + var(psi[b]) / sum(b)))) }
p <- c(sexo = dif(G$hombre, G$mujer), edad = dif(G$`20-24 años`, G$`16-17 años`), hispano = dif(G$`no hispano`, G$hispano), hijos = dif(G$`sin hijos`, G$`con hijos`))
print(round(rbind(p_sin_ajustar = p, p_holm = p.adjust(p, "holm")), 3))

# %% ml
print(round(test_calibration(cf)[, ], 3))
set.seed(82); f <- sample(rep(1:5, length.out = n))
cl <- causal_forest(X, Y, D, W.hat = e, clusters = f, num.trees = 2000, seed = 82); S <- predict(cl)$predictions
q <- ave(S, f, FUN = function(s) ceiling(5 * rank(s, ties.method = "first") / length(s))); ps <- get_scores(cl)
print(round(sapply(split(ps, q), function(v) c(GATE = mean(v), se = sd(v) / sqrt(length(v)))), 1))

# %% potencia
s <- sd(psi); ee <- function(m) s / sqrt(m)
cat("Efecto mínimo detectable (80% de potencia):\n  promedio, toda la muestra:", round(2.8 * ee(n), 1),
    "\n  diferencia entre dos mitades:", round(2.8 * sqrt(2) * ee(n / 2), 1), "\n")
cat("Muestra para detectar una diferencia entre mitades igual a la mitad del ATE:", format(round(4 * (2.8 * s / (mean(psi) / 2))^2, -3), big.mark = " "), "\n")
