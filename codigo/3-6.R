# Tema 3.6. Código completo, en el orden del libro.

# %% datos
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
h <- read.csv(paste0(url, "transferencias.csv"))
print(head(h, 4))
print(round(aggregate(cbind(asistencia, puntaje, ingreso, hijos, jefa_mujer, rural) ~ inscrito, h, mean), 2))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% partea
library(grf)
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
h <- read.csv(paste0(url, "transferencias.csv"))
Y <- h$asistencia; D <- h$inscrito; X <- h[, setdiff(names(h), c("asistencia", "inscrito"))]
set.seed(90); f <- sample(rep(1:5, length.out = nrow(h)))
cf <- causal_forest(X, Y, D, clusters = f, num.trees = 2000, seed = 90)      # cada pliegue se predice sin verse
e <- cf$W.hat; n <- nrow(h)
m <- summary(lm(Y ~ D + as.matrix(X)))$coefficients["D", 1:2]
y1 <- weighted.mean(Y, D / e); y0 <- weighted.mean(Y, (1 - D) / (1 - e))
r <- D * (Y - y1) / e - (1 - D) * (Y - y0) / (1 - e)
rY <- Y - cf$Y.hat; rD <- D - e; th <- sum(rD * rY) / sum(rD^2)
psi <- get_scores(cf)
print(round(rbind(diferencia_simple = c(mean(Y[D == 1]) - mean(Y[D == 0]), sqrt(var(Y[D == 1]) / sum(D) + var(Y[D == 0]) / sum(1 - D))),
  MCO = m, IPW = c(y1 - y0, sd(r) / sqrt(n)), DML_PLR = c(th, sqrt(mean((rY - th * rD)^2 * rD^2) / mean(rD^2)^2 / n)),
  AIPW = c(mean(psi), sd(psi) / sqrt(n))), 2))
cat("Propensión estimada: de", round(min(e), 2), "a", round(max(e), 2), "\n")

# %% parteb
print(round(test_calibration(cf)[, ], 3))
S <- predict(cf)$predictions
q <- ave(S, f, FUN = function(s) ceiling(5 * rank(s, ties.method = "first") / length(s)))
print(round(t(sapply(split(psi, q), function(g) c(GATE = mean(g), se = sd(g) / sqrt(length(g))))), 2))
print(round(sapply(X, function(x) c(Q1 = mean(x[q == 1]), Q5 = mean(x[q == 5]), dif = (mean(x[q == 5]) - mean(x[q == 1])) / sd(x))), 2))

# %% partec
set.seed(91)
top <- function(s) rank(-s, ties.method = "random") <= 0.4 * n
reglas <- list(bosque = top(S), puntaje = top(-X$puntaje), pobre_y_adolescente = top(100 * (X$edad_hijo >= 12) - X$puntaje), azar = top(runif(n)))
print(round(t(sapply(reglas, function(r) c(efecto = mean(psi[r]), se = sd(psi[r]) / sqrt(sum(r)),
  ganancia = mean(psi[r]) - mean(psi), pct_rural = 100 * mean(X$rural[r]), pct_jefa = 100 * mean(X$jefa_mujer[r])))), 2))
