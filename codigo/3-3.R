# Tema 3.3. Código completo, en el orden del libro.

# %% corte
set.seed(60)
n <- 2000; X <- matrix(rnorm(n * 4), n); D <- rbinom(n, 1, 0.5)
Y <- 3 * X[, 1] + D * 2 * (X[, 2] > 0) + rnorm(n)   # X1 mueve el nivel; X2 mueve el EFECTO
dif <- function(i) mean(Y[i & D == 1]) - mean(Y[i & D == 0])
mejor <- function(criterio) {
  g <- expand.grid(var = 1:4, q = seq(0.1, 0.9, 0.05))
  g$corte <- mapply(function(v, q) quantile(X[, v], q), g$var, g$q)
  g$valor <- mapply(function(v, c) { L <- X[, v] <= c; criterio(L, mean(L)) }, g$var, g$corte)
  g[which.max(g$valor), c("var", "corte")]
}
pred   <- mejor(function(L, p) p * (1 - p) * (mean(Y[L]) - mean(Y[!L]))^2)   # árbol de predicción
causal <- mejor(function(L, p) p * (1 - p) * (dif(L) - dif(!L))^2)           # árbol causal
cat("Corte predictivo: X", pred$var, " <= ", round(pred$corte, 2), "\n", sep = "")
cat("Corte causal:     X", causal$var, " <= ", round(causal$corte, 2), "\n", sep = "")
L <- X[, causal$var] <= causal$corte
cat("Efecto a la izquierda:", round(dif(L), 2), "  a la derecha:", round(dif(!L), 2), "\n")

# %% honesto
una <- function(n = 400, p = 10) {                  # el efecto verdadero es CERO para todos
  X <- matrix(rnorm(n * p), n); D <- rbinom(n, 1, 0.5); Y <- rnorm(n)
  ef <- function(i) { a <- Y[i & D == 1]; b <- Y[i & D == 0]
    c(mean(a) - mean(b), sqrt(var(a) / length(a) + var(b) / length(b))) }
  buscar <- function(m) {                           # hoja con el mayor efecto usando las filas m
    best <- c(-Inf, NA, NA, NA)
    for (v in 1:p) for (c in quantile(X[m, v], seq(0.2, 0.8, 0.1))) for (s in c(-1, 1)) {
      e <- ef(m & s * X[, v] <= s * c)[1]; if (e > best[1]) best <- c(e, v, c, s) }
    function(filas) ef(filas & best[4] * X[, best[2]] <= best[4] * best[3])
  }
  todo <- rep(TRUE, n); A <- seq_len(n) <= n / 2
  ad <- buscar(todo)(todo)                          # adaptativo: busca y estima con lo mismo
  ho <- buscar(A)(!A)                               # honesto: busca con A, estima con B
  c(ad[1], abs(ad[1]) < 1.96 * ad[2], ho[1], abs(ho[1]) < 1.96 * ho[2])
}
r <- rowMeans(replicate(400, una()))
print(round(rbind(adaptativo = c(efecto_medio = r[1], cobertura = r[2]), honesto = r[3:4]), 3))

# %% bosque
library(grf)
simular <- function(n, p = 10) {
  X <- matrix(rnorm(n * p), n); e <- plogis(0.5 * X[, 1]); D <- rbinom(n, 1, e)
  tau <- 1 + plogis(4 * X[, 2]) * 2                 # sube de 1 a 3 con X2
  list(X = X, D = D, tau = tau, Y = X[, 1] + X[, 3]^2 + D * tau + rnorm(n))
}
set.seed(61); s <- simular(4000)
cf <- causal_forest(s$X, s$Y, s$D, num.trees = 2000)
Xt <- matrix(0, 5, 10); Xt[, 2] <- c(-1.5, -0.75, 0, 0.75, 1.5)
pr <- predict(cf, Xt, estimate.variance = TRUE); se <- sqrt(pr$variance.estimates)
print(round(data.frame(x2 = Xt[, 2], verdadero = 1 + plogis(4 * Xt[, 2]) * 2, estimado = pr$predictions,
                       ic_inf = pr$predictions - 1.96 * se, ic_sup = pr$predictions + 1.96 * se), 2), row.names = FALSE)
print(round(average_treatment_effect(cf), 3))
cat("ATE verdadero en la muestra:", round(mean(s$tau), 3), "\n")

# %% k401
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k <- read.csv(paste0(url, "pension401k.csv"))
Y <- k$net_tfa; D <- k$e401
X <- k[, c("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown")]
cf <- causal_forest(X, Y, D, num.trees = 2000, seed = 62)
tau <- predict(cf)$predictions                      # predicciones out-of-bag
print(round(average_treatment_effect(cf, target.sample = "all")))
print(round(average_treatment_effect(cf, target.sample = "treated")))
print(round(quantile(tau, c(.05, .25, .5, .75, .95))))

# %% importancia
imp <- setNames(variable_importance(cf)[, 1], names(X))
print(round(sort(imp, decreasing = TRUE), 2))

# %% perfiles
pf <- data.frame(age = c(30, 45, 60), inc = c(20000, 45000, 90000), educ = c(12, 14, 16), fsize = 3,
                 marr = c(0, 1, 1), twoearn = c(0, 1, 1), db = 0, pira = c(0, 0, 1), hown = c(0, 1, 1))
p <- predict(cf, pf, estimate.variance = TRUE); se <- sqrt(p$variance.estimates)
print(round(cbind(pf[, c("age", "inc")], cate = p$predictions, ic_inf = p$predictions - 1.96 * se,
                  ic_sup = p$predictions + 1.96 * se)), row.names = FALSE)

# %% graf
malla <- X[rep(1, 40), ]; for (v in names(X)) malla[[v]] <- median(X[[v]])       # hogar "típico"
malla$inc <- seq(quantile(X$inc, .05), quantile(X$inc, .95), length.out = 40)     # solo cambia el ingreso
p <- predict(cf, malla, estimate.variance = TRUE); se <- sqrt(p$variance.estimates); m <- malla$inc / 1000
plot(m, p$predictions / 1000, type = "l", lwd = 3, col = "#0f6b66", ylim = range((p$predictions - 1.96 * se) / 1000, (p$predictions + 1.96 * se) / 1000),
     xlab = "Ingreso (miles de dólares)", ylab = "CATE (miles de dólares)")
polygon(c(m, rev(m)), c(p$predictions - 1.96 * se, rev(p$predictions + 1.96 * se)) / 1000, col = "#0f6b6633", border = NA); abline(h = 0)
abline(h = average_treatment_effect(cf)[1] / 1000, lty = 2, col = "#d98a00")

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% variables
una <- function(p, n = 400) {                       # efecto verdadero cero; busca la mejor hoja en p variables
  X <- matrix(rnorm(n * p), n); D <- rbinom(n, 1, .5); Y <- rnorm(n)
  ef <- function(i) mean(Y[i & D == 1]) - mean(Y[i & D == 0])
  max(apply(X, 2, function(x) max(ef(x > 0), ef(x <= 0)))) }
set.seed(110); ps <- c(1, 5, 20, 80)
print(round(data.frame(p = ps, mayor_efecto_hallado = sapply(ps, function(p) mean(replicate(200, una(p))))), 2), row.names = FALSE)

# %% centrar
library(grf)
una <- function(i, n = 2000) { set.seed(i); X <- matrix(rnorm(n * 6), n); e <- plogis(2 * X[, 1]); D <- rbinom(n, 1, e)
  Y <- 4 * X[, 1] + D * 1 + rnorm(n)                # efecto constante = 1, mucha confusión por X1
  a <- predict(causal_forest(X, Y, D, Y.hat = rep(mean(Y), n), W.hat = rep(mean(D), n), num.trees = 1000))$predictions
  b <- predict(causal_forest(X, Y, D, num.trees = 1000))$predictions
  c(sin_centrar = mean(a), centrado = mean(b), ecm_sin = sqrt(mean((a - 1)^2)), ecm_centrado = sqrt(mean((b - 1)^2))) }
print(round(rowMeans(sapply(1:10, una)), 2))
