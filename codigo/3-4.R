# Tema 3.4. Código completo, en el orden del libro.

# %% enganoso
library(grf)
set.seed(70)
n <- 2000; X <- matrix(rnorm(n * 10), n); D <- rbinom(n, 1, 0.5)
Y0 <- X[, 1] + rnorm(n)
Ya <- Y0 + 0.5 * D                                  # mundo A: el efecto es 0.5 para TODOS
Yb <- Y0 + (0.5 + 0.8 * X[, 2]) * D                 # mundo B: el efecto depende de X2
fa <- causal_forest(X, Ya, D); fb <- causal_forest(X, Yb, D)
q <- function(f) round(quantile(predict(f)$predictions, c(.05, .5, .95)), 2)
print(rbind(`A: sin heterogeneidad` = q(fa), `B: con heterogeneidad` = q(fb)))
print(round(rbind(A = test_calibration(fa)[2, ], B = test_calibration(fb)[2, ]), 3))

# %% calibracion
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k <- read.csv(paste0(url, "pension401k.csv"))
Y <- k$net_tfa; D <- k$e401
X <- k[, c("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown")]
cf <- causal_forest(X, Y, D, num.trees = 2000, seed = 71)
print(round(test_calibration(cf)[, ], 3))

# %% grupos
K <- 5; set.seed(72); f <- sample(rep(1:K, length.out = length(Y)))
# Cada persona se ordena con un bosque que nunca la vio (ni a ella ni a su pliegue)
cl <- causal_forest(X, Y, D, clusters = f, num.trees = 2000, seed = 72)
S <- predict(cl)$predictions
G <- ave(S, f, FUN = function(s) ceiling(5 * rank(s, ties.method = "first") / length(s)))
psi <- get_scores(cl)                               # puntajes AIPW
gates <- t(sapply(split(psi, G), function(g) c(GATE = mean(g), se = sd(g) / sqrt(length(g)))))
print(round(cbind(gates, ic_inf = gates[, 1] - 1.96 * gates[, 2], ic_sup = gates[, 1] + 1.96 * gates[, 2])))
d <- gates[5, 1] - gates[1, 1]; sd_ <- sqrt(gates[5, 2]^2 + gates[1, 2]^2)
cat("Q5 - Q1:", round(d), " error estándar:", round(sd_), " t:", round(d / sd_, 2), "\n")

# %% clan
cl_tab <- t(sapply(X, function(x) c(Q1 = mean(x[G == 1]), Q5 = mean(x[G == 5]),
                                    dif_estand = (mean(x[G == 5]) - mean(x[G == 1])) / sd(x))))
print(round(cl_tab[order(-abs(cl_tab[, 3])), ], 2))

# %% rate
set.seed(73); tr <- sample(length(Y), length(Y) / 2)
regla <- causal_forest(X[tr, ], Y[tr], D[tr], num.trees = 2000, seed = 73)     # aprende a quién priorizar
eval  <- causal_forest(X[-tr, ], Y[-tr], D[-tr], num.trees = 2000, seed = 74)  # evalúa la prioridad
prio <- list(bosque = predict(regla, X[-tr, ])$predictions, ingreso = X$inc[-tr], azar = runif(length(Y) - length(tr)))
rate <- function(e, prio) round(t(sapply(prio, function(p) {
  a <- rank_average_treatment_effect(e, p); q <- rank_average_treatment_effect(e, p, target = "QINI")
  c(AUTOC = a$estimate, t = a$estimate / a$std.err, Qini = q$estimate, t = q$estimate / q$std.err) })), 1)
print(rate(eval, prio))

# %% colas
L <- quantile(Y, c(0.01, 0.99)); Yr <- pmin(pmax(Y, L[1]), L[2])     # recorta el 1% de cada extremo
cat("Riqueza máxima:", max(Y), "  después de recortar:", round(L[2]), "\n")
print(round(test_calibration(causal_forest(X, Yr, D, num.trees = 2000, seed = 71))[, ], 3))
regla <- causal_forest(X[tr, ], Yr[tr], D[tr], num.trees = 2000, seed = 73)
eval  <- causal_forest(X[-tr, ], Yr[-tr], D[-tr], num.trees = 2000, seed = 74)
prio$bosque <- predict(regla, X[-tr, ])$predictions
print(rate(eval, prio))

# %% graf
gr <- causal_forest(X, Yr, D, clusters = f, num.trees = 2000, seed = 77); Sr <- predict(gr)$predictions; pr <- get_scores(gr)
Gr <- ave(Sr, f, FUN = function(s) ceiling(5 * rank(s, ties.method = "first") / length(s)))
g5 <- sapply(split(pr, Gr), function(v) c(mean(v), sd(v) / sqrt(length(v)))) / 1000
toc <- function(o) { v <- pr[order(-o)]; (cumsum(v) / seq_along(v) - mean(v))[-(1:100)] / 1000 }; q <- (101:length(pr)) / length(pr)
par(mfrow = c(1, 2)); plot(1:5, g5[1, ], pch = 19, col = "#0f6b66", ylim = range(0, g5[1, ] + 2 * g5[2, ], g5[1, ] - 2 * g5[2, ]), xlab = "Grupo por CATE predicho", ylab = "Efecto (miles de dólares)", main = "GATES")
segments(1:5, g5[1, ] - 1.96 * g5[2, ], 1:5, g5[1, ] + 1.96 * g5[2, ], col = "#0f6b66", lwd = 2); abline(h = mean(pr) / 1000, lty = 2, col = "#d98a00")
plot(q, toc(Sr), type = "l", lwd = 2, col = "#0f6b66", xlab = "Fracción tratada", ylab = "Ganancia sobre el ATE (miles)", main = "Curva TOC")
lines(q, toc(X$inc), lwd = 2, col = "#d98a00"); abline(h = 0); legend("topright", c("bosque", "ingreso"), col = c("#0f6b66", "#d98a00"), lwd = 2, bty = "n")

# %% shap
# Valores de Shapley por simulación: ¿cuánto aporta cada variable al CATE de UNA persona?
modelo <- causal_forest(X, Yr, D, num.trees = 1000, seed = 75)
set.seed(75); fondo <- X[sample(nrow(X), 400), ]                      # hogares con los que se compara
shapley <- function(x, orden_n = nrow(fondo)) {
  phi <- setNames(numeric(ncol(X)), names(X)); filas <- list(); ord <- replicate(orden_n, sample(ncol(X)))
  for (i in 1:orden_n) { z <- fondo[i, ]; filas[[length(filas) + 1]] <- z        # parte de un hogar al azar
    for (j in ord[, i]) { z[j] <- x[j]; filas[[length(filas) + 1]] <- z } }       # y le pone las variables de x, una a una
  p <- matrix(predict(modelo, do.call(rbind, filas))$predictions, ncol(X) + 1)
  for (i in 1:orden_n) phi[ord[, i]] <- phi[ord[, i]] + diff(p[, i]) / orden_n
  phi
}
casos <- data.frame(age = c(30, 55), inc = c(20000, 80000), educ = c(12, 16), fsize = c(3, 2), marr = c(0, 1),
                    twoearn = c(0, 1), db = 0, pira = c(0, 1), hown = c(0, 1))
sh <- sapply(1:2, function(i) shapley(casos[i, ])); colnames(sh) <- c("joven_ingreso_bajo", "mayor_ingreso_alto")
base <- mean(predict(modelo, fondo)$predictions)
print(round(rbind(promedio = base, sh, `= CATE` = base + colSums(sh))))

# %% equidad
S  <- predict(causal_forest(X, Yr, D, clusters = f, num.trees = 2000, seed = 76))$predictions   # CATE fuera de su pliegue
g  <- get_scores(causal_forest(X, Yr, D, num.trees = 2000, seed = 71))                          # puntajes para evaluar
pobre <- X$inc <= median(X$inc); cupo <- 0.3
top <- function(s, q) s >= quantile(s, 1 - q)
paridad <- logical(length(S))
for (p in c(TRUE, FALSE)) paridad[pobre == p] <- top(S[pobre == p], cupo)                       # mismo cupo en cada mitad
set.seed(76)
reglas <- list(mayor_efecto = top(S, cupo), paridad = paridad, solo_mitad_pobre = pobre & rank(-S * pobre + 1e9 * !pobre) <= cupo * length(S),
               azar = runif(length(S)) < cupo)
print(round(t(sapply(reglas, function(r) c(efecto_medio = mean(g[r]), se = sd(g[r]) / sqrt(sum(r)),
  `%tratado_mitad_pobre` = 100 * mean(r[pobre]), `%tratado_mitad_rica` = 100 * mean(r[!pobre]))))))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% trampa
library(ranger)
una <- function(i, n = 1000) { set.seed(i)
  X <- as.data.frame(matrix(rnorm(n * 10), n)); D <- rbinom(n, 1, .5); Y <- X[, 1] + 0.5 * D + rnorm(n)   # sin heterogeneidad
  psi <- 2 * (2 * D - 1) * Y                        # puntaje válido con e = 1/2
  dif <- function(S, i) { g <- S > median(S); mean(psi[i][g]) - mean(psi[i][!g]) }
  A <- 1:n <= n / 2; m <- function(i) ranger(x = X[i, ], y = psi[i], num.trees = 200, min.node.size = 20)
  dentro <- predict(m(rep(TRUE, n)), X)$predictions; fuera <- predict(m(A), X[!A, ])$predictions
  c(misma_muestra = dif(dentro, rep(TRUE, n)), muestra_nueva = dif(fuera, !A)) }
r <- sapply(1:100, una)
print(round(rbind(diferencia_media = rowMeans(r), desv_est = apply(r, 1, sd)), 2))

# %% toc
toc <- function(psi, S) { o <- psi[order(-S)]; cumsum(o) / seq_along(o) - mean(o) }
set.seed(111); n <- 1e5; x <- runif(n); psi <- 2 * x + rnorm(n)     # tau(x) = 2x, así que TOC(q) = 1 - q
q <- c(.1, .25, .5, .75, 1); t <- toc(psi, x)
print(round(rbind(q = q, estimado = t[q * n], teoria = 1 - q), 2))
cat("AUTOC:", round(mean(t), 3), " (teoría: 0.5)   Qini:", round(mean(t * (1:n) / n), 3), " (teoría: 0.167)\n")
