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
