# Tema 2.3. Código completo, en el orden del libro.

# %% perturbar
set.seed(20)
n <- 1e6; theta <- 0
X <- rnorm(n); m0 <- X; g0 <- X                 # E[D|X] = X,  g(X) = X
D <- m0 + rnorm(n); Y <- theta * D + g0 + rnorm(n)
l0 <- theta * m0 + g0                            # E[Y|X]
delta <- c(0, 0.05, 0.1, 0.2, 0.4)
est <- t(sapply(delta, function(d) {
  err <- d * X                                   # nos equivocamos en d*X en cada función
  no_orto <- sum(D * (Y - (g0 + err))) / sum(D^2)
  rD <- D - (m0 + err); rY <- Y - (l0 + err)
  c(no_orto - theta, sum(rD * rY) / sum(rD^2) - theta)
}))
print(round(data.frame(delta, sesgo_no_ortogonal = est[, 1], sesgo_ortogonal = est[, 2]), 3), row.names = FALSE)

# %% tres
library(ranger); library(parallel)
simular <- function(n = 500, p = 20) {
  X <- matrix(rnorm(n * p), n, dimnames = list(NULL, paste0("x", 1:p)))
  m <- 0.5 * plogis(2 * X[, 1]);  g <- plogis(2 * X[, 1]) + 0.25 * X[, 3]
  D <- m + rnorm(n); list(Y = 0.5 * D + g + rnorm(n), D = D, X = X)
}
# Cada función se calibra aparte: la de Y quedó sobreajustada (hojas chicas) y la de D no
fY <- function(X, y) ranger(x = as.data.frame(X), y = y, num.trees = 200, mtry = 7, min.node.size = 2)
fD <- function(X, y) ranger(x = as.data.frame(X), y = y, num.trees = 200, mtry = 7, min.node.size = 60)
pred <- function(f, X) predict(f, as.data.frame(X))$predictions
rr <- function(rY, rD) sum(rD * rY) / sum(rD^2)

una <- function(i) {
  set.seed(i); s <- simular(); n <- length(s$Y)
  # (a) ortogonal pero SIN dividir la muestra: predice las mismas filas con que entrenó
  sin <- rr(s$Y - pred(fY(s$X, s$Y), s$X), s$D - pred(fD(s$X, s$D), s$X))
  # (b) ortogonal CON cross-fitting
  k <- sample(rep(1:5, length.out = n)); rY <- rD <- numeric(n)
  for (j in 1:5) { te <- k == j
    rY[te] <- s$Y[te] - pred(fY(s$X[!te, ], s$Y[!te]), s$X[te, ])
    rD[te] <- s$D[te] - pred(fD(s$X[!te, ], s$D[!te]), s$X[te, ]) }
  th <- rr(rY, rD); se <- sqrt(mean((rY - th * rD)^2 * rD^2) / mean(rD^2)^2 / n)
  c(sin_dividir = sin, cross_fitting = th, se = se)
}
r <- do.call(rbind, mclapply(1:300, una, mc.cores = detectCores()))
print(round(rbind(sesgo = colMeans(r[, 1:2]) - 0.5, desv_est = apply(r[, 1:2], 2, sd)), 3))
cat("Cobertura con cross-fitting:", mean(abs(r[, 2] - 0.5) < 1.96 * r[, 3]), "\n")

# %% pliegues
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k401 <- read.csv(paste0(url, "pension401k.csv"))
Y <- k401$net_tfa; D <- k401$e401
X <- k401[, c("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown")]
bosque <- function(X, y, Xn) predict(ranger(x = X, y = y, num.trees = 200, min.node.size = 50), Xn)$predictions
dml <- function(K) {
  k <- sample(rep(1:K, length.out = length(Y))); l <- m <- numeric(length(Y))
  for (j in 1:K) { te <- k == j
    l[te] <- bosque(X[!te, ], Y[!te], X[te, ]); m[te] <- bosque(X[!te, ], D[!te], X[te, ]) }
  rY <- Y - l; rD <- D - m; th <- rr(rY, rD)
  c(efecto = th, error_est = sqrt(mean((rY - th * rD)^2 * rD^2) / mean(rD^2)^2 / length(Y)))
}
set.seed(21)
print(round(t(sapply(c(K2 = 2, K5 = 5, K10 = 10), dml))))

# %% repetir
set.seed(22)
S <- t(replicate(20, dml(5)))                    # 20 particiones distintas
cat("Efecto en cada partición: de", round(min(S[, 1])), "a", round(max(S[, 1])), "\n")
med <- median(S[, 1])
se_med <- sqrt(median(S[, 2]^2 + (S[, 1] - med)^2))   # suma la variación entre particiones
cat("Mediana:", round(med), "  error estándar:", round(se_med), "\n")

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% producto
set.seed(104); n <- 1e6; X <- rnorm(n); D <- X + rnorm(n); Y <- 0 * D + X + rnorm(n)   # theta = 0
est <- function(dl, dm) { rD <- D - (1 + dm) * X; rY <- Y - (1 + dl) * X; sum(rD * rY) / sum(rD^2) }
print(round(c(solo_l_mal = est(0.4, 0), solo_m_mal = est(0, 0.4), ambas_mal = est(0.4, 0.4)), 3))

# %% aipw
set.seed(105); n <- 1e6; X <- rnorm(n); e <- plogis(X / 2); D <- rbinom(n, 1, e); Y <- 1 * D + X + rnorm(n)
ate <- function(d) { m1 <- 1 + X + d * X + d * X^2 / 2; m0 <- X - d * X - d * X^2 / 2; eh <- plogis((0.5 + d) * X)
  c(d = d, regresion = mean(m1 - m0) - 1, aipw = mean(m1 - m0 + D * (Y - m1) / eh - (1 - D) * (Y - m0) / (1 - eh)) - 1) }
print(round(t(sapply(c(0, 0.05, 0.1, 0.2, 0.4), ate)), 3))
