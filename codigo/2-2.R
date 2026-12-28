# Tema 2.2. Código completo, en el orden del libro.

# %% simular
library(ranger)
g0 <- function(X) 2 * sin(X[, 1]) + X[, 2]^2 / 2 + X[, 3]     # efecto de X sobre Y
m0 <- function(X) sin(X[, 1]) + 0.5 * X[, 3]                  # efecto de X sobre D
simular <- function(n = 500, p = 10, theta = 0.5) {
  X <- matrix(rnorm(n * p), n, dimnames = list(NULL, paste0("x", 1:p)))
  D <- m0(X) + rnorm(n)
  Y <- theta * D + g0(X) + rnorm(n)
  list(Y = Y, D = D, X = X)
}
set.seed(10)
s <- simular()
cat("MCO sin controles:   ", round(coef(lm(s$Y ~ s$D))[2], 3), "\n")
cat("MCO controles lineales:", round(coef(lm(s$Y ~ s$D + s$X))[2], 3), "\n")

# %% funcion
# Un "aprendiz" recibe datos de entrenamiento y devuelve predicciones en X nuevas
bosque <- function(X, y, Xn) {
  f <- ranger(x = as.data.frame(X), y = y, num.trees = 300, mtry = 5, min.node.size = 5)
  predict(f, as.data.frame(Xn))$predictions
}

dml_plr <- function(Y, D, X, aprendiz, K = 5) {
  n <- length(Y); pliegue <- sample(rep(1:K, length.out = n))
  l <- m <- numeric(n)
  for (k in 1:K) {                                   # 1. cross-fitting
    te <- pliegue == k; tr <- !te
    l[te] <- aprendiz(X[tr, ], Y[tr], X[te, ])       #    E[Y|X]
    m[te] <- aprendiz(X[tr, ], D[tr], X[te, ])       #    E[D|X]
  }
  rY <- Y - l; rD <- D - m                           # 2. residuos
  theta <- sum(rD * rY) / sum(rD^2)                  # 3. MCO de residuo en residuo
  psi <- (rY - theta * rD) * rD                      # 4. error estándar robusto
  se <- sqrt(mean(psi^2) / mean(rD^2)^2 / n)
  c(efecto = theta, error_est = se, ic_inf = theta - 1.96 * se, ic_sup = theta + 1.96 * se)
}
set.seed(11)
print(round(dml_plr(s$Y, s$D, s$X, bosque), 3))

# %% montecarlo
library(parallel); library(glmnet); library(splines)
# Segundo aprendiz: lasso sobre splines de cada variable (función aditiva y suave)
spl <- function(X, y, Xn) {
  B  <- lapply(1:ncol(X), function(j) bs(X[, j], df = 6, Boundary.knots = c(-5, 5)))
  Bn <- lapply(1:ncol(X), function(j) predict(B[[j]], Xn[, j]))
  drop(predict(cv.glmnet(do.call(cbind, B), y, nfolds = 5), do.call(cbind, Bn), s = "lambda.min"))
}
una <- function(i) {
  set.seed(i); s <- simular()
  # Ingenuo: estimar g(X) con ML y restarla de Y, sin ortogonalizar D
  tr <- 1:250; te <- 251:500
  g <- spl(s$X[tr, ], s$Y[tr] - 0.5 * s$D[tr], s$X[te, ])      # ¡usa el theta verdadero!
  ing <- sum(s$D[te] * (s$Y[te] - g)) / sum(s$D[te]^2)
  b <- dml_plr(s$Y, s$D, s$X, bosque); l <- dml_plr(s$Y, s$D, s$X, spl)
  cubre <- function(d) d[["ic_inf"]] < 0.5 & 0.5 < d[["ic_sup"]]
  c(ing, b[["efecto"]], l[["efecto"]], NA, cubre(b), cubre(l))
}
r <- do.call(rbind, mclapply(1:200, una, mc.cores = detectCores()))
tab <- data.frame(sesgo = colMeans(r[, 1:3]) - 0.5, desv_est = apply(r[, 1:3], 2, sd),
                  cobertura = colMeans(r[, 4:6]),
                  row.names = c("ingenuo (splines)", "DML (bosque)", "DML (splines)"))
print(round(tab, 3))

# %% datos401k
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k <- read.csv(paste0(url, "pension401k.csv"))
Y <- k$net_tfa; D <- k$e401
X <- as.matrix(k[, c("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown")])
cat("n =", nrow(k), "\n")
cat("Diferencia simple de medias:", round(mean(Y[D == 1]) - mean(Y[D == 0])), "dólares\n")
print(round(aggregate(cbind(net_tfa, inc, age, educ) ~ e401, k, mean), 1))

# %% dml401k
library(glmnet)
expandir <- function(X) {                        # polinomios de las continuas e interacciones
  Z <- cbind(poly(X[, "age"], 4), poly(X[, "inc"], 6), poly(X[, "educ"], 3), poly(X[, "fsize"], 2),
             X[, c("marr", "twoearn", "db", "pira", "hown")])
  model.matrix(~ .^2, data.frame(Z))[, -1]
}
XL <- expandir(X)
lasso <- function(X, y, Xn) drop(predict(cv.glmnet(X, y), Xn, s = "lambda.min"))
bosque_g <- function(X, y, Xn) {
  f <- ranger(x = as.data.frame(X), y = y, num.trees = 500, min.node.size = 50)
  predict(f, as.data.frame(Xn))$predictions
}
set.seed(12)
m <- unname(summary(lm(Y ~ D + X))$coefficients["D", 1:2])
print(round(rbind(MCO = c(efecto = m[1], error_est = m[2], ic_inf = m[1] - 1.96 * m[2], ic_sup = m[1] + 1.96 * m[2]),
                  DML_lasso  = dml_plr(Y, D, XL, lasso),
                  DML_bosque = dml_plr(Y, D, X, bosque_g))))

# %% irm
dml_ate <- function(Y, D, X, aprendiz, K = 5, recorte = 0.01) {
  n <- length(Y); pliegue <- sample(rep(1:K, length.out = n))
  mu1 <- mu0 <- e <- numeric(n)
  for (k in 1:K) {
    te <- pliegue == k; tr <- !te
    mu1[te] <- aprendiz(X[tr & D == 1, ], Y[tr & D == 1], X[te, ])
    mu0[te] <- aprendiz(X[tr & D == 0, ], Y[tr & D == 0], X[te, ])
    e[te]   <- aprendiz(X[tr, ], D[tr], X[te, ])
  }
  e <- pmin(pmax(e, recorte), 1 - recorte)
  G <- mu1 - mu0 + D * (Y - mu1) / e - (1 - D) * (Y - mu0) / (1 - e)   # puntaje AIPW
  se <- sd(G) / sqrt(n)
  list(res = c(efecto = mean(G), error_est = se, ic_inf = mean(G) - 1.96 * se,
               ic_sup = mean(G) + 1.96 * se), e = e, puntaje = G, mu1 = mu1, mu0 = mu0)
}
set.seed(13)
a <- dml_ate(Y, D, X, bosque_g)
print(round(a$res))
cat("Propensión estimada, cuantiles 0, 1, 50, 99 y 100%:", round(quantile(a$e, c(0, .01, .5, .99, 1)), 2), "\n")

# %% balance
# Diferencia de medias estandarizada: |SMD| < 0.1 se considera buen balance
smd <- function(x, w) { m <- function(g) weighted.mean(x[D == g], w[D == g])
  (m(1) - m(0)) / sqrt((var(x[D == 1]) + var(x[D == 0])) / 2) }
w <- D / a$e + (1 - D) / (1 - a$e)                 # pesos por el inverso de la propensión
print(round(t(apply(X, 2, function(x) c(sin_ajustar = smd(x, rep(1, length(D))), con_pesos = smd(x, w)))), 2))

# %% estimadores
fila <- function(est, se) c(efecto = est, error_est = se, ic_inf = est - 1.96 * se, ic_sup = est + 1.96 * se)
# IPW: solo usa la propensión (pesos normalizados)
y1 <- weighted.mean(Y, D / a$e); y0 <- weighted.mean(Y, (1 - D) / (1 - a$e))
r  <- D * (Y - y1) / a$e / mean(D / a$e) - (1 - D) * (Y - y0) / (1 - a$e) / mean((1 - D) / (1 - a$e))
# Regresión: solo usa las predicciones de Y
reg <- mean(a$mu1 - a$mu0)
# TMLE: corrige mu con un solo coeficiente y luego promedia
H   <- D / a$e - (1 - D) / (1 - a$e)
eps <- sum(H * (Y - ifelse(D == 1, a$mu1, a$mu0))) / sum(H^2)
m1  <- a$mu1 + eps / a$e; m0 <- a$mu0 - eps / (1 - a$e)
psi <- m1 - m0 + H * (Y - ifelse(D == 1, m1, m0))
n <- length(Y); s <- function(v) sd(v) / sqrt(n)
print(round(rbind(diferencia_simple = fila(mean(Y[D == 1]) - mean(Y[D == 0]), sqrt(var(Y[D == 1]) / sum(D) + var(Y[D == 0]) / sum(1 - D))),
                  solo_regresion = c(reg, NA, NA, NA), solo_IPW = fila(y1 - y0, s(r)),
                  AIPW = a$res, TMLE = fila(mean(m1 - m0), s(psi)))))

# %% sensibilidad
residuos <- function(quitar = NULL) {              # residuos de DML, dejando por fuera alguna variable
  Z <- X[, setdiff(colnames(X), quitar)]; set.seed(14); f <- sample(rep(1:5, length.out = length(Y))); l <- m <- numeric(length(Y))
  for (j in 1:5) { te <- f == j; l[te] <- bosque_g(Z[!te, ], Y[!te], Z[te, ]); m[te] <- bosque_g(Z[!te, ], D[!te], Z[te, ]) }
  rY <- Y - l; rD <- D - m; th <- sum(rD * rY) / sum(rD^2)
  list(theta = th, v_eps = mean((rY - th * rD)^2), v_D = mean(rD^2))
}
b <- residuos(); S <- sqrt(b$v_eps / b$v_D)
sesgo <- function(r2y, r2d) S * sqrt(r2y * r2d / (1 - r2d))      # cota del sesgo si falta un confusor
q <- (b$theta / S)^2
cat("Efecto:", round(b$theta), "  Valor de robustez:", round(100 * (sqrt(q^2 + 4 * q) - q) / 2, 1), "%\n")
# ¿Qué tan fuerte sería un confusor "como el ingreso"? Lo quitamos y miramos cuánto explicaba
print(round(t(sapply(c("inc", "age", "educ", "pira", "hown"), function(v) { c0 <- residuos(v)
  r2y <- max(1 - b$v_eps / c0$v_eps, 0); r2d <- max(1 - b$v_D / c0$v_D, 0)
  c(`r2_Y_%` = 100 * r2y, `r2_D_%` = 100 * r2d, sesgo_maximo = sesgo(r2y, r2d), efecto_sin_ella = c0$theta) })), 1))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% fwl
set.seed(102); n <- 300; X <- matrix(rnorm(n * 4), n); D <- X[, 1] + rnorm(n); Y <- 0.5 * D + X[, 1] - X[, 2] + rnorm(n)
a <- coef(lm(Y ~ D + X))["D"]
b <- coef(lm(resid(lm(Y ~ X)) ~ resid(lm(D ~ X)) - 1))
cat("Regresión larga:", a, "\nResiduos:       ", b, "\nDiferencia:     ", a - b, "\n")

# %% placebo
library(ranger)
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k <- read.csv(paste0(url, "pension401k.csv"))
Y <- k$net_tfa; X <- k[, c("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown")]
bosque <- function(X, y, Xn) predict(ranger(x = X, y = y, num.trees = 200, min.node.size = 50), Xn)$predictions
dml <- function(D) { f <- sample(rep(1:5, length.out = length(Y))); rY <- rD <- numeric(length(Y))
  for (j in 1:5) { te <- f == j
    rY[te] <- Y[te] - bosque(X[!te, ], Y[!te], X[te, ]); rD[te] <- D[te] - bosque(X[!te, ], D[!te], X[te, ]) }
  th <- sum(rD * rY) / sum(rD^2); c(th, sqrt(mean((rY - th * rD)^2 * rD^2) / mean(rD^2)^2 / length(Y))) }
set.seed(103)
sel <- plogis(-1 + scale(k$inc)[, 1])               # los de más ingreso "reciben" más el placebo
r <- t(replicate(10, { D <- rbinom(length(Y), 1, sel); c(mean(Y[D == 1]) - mean(Y[D == 0]), dml(D)) }))
print(round(colMeans(setNames(as.data.frame(r), c("dif_medias", "dml", "se_dml")))))
