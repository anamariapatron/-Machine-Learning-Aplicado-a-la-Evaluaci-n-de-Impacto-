# Tema 3.2. Código completo, en el orden del libro.

# %% base
library(ranger)
bosque <- function(X, y, Xn, w = NULL)              # aprendiz base; cámbialo por el que quieras
  predict(ranger(x = as.data.frame(X), y = y, num.trees = 300, mtry = ceiling(ncol(X) / 2),
                 min.node.size = 20, case.weights = w), as.data.frame(Xn))$predictions

# %% st
s_learner <- function(Y, D, X, Xn) {
  XD <- cbind(X, D = D)
  bosque(XD, Y, cbind(Xn, D = 1)) - bosque(XD, Y, cbind(Xn, D = 0))
}
t_learner <- function(Y, D, X, Xn)
  bosque(X[D == 1, ], Y[D == 1], Xn) - bosque(X[D == 0, ], Y[D == 0], Xn)

# %% x
x_learner <- function(Y, D, X, Xn) {
  X1 <- X[D == 1, ]; X0 <- X[D == 0, ]
  d1 <- Y[D == 1] - bosque(X0, Y[D == 0], X1)      # efecto imputado a los tratados
  d0 <- bosque(X1, Y[D == 1], X0) - Y[D == 0]      # efecto imputado a los controles
  e  <- bosque(X, D, Xn)
  e * bosque(X0, d0, Xn) + (1 - e) * bosque(X1, d1, Xn)
}

# %% rdr
nuisance <- function(Y, D, X, K = 5) {              # cross-fitting de todas las piezas
  f <- sample(rep(1:K, length.out = length(Y))); l <- e <- m1 <- m0 <- numeric(length(Y))
  for (k in 1:K) { te <- f == k; tr <- !te
    l[te]  <- bosque(X[tr, ], Y[tr], X[te, ]);  e[te] <- bosque(X[tr, ], D[tr], X[te, ])
    m1[te] <- bosque(X[tr & D == 1, ], Y[tr & D == 1], X[te, ])
    m0[te] <- bosque(X[tr & D == 0, ], Y[tr & D == 0], X[te, ]) }
  list(l = l, e = pmin(pmax(e, 0.02), 0.98), m1 = m1, m0 = m0)
}
r_learner <- function(Y, D, X, Xn, h = nuisance(Y, D, X)) {
  rD <- D - h$e; bosque(X, (Y - h$l) / rD, Xn, w = rD^2)          # mínimos cuadrados ponderados
}
dr_learner <- function(Y, D, X, Xn, h = nuisance(Y, D, X)) {
  G <- h$m1 - h$m0 + D * (Y - h$m1) / h$e - (1 - D) * (Y - h$m0) / (1 - h$e)
  bosque(X, G, Xn)
}

# %% carrera
library(parallel)
mundos <- list(
  `A. Efecto simple, base compleja` = list(e = function(X) 0.5 + 0 * X[, 1],
    mu0 = function(X) 3 * sin(2 * X[, 1]) + 2 * abs(X[, 2]), tau = function(X) 0.5 + 0 * X[, 1]),
  `B. Pocos tratados` = list(e = function(X) 0.08 + 0 * X[, 1],
    mu0 = function(X) 3 * sin(2 * X[, 1]) + 2 * abs(X[, 2]), tau = function(X) 1 + X[, 1]),
  `C. Confusión fuerte` = list(e = function(X) plogis(2 * sin(2 * X[, 1])),
    mu0 = function(X) 3 * sin(2 * X[, 1]) + X[, 2], tau = function(X) 1 + 0.5 * X[, 3]),
  `D. Superficies distintas` = list(e = function(X) 0.5 + 0 * X[, 1],
    mu0 = function(X) 2 * X[, 1], tau = function(X) 3 * sin(2 * X[, 2]) - 2 * X[, 1]))
una <- function(i, M, n = 2000) {
  set.seed(i); f <- function(n) matrix(rnorm(n * 6), n, dimnames = list(NULL, paste0("x", 1:6)))
  X <- f(n); Xn <- f(1000); D <- rbinom(n, 1, M$e(X))
  Y <- M$mu0(X) + D * M$tau(X) + rnorm(n); h <- nuisance(Y, D, X)
  ecm <- function(t) mean((t - M$tau(Xn))^2)
  c(S = ecm(s_learner(Y, D, X, Xn)), T = ecm(t_learner(Y, D, X, Xn)), X = ecm(x_learner(Y, D, X, Xn)),
    R = ecm(r_learner(Y, D, X, Xn, h)), DR = ecm(dr_learner(Y, D, X, Xn, h)))
}
cat("Raíz del error cuadrático medio del CATE (menos es mejor)\n")
print(round(t(sapply(mundos, function(M)
  sqrt(rowMeans(simplify2array(mclapply(1:40, una, M = M, mc.cores = detectCores())))))), 2))

# %% k401
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k <- read.csv(paste0(url, "pension401k.csv"))
Y <- k$net_tfa; D <- k$e401
X <- as.matrix(k[, c("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown")])
set.seed(50); h <- nuisance(Y, D, X)
cate <- data.frame(S = s_learner(Y, D, X, X), T = t_learner(Y, D, X, X), X = x_learner(Y, D, X, X),
                   R = r_learner(Y, D, X, X, h), DR = dr_learner(Y, D, X, X, h))
print(round(sapply(cate, function(t) c(media = mean(t), desv_est = sd(t), p10 = quantile(t, .1, names = FALSE),
                                       p90 = quantile(t, .9, names = FALSE)))))
cat("Correlación entre métodos:\n"); print(round(cor(cate), 2))

# %% graf
colores <- c(S = "#7b8f8d", T = "#d98a00", X = "#0f6b66", R = "#c2452d", DR = "#5b4b9a")
plot(NULL, xlim = c(-20, 50), ylim = c(0, 0.09), xlab = "CATE estimado (miles de dólares)", ylab = "Densidad")
for (l in names(cate)) lines(density(cate[[l]] / 1000, bw = 1.5, from = -20, to = 50), col = colores[l], lwd = 2)
abline(v = 0, lty = 3); legend("topright", names(cate), col = colores, lwd = 2, bty = "n")

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% base
library(ranger); library(glmnet)
rf <- function(X, y, Xn) predict(ranger(x = as.data.frame(X), y = y, num.trees = 300, mtry = 3, min.node.size = 20), as.data.frame(Xn))$predictions
la <- function(X, y, Xn) drop(predict(cv.glmnet(X, y), Xn, s = "lambda.min"))
una <- function(i, n = 1000) { set.seed(i); nm <- list(NULL, paste0("x", 1:6))
  X <- matrix(rnorm(n * 6), n, dimnames = nm); Xn <- matrix(rnorm(1000 * 6), 1000, dimnames = nm)
  D <- rbinom(n, 1, .5); t1 <- function(X) 1 + X[, 1]; t2 <- function(X) 2 * (X[, 1] > 0)
  ec <- function(tau, m) { Y <- X[, 2] + D * tau(X) + rnorm(n)
    sqrt(mean((m(X[D == 1, ], Y[D == 1], Xn) - m(X[D == 0, ], Y[D == 0], Xn) - tau(Xn))^2)) }
  c(ec(t1, rf), ec(t1, la), ec(t2, rf), ec(t2, la)) }
r <- rowMeans(sapply(1:30, una))
print(round(matrix(r, 2, dimnames = list(c("T-learner con bosque", "T-learner con lasso"), c("tau lineal", "tau escalón"))), 2))

# %% encoge
set.seed(109); n <- 1000
una <- function(theta) { X <- matrix(rnorm(n * 10), n, dimnames = list(NULL, paste0("x", 1:10))); D <- rbinom(n, 1, .5)
  Y <- 3 * X[, 1] + 2 * X[, 2] + theta * D + rnorm(n); XD <- cbind(X, D = D)
  m <- ranger(x = as.data.frame(XD), y = Y, num.trees = 300, min.node.size = 20)
  mean(predict(m, as.data.frame(cbind(X, D = 1)))$predictions - predict(m, as.data.frame(cbind(X, D = 0)))$predictions) }
th <- c(0.25, 0.5, 1, 2, 4)
print(round(data.frame(efecto_verdadero = th, s_learner = sapply(th, function(t) mean(replicate(10, una(t))))), 2), row.names = FALSE)
