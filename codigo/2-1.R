# Tema 2.1. Código completo, en el orden del libro.

# %% sobreajuste
set.seed(1)
n <- 100; sigma <- 1
riesgo <- function(p, B = 200) {
  r <- replicate(B, {
    X <- matrix(rnorm(n * p), n)
    y <- X[, 1] + rnorm(n, sd = sigma)          # solo X1 importa
    aj <- lm.fit(X, y)
    Xn <- matrix(rnorm(1000 * p), 1000)         # datos nuevos
    c(dentro = mean(aj$residuals^2),
      fuera  = mean((Xn[, 1] + rnorm(1000, sd = sigma) - Xn %*% aj$coefficients)^2))
  })
  rowMeans(r)
}
ps <- c(1, 10, 25, 50, 75, 90)
print(round(data.frame(p = ps, t(sapply(ps, riesgo))), 2), row.names = FALSE)

# %% ortonormal
b <- c(-3, -1, -0.4, 0, 0.4, 1, 3)              # coeficientes de MCO
lambda <- 0.5
ridge <- b / (1 + lambda)
lasso <- sign(b) * pmax(abs(b) - lambda, 0)
print(round(data.frame(mco = b, ridge, lasso), 2), row.names = FALSE)

# %% comparar
library(glmnet)
set.seed(2)
n <- 200; p <- 300; s <- 5
beta <- c(rep(1, s), rep(0, p - s))
X <- matrix(rnorm(n * p), n);  y  <- drop(X %*% beta) + rnorm(n)
Xn <- matrix(rnorm(5000 * p), 5000); yn <- drop(Xn %*% beta) + rnorm(5000)

evalua <- function(alpha) {
  cv <- cv.glmnet(X, y, alpha = alpha)          # alpha: 1 lasso, 0 ridge
  b  <- as.numeric(coef(cv, s = "lambda.min"))[-1]
  c(ecm_fuera = mean((yn - predict(cv, Xn, s = "lambda.min"))^2),
    seleccionadas = sum(b != 0),
    de_las_5_verdaderas = sum(b[1:s] != 0))
}
print(round(rbind(ridge = evalua(0), elastic_net = evalua(0.5), lasso = evalua(1)), 2))

# %% plugin
library(hdm)
pi_ <- rlasso(X, y)                              # post-lasso con penalidad plug-in
cat("Variables elegidas:", which(pi_$beta != 0), "\n")
cat("ECM fuera de muestra:", round(mean((yn - predict(pi_, Xn))^2), 2), "\n")

# %% ingenuo
library(hdm)
set.seed(3)
una <- function(n = 100, p = 200, theta = 1) {
  X <- matrix(rnorm(n * p), n)
  D <- 0.8 * X[, 1] + rnorm(n)                   # X1 explica mucho a D
  Y <- theta * D + 0.3 * X[, 1] + rnorm(n)       # y un poco a Y
  # Selección simple: lasso de Y en (D, X) sin penalizar D, y luego MCO
  S <- which(rlasso(resid(lm(X ~ D)), resid(lm(Y ~ D)))$beta != 0)
  simple <- if (length(S)) coef(lm(Y ~ D + X[, S]))["D"] else coef(lm(Y ~ D))["D"]
  # Doble selección: unión de lo que explica a Y y lo que explica a D
  doble <- rlassoEffect(X, Y, D, method = "double selection")$alpha
  c(simple = unname(simple), doble = unname(doble))
}
r <- replicate(500, una())
print(round(cbind(media = rowMeans(r), sesgo = rowMeans(r) - 1, desv_est = apply(r, 1, sd)), 3))

# %% crecimiento
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
cr <- read.csv(paste0(url, "crecimiento.csv"))
Y <- cr$Outcome; D <- cr$gdpsh465
X <- as.matrix(cr[, !(names(cr) %in% c("Outcome", "intercept", "gdpsh465"))])
cat("n =", nrow(X), " controles =", ncol(X), "\n")

mco <- summary(lm(Y ~ D + X))$coefficients["D", 1:2]
ds  <- rlassoEffect(X, Y, D, method = "double selection")
po  <- rlassoEffect(X, Y, D, method = "partialling out")
tab <- rbind(MCO = mco, doble_seleccion = c(ds$alpha, ds$se), partialling_out = c(po$alpha, po$se))
colnames(tab) <- c("efecto", "error_est")
print(round(cbind(tab, ic_inf = tab[, 1] - 1.96 * tab[, 2], ic_sup = tab[, 1] + 1.96 * tab[, 2]), 3))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% ruido
library(glmnet); library(hdm)
set.seed(101)
r <- replicate(50, { X <- matrix(rnorm(100 * 200), 100); y <- rnorm(100)      # y no depende de X
  c(cv = sum(coef(cv.glmnet(X, y), s = "lambda.min")[-1] != 0), plugin = sum(rlasso(X, y)$beta != 0)) })
print(rbind(promedio_elegidas = rowMeans(r), veces_que_elige_alguna = rowMeans(r > 0)))

# %% fuerza
una <- function(b, n = 100, p = 200) {
  X <- matrix(rnorm(n * p), n); D <- 0.8 * X[, 1] + rnorm(n); Y <- D + b * X[, 1] + rnorm(n)
  S <- which(rlasso(resid(lm(X ~ D)), resid(lm(Y ~ D)))$beta != 0)
  c(simple = unname(coef(if (length(S)) lm(Y ~ D + X[, S]) else lm(Y ~ D))["D"]) - 1,
    doble = unname(rlassoEffect(X, Y, D, method = "double selection")$alpha) - 1) }
b <- c(0, 0.2, 0.4, 0.8, 1.6)
print(round(cbind(coef_X1 = b, t(sapply(b, function(v) rowMeans(replicate(100, una(v)))))), 3))
