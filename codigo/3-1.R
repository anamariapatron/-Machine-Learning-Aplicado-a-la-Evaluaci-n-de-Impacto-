# Tema 3.1. Código completo, en el orden del libro.

# %% simular
set.seed(40)
n <- 4000
edad <- runif(n, 20, 60); mujer <- rbinom(n, 1, 0.5); X <- cbind(edad, mujer)
tau <- 2 + 1.5 * mujer - 0.05 * (edad - 40)        # CATE verdadero
D <- rbinom(n, 1, 0.5)                             # experimento
Y0 <- 10 + 0.1 * edad + rnorm(n); Y <- Y0 + D * tau
cat("ATE verdadero:", round(mean(tau), 2), "  diferencia de medias:", round(mean(Y[D == 1]) - mean(Y[D == 0]), 2), "\n")
grupo <- interaction(ifelse(mujer == 1, "mujer", "hombre"), cut(edad, c(20, 40, 60), include.lowest = TRUE))
est <- sapply(split(data.frame(Y, D, tau), grupo), function(g)
  c(estimado = mean(g$Y[g$D == 1]) - mean(g$Y[g$D == 0]), verdadero = mean(g$tau), n = nrow(g)))
print(round(t(est), 2))

# %% interaccion
m <- lm(Y ~ D * (I(edad - 40) + mujer))
V <- sandwich::vcovHC(m, "HC1"); co <- coef(m)
print(round(cbind(coef = co, se = sqrt(diag(V)))[grep("^D", names(co)), ], 3))

# %% multiples
set.seed(41)
una <- function(n = 1000, G = 20) {                # efecto CERO en todos los grupos
  D <- rbinom(n, 1, 0.5); Y <- rnorm(n)
  Z <- matrix(rbinom(n * G, 1, 0.5), n)            # 20 características binarias
  p <- apply(Z, 2, function(z) summary(lm(Y ~ D * z))$coefficients["D:z", 4])
  c(sin_ajuste = any(p < 0.05), bonferroni = any(p.adjust(p, "bonferroni") < 0.05),
    holm = any(p.adjust(p, "holm") < 0.05))
}
cat("Probabilidad de 'descubrir' heterogeneidad que no existe:\n")
print(round(rowMeans(replicate(500, una())), 3))

# %% puntajes
library(ranger)
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
k <- read.csv(paste0(url, "pension401k.csv"))
Y <- k$net_tfa; D <- k$e401
X <- k[, c("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown")]
bosque <- function(X, y, Xn) predict(ranger(x = X, y = y, num.trees = 500, min.node.size = 50), Xn)$predictions
aipw <- function(Y, D, X, K = 5) {                 # la misma receta del tema 2.2
  f <- sample(rep(1:K, length.out = length(Y))); m1 <- m0 <- e <- numeric(length(Y))
  for (j in 1:K) { te <- f == j; tr <- !te
    m1[te] <- bosque(X[tr & D == 1, ], Y[tr & D == 1], X[te, ])
    m0[te] <- bosque(X[tr & D == 0, ], Y[tr & D == 0], X[te, ])
    e[te]  <- bosque(X[tr, ], D[tr], X[te, ]) }
  e <- pmin(pmax(e, 0.01), 0.99)
  m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)
}
set.seed(42); G <- aipw(Y, D, X)
cat("ATE:", round(mean(G)), " error estándar:", round(sd(G) / sqrt(length(G))), "\n")

# %% gate
quintil <- cut(k$inc, quantile(k$inc, 0:5 / 5), labels = paste0("Q", 1:5), include.lowest = TRUE)
gate <- t(sapply(split(G, quintil), function(g) c(GATE = mean(g), se = sd(g) / sqrt(length(g)))))
z <- qnorm(1 - 0.05 / (2 * 5))                     # Bonferroni para 5 intervalos
print(round(cbind(gate, ic_inf = gate[, 1] - z * gate[, 2], ic_sup = gate[, 1] + z * gate[, 2])))

# %% blp
Xs <- as.data.frame(scale(X))                      # en desviaciones estándar
b <- lm(G ~ ., Xs)
s <- cbind(coef = coef(b), se = sqrt(diag(sandwich::vcovHC(b, "HC1"))))
print(round(cbind(s, t = s[, 1] / s[, 2]), 1))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% att
set.seed(107); n <- 1e5; x <- runif(n); e <- 0.1 + 0.8 * x; D <- rbinom(n, 1, e); tau <- 2 * x
Y <- 1 + x + D * tau + rnorm(n); m0 <- 1 + x; m1 <- m0 + tau
ate <- m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)
att <- (D * (Y - m0) - (1 - D) * e / (1 - e) * (Y - m0)) / mean(D)
atu <- ((1 - D) * (m1 - Y) + D * (1 - e) / e * (Y - m1)) / mean(1 - D)
print(round(rbind(estimado = c(ATE = mean(ate), ATT = mean(att), ATU = mean(atu)),
                  verdadero = c(1, mean(tau[D == 1]), mean(tau[D == 0]))), 3))

# %% potencia
set.seed(108)
r <- replicate(1000, { z <- rnorm(20) + c(rep(3, 5), rep(0, 15)); p <- 2 * pnorm(-abs(z))   # 5 grupos sí difieren
  sapply(c(ninguno = "none", bonferroni = "bonferroni", holm = "holm", BH = "BH"), function(m) {
    s <- p.adjust(p, m) < 0.05; c(detectados = sum(s[1:5]), falsos = sum(s[6:20]), algun_falso = any(s[6:20])) }) })
print(round(apply(r, 1:2, mean), 2))
