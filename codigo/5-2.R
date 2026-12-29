# Tema 5.2. Código completo, en el orden del libro.

# %% evaluar
library(grf); library(parallel)
una <- function(i, n = 1000) {
  set.seed(i); X <- matrix(rnorm(n * 4), n); e <- plogis(X[, 1]); D <- rbinom(n, 1, e)
  Y <- 2 * X[, 1] + X[, 3]^2 + D * X[, 2] + rnorm(n)      # el efecto es X2
  p <- as.numeric(X[, 2] > 0)                              # política a evaluar; ganancia verdadera = 0.399
  cf <- causal_forest(X, Y, D, num.trees = 500, num.threads = 1); g <- get_scores(cf); eh <- cf$W.hat
  ipw <- p * (D * Y / eh - (1 - D) * Y / (1 - eh)); aipw <- p * g
  s <- function(v) sd(v) / sqrt(n); v <- dnorm(0)
  c(ingenuo = mean(p) * (mean(Y[D == 1 & p == 1]) - mean(Y[D == 0 & p == 1])), IPW = mean(ipw), AIPW = mean(aipw),
    NA, abs(mean(ipw) - v) < 1.96 * s(ipw), abs(mean(aipw) - v) < 1.96 * s(aipw))
}
r <- simplify2array(mclapply(1:300, una, mc.cores = detectCores()))
print(round(data.frame(media = rowMeans(r)[1:3], sesgo = rowMeans(r)[1:3] - dnorm(0), desv_est = apply(r[1:3, ], 1, sd), cobertura = rowMeans(r)[4:6]), 3))

# %% optimismo
aprende <- function(X, g) {                                # mejor regla de la forma "X_j > t" o "X_j <= t"
  mejor <- c(-Inf, 1, 0, 1)
  for (v in 1:ncol(X)) for (t in quantile(X[, v], 1:9 / 10)) for (s in c(1, -1)) {
    val <- mean((s * X[, v] > s * t) * g); if (val > mejor[1]) mejor <- c(val, v, t, s) }
  list(valor = mejor[1], regla = function(Z) mejor[4] * Z[, mejor[2]] > mejor[4] * mejor[3])
}
una <- function(n, p = 10) {
  X <- matrix(rnorm(n * p), n); D <- rbinom(n, 1, 0.5); tau <- ifelse(X[, 1] > 0, 0.3, -0.3)
  Y <- tau * D + rnorm(n); a <- aprende(X, 2 * (2 * D - 1) * Y)      # puntaje válido con propensión 1/2
  Z <- matrix(rnorm(20000 * p), 20000); c(a$valor, mean(a$regla(Z) * ifelse(Z[, 1] > 0, 0.3, -0.3)))
}
set.seed(94); ns <- c(100, 300, 1000, 3000)
r <- t(sapply(ns, function(n) rowMeans(replicate(100, una(n)))))
print(round(data.frame(n = ns, valor_aparente = r[, 1], valor_real = r[, 2], optimo = 0.15, arrepentimiento = 0.15 - r[, 2]), 3), row.names = FALSE)

# %% puntajes
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
j <- read.csv(paste0(url, "job_corps.csv"))
Y <- j$earny4; D <- j$assignment; X <- j[, 8:ncol(j)]; n <- nrow(j); e <- ave(D, X$female)
set.seed(95); f <- sample(rep(1:5, length.out = n))
cf <- causal_forest(X, Y, D, W.hat = e, clusters = f, num.trees = 2000, seed = 95)
S <- predict(cf)$predictions
G <- get_scores(cf) - 15                                   # beneficio NETO de ofrecer el programa, con costo de 15

# %% comparar
valor <- function(p) { d <- p * G - G; c(pct_tratado = 100 * mean(p), ganancia = mean(p * G), se = sd(p * G) / sqrt(n),
                                         vs_todos = mean(d), se_dif = sd(d) / sqrt(n)) }
politicas <- list(nadie = rep(0, n), todos = rep(1, n), `20 años o más` = X$age >= 20, `CATE > costo` = S > 15)
print(round(t(sapply(politicas, valor)), 2))

# %% clasificar
lineal <- numeric(n); Xs <- as.data.frame(scale(X))
datos <- data.frame(Xs, etiqueta = as.numeric(G > 0)); peso <- abs(G) / mean(abs(G))
for (k in 1:5) { tr <- f != k                              # aprende en 4 pliegues y decide en el quinto
  m <- glm(etiqueta ~ ., quasibinomial, datos[tr, ], weights = peso[tr])
  lineal[!tr] <- predict(m, Xs[!tr, ]) > 0 }
print(round(rbind(regla_lineal = valor(lineal)), 2))
co <- sort(coef(m)[-1]); print(round(co[order(-abs(co))][1:5], 2))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% robusto
set.seed(122); n <- 1e6; x <- rnorm(n); e <- plogis(x); D <- rbinom(n, 1, e); tau <- x; Y <- 1 + 2 * x + D * tau + rnorm(n)
p <- x > 0                                                  # ganancia verdadera: 0.399
v <- function(m1, m0, e) mean(p * (m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)))
m0 <- 1 + 2 * x; m1 <- m0 + tau; cero <- rep(0, n); medio <- rep(0.5, n)
print(round(c(ambas_bien = v(m1, m0, e), solo_mu_bien = v(m1, m0, medio), solo_e_bien = v(cero, cero, e), ambas_mal = v(cero, cero, medio)), 3))

# %% maldicion
set.seed(123); n <- 1000
una <- function(K) { g <- rnorm(n, 0, 2); g2 <- rnorm(n, 0, 2)                # el programa no sirve: ganancia 0 para todos
  P <- matrix(rbinom(n * K, 1, 0.5), n); v <- colMeans(P * g); m <- which.max(v)
  c(aparente = v[m], muestra_nueva = mean(P[, m] * g2), t = v[m] / (sd(P[, m] * g) / sqrt(n))) }
Ks <- c(1, 5, 20, 100, 500); r <- t(sapply(Ks, function(K) { z <- replicate(300, una(K)); c(rowMeans(z), significativa_pct = 100 * mean(z[3, ] > 1.96)) }))
print(round(cbind(politicas_probadas = Ks, r), 3))
