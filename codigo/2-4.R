# Tema 2.4. Código completo, en el orden del libro.

# %% base
library(ranger)
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
bosque <- function(X, y, Xn, hoja = 25, w = NULL)
  predict(ranger(x = as.data.frame(X), y = y, num.trees = 500, min.node.size = 2 * hoja,
                 case.weights = w), as.data.frame(Xn))$predictions
# Predicciones con cross-fitting; `filas` limita con qué observaciones se entrena
cruzar <- function(y, X, pliegue, filas = rep(TRUE, length(y)), aprendiz = bosque) {
  p <- numeric(length(y))
  for (k in unique(pliegue)) { te <- pliegue == k; tr <- !te & filas
    p[te] <- aprendiz(X[tr, , drop = FALSE], y[tr], X[te, , drop = FALSE]) }
  p
}
pliegues <- function(n, K = 5) sample(rep(1:K, length.out = n))
resumen <- function(est, se) round(c(efecto = est, error_est = se, ic_inf = est - 1.96 * se, ic_sup = est + 1.96 * se), 3)

# %% ajr
a <- read.csv(paste0(url, "ajr.csv"))
Y <- a$GDP; D <- a$Exprop; Z <- a$logMort
X <- as.matrix(a[, c("Latitude", "Latitude2", "Africa", "Asia", "Namer", "Samer")])
set.seed(30); f <- pliegues(nrow(a), 10)
hoja3 <- function(X, y, Xn) bosque(X, y, Xn, hoja = 3)
rY <- Y - cruzar(Y, X, f, aprendiz = hoja3)
rD <- D - cruzar(D, X, f, aprendiz = hoja3)
rZ <- Z - cruzar(Z, X, f, aprendiz = hoja3)

theta <- sum(rZ * rY) / sum(rZ * rD)
se <- sqrt(mean((rY - theta * rD)^2 * rZ^2) / mean(rZ * rD)^2 / length(Y))
print(resumen(theta, se))
pe <- lm(rD ~ rZ - 1)                              # primera etapa
se1 <- sqrt(sum(resid(pe)^2 * rZ^2)) / sum(rZ^2)
cat("F robusto de la primera etapa:", round((coef(pe) / se1)^2, 1), "\n")

# %% ar
# Anderson-Rubin: si theta es el verdadero, rY - theta*rD no debe depender de rZ
ar <- function(t) { u <- (rY - t * rD) * rZ; length(u) * mean(u)^2 / var(u) }
malla <- seq(-20, 20, by = 0.01)
acepta <- sapply(malla, ar) < qchisq(0.95, 1)
cat("Porcentaje de la malla [-20, 20] que NO se rechaza:", round(100 * mean(acepta)), "%\n")
cat("Valores rechazados:", if (all(acepta)) "ninguno" else paste("de", round(min(malla[!acepta]), 2), "a", round(max(malla[!acepta]), 2)), "\n")

# %% late
k <- read.csv(paste0(url, "pension401k.csv"))
Y <- k$net_tfa; D <- k$p401; Z <- k$e401           # participar, instrumentado con ser elegible
X <- as.matrix(k[, c("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown")])
set.seed(31); f <- pliegues(length(Y))
e <- pmin(pmax(cruzar(Z, X, f), 0.01), 0.99)
aipw <- function(V) {                               # efecto de Z sobre V, doblemente robusto
  m1 <- cruzar(V, X, f, Z == 1); m0 <- cruzar(V, X, f, Z == 0)
  m1 - m0 + Z * (V - m1) / e - (1 - Z) * (V - m0) / (1 - e)
}
gY <- aipw(Y); gD <- aipw(D)
late <- mean(gY) / mean(gD)
se <- sd(gY - late * gD) / mean(gD) / sqrt(length(Y))
cat("Primera etapa (elegible -> participa):", round(mean(gD), 3), "\n")
print(round(resumen(late, se)))

# %% did_simulado
library(parallel)
did_dr <- function(dY, G, X, K = 5, aprendiz = bosque) {
  f <- pliegues(length(dY), K)
  mu0 <- cruzar(dY, X, f, G == 0, aprendiz)         # tendencia de los controles dado X
  e <- pmin(pmax(cruzar(G, X, f, aprendiz = aprendiz), 0.01), 0.95)
  w1 <- G / mean(G); w0 <- e * (1 - G) / (1 - e); w0 <- w0 / mean(w0)
  att <- mean((w1 - w0) * (dY - mu0))
  psi <- w1 * (dY - mu0 - mean(w1 * (dY - mu0))) - w0 * (dY - mu0 - mean(w0 * (dY - mu0)))
  c(att = att, se = sd(psi) / sqrt(length(dY)))
}
fino <- function(X, y, Xn) predict(ranger(x = as.data.frame(X), y = y, num.trees = 300, mtry = 4,
                                          min.node.size = 15), as.data.frame(Xn))$predictions
una <- function(i, n = 2000) {
  set.seed(i); X <- matrix(runif(n * 5, -2, 2), n, dimnames = list(NULL, paste0("x", 1:5)))
  G <- rbinom(n, 1, plogis(0.6 * (X[, 1]^2 - 1.3) + 0.4 * X[, 2]))
  dY <- 1 * G + X[, 1]^2 + X[, 2] + rnorm(n)        # ATT = 1; la tendencia depende de X
  d <- did_dr(dY, G, X, aprendiz = fino)
  c(did_simple = mean(dY[G == 1]) - mean(dY[G == 0]),
    controles_lineales = coef(lm(dY ~ G + X))[["G"]], did_dml = d[["att"]],
    cubre = abs(d[["att"]] - 1) < 1.96 * d[["se"]])
}
r <- do.call(rbind, mclapply(1:200, una, mc.cores = detectCores()))
print(round(rbind(media = colMeans(r[, 1:3]), desv_est = apply(r[, 1:3], 2, sd)), 3))
cat("Cobertura DML:", mean(r[, "cubre"]), "\n")

# %% did_real
m <- read.csv(paste0(url, "salario_minimo.csv"))
m <- subset(m, first.treat %in% c(0, 2007))          # tratados en 2007 y nunca tratados
ancho <- reshape(m[, c("countyreal", "year", "lemp", "lpop", "first.treat")], idvar = c("countyreal", "lpop", "first.treat"),
                 timevar = "year", direction = "wide")
G <- as.numeric(ancho$first.treat == 2007); X <- as.matrix(ancho[, "lpop", drop = FALSE])
cat("Tratados:", sum(G), " controles:", sum(1 - G), "\n")
# Con una sola covariable no hace falta un bosque: basta un polinomio
cubico <- function(X, y, Xn) { x <- X[, 1]
  predict(lm(y ~ poly(x, 3)), data.frame(x = Xn[, 1])) }
efecto <- function(t1, t0) {
  dY <- ancho[[paste0("lemp.", t1)]] - ancho[[paste0("lemp.", t0)]]
  s <- lm(dY ~ G); d <- did_dr(dY, G, X, K = 10, aprendiz = cubico)
  c(did_simple = coef(s)[["G"]], d)
}
set.seed(32)
print(round(rbind(`2003-2004 (placebo)` = efecto(2004, 2003), `2004-2005 (placebo)` = efecto(2005, 2004),
                  `2005-2006 (placebo)` = efecto(2006, 2005), `2006-2007 (efecto)` = efecto(2007, 2006)), 3))

# %% pesos
# ¿Qué pondera la regresión con efectos fijos (TWFE)? Pesos de cada condado-año tratado
p <- read.csv(paste0(url, "salario_minimo.csv")); p$tr <- as.numeric(p$first.treat > 0 & p$year >= p$first.treat)
pesos <- function(d) { r <- d$tr - ave(d$tr, d$countyreal) - ave(d$tr, d$year) + mean(d$tr)
  w <- (r / sum(r[d$tr == 1]))[d$tr == 1]
  c(twfe = sum(r * d$lemp) / sum(r * d$tr), negativos_pct = 100 * mean(w < 0), suma_negativos = sum(w[w < 0])) }
print(round(rbind(con_nunca_tratados = pesos(p), solo_alguna_vez_tratados = pesos(subset(p, first.treat > 0))), 3))

# %% escalonado
a <- reshape(p[, c("countyreal", "year", "lemp", "lpop", "first.treat")], idvar = c("countyreal", "lpop", "first.treat"), timevar = "year", direction = "wide")
n <- nrow(a); grupos <- c(2004, 2006, 2007)
att_gt <- function(g, t) {                          # grupo g en el año t contra los nunca tratados
  b <- if (t >= g) g - 1 else t - 1                 # base: último año sin tratar (o el año anterior, en placebos)
  i <- a$first.treat %in% c(0, g); G <- as.numeric(a$first.treat[i] == g)
  dY <- a[[paste0("lemp.", t)]][i] - a[[paste0("lemp.", b)]][i]; X <- as.matrix(a[i, "lpop", drop = FALSE])
  f <- pliegues(sum(i), 10); mu0 <- cruzar(dY, X, f, G == 0, cubico); e <- pmin(pmax(cruzar(G, X, f, aprendiz = cubico), 0.01), 0.95)
  w1 <- G / mean(G); w0 <- e * (1 - G) / (1 - e); w0 <- w0 / mean(w0); r <- dY - mu0; att <- mean((w1 - w0) * r)
  psi <- numeric(n); psi[i] <- n / sum(i) * (w1 * (r - mean(w1 * r)) - w0 * (r - mean(w0 * r)))
  list(att = att, psi = psi)                        # psi: contribución de cada condado, para sumar varianzas
}
set.seed(34); R <- list()
for (g in grupos) for (t in 2004:2007) R[[paste(g, t)]] <- c(list(g = g, e = t - g), att_gt(g, t))
agrega <- function(L) { w <- sapply(L, function(x) sum(a$first.treat == x$g)); w <- w / sum(w)   # pesa por tamaño del grupo
  c(efecto = sum(w * sapply(L, `[[`, "att")), se = sd(Reduce(`+`, Map(`*`, w, lapply(L, `[[`, "psi")))) / sqrt(n)) }
ev <- t(sapply(-3:3, function(k) agrega(Filter(function(x) x$e == k, R)))); rownames(ev) <- paste("e =", -3:3)
print(round(cbind(ev, ic_inf = ev[, 1] - 1.96 * ev[, 2], ic_sup = ev[, 1] + 1.96 * ev[, 2]), 3))
cat("Promedio de todos los efectos posteriores:", round(agrega(Filter(function(x) x$e >= 0, R)), 3), "\n")

# %% evento
x <- -3:3; li <- ev[, 1] - 1.96 * ev[, 2]; ls <- ev[, 1] + 1.96 * ev[, 2]; col <- ifelse(x < 0, "#7b8f8d", "#0f6b66")
plot(x, ev[, 1], pch = 19, col = col, ylim = range(li, ls), xlab = "Años desde el aumento del salario mínimo", ylab = "Efecto sobre log(empleo juvenil)")
segments(x, li, x, ls, col = col, lwd = 2); abline(h = 0); abline(v = -0.5, lty = 2, col = "#d98a00")

# %% rd
library(rdrobust)
s <- read.csv(paste0(url, "senado.csv"))
cov <- c("presdemvoteshlag1", "demvoteshlag1", "demvoteshlag2", "population", "dopen", "dmidterm", "dpresdem", "demwinprv1")
s <- s[complete.cases(s[, c("vote", "margin", cov)]), ]
Y <- s$vote; R <- s$margin; X <- as.matrix(s[, cov])
base <- rdrobust(Y, R)
h <- 2 * base$bws["h", 1]                          # entrenar cerca del corte
set.seed(33); f <- pliegues(length(Y), 10); w <- pmax(1 - abs(R) / h, 0)
eta <- numeric(length(Y))
for (k in 1:10) for (lado in c(TRUE, FALSE)) {     # un modelo a cada lado, sin usar R
  te <- f == k; tr <- !te & w > 0 & (R >= 0) == lado
  eta[te] <- eta[te] + bosque(X[tr, ], Y[tr], X[te, ], hoja = 5, w = w[tr]) / 2
}
fila <- function(m) c(efecto = m$coef["Conventional", 1], error_est = m$se["Conventional", 1],
                      ic_inf = m$ci["Robust", 1], ic_sup = m$ci["Robust", 2], h = m$bws["h", 1])
print(round(rbind(sin_covariables = fila(base), covariables_lineales = fila(rdrobust(Y, R, covs = X)),
                  ajuste_ML = fila(rdrobust(Y - eta, R))), 2))
cat("n =", length(Y), "\n")

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% robusto
set.seed(106); n <- 2e5
x <- runif(n, -2, 2); p <- plogis(0.6 * (x^2 - 1.3)); G <- rbinom(n, 1, p); dY <- G + x^2 + rnorm(n)   # ATT = 1
att <- function(mu, e) { w1 <- G / mean(G); w0 <- e * (1 - G) / (1 - e); w0 <- w0 / mean(w0); mean((w1 - w0) * (dY - mu)) }
mal <- rep(0, n); mal_e <- rep(mean(G), n)
print(round(c(ambas_bien = att(x^2, p), solo_tendencia_bien = att(x^2, mal_e), solo_propension_bien = att(mal, p),
              ambas_mal = att(mal, mal_e)), 3))

# %% rdsim
library(rdrobust); library(ranger)
una <- function(i, n = 1500) {
  set.seed(i); R <- runif(n, -1, 1); X <- matrix(rnorm(n * 4), n, dimnames = list(NULL, paste0("x", 1:4)))
  Y <- 0.5 * (R >= 0) + R + 2 * X[, 1]^2 + X[, 2] + rnorm(n, sd = 0.5)
  f <- sample(rep(1:5, length.out = n)); eta <- numeric(n)
  for (k in 1:5) { te <- f == k; m <- ranger(x = as.data.frame(X[!te, ]), y = Y[!te], num.trees = 200, mtry = 3)
    eta[te] <- predict(m, as.data.frame(X[te, ]))$predictions }
  g <- function(m) c(m$coef[1], m$se[1])
  c(g(rdrobust(Y, R)), g(rdrobust(Y, R, covs = X)), g(rdrobust(Y - eta, R))) }
r <- sapply(1:40, una)
print(round(data.frame(efecto_medio = rowMeans(r)[c(1, 3, 5)], error_est_medio = rowMeans(r)[c(2, 4, 6)],
                       row.names = c("sin covariables", "lineales", "ajuste ML")), 2))
