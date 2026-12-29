# Tema 5.1. Código completo, en el orden del libro.

# %% datos
library(grf)
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
j <- read.csv(paste0(url, "job_corps.csv"))
Y <- j$earny4; D <- j$assignment; X <- j[, 8:ncol(j)]; n <- nrow(j)
e <- ave(D, X$female)                               # propensión del sorteo (distinta por sexo, ver 3.5)
set.seed(92); f <- sample(rep(1:5, length.out = n))
cf  <- causal_forest(X, Y, D, W.hat = e, clusters = f, num.trees = 2000, seed = 92)
S   <- predict(cf)$predictions                      # beneficio: CATE, sin haber visto a la persona
m0  <- cf$Y.hat - e * S                             # necesidad: salario predicho SIN el programa
psi <- get_scores(cf)                               # puntajes AIPW, para evaluar
cat("Salario semanal predicho sin programa, cuantiles 10, 50 y 90%:", round(quantile(m0, c(.1, .5, .9))), "\n")
cat("Correlación entre necesidad (-salario) y beneficio (CATE):", round(cor(-m0, S), 2), "\n")

# %% reglas
top <- function(s, q = 0.3) rank(-s, ties.method = "first") <= q * n
fila <- function(r) c(efecto = mean(psi[r]), se = sd(psi[r]) / sqrt(sum(r)), salario_sin_prog = mean(m0[r]),
                      pct_mujer = 100 * mean(X$female[r]), pct_20_o_mas = 100 * mean(X$age[r] >= 20))
set.seed(93)
reglas <- list(mayor_necesidad = top(-m0), mayor_beneficio = top(S), promedio_de_rangos = top(rank(-m0) + rank(S)), azar = top(runif(n)))
print(round(t(sapply(reglas, fila)), 1))

# %% costo
tab <- t(sapply(c(0, 10, 20, 30, 40), function(k) {
  g <- psi - k; r <- S > k                          # g: beneficio neto; r: tratar si el CATE supera el costo
  d <- r * g - g                                    # regla menos "tratar a todos"
  c(costo = k, pct_tratado = 100 * mean(r), todos = mean(g), regla = mean(r * g), diferencia = mean(d), se_dif = sd(d) / sqrt(n)) }))
print(round(tab, 1))

# %% bienestar
fila2 <- function(eta) { w <- (mean(m0) / m0)^eta; r <- top(w * S)       # peso social de un dólar
  c(eta = eta, peso_p10 = quantile(w, .9, names = FALSE), peso_p90 = quantile(w, .1, names = FALSE), fila(r)[c(1:4)]) }
print(round(t(sapply(c(0, 1, 2, 4), fila2)), 1))

# %% graf
q <- (1:n) / n; curva <- function(s, k) cumsum((psi - k)[order(-s)]) / n
plot(q, curva(S, 15), type = "l", lwd = 2, col = "#0f6b66", xlab = "Fracción de jóvenes con oferta", ylab = "Ganancia neta por joven (dólares por semana)")
lines(q, curva(-m0, 15), lwd = 2, col = "#c2452d"); segments(0, 0, 1, mean(psi) - 15, lty = 2, col = "#d98a00", lwd = 2); abline(h = 0)
legend("topleft", c("por beneficio", "por necesidad", "al azar"), col = c("#0f6b66", "#c2452d", "#d98a00"), lwd = 2, lty = c(1, 1, 2), bty = "n")

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% razon
set.seed(120); n <- 20000; x <- runif(n); tau <- 5 + 10 * x; costo <- 20 + 180 * x^2      # quien más gana cuesta mucho más
presupuesto <- 0.2 * sum(costo)
gasta <- function(prioridad) { o <- order(-prioridad); s <- cumsum(costo[o]) <= presupuesto
  c(personas = sum(s), efecto_por_persona = mean(tau[o][s]), efecto_total = sum(tau[o][s])) }
print(round(rbind(por_efecto = gasta(tau), por_efecto_sobre_costo = gasta(tau / costo), azar = gasta(runif(n))), 1))

# %% ruido
set.seed(121); n <- 1e5; tau <- rnorm(n, 20, 10)                  # efectos verdaderos; costo 15
f <- function(s) { h <- tau + rnorm(n, 0, s); mean((h > 15) * (tau - 15)) }                 # CATE estimado con error s
print(round(data.frame(error_del_CATE = c(0, 5, 10, 20, 40), regla = sapply(c(0, 5, 10, 20, 40), f), todos = mean(tau - 15)), 2), row.names = FALSE)
