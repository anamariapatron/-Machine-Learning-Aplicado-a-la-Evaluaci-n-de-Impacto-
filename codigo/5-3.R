# Tema 5.3. Código completo, en el orden del libro.

# %% exacto
# Todos los árboles de profundidad 2 a la vez. B[i, s] = 1 si la persona i cumple la pregunta s ("variable <= corte")
preguntas <- function(X, m = 9) do.call(rbind, lapply(colnames(X), function(v) {
  t <- unique(quantile(X[, v], 1:m / (m + 1), names = FALSE)); t <- t[t < max(X[, v])]
  if (length(t)) data.frame(var = v, corte = t) }))
responde <- function(P, X) sapply(seq_len(nrow(P)), function(s) as.numeric(X[, P$var[s]] <= P$corte[s]))
arbol2 <- function(X, G, P = preguntas(X), minimo = 0.05 * nrow(X)) {
  B <- responde(P, X); si <- colSums(B * G); tot <- sum(G)
  M <- crossprod(B, B * G)                                 # M[r, s]: suma de G entre quienes cumplen r Y s
  N <- crossprod(B); ns <- diag(N); n <- nrow(X); k <- nrow(P)
  hoja <- function(g) pmax(g, 0)                           # en cada hoja se trata solo si la suma es positiva
  izq <- hoja(M) + hoja(si - M)                            # raíz r = sí, segunda pregunta s
  der <- hoja(matrix(si, k, k, byrow = TRUE) - M) + hoja(tot - si - matrix(si, k, k, byrow = TRUE) + M)
  izq[pmin(N, ns - N) < minimo] <- -Inf; nd <- matrix(ns, k, k, byrow = TRUE) - N
  der[pmin(nd, n - ns - nd) < minimo] <- -Inf
  izq <- cbind(izq, hoja(si)); der <- cbind(der, hoja(tot - si))        # última columna: no volver a preguntar
  v <- apply(izq, 1, max) + apply(der, 1, max); v[pmin(ns, n - ns) < minimo] <- -Inf
  r <- which.max(v); a <- list(P = P, r = r, i = which.max(izq[r, ]), d = which.max(der[r, ]), k = k)
  B1 <- cbind(B, 1); h <- 4 - 2 * B1[, r] - ifelse(B1[, r] == 1, B1[, a$i], B1[, a$d])     # hoja 1 a 4
  a$trata <- sapply(1:4, function(q) sum(G[h == q]) > 0); a$n <- tabulate(h, 4); a$media <- sapply(1:4, function(q) mean(G[h == q])); a
}
decide <- function(a, X) { B1 <- cbind(responde(a$P, X), 1)
  a$trata[4 - 2 * B1[, a$r] - ifelse(B1[, a$r] == 1, B1[, a$i], B1[, a$d])] }
muestra <- function(a) { q <- function(s) if (s > a$k) "(sin pregunta)" else paste0("¿", a$P$var[s], " <= ", round(a$P$corte[s], 1), "?")
  h <- function(k) if (a$n[k] == 0) "" else sprintf("%-10s (n = %d, ganancia media %.1f)", ifelse(a$trata[k], "OFRECER", "no ofrecer"), a$n[k], a$media[k])
  cat(q(a$r), "\n  sí ->", q(a$i), "\n        sí ->", h(1), "\n        no ->", h(2), "\n  no ->", q(a$d), "\n        sí ->", h(3), "\n        no ->", h(4), "\n") }

# %% xor
set.seed(96); n <- 4000
X <- matrix(runif(n * 5, -1, 1), n, dimnames = list(NULL, paste0("x", 1:5)))
tau <- ifelse(X[, 1] * X[, 2] > 0, 1, -1)                  # ayuda si x1 y x2 tienen el mismo signo; si no, perjudica
D <- rbinom(n, 1, 0.5); G <- 2 * (2 * D - 1) * (tau * D + rnorm(n))
library(rpart)
voraz <- rpart(G ~ ., data.frame(X), control = rpart.control(maxdepth = 2, cp = 0, minbucket = 200))
a <- arbol2(X, G); muestra(a)
cat("Ganancia real por persona. Óptima: 0.5  Árbol voraz:", round(mean((predict(voraz) > 0) * tau), 2), "  Árbol exacto:", round(mean(decide(a, X) * tau), 2), "\n")

# %% puntajes
library(grf)
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
j <- read.csv(paste0(url, "job_corps.csv")); Y <- j$earny4; D <- j$assignment; n <- nrow(j)
X <- as.matrix(j[, 8:ncol(j)]); e <- ave(D, X[, "female"])
puntajes <- function(i, seed = 97, ...) {                  # puntajes AIPW netos usando solo las filas i
  cf <- causal_forest(X[i, ], Y[i], D[i], W.hat = e[i], num.trees = 1000, seed = seed, ...); list(G = get_scores(cf) - 15, cf = cf) }
set.seed(97); f <- sample(rep(1:5, length.out = n))
G <- puntajes(1:n, clusters = f)$G

# %% arbol
a <- arbol2(X, G); muestra(a)

# %% paquete
library(policytree)
pt <- policy_tree(X, cbind(no_ofrecer = 0, ofrecer = G), depth = 2, split.step = 10, min.node.size = 460); print(pt)
cat("Coincide con el nuestro en el", round(100 * mean((predict(pt, X) == 2) == decide(a, X))), "% de los jóvenes\n")

# %% evaluar
P2 <- plug <- P2s <- logical(n); sens <- c("female", "white", "black", "hispanic", "english")
for (k in 1:5) { tr <- which(f != k); te <- which(f == k)
  h <- puntajes(tr, seed = 97 + k)                         # todo se aprende sin mirar el pliegue k
  P2[te]  <- decide(arbol2(X[tr, ], h$G), X[te, ])
  Xs <- X[, !(colnames(X) %in% sens)]; P2s[te] <- decide(arbol2(Xs[tr, ], h$G), Xs[te, ])
  plug[te] <- predict(h$cf, X[te, ])$predictions > 15 }
valor <- function(p) { d <- p * G - G; c(pct_tratado = 100 * mean(p), ganancia = mean(p * G), se = sd(p * G) / sqrt(n), vs_todos = mean(d), se_dif = sd(d) / sqrt(n)) }
print(round(rbind(todos = valor(rep(1, n)), `árbol, en su propia muestra` = valor(decide(a, X)), `árbol, evaluado fuera` = valor(P2),
                  `árbol sin sexo ni etnia` = valor(P2s), `bosque: CATE > costo` = valor(plug)), 2))

# %% repetir
set.seed(99); P <- preguntas(X)
r <- t(replicate(50, { f <- sample(rep(1:5, length.out = n)); p <- logical(n)       # otra partición cada vez
  for (k in 1:5) { tr <- f != k; p[!tr] <- decide(arbol2(X[tr, ], G[tr], P), X[!tr, ]) }
  c(ganancia = mean(p * G), vs_todos = mean(p * G - G)) }))
print(round(apply(r, 2, quantile, c(0, .1, .5, .9, 1)), 1))

# %% estabilidad
set.seed(98); P <- preguntas(X)
raiz <- replicate(200, { i <- sample(n, replace = TRUE); a <- arbol2(X[i, ], G[i], P); c(P$var[a$r], paste(sort(unique(c(P$var, "-")[pmin(c(a$r, a$i, a$d), nrow(P) + 1)])), collapse = " ")) })
cat("Primera pregunta en 200 remuestreos (%):\n"); print(head(sort(round(100 * table(raiz[1, ]) / 200), decreasing = TRUE), 6))
usa <- sapply(colnames(X), function(v) mean(grepl(paste0("\\b", v, "\\b"), raiz[2, ])))
cat("Variables que aparecen en algún lugar del árbol (%):\n"); print(round(100 * sort(usa, decreasing = TRUE)[1:6]))

# ----------------------------------------------------------------------
# SOLUCIONES DE LOS EJERCICIOS (cada una parte de cero)
# ----------------------------------------------------------------------

# %% costos
library(policytree)
url <- "https://raw.githubusercontent.com/anamariapatron/-Machine-Learning-Aplicado-a-la-Evaluaci-n-de-Impacto-/main/datos/"
j <- read.csv(paste0(url, "job_corps.csv")); Y <- j$earny4; D <- j$assignment; X <- as.matrix(j[, 8:ncol(j)]); e <- ave(D, X[, "female"])
m1 <- predict(lm(Y ~ ., data.frame(X, Y), subset = D == 1), data.frame(X)); m0 <- predict(lm(Y ~ ., data.frame(X, Y), subset = D == 0), data.frame(X))
G <- m1 - m0 + D * (Y - m1) / e - (1 - D) * (Y - m0) / (1 - e)                 # AIPW con regresiones: rápido, y válido por el sorteo
for (k in c(0, 15, 30)) { a <- policy_tree(X, cbind(0, G - k), depth = 2, split.step = 10, min.node.size = 460); p <- predict(a, X) == 2
  cat("Costo", k, ": se ofrece al", round(100 * mean(p)), "%. Preguntas:", unique(unlist(lapply(a$nodes, function(z) if (!z$is_leaf) colnames(X)[z$split_variable]))), "\n") }

# %% brazos
set.seed(124); n <- 6000; X <- matrix(runif(n * 4, -1, 1), n); W <- sample(0:2, n, TRUE)      # 0: nada, 1: capacitación, 2: subsidio
efecto <- cbind(0, 2 * X[, 1], ifelse(X[, 2] > 0, 1, -1)); Y <- X[, 3] + efecto[cbind(1:n, W + 1)] + rnorm(n)
G <- sapply(0:2, function(w) (W == w) * Y * 3)                                 # puntaje IPW de cada opción, con probabilidad 1/3
a <- policy_tree(X, G, depth = 2, split.step = 20); p <- predict(a, X)
real <- function(p) mean(efecto[cbind(1:n, p)])
print(round(c(todos_capacitacion = real(rep(2, n)), todos_subsidio = real(rep(3, n)), arbol = real(p), optimo = mean(apply(efecto, 1, max))), 2))
cat("Personas por opción (nada, capacitación, subsidio):", tabulate(p, 3), "\n")
