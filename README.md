# Evaluación de Impacto con Machine Learning

Libro virtual del curso, hecho con [Quarto](https://quarto.org).

| Módulo | A cargo de |
|---|---|
| 1. Fundamentos de la evaluación causal y Machine Learning | Alejandro Sarasti Sierra |
| 2. Machine Learning para fortalecer la estimación causal | Ana María Patrón Piñerez |
| 3. Comprendiendo para quiénes funcionan las intervenciones | Ana María Patrón Piñerez |
| 4. Construcción de contrafactuales y tratamiento de datos complejos | Alejandro Sarasti Sierra |
| 5. De la evaluación a la toma de decisiones | Ana María Patrón Piñerez y Alejandro Sarasti Sierra |

## Publicar por primera vez

1. Sube estos archivos a la rama `main` de un repositorio, incluida la carpeta oculta `.github`.
2. En el repositorio, entra a Settings > Pages y en Source elige **GitHub Actions**.
3. En la pestaña Actions, abre "Publicar libro" y ejecútalo con "Run workflow".

Desde ahí, cada cambio en `main` vuelve a publicar el libro.

## Editar

- Desde GitHub: abre el archivo del tema, por ejemplo `modulo-2/2-dml.qmd`, y usa el lápiz.
- En tu computador: instala Quarto y corre `quarto preview`.

El formato de ecuaciones, recuadros, figuras y citas está en `guia-de-edicion.qmd`.

## Qué hay en cada carpeta

- `modulo-1` a `modulo-5`: el texto, un archivo por tema.
- `codigo/`: el código completo de cada tema en R y Python, y `figuras.py`, que genera las figuras.
- `datos/`: los datos que usan los ejemplos, con sus fuentes.
- `numerar.lua`: ajusta la numeración de ecuaciones y figuras al armar el libro. No hay que tocarlo.

El libro no ejecuta el código al publicarse. Las salidas que aparecen en los módulos 2 y 3 salen de correr los archivos de `codigo/`. Si cambias un ejemplo, vuelve a correrlo y pega la salida nueva.
