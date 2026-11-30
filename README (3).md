# ALCOVE en el mundo de categorías

Línea base de **ejemplares** para el TFM *Generative Schemas in LLMs? A project on category induction, episodic retrieval, and consolidation*.

[ALCOVE](https://doi.org/10.1037/0033-295X.99.1.22) (Kruschke, 1992) es un modelo de ejemplares que aprende por error y aprende a qué dimensiones atender. Aquí se entrena sobre **el mismo mundo sintético, los mismos registros y la misma corriente de datos** que el GPT del TFM, y se compara con un **observador bayesiano exacto**.

**Para qué sirve.** Es la hipótesis nula de "tener un esquema". Si un modelo de ejemplares, que no tiene variables latentes, consigue lo mismo que el GPT en una prueba, esa prueba no demuestra que el GPT haya aprendido un esquema.

---

## Índice

1. [Resultados en una frase](#1-resultados-en-una-frase)
2. [Qué entendemos por esquema](#2-qué-entendemos-por-esquema)
3. [El mundo](#3-el-mundo)
4. [El modelo](#4-el-modelo)
5. [Resultados](#5-resultados)
6. [Qué está demostrado y qué no](#6-qué-está-demostrado-y-qué-no)
7. [Estructura del repositorio](#7-estructura-del-repositorio)
8. [Instalación y uso](#8-instalación-y-uso)
9. [Relación con el repositorio del GPT](#9-relación-con-el-repositorio-del-gpt)
10. [Referencias](#10-referencias)

---

## 1. Resultados en una frase

| # | Resultado | Sección |
|---|---|---|
| 1 | ALCOVE queda **casi en el óptimo bayesiano en todos los campos**, incluidas las consecuencias de actuar (Y1, Y2): KL total 0,005 | [5.2](#52-alcove-frente-al-óptimo-bayesiano) |
| 2 | Reproduce la relación F3–F4 que un prototipo no capta: **G₃₄ = 0,668** (exacto 0,64) | [5.1](#51-la-atención-aprendida) |
| 3 | La **atención aprendida** recupera exactamente las variables relevantes de cada campo, sin que nadie se las indique | [5.1](#51-la-atención-aprendida) |
| 4 | **Recuerda individuos**: en objetos conocidos predice F3 y F6 *mejor* que el óptimo de la categoría | [5.2](#52-alcove-frente-al-óptimo-bayesiano) |
| 5 | Comparado con el GPT (datos de su README), está **13 veces más cerca del óptimo**; la diferencia se concentra en F5, Y1 e Y2 | [5.4](#54-comparación-con-el-gpt) |
| 6 | En el **test composicional** fracasa: 0,56 frente al 0,82 de un modelo con causa latente. Es la primera prueba que **separa esquema de ejemplares** | [5.5](#55-test-composicional-f4--f5) |

**Conclusión:** las medidas de inducción en distribución (KL, G₃₄) no bastan para afirmar que un modelo tiene un esquema. Hace falta una prueba que exija combinar relaciones aprendidas por separado.

---

## 2. Qué entendemos por esquema

Un **esquema generativo** de una categoría permite predecir propiedades ocultas, prever las consecuencias de actuar, generar miembros plausibles y recordar individuos sin normalizarlos. Además, es **reutilizable**: lo aprendido en unas experiencias sirve para otras.

Tres hipótesis sobre lo que aprende un sistema, escritas como modelos de las propiedades `x` de un miembro de la categoría `c`:

| Hipótesis | Modelo | Qué puede representar |
|---|---|---|
| **Prototipo** | q(x \| c) = ∏ᵢ q(xᵢ \| c) | Solo la frecuencia de cada propiedad. No ve relaciones: G₃₄ = 0 |
| **Ejemplares** | q(xₖ \| c, x_O) ∝ Σⱼ K(x_O, hⱼ) · [hⱼₖ = 1] | Casos guardados comparados por semejanza. En el límite, una tabla de frecuencias condicionadas |
| **Esquema con causa latente** | q(x \| c) = Σ_z π(z \| c) ∏ᵢ q(xᵢ \| c, z) | Una variable oculta `z` que se **reutiliza** para todas las propiedades y para las consecuencias de actuar |

**Definición operativa:** un sistema tiene un esquema si se comporta como el tercer modelo y no como una tabla. En particular, si puede **combinar relaciones que solo ha visto por separado**, porque las vincula a través de la causa latente.

---

## 3. El mundo

Copia exacta del mundo del repositorio del GPT (sección 4 del documento del TFM). `⊕` es XOR.

```
Categoría c = (u, v): 4 categorías        Subtipo oculto z ~ Bernoulli(1/2)
Desviaciones estables nᵢ ~ Bernoulli(0,1) Despistes de cada encuentro νᵢ ~ Bernoulli(0,1)

F1 = u ⊕ n1        F2 = v ⊕ n2                          diagnósticas
F3 = z ⊕ n3        F4 = u ⊕ z ⊕ n4    F5 = v ⊕ z ⊕ n5     relacionales
F6 ~ Bernoulli(1/2)                                     irrelevante
Y1 = u ⊕ z ⊕ a ⊕ ν1     Y2 = v ⊕ Y1 ⊕ ν2                consecuencias de la acción a
```

- **F3, F4 y F5 valen 1 al 50 % en todas las categorías**, así que un prototipo no dice nada sobre ellas.
- Su **relación** sí informa: P(F4 = u ⊕ F3 | c, F3) = (1 − η)² + η² = **0,82**. La medida resumen es G₃₄ = ¼ Σ_c (−1)ᵘ [q(F4=1 | c, F3=1) − q(F4=1 | c, F3=0)], que vale **0,64** en el mundo y 0 para un prototipo.
- Para predecir **Y1** hay que **inferir z** desde F3–F5 y combinarlo con u y la acción.
- Las desviaciones `n` son **estables** (propias del individuo) y los despistes `ν` **no**.

Cada experiencia es un registro de 21 tokens con valores ocultos (`?`, probabilidad 0,3 por propiedad):

```
CAT MIP F1 1 F2 0 F3 ? F4 1 F5 0 F6 1 ACT 0 Y1 1 Y2 0 END
```

Solo cuentan en la pérdida los valores de F1–F6, Y1 e Y2, y cada uno se predice a partir de lo que va **antes** en el registro.

---

## 4. El modelo

### ALCOVE adaptado ([`alcove/model.py`](alcove/model.py))

- **Nodos ocultos = ejemplares:** 4 registros guardados por objeto de entrenamiento, tal como se vivieron (4.000 nodos).
- **Activación** del nodo `j` para predecir el campo `t` (regla multiplicativa de Medin y Schaffer):

  a_tj = exp( −c · Σ_{d<t} α_td · [q_d ≠ h_jd] )   (solo dimensiones observadas en los dos)

- **Salida:** q(x_t = k) = softmax_k( φ · Σⱼ w_tkj · a_tj )
- **Se aprenden** los pesos de asociación `w` y la atención `α ≥ 0` (una por tarea y dimensión), por descenso de gradiente.

### Diferencias con el artículo, para comparar con el GPT en igualdad de condiciones

| Original (Kruschke, 1992) | Aquí | Motivo |
|---|---|---|
| Error cuadrático con "maestro humilde" | **Entropía cruzada** | Salidas calibradas, comparables con Bayes en KL |
| Una tarea de clasificación | **Una tarea por campo** (F1…F6, Y1, Y2), cada una con su atención | El GPT predice todos los campos |
| Todas las dimensiones | **Solo las anteriores al campo** | Misma causalidad que el GPT |
| — | El `?` no cuenta en la distancia | Las dimensiones ausentes se colapsan, como en el artículo |

**Parámetros** ([`alcove/config.py`](alcove/config.py)): c = 6,5 · φ = 1 · λ_w = 0,01 · λ_α = 0,05 · 3.000 pasos · lotes de 64.

### Observador bayesiano ([`alcove/bayes.py`](alcove/bayes.py))

Enumera las 8 hipótesis (u, v, z), las pondera por la verosimilitud de lo observado antes de cada campo y predice promediando sobre el posterior. Es la **mejor predicción posible para un objeto nuevo**. Se mide la distancia de cada modelo a ese óptimo con la **KL(Bayes ‖ modelo)**, que compara probabilidades y no depende de los valores sorteados.

---

## 5. Resultados

Todo con `world_seed=0`, `seed=0` y `memory_seed=1`, en CPU. **Una sola semilla.**

### 5.1 La atención aprendida

`python -m alcove.train` · atención inicial 0,1 en todas las dimensiones · `·` = dimensión posterior al campo

| Tarea | CAT | F1 | F2 | F3 | F4 | F5 | F6 | ACT | Y1 |
|---|---|---|---|---|---|---|---|---|---|
| F1 | 0,26 | · | · | · | · | · | · | · | · |
| F2 | 0,27 | 0,01 | · | · | · | · | · | · | · |
| F3 | 0,28 | 0,17 | 0,13 | · | · | · | · | · | · |
| F4 | **0,35** | 0,05 | 0,00 | **0,34** | · | · | · | · | · |
| F5 | **0,36** | 0,00 | 0,00 | **0,28** | **0,28** | · | · | · | · |
| F6 | 0,22 | 0,14 | 0,15 | 0,17 | 0,15 | 0,14 | · | · | · |
| Y1 | **0,45** | 0,00 | 0,00 | **0,32** | **0,21** | **0,34** | 0,00 | **0,54** | · |
| Y2 | **0,37** | 0,00 | 0,00 | 0,03 | 0,02 | 0,00 | 0,00 | 0,03 | **0,38** |

Cada fila coincide con las ecuaciones del mundo: F4 necesita u (CAT) y evidencia sobre z (F3); Y1 necesita u, toda la evidencia sobre z y la acción; Y2 solo v (CAT) e Y1.

**G₃₄ de ALCOVE** (consultando el modelo con F1 y F2 ocultos):

| Categoría | (u, v) | q(F4=1 \| F3=1) | q(F4=1 \| F3=0) | Exacto |
|---|---|---|---|---|
| KAV | (0, 1) | 0,836 | 0,121 | 0,82 / 0,18 |
| MIP | (1, 0) | 0,135 | 0,828 | 0,18 / 0,82 |
| RUD | (0, 0) | 0,816 | 0,203 | 0,82 / 0,18 |
| ZET | (1, 1) | 0,140 | 0,791 | 0,18 / 0,82 |
| **G₃₄** | | **0,668** | | **0,64** |

### 5.2 ALCOVE frente al óptimo bayesiano

`python -m experiments.compare_bayes` · 2.000 ejemplos por conjunto · pérdida en nats · exceso = ALCOVE − Bayes

| Campo | Entrenamiento: exceso | KL | Prueba (objetos nuevos): exceso | KL |
|---|---|---|---|---|
| F1 | +0,001 | 0,0015 | +0,005 | 0,0016 |
| F2 | −0,001 | 0,0004 | −0,000 | 0,0004 |
| F3 | **−0,012** | 0,0112 | +0,005 | 0,0106 |
| F4 | −0,000 | 0,0058 | −0,007 | 0,0059 |
| F5 | −0,001 | 0,0022 | +0,007 | 0,0022 |
| F6 | **−0,006** | 0,0071 | +0,001 | 0,0078 |
| Y1 | +0,009 | 0,0074 | +0,009 | 0,0076 |
| Y2 | +0,003 | 0,0016 | +0,001 | 0,0015 |

- **Casi óptimo en todo**, incluidos Y1 e Y2 y en objetos nunca vistos.
- **"Mejor que Bayes" en F3 y F6 en objetos de entrenamiento.** No es una contradicción: Bayes es óptimo para un objeto *nuevo*, pero F6 y las desviaciones n₃ son fijos para cada objeto. ALCOVE guarda registros de esos objetos y **los reconoce**: recuerda al individuo. En objetos de prueba la ventaja desaparece. Es la tensión del objetivo B del TFM: la mejor predicción para la categoría no es el mejor recuerdo del individuo.

### 5.3 Curvas de aprendizaje y ablaciones

`python -m experiments.curves` · cada variante cambia un solo parámetro

![Curvas de aprendizaje por campo](figuras/paso6_curvas.png)

| Variante (3.000 pasos, prueba) | F4 | F5 | Y1 | Y2 |
|---|---|---|---|---|
| ALCOVE | 0,549 | 0,515 | **0,409** | **0,356** |
| Sin aprender atención (λ_α = 0) | 0,555 | 0,517 | 0,480 | 0,395 |
| 1 registro por objeto | 0,548 | 0,511 | 0,439 | 0,356 |
| *Bayes (óptimo)* | *0,548* | *0,505* | *0,403* | *0,357* |

1. **Orden de adquisición:** F1–F2 → F4, F5, Y2 → **Y1 el último**. Es el mismo orden que describe el README del GPT. Lo impone la estructura del mundo: Y1 es lo que más evidencia necesita combinar.
2. **La atención resuelve Y1 e Y2.** Sin ella, Y1 se queda en 0,48, como el tipo II de Shepard, Hovland y Jenkins en Kruschke.
3. **La memoria importa para Y1, no para las propiedades**, porque los resultados dependen de la acción y del ruido de cada encuentro.

### 5.4 Comparación con el GPT

`python -m experiments.compare_gpt`

> ⚠️ **Comparación aproximada.** Los números del GPT se han copiado del README de su repositorio ([`experiments/gpt_readme.py`](experiments/gpt_readme.py)); el código que los produjo no está localizado y se evaluaron en otro conjunto de 2.000 ejemplos. Por eso se compara la **distancia de cada modelo a su propio óptimo**.

![ALCOVE frente al GPT](figuras/paso7_alcove_vs_gpt.png)

KL(Bayes ‖ modelo) en objetos de prueba:

| Campo | GPT 3.000 | GPT 12.000 | ALCOVE 3.000 | GPT 3.000 / ALCOVE |
|---|---|---|---|---|
| F1 | 0,0005 | 0,0004 | 0,0016 | 0,3× |
| F2 | 0,0007 | 0,0005 | 0,0004 | 1,9× |
| F3 | 0,0032 | 0,0037 | 0,0106 | 0,3× |
| F4 | 0,0032 | 0,0029 | 0,0059 | 0,5× |
| F5 | 0,0550 | 0,0304 | 0,0022 | **24,8×** |
| F6 | 0,0012 | 0,0005 | 0,0078 | 0,2× |
| Y1 | 0,1155 | 0,0884 | 0,0076 | **15,1×** |
| Y2 | 0,2194 | 0,0978 | 0,0015 | **144,5×** |
| **Total** | 0,0613 | 0,0344 | **0,0047** | **13,1×** |

- **F1–F4 y F6:** empate o ventaja del GPT. ALCOVE paga ahí su memoria de individuos.
- **F5, Y1, Y2:** el GPT queda entre 15 y 145 veces más lejos del óptimo. Los tres exigen combinar evidencia sobre z.
- **Mesetas:** el GPT se estanca (exceso ≈ 0,07 a 3.000 pasos y ≈ 0,04 a 12.000); ALCOVE baja de forma continua.

**Conclusión:** la información para predecir Y1 está en los datos, porque ALCOVE la extrae. La dificultad del GPT es de aprendizaje o de representación (paridades con SGD o falta de profundidad), no de información.

### 5.5 Test composicional F4 → F5

`python -m experiments.compositional` · guía del TFM, Apéndice F.3

Como F4 = u ⊕ z ⊕ n4 y F5 = v ⊕ z ⊕ n5, se cumple **P(F5 = F4 ⊕ u ⊕ v | c, F4) = 0,82**.

- **Entrenamiento:** F4 y F5 **nunca se observan en el mismo registro**. Se aprenden F3–F4 y F3–F5 por separado.
- **Prueba:** F3 oculto, F4 y F5 visibles; se predice F5.
- No se elimina ningún objeto ni perfil, así que el mundo es el mismo y **no hay sesgo de selección** (Apéndice F.4).

Medidas: P(relación) = probabilidad media de F4 ⊕ u ⊕ v · G₄₅ = ¼ Σ_c (−1)^(u⊕v) [q(F5=1 | c, F4=1) − q(F5=1 | c, F4=0)] · KL en F5.

| | P(relación) | G₄₅ | KL F5 |
|---|---|---|---|
| Bayes (lo que haría un esquema con z) | 0,820 | 0,640 | 0,0000 |
| Sin composición (siempre 0,5) | 0,500 | 0,000 | 0,2218 |
| ALCOVE, estándar (F4 y F5 a veces juntos) | 0,826 | 0,651 | 0,0027 |
| **ALCOVE, composicional (nunca juntos)** | **0,564** | **0,128** | **0,1505** |

| Atención para predecir F5 | CAT | F1 | F2 | F3 | F4 |
|---|---|---|---|---|---|
| Estándar | 0,36 | 0,00 | 0,00 | 0,28 | **0,28** |
| Composicional | 0,34 | 0,03 | 0,00 | 0,33 | **0,10** |

- Con F4 y F5 vistos juntos, ALCOVE **memoriza** la relación y acierta.
- Con las relaciones por separado, **casi no compone** (0,56, cerca del 0,50 de ignorar F4) y deja de atender a F4.
- El poco que compone (+0,06) viene de varios registros del **mismo objeto**, que se conectan a través de F3: memoria de individuos, no estructura.

Es la Figura 3 de Kruschke: la relación F4–F5 es una "diagonal" que la atención, que solo reescala ejes, no puede construir si no la ha visto. Un modelo con causa latente sí puede: infiere z desde F4 y predice F5 desde z.

---

## 6. Qué está demostrado y qué no

**Demostrado** (en este mundo, con una semilla):

1. **Las métricas de inducción en distribución no distinguen esquema de ejemplares.** Un modelo de ejemplares con atención alcanza el óptimo en F4, G₃₄, Y1 e Y2.
2. **La información para las consecuencias de actuar está en los datos.**
3. **Un modelo de ejemplares recuerda individuos**, y en objetos conocidos supera al óptimo de la categoría.
4. **El test composicional separa las dos hipótesis.**

**Pendiente:**

- Aplicar el test composicional al **GPT**: es la predicción clave.
- **Varias semillas** y asignaciones de nombres.
- **Reproducir** los números del GPT: su código no está localizado.
- Validar con el tutor el supuesto de identificabilidad del test (Apéndice F.5) y las variantes que cierren las vías indirectas (a través de Y1 y de registros del mismo objeto).

**Qué se esperaría de un esquema:**

| Prueba | Prototipo | Ejemplares (ALCOVE) | Esquema con causa latente |
|---|---|---|---|
| G₃₄ en distribución | ≈ 0 | ≈ 0,64 (*0,668*) | ≈ 0,64 |
| KL en Y1, Y2 | alta | baja (*0,008; 0,002*) | baja |
| Composición F4 → F5 | 0,50 | ≈ 0,5 (*0,564*) | ≈ 0,82 |
| Sonda de z en la representación | no | no existe z | decodificable linealmente |
| Intervención sobre u | — | — | invierte F4 e Y1; no cambia F5, F6, Y2 \| Y1 |
| Con pocos datos | — | necesita cubrir las regiones | regla compartida: aprende con menos |

*En cursiva, lo medido con ALCOVE.* Solo las cuatro últimas filas separan esquema de ejemplares.

---

## 7. Estructura del repositorio

```
alcove/
  config.py         WorldConfig, DataConfig (copias) y AlcoveConfig
  world.py          el mundo (copia del repositorio del GPT, con el arreglo de rng)
  tokenizer.py      tokenizador (copia)
  records.py        formato de registro y máscara de la ecuación 20 (copia)
  dataset.py        separación por objeto, máscaras, lotes (copia)
  model.py          el modelo ALCOVE y la memoria de ejemplares
  train.py          entrenamiento y evaluación por campo
  bayes.py          observador bayesiano exacto
  compositional.py  máscaras y métricas del test composicional
experiments/
  compare_bayes.py  paso 5: ALCOVE frente a Bayes
  curves.py         paso 6: curvas de aprendizaje y ablaciones
  gpt_readme.py     resultados del GPT copiados de su README
  compare_gpt.py    paso 7: ALCOVE frente al GPT
  compositional.py  paso 8: test composicional F4 -> F5
tools/
  huella.py         huella del mundo, para comprobar que coincide con el del GPT
tests/              un archivo de tests por módulo
figuras/            figuras definitivas
runs/               resultados generados (no se sube a git)
```

---

## 8. Instalación y uso

Python 3.10 o superior. Todos los comandos, **desde la raíz del repositorio**.

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Linux/macOS:           source .venv/bin/activate
pip install -r requirements.txt
```

| Comando | Qué hace | Tiempo (CPU) |
|---|---|---|
| `python -m pytest -q` | tests | ~10 s |
| `python -m alcove.model` | ejemplo de activaciones con 4 ejemplares | < 1 s |
| `python -m alcove.bayes` | ejemplos del observador bayesiano (el 0,82) | < 1 s |
| `python -m alcove.train` | entrena ALCOVE y muestra la atención | ~1 min |
| `python -m experiments.compare_bayes` | tabla 5.2 | ~1 min |
| `python -m experiments.curves` | figura y tabla 5.3 | ~2 min |
| `python -m experiments.compare_gpt` | figura y tabla 5.4 | ~1 min |
| `python -m experiments.compositional` | tablas 5.5 | ~1,5 min |
| `python tools/huella.py alcove` | huella del mundo | < 1 s |

Cada experimento guarda sus resultados en `runs/` (JSON y figuras).

---

## 9. Relación con el repositorio del GPT

Los módulos `world.py`, `tokenizer.py`, `records.py` y `dataset.py` son **copias** de los del repositorio del GPT, solo con los imports cambiados (`minigpt` → `alcove`) y un arreglo: `World.sample_encounter` no recibía el argumento `rng` que usa `get_batch`.

Para comprobar que los dos repositorios usan **exactamente el mismo mundo**, ejecuta la huella en ambos y compara:

```bash
python tools/huella.py alcove                          # aquí
python ../alcove-categorias/tools/huella.py minigpt    # desde la raíz del repositorio del GPT
```

Las líneas `nombres`, `objetos`, `lote` y `HUELLA` deben coincidir.

---

## 10. Referencias

- Barak, B. et al. (2022). Hidden progress in deep learning: SGD learns parities near the computational limit. *NeurIPS*.
- Kruschke, J. K. (1992). ALCOVE: An exemplar-based connectionist model of category learning. *Psychological Review*, 99(1), 22–44.
- Medin, D. L. y Schaffer, M. M. (1978). Context theory of classification learning. *Psychological Review*, 85(3), 207–238.
- Murphy, G. L. (2002). *The Big Book of Concepts*. MIT Press.
- Nosofsky, R. M. (1986). Attention, similarity, and the identification–categorization relationship. *Journal of Experimental Psychology: General*, 115(1), 39–57.
- Shepard, R. N., Hovland, C. I. y Jenkins, H. M. (1961). Learning and memorization of classifications. *Psychological Monographs*, 75(13).
- Spens, E. y Burgess, N. (2026). Hippocampo-neocortical interaction as compressive retrieval-augmented generation. *Nature Communications*, 17, 7971.
- Guía conceptual del TFM: *From learned categories to generative schemas* (28 oct. 2026), Apéndice F.
