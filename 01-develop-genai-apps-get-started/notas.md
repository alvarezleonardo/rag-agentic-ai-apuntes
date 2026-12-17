# 01 — Develop Generative AI Applications: Get Started

https://www.coursera.org/learn/develop-generative-ai-applications-get-started
3 modulos, ~10 hs. 3 labs (60 min c/u).

## Estructura

| Modulo | Hs | Lab | Estado |
|---|---|---|---|
| M1 Foundations of GenAI and Prompt Engineering | 4 | Practica de prompting, plantillas y LCEL (lab propio) | Apuntes y lab completos |
| M2 Introduction to LangChain in GenAI Applications | 3 | Build Smarter AI Apps: Empower LLMs with LangChain | En curso |
| M3 Build a GenAI Application with LangChain | 3 | Hands-on: Choosing the Right Model for Your Application | Pendiente |

- **M1:** que es GenAI y NLP, in-context learning, prompt engineering (basico y avanzado),
  PromptTemplates, encadenado con LCEL.
  - L0 Bienvenida · L1 (opcional) Intro a GenAI · L2 Prompt engineering y plantillas · L3 Resumen y evaluacion.
  - **Lab del M1:** [`labs/m1-prompt-templates/`](labs/m1-prompt-templates/README.md): lab propio (version resuelta y portable, `MODEL=fake` sin red) y notas en [M1 · Lab](#m1--lab--practica-de-prompting-plantillas-y-lcel).
- **M2:** componentes core de LangChain, chains y agentes, flujos complejos.
  - L1 Componentes principales y features avanzadas · L2 Resumen y evaluacion.
- **M3:** app web con Flask + LangChain, salida estructurada con `JsonOutputParser`,
  comparar modelos (Llama 3, Granite, Mixtral) y elegir segun el caso de uso.
  - L1 Flujo de desarrollo de apps GenAI · L2 Resumen y evaluacion · L3 Cierre del curso.

## Objetivos (al terminar)

1. Explicar los fundamentos de GenAI y LangChain: como prompt engineering e in-context learning
   mejoran las respuestas.
2. Usar prompt templates, chains y agents para apps modulares y sensibles al contexto.
3. Construir una web app GenAI con Flask que devuelva JSON estructurado (`JsonOutputParser`).
4. Evaluar y comparar LLMs para elegir el adecuado a cada caso de uso.

## Prerequisitos y herramientas

- **Requisito:** Python con experiencia real (el curso es de codigo). Recomendado: nociones de IA
  y desarrollo web.
- **Herramientas:** LangChain (workflows, integracion con datos externos, prompts),
  `JsonOutputParser`, Flask + HTML5 + CSS3 (frontend de la app), Python, y los LLMs
  Llama 3 (Meta), Granite (IBM) y Mixtral (Mistral, mixture-of-experts).

## Vision general del certificado

Tres ejes del curso:
1. **Fundamentos y prompt engineering:** in-context learning (dar ejemplos en el prompt),
   plantillas de prompts, manejo de errores comunes, probar distintos modelos.
2. **LangChain:** chains, tools y agents para armar flujos estructurados.
3. **Apps completas:** backend Python + interfaz con Flask o Gradio, y evaluacion de modelos.

Las piezas de LangChain:
- **Prompt template:** prompt reutilizable con variables (`{tema}`), consistente entre llamadas.
- **Chain:** secuencia de pasos (prompt -> modelo -> parser). En LangChain moderno se escribe
  con LCEL: `prompt | llm | parser`.
- **Tool:** funcion o API externa que el modelo puede pedir ejecutar (buscar, calcular, consultar una DB).
- **Agent:** el LLM decide en un loop que tool usar y cuando terminar. La diferencia con una chain:
  la chain tiene los pasos fijos; el agente los elige.
- **Interfaz:** Flask (web app clasica, endpoints) o Gradio (UI rapida para demos de ML).

## LangChain: gratis o pago

- **LangChain, LangGraph** (librerias Python/JS): open source, licencia MIT, gratis.
- **Lo que se paga:**
  - El **LLM** al que te conectas (OpenAI, Anthropic, watsonx, etc.), por tokens. Modelos
    locales (Ollama, Hugging Face) no tienen costo de API.
  - **LangSmith**: la plataforma comercial de LangChain Inc. Sirve para observabilidad
    (trazas), evaluaciones, prompt hub y deploy de agentes. Tiene plan gratuito con limite
    de trazas y planes pagos. Los precios del sitio son de esto.
- **Por que .com:** atras hay una empresa (LangChain Inc.) que mantiene el codigo abierto y
  vende LangSmith. Mismo modelo que Docker, MongoDB, GitLab: core abierto + producto comercial.
- En los labs del curso el entorno (IBM Skills Network) ya trae el acceso a los modelos, no se
  paga nada aparte.

## Links

- Sitio: https://www.langchain.com/
- Docs (unificadas Python/JS desde v1, oct-2025): https://docs.langchain.com/
  Los dominios viejos `python.langchain.com` y `js.langchain.com` redirigen o quedaron como legacy.

## M1 · L1 — Introduccion a la IA generativa

> Fuentes: solo papers originales y documentacion oficial de cada vendor; la URL va junto a cada dato.
> Lo que no se pudo verificar en una fuente oficial se marca "(sin verificar)".

### Discriminativa vs generativa

| | Discriminativa | Generativa |
|---|---|---|
| Que aprende | La frontera entre clases: P(etiqueta \| dato) | La distribucion de los datos: P(dato) |
| Que hace | Clasifica, predice | Crea contenido nuevo parecido a los datos de entrenamiento |
| Datos | Etiquetados (supervisado) | Mayormente sin etiquetar (auto-supervisado) |
| Ejemplo | Filtro de spam, deteccion de fraude | Generador de texto (GPT), de imagenes, de codigo, de audio |

Intuicion con dos mini ejemplos:

- **Clasificador de spam (discriminativo).** Entrada: un mail. Salida: una etiqueta, `spam` o `no spam`,
  con una probabilidad (ej. 0,97 spam). Nunca produce un mail nuevo; solo decide de que lado de la frontera cae.
- **Generador de texto (generativo).** Entrada: "Estimado cliente, le informamos que". Salida: una
  continuacion nueva, palabra por palabra, que no estaba en ningun mail de entrenamiento pero se parece a
  ellos. Si el modelo aprendio la distribucion de los mails, tambien puede *generar* un mail de spam falso.

Regla practica: si la respuesta es una **etiqueta o un numero** de un conjunto cerrado, es discriminativo; si la
respuesta es **contenido nuevo** (texto, imagen, audio, codigo), es generativo. No compiten: muchas apps usan
las dos (ej. un LLM genera una respuesta y un clasificador de seguridad la filtra).

**GenAI no es la respuesta a todo.** Para *predecir* a partir de datos historicos (churn, demanda,
comportamiento de clientes, fraude) el enfoque es **machine learning predictivo** (discriminativo), no
IA generativa: la salida es un numero o una clase, no contenido nuevo. Los sistemas expertos y la IA basada
en reglas codifican reglas escritas a mano y no aprenden patrones de los datos.

Definicion de IBM del termino "foundation model" (ver mas abajo): modelos entrenados con datos enormes que
sirven de base para tareas generales. Fuente: https://www.ibm.com/think/topics/foundation-models

### Familias de modelos generativos

- **GAN (2014).** Dos redes entrenadas una contra la otra: un *generador* fabrica datos y un *discriminador*
  intenta distinguirlos de los reales; el generador aprende la distribucion de los datos usando solo
  backpropagation estandar. Analogia: falsificador vs. perito.
  Paper: Goodfellow et al., "Generative Adversarial Networks", arXiv:1406.2661 (10/06/2014).
  https://arxiv.org/abs/1406.2661
- **VAE (2013).** Un *encoder* (modelo de reconocimiento) lleva el dato a una distribucion en un espacio
  latente continuo y un *decoder* reconstruye; el truco central es reparametrizar la cota inferior
  variacional para optimizarla con descenso de gradiente estocastico. Para generar se samplea un punto latente
  y se decodifica.
  Paper: Kingma y Welling, "Auto-Encoding Variational Bayes", arXiv:1312.6114 (20/12/2013).
  https://arxiv.org/abs/1312.6114
- **Transformer (2017).** Arquitectura basada solo en mecanismos de atencion, sin recurrencia ni
  convoluciones; mas paralelizable y rapida de entrenar. Es la base de los LLMs.
  Paper: Vaswani et al., "Attention Is All You Need", arXiv:1706.03762 (12/06/2017).
  https://arxiv.org/abs/1706.03762
- **Modelos de difusion (2020).** Modelos de variables latentes inspirados en la termodinamica de no
  equilibrio: se aprende a quitar ruido de a pasos y, para generar, se parte de ruido. Los DDPM lograron
  FID 3,17 en CIFAR-10 incondicional y calidad comparable a ProgressiveGAN en LSUN 256x256 (segun el abstract).
  Paper: Ho, Jain y Abbeel, "Denoising Diffusion Probabilistic Models", arXiv:2006.11239 (19/06/2020).
  https://arxiv.org/abs/2006.11239
  (La nota anterior decia que base de Stable Diffusion, DALL-E y Midjourney: no se verifico con fuente
  oficial en esta pasada, por eso se quito: sin verificar.)

### GAN vs VAE

| | GAN | VAE |
|---|---|---|
| Arquitectura | Generador + discriminador (2 redes) | Encoder + decoder (1 red, 2 mitades) |
| Entrenamiento | Adversarial (juego minimax) | Reconstruccion + regularizacion del latente (KL) |
| Calidad | Muy nitida, realista | Mas borrosa |
| Diversidad | Menor: riesgo de *mode collapse* | Mayor, cubre mejor la distribucion |
| Estabilidad | Dificil de entrenar | Estable |
| Espacio latente | Implicito, no hay encoder | Explicito y continuo: permite interpolar |

*Mode collapse:* el generador encuentra unas pocas salidas que enganan al discriminador y produce
solo variantes de esas (ej. siempre la misma cara).

Nota: las filas "Calidad", "Diversidad" y "Estabilidad" son la comparacion habitual del campo, no una
afirmacion de los abstracts citados arriba (sin verificar en fuente oficial).

### Transformer y self-attention (explicado simple)

Pasos, segun la explicacion de IBM (https://www.ibm.com/think/topics/transformer-model):

1. El texto se parte en **tokens** y cada token se convierte en un **embedding** (vector numerico).
2. Como el transformer procesa todos los tokens a la vez, se suma una **codificacion posicional** para
   que el modelo sepa el orden.
3. Cada embedding se multiplica por tres matrices aprendidas y produce **Query** (que busca este token),
   **Key** (que contiene) y **Value** (que informacion aporta).
4. La Query de cada token se compara (producto punto) con las Key de todos los tokens: eso da puntajes de
   alineacion. Un **softmax** los convierte en pesos entre 0 y 1 que suman 1.
5. Se suman los Value ponderados por esos pesos y el resultado actualiza el embedding del token con contexto.
6. **Multi-head:** se hace en paralelo con varias "cabezas", cada una con sus propias matrices, y cada una
   puede aprender una relacion distinta.

Mini ejemplo (los numeros son **inventados para ilustrar**, no salen de un modelo real). Frase:
`El juez dicto sentencia`. Queremos actualizar el token **sentencia** (que sola es ambigua: condena judicial
o frase gramatical). Supongamos que los puntajes Query(sentencia) . Key(token) son:

| Token | Puntaje | Peso tras softmax |
|---|---|---|
| El | 0,5 | 0,05 |
| juez | 3,0 | 0,60 |
| dicto | 2,0 | 0,22 |
| sentencia | 1,5 | 0,13 |

El nuevo vector de "sentencia" mezcla 60 % del Value de "juez", 22 % de "dicto", 13 % de si misma y 5 % de
"El": el contexto lo empuja hacia el sentido judicial. El ejemplo "judge issued a sentence" es el que usa IBM
en la misma pagina. (En el paper original los puntajes se escalan dividiendo por raiz de la dimension de las
keys antes del softmax: arXiv:1706.03762; detalle omitido aqui.)

### Como un LLM genera texto

1. El prompt se tokeniza (tokens, no palabras: pueden ser palabras, trozos de palabra o signos).
2. El modelo calcula, para el siguiente token, una **distribucion de probabilidad** sobre todo el vocabulario.
3. Se **elige** un token segun la estrategia de decodificacion y se agrega al texto.
4. Se repite hasta un token de fin o hasta `max tokens`. Es generacion *autorregresiva* (GPT-3 se describe asi
   en https://arxiv.org/abs/2005.14165).

**Parametros de decodificacion** (definiciones oficiales):

- **Greedy:** elige siempre el token mas probable; sirve para tareas de hechos pero puede repetirse en bucles.
  **Sampling:** elige al azar entre los tokens probables; da variedad pero sube el riesgo de salidas
  incorrectas. En watsonx: temperature va de 0,0 a 2,0 (default 0,7), Top K de 1 a 100 (default 50), Top P
  de 0,0 a 1,0 (default 1,0, o sea desactivado), y max new tokens default 200.
  https://www.ibm.com/docs/en/watsonx/saas?topic=lab-model-parameters-prompting
- **OpenAI API:** `temperature` entre 0 y 2 (default 1): mas alto = mas aleatorio, mas bajo = mas
  enfocado y deterministico. `top_p` es una alternativa llamada nucleus sampling: solo se consideran los
  tokens dentro de la masa de probabilidad top_p (0,1 = el 10 % superior). La doc recomienda alterar uno u
  otro, no ambos.
  https://developers.openai.com/api/reference/resources/chat
- (Anthropic: la pagina de la API Messages es demasiado larga para extraer sus definiciones de
  `temperature`/`top_p`/`top_k`; no se citan aqui: sin verificar. https://platform.claude.com/docs/en/api/messages)

**Ejemplo numerico de temperatura** (logits inventados para ilustrar). Prompt: `El cielo es ___`.
Logits: azul 4,0; grande 3,0; nublado 2,0; verde 0,0. La temperatura divide los logits antes del softmax:
p_i = exp(l_i / T) / suma_j exp(l_j / T).

| Token | T = 0,5 | T = 1 | T = 2 |
|---|---|---|---|
| azul | 86,7 % | 65,7 % | 47,4 % |
| grande | 11,7 % | 24,2 % | 28,7 % |
| nublado | 1,6 % | 8,9 % | 17,4 % |
| verde | 0,0 % | 1,2 % | 6,4 % |

T baja afila la distribucion (casi siempre "azul"); T alta la aplana (mas variedad y mas riesgo de
"verde"). **Top-p** con T = 1: con p = 0,8 el conjunto candidato es {azul, grande} (suman 89,9 %) y se
renormaliza; con p = 0,9 hacen falta tambien "nublado" (suman 98,8 %) y "verde" queda fuera.

### Linea de tiempo verificada

| Ano | Hito | Fuente |
|---|---|---|
| 1966 | ELIZA (Weizenbaum), programa que conversa por reglas de descomposicion/reensamblado. CACM vol. 9, n. 1, ene-1966, pp. 36-45 | https://dl.acm.org/doi/10.1145/365153.365168 (la pagina bloqueo la descarga automatica; datos de bibliografia confirmados por la busqueda en dl.acm.org) |
| 2013 | VAE | https://arxiv.org/abs/1312.6114 |
| 2014 | GAN | https://arxiv.org/abs/1406.2661 |
| 2017 | Transformer | https://arxiv.org/abs/1706.03762 |
| 11/06/2018 | GPT-1: transformer + pre-entrenamiento no supervisado y fine-tuning supervisado (post "Improving language understanding with unsupervised learning") | https://openai.com/index/language-unsupervised/ |
| 10/2018 | BERT: representaciones bidireccionales profundas; 11 benchmarks SOTA | https://arxiv.org/abs/1810.04805 |
| 28/05/2020 | GPT-3: 175.000 M de parametros, few-shot sin actualizar gradientes | https://arxiv.org/abs/2005.14165 |
| 06/2020 | DDPM (difusion) | https://arxiv.org/abs/2006.11239 |
| 01/2022 | Chain-of-thought prompting | https://arxiv.org/abs/2201.11903 |
| 30/11/2022 | ChatGPT (research preview), hermano de InstructGPT, entrenado con RLHF desde un modelo de la serie GPT-3.5 | https://openai.com/index/chatgpt/ |
| 11/12/2023 | Mixtral 8x7B | https://mistral.ai/news/mixtral-of-experts |
| 18/04/2024 | Llama 3 (8B y 70B) | https://ai.meta.com/blog/meta-llama-3/ |

Correcciones respecto de la version anterior: se quitaron "1950s-60s modelos estadisticos", "1990s redes y
HMM" y "Stable Diffusion 2022" por no tener fuente oficial verificada en esta pasada (sin verificar). El
hito "Hoy: multimodal y agentes" es de contexto del curso, no de una fuente.

### Foundation models

Definicion (IBM): modelos de IA "entrenados con datos vastos, inmensos, que pueden cumplir una amplia gama
de tareas generales", y que sirven de base para aplicaciones mas acotadas. El termino lo introdujeron
investigadores de Stanford (Center for Research on Foundation Models y HAI) en un paper de 2021. Rasgos:
escala y generalidad, aprendizaje por transferencia, pueden ser unimodales o multimodales, a menudo son
transformers (lenguaje) o modelos de difusion (imagen), y se adaptan con fine-tuning o solo con prompting.
https://www.ibm.com/think/topics/foundation-models

Los tres modelos que usa el curso:

- **IBM Granite.** Familia de modelos abiertos de IBM orientados a empresa, bajo licencia Apache 2.0.
  Segun la pagina oficial hoy incluye Granite Language (3B, 8B y 30B), Speech, Vision, Guardian
  (guardrails), Embedding y Time Series; se descargan de Hugging Face y estan en watsonx.ai, Ollama y otros.
  https://www.ibm.com/granite (la pagina describe la version actual, Granite 4.2; las versiones que use el
  lab pueden ser anteriores: verificar en el lab).
- **Llama 3 (Meta).** Publicado el 18/04/2024 en tamanos 8B y 70B, preentrenado y con ajuste por
  instrucciones; entrenado con mas de 15T de tokens de fuentes publicas, con secuencias de 8.192 tokens; Meta
  anuncio ventanas de contexto mas largas para despues.
  https://ai.meta.com/blog/meta-llama-3/
- **Mixtral (Mistral AI).** Publicado el 11/12/2023. Es un decoder-only con *sparse mixture of experts*
  (SMoE): en cada capa el bloque feed-forward tiene 8 grupos de parametros ("expertos") y una red
  *router* elige 2 por token y combina sus salidas. Asi tiene 46,7B parametros totales pero usa unos 12,9B
  por token: costo y velocidad de un modelo de 12,9B. Contexto de 32k tokens, licencia Apache 2.0, ingles,
  frances, italiano, aleman y espanol.
  https://mistral.ai/news/mixtral-of-experts y paper "Mixtral of Experts", arXiv:2401.04088 (que cita 47B
  parametros accesibles y 13B activos). https://arxiv.org/abs/2401.04088

### Para el curso

En este certificado todo gira alrededor de **transformers/LLMs**. GANs y VAEs son contexto
historico: no aparecen en los labs.

### Autoevaluacion

1. Un filtro de spam que devuelve "spam / no spam", es discriminativo o generativo? Y un modelo que redacta un mail nuevo?
2. En una GAN, que hace cada red y que es el *mode collapse*?
3. Que ventaja de arquitectura tiene el Transformer frente a las redes recurrentes segun su paper?
4. En self-attention, que representan Query, Key y Value, y para que sirve el softmax?
5. Como genera un LLM la respuesta: que se predice en cada paso y cuando termina?
6. Que pasa con la distribucion de probabilidad al bajar la temperatura? Y que hace top-p?
7. Por que Mixtral tiene 46,7B parametros pero "cuesta" como un modelo de 12,9B?
8. Segun IBM, que es un foundation model y como se lo adapta a una tarea concreta?

<details>
<summary>Respuestas</summary>

1. El filtro es discriminativo (aprende P(etiqueta | mail)). El que redacta mails nuevos es generativo (aprende P(dato)).
2. El generador fabrica datos falsos y el discriminador intenta distinguirlos de los reales (arXiv:1406.2661). Mode collapse: el generador produce solo unas pocas variantes que enganan al discriminador y pierde diversidad.
3. Se basa solo en atencion, sin recurrencia ni convoluciones: es mas paralelizable y se entrena en menos tiempo (arXiv:1706.03762).
4. Query = lo que busca un token; Key = lo que contiene; Value = la informacion que aporta. El softmax convierte los puntajes Query.Key en pesos entre 0 y 1 que suman 1, con los que se promedian los Value.
5. Predice la distribucion del siguiente token, elige uno (greedy o sampling), lo agrega y repite hasta un token de fin o el limite de max tokens.
6. Se afila: el token mas probable concentra casi toda la masa (determinista en el limite). Top-p (nucleus sampling) recorta a los tokens que suman la masa p y samplea solo entre ellos.
7. Es un mixture-of-experts: tiene 8 expertos por capa pero el router activa solo 2 por token, asi que el calculo por token es el de ~12,9B de parametros.
8. Un modelo entrenado con datos enormes y mayormente sin etiquetar, apto para muchas tareas; se adapta con fine-tuning sobre datos etiquetados o solo con prompting, sin reentrenar.

</details>

## M1 · L1b — Que son los modelos generativos (foundation models y LLMs)

Complementa la subseccion [Foundation models](#foundation-models) de L1 (alli estan Granite, Llama 3 y
Mixtral); aca va el cambio de paradigma, las formas de adaptar un modelo y las aplicaciones de IBM.

### Definicion y origen del termino

- **Foundation model** segun el paper que acuno el termino: modelo "entrenado con datos amplios a gran escala
  y adaptable a una amplia gama de tareas posteriores" (ejemplos del paper: BERT, DALL-E, GPT-3). Es el
  informe "On the Opportunities and Risks of Foundation Models" del Stanford Center for Research on
  Foundation Models (CRFM), dentro de Stanford HAI. https://arxiv.org/abs/2108.07258
- El paper advierte que "los defectos del foundation model son heredados por todos los modelos adaptados
  derivados" (homogeneizacion: poder de palanca, pero riesgo concentrado). https://arxiv.org/abs/2108.07258
- **IBM**: modelos de IA entrenados con datos vastos que pueden cumplir una amplia gama de tareas generales y
  sirven de base para aplicaciones mas especificas; el entrenamiento suele ser self-supervised.
  https://www.ibm.com/think/topics/foundation-models
- **LLM**: foundation model de lenguaje. Genera texto prediciendo el siguiente token (ver "Como un LLM genera
  texto" en L1). Todo LLM es un foundation model, pero no todo foundation model es un LLM (hay de vision,
  geoespaciales, quimica, etc.).

### Cambio de paradigma: de un modelo por tarea a preentrenar una vez y adaptar

| | Enfoque clasico | Foundation model |
|---|---|---|
| Que se entrena | Un modelo desde cero por cada tarea | Un modelo preentrenado, reutilizado |
| Datos | Muchos datos etiquetados por tarea | Corpus enorme sin etiquetar (una vez) + pocos datos etiquetados (o ninguno) para adaptar |
| Costo marginal por tarea nueva | Alto (recolectar, etiquetar, entrenar) | Bajo (prompt o ajuste liviano) |
| Riesgo | Aislado por modelo | Los defectos del modelo base se heredan en todos los adaptados (arXiv:2108.07258) |

Esto es **transfer learning**: lo aprendido en el preentrenamiento se transfiere a tareas posteriores.
IBM lo describe como adoptar un modelo existente en lugar de desarrollarlo y preentrenarlo desde cero.
https://www.ibm.com/think/topics/foundation-models

**"No supervisado" vs self-supervised.** A veces se describe el preentrenamiento como "no supervisado". Mas preciso: el
preentrenamiento es **self-supervised** (autosupervisado). Los datos no tienen etiquetas humanas, pero la
etiqueta sale del propio texto: el objetivo es predecir el siguiente token (o un token enmascarado) y la
"respuesta correcta" ya esta en el dato. No hay un humano etiquetando, pero si hay una funcion de perdida
supervisada contra ese target. IBM habla de self-supervised learning para estos modelos.
https://www.ibm.com/think/topics/foundation-models (la distincion conceptual es explicacion propia).

### Ventajas y desventajas

| | Punto | Fuente |
|---|---|---|
| Ventaja | **Rendimiento**: modelo base ya evaluado en precision y desempeno | https://www.ibm.com/think/topics/foundation-models |
| Ventaja | **Productividad / tiempo a valor**: se salta desarrollo y preentrenamiento | https://www.ibm.com/think/topics/foundation-models |
| Ventaja | **Menos datos etiquetados**: no hace falta armar un dataset de preentrenamiento propio | https://www.ibm.com/think/topics/foundation-models |
| Ventaja | **Menor costo** que construir un modelo desde cero | https://www.ibm.com/think/topics/foundation-models |
| Desventaja | **Costo de computo**: ajustar, desplegar y mantener exige memoria y hardware (GPUs) | https://www.ibm.com/think/topics/foundation-models |
| Desventaja | **Confiabilidad / sesgo**: el sesgo de los datos de entrenamiento puede pasar a las salidas | https://www.ibm.com/think/topics/foundation-models |
| Desventaja | **Privacidad y propiedad intelectual**: datos posiblemente obtenidos sin consentimiento | https://www.ibm.com/think/topics/foundation-models |
| Desventaja | **Alucinaciones**: hay que verificar la exactitud de las salidas | https://www.ibm.com/think/topics/foundation-models |
| Desventaja | **Impacto ambiental**: entrenar y operar consume energia y agua | https://www.ibm.com/think/topics/foundation-models |
| Desventaja | **Falta de comprension de como fallan** y herencia de defectos | https://arxiv.org/abs/2108.07258 |

### Formas de adaptar un modelo a tu tarea

"Tuning" = actualizar parametros con un conjunto chico etiquetado. "Prompting" = usar el modelo
sin entrenamiento extra. Hay opciones intermedias y una alternativa sin entrenar (RAG).

| Metodo | Que cambia | Datos necesarios | Costo | Cuando usarlo |
|---|---|---|---|---|
| **Prompting zero/few-shot** | Nada del modelo; solo el texto de entrada. GPT-3 mostro few-shot sin actualizar pesos (https://arxiv.org/abs/2005.14165) | 0 ejemplos (zero) o unos pocos dentro del prompt (few) | Solo inferencia | Primer intento; prototipos; tareas simples |
| **Full fine-tuning** | Todos los pesos del modelo | Dataset etiquetado (cientos a miles de pares; orden de magnitud, sin fuente) | Alto: GPUs y una copia del modelo por tarea | Cuando hace falta maximo desempeno en una tarea fija y hay datos y presupuesto |
| **Tuning eficiente en parametros: LoRA** | Congela los pesos y entrena matrices pequenas de bajo rango; frente a fine-tuning de GPT-3 175B con Adam reduce ~10.000x los parametros entrenables y ~3x la memoria de GPU, sin latencia extra de inferencia (https://arxiv.org/abs/2106.09685) | Dataset etiquetado, similar al full fine-tuning | Medio | Fine-tuning con menos hardware; varios adaptadores sobre un mismo modelo base |
| **Prompt tuning** | Modelo congelado; se aprenden "soft prompts" por backpropagation; con modelos grandes iguala al fine-tuning completo y supera al few-shot de GPT-3 (https://arxiv.org/abs/2104.08691). En watsonx.ai (Tuning Studio) se entrena un vector de prompt sobre pares entrada/salida sin tocar los pesos | Pares entrada/salida etiquetados | Bajo a medio | Un modelo congelado compartido para muchas tareas; cuando el prompt manual no alcanza |
| **RAG** | No se entrena: se combina el modelo (memoria parametrica) con un indice externo recuperado (memoria no parametrica) (https://arxiv.org/abs/2005.11401) | Documentos/base de conocimiento, no etiquetas | Indexado + recuperacion en cada consulta | Conocimiento actualizable o privado; necesitas citar de donde sale la respuesta |

Notas:
- Doc IBM de prompt tuning en watsonx.ai: https://dataplatform.cloud.ibm.com/docs/content/wsj/analyze-data/fm-tuning-methods-prompt.html
  (la pagina devolvio error 500 al intentar abrirla; el detalle sobre el vector de prompt y los pares
  entrada/salida viene de un resultado de busqueda y esta **sin verificar** en la pagina misma). Limites de
  tokens por ejemplo (256 entrada / 128 salida segun un resultado de busqueda): sin verificar.
- Regla practica (criterio propio, no de una fuente): probar prompting, luego RAG si falta conocimiento, y
  recien despues tuning si falta comportamiento/formato/estilo.
- Los numeros de LoRA son los de la comparacion del paper con GPT-3 175B, no valen para cualquier modelo.

### Ejemplos trabajados: clasificacion de sentimiento

**Zero-shot** (solo la instruccion, sin ejemplos):

```text
Clasifica el sentimiento de la resena como positivo, negativo o neutro.
Responde solo con una palabra.

Resena: El servicio fue lento y la comida llego fria.
Sentimiento:
```

**Few-shot** (la instruccion mas ejemplos en el propio prompt; no se actualiza ningun peso):

```text
Clasifica el sentimiento de la resena como positivo, negativo o neutro.
Responde solo con una palabra.

Resena: Me encanto la pelicula, actuaciones geniales.
Sentimiento: positivo

Resena: El paquete llego el martes.
Sentimiento: neutro

Resena: El servicio fue lento y la comida llego fria.
Sentimiento:
```

**Dataset de fine-tuning** (formato de ejemplo en JSONL; cada linea es un par entrada/salida. El formato
exacto depende de la herramienta: para watsonx.ai ver https://dataplatform.cloud.ibm.com/docs/content/wsj/analyze-data/fm-tuning-data.html,
no verificado en detalle):

```jsonl
{"input": "Resena: Me encanto la pelicula, actuaciones geniales.\nSentimiento:", "output": "positivo"}
{"input": "Resena: El servicio fue lento y la comida llego fria.\nSentimiento:", "output": "negativo"}
{"input": "Resena: El paquete llego el martes.\nSentimiento:", "output": "neutro"}
```

Codigo ejecutable con LangChain: [ejemplos/07_clasificacion_prompting.py](ejemplos/07_clasificacion_prompting.py).

### Aplicaciones de IBM (corregidas)

Lista de aplicaciones de IBM por dominio, con la verificacion de cada una contra fuentes oficiales
(lo no confirmado va marcado "sin verificar").

| Dominio | Aplicacion | Estado de la verificacion |
|---|---|---|
| Lenguaje | watsonx Assistant (asistente conversacional para clientes) https://www.ibm.com/products/watsonx-assistant | Producto confirmado en ibm.com; "Watson Assistant" es el nombre previo (sin verificar el cambio de nombre) |
| Vision | IBM Maximo Visual Inspection: entrena modelos de clasificacion de imagenes y deteccion de objetos https://developer.ibm.com/components/maximo-visual-inspection/ | Producto confirmado; que use un foundation model concreto: sin verificar |
| Codigo | **Correccion: no es "Copilot"** (es de GitHub/Microsoft). Es **Project Wisdom**, esfuerzo conjunto IBM y Red Hat para Ansible, hoy **Red Hat Ansible Lightspeed with IBM watsonx Code Assistant**: toma lenguaje natural y devuelve sugerencias de contenido Ansible. https://www.redhat.com/en/technologies/management/ansible/ansible-lightspeed y https://www.redhat.com/en/about/press-releases/red-hat-launches-red-hat-ansible-lightspeed-ibm-watsonx-code-assistant-ai-driven-enterprise-it-automation | Confirmado; ademas IBM tiene Granite Code (116 lenguajes) https://www.ibm.com/think/topics/foundation-models |
| Quimica | **Correccion: no es "Moleformer"**, es **MoLFormer** (MoLFormer-XL, preentrenado con 1.100 millones de moleculas en notacion SMILES; predice propiedades como solubilidad o actividad antiviral). https://research.ibm.com/blog/molecular-transformer-discovery y paper https://arxiv.org/abs/2106.09553 | Confirmado |
| Clima | Modelos geoespaciales IBM-NASA **Prithvi** (Prithvi-EO con imagenes Landsat/Sentinel-2; Prithvi WxC, 2.300 M de parametros, con datos MERRA-2 de clima y tiempo). https://research.ibm.com/blog/foundation-model-weather-climate , https://huggingface.co/ibm-nasa-geospatial y https://arxiv.org/abs/2409.13598 | Confirmado que existen; que el video nombre Prithvi: sin verificar |

### Tuning vs enviar contexto (caso: llamadas de clientes)

Verificado el 05/12/2026 contra las paginas oficiales citadas. Lo que no se pudo abrir va marcado "(sin verificar)".

**Confusion frecuente:** "si no podes correr el modelo localmente no podes hacer tuning". Es impreciso: existe **tuning administrado** por el proveedor.
Subis un dataset, el proveedor corre el entrenamiento y recibis un modelo ajustado detras de un endpoint. La
restriccion real es otra:

- El proveedor tiene que **ofrecer tuning para ese modelo puntual** (no todos lo permiten).
- Obtenes un **modelo/endpoint ajustado, no los pesos**: no los descargas ni los corres local.
- Tiene **costo** (entrenamiento + inferencia posterior) y requiere dataset de calidad.

Estado por proveedor (segun cada pagina oficial, hoy):

| Proveedor | Que ofrece | Fuente |
|---|---|---|
| Google Vertex AI | Supervised fine-tuning de Gemini. La pagina lista 2.5 Pro, 2.5 Flash, 2.5 Flash-Lite y variantes 3.x (3.8 Flash, 3.5 Flash, 3.5 Flash-Lite, 3.1 Flash-Lite); JSONL de hasta 1 GB; la inferencia sigue teniendo costo | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning |
| OpenAI | Fine-tuning supervisado administrado; la pagina lista `gpt-4.1-2025-04-14` y `gpt-4.1-mini-2025-04-14`. **Ojo**: la misma pagina avisa que la plataforma de fine-tuning se esta dando de baja: clientes elegibles pueden crear jobs hasta el 15/12/2026 y los modelos ajustados siguen sirviendo hasta que cierre su modelo base | https://developers.openai.com/api/docs/guides/supervised-fine-tuning |
| Amazon Bedrock | Customizacion de modelos: supervised fine-tuning, reinforcement fine-tuning y distillation; se cobra por tokens de entrenamiento x epochs mas almacenamiento mensual del modelo | https://docs.aws.amazon.com/bedrock/latest/userguide/custom-models.html |
| IBM watsonx.ai | Tuning Studio (prompt tuning sobre modelos fundacionales, ver tabla de L1b). Lista actual de modelos tuneables y formato de datos: (sin verificar), las paginas de IBM devolvieron error al abrirlas | https://dataplatform.cloud.ibm.com/docs/content/wsj/analyze-data/fm-tuning-data.html |

La lista de modelos cambia seguido: siempre mirar la pagina del proveedor antes de planificar.

#### Tuning vs contexto: comparacion

| | Enviar contexto / few-shot | RAG | Fine-tuning |
|---|---|---|---|
| Que cambia | Nada del modelo; solo el texto de entrada | Nada del modelo; el texto de entrada incluye lo recuperado (https://arxiv.org/abs/2005.11401) | Los pesos (o un adaptador) del modelo |
| Cuando ocurre | En cada llamada | En cada llamada (recuperar y luego generar) | Una vez, en un job aparte; despues se llama al modelo nuevo |
| Datos | Unos pocos ejemplos escritos a mano | Base de documentos/casos indexada, sin etiquetas | Dataset de pares entrada/salida. Vertex recomienda empezar con 100 ejemplos y prioriza calidad sobre cantidad; OpenAI exige al menos 10 lineas |
| Costo | Tokens del prompt en cada llamada | Indexado + recuperacion + tokens extra por llamada | Entrenamiento (unico) + inferencia del modelo ajustado |
| Quien puede | Cualquiera con acceso a la API | Cualquiera con un indice | Solo si el proveedor ofrece tuning para ese modelo (o modelo abierto propio) |
| Forma en la API | `messages` + parametros de muestreo (temperature, etc.) | Igual: `messages` con el contexto recuperado pegado | Llamada de tuning aparte (subir archivo, crear job) que devuelve un modelo nuevo |
| Conocimiento que cambia | Se edita el prompt | Se actualiza el indice, sin reentrenar | Mal indicado: habria que reentrenar |
| Bueno para | Prototipo, tareas simples | Hechos que cambian o son muchos, citar la fuente | Formato, estilo, comportamiento, clasificacion consistente |

Guia oficial sobre cuando conviene tuning: Google lo recomienda con una tarea bien definida y datos etiquetados,
cuando los prompts no dan resultados consistentes, cuando se necesita un formato/comportamiento especifico
(etiquetas de clasificacion, persona consistente) o para acortar el contexto quitando few-shot
(https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning). OpenAI lo
recomienda para clasificacion, traduccion con matices, generar un formato especifico y corregir fallas de
seguimiento de instrucciones, y pide armar evals primero
(https://developers.openai.com/api/docs/guides/supervised-fine-tuning). Ninguna de las dos paginas compara
directamente contra RAG; que tuning sea peor para inyectar hechos cambiantes es criterio propio, coherente con
la fila RAG de la tabla de "Formas de adaptar un modelo".

**Parametros en la API.** En inferencia solo mandas texto (`messages`) mas parametros de muestreo
(`temperature`, etc.); eso nunca cambia el modelo. El tuning es una operacion separada: subis un dataset,
creas un job y el resultado es un **ID de modelo nuevo** que despues llamas como cualquier otro.

#### Caso: N llamadas transcriptas con su resolucion

Escenario: hay N llamadas de soporte transcriptas con su resolucion y se quiere sugerir una resolucion para una
llamada nueva. Tuning o contexto inicial? Se puede hacer de las **tres** formas:

1. **Contexto / few-shot**: pegar en el prompt algunos casos pasados (transcripcion + resolucion) y la llamada
   nueva. Funciona con pocos casos; no escala porque el prompt tiene limite y cada token se paga.
2. **RAG**: indexar todos los casos, recuperar los mas parecidos a la llamada nueva y ponerlos en el prompt.
   Suele ser lo mejor cuando hay muchos casos o las resoluciones cambian (politicas, productos), porque se
   actualiza el indice sin reentrenar. Los embeddings y la recuperacion vienen en los cursos 02-04.
3. **Fine-tuning**: entrenar con pares (transcripcion -> resolucion). Ensena formato, tono y criterio
   consistente de clasificacion; es peor para memorizar hechos que cambian.

Regla de decision (criterio propio): empezar por 1; si los casos no entran o cambian, pasar a 2; recien si el
problema es de comportamiento (formato, estilo, consistencia) y hay un set etiquetado de calidad con evals, evaluar 3. Se
pueden combinar: modelo ajustado para el formato y RAG para los casos.

**(a) Prompt con contexto + few-shot de casos pasados**

```text
Eres un asistente de soporte. Sugiere una resolucion para la llamada nueva.
Usa el estilo y criterio de los casos anteriores. Responde en una frase.

Caso 1
Llamada: "Me cobraron dos veces la cuota de mayo."
Resolucion: Reembolsar el cargo duplicado y avisar por mail.

Caso 2
Llamada: "No puedo entrar a la app, dice clave invalida."
Resolucion: Enviar enlace de restablecimiento de clave.

Llamada nueva: "Me aparece un cargo repetido en la tarjeta este mes."
Resolucion sugerida:
```

**(b) Dataset de fine-tuning en formato chat de OpenAI** (una linea JSON por ejemplo, con `messages` y roles
`system`/`user`/`assistant`; la pagina pide al menos 10 lineas y el ejemplo de abajo es ilustrativo, no copiado
de la pagina): https://developers.openai.com/api/docs/guides/supervised-fine-tuning y
https://developers.openai.com/api/docs/guides/fine-tuning-best-practices

```jsonl
{"messages": [{"role": "system", "content": "Sugiere una resolucion para la llamada de soporte."}, {"role": "user", "content": "Me cobraron dos veces la cuota de mayo."}, {"role": "assistant", "content": "Reembolsar el cargo duplicado y avisar por mail."}]}
{"messages": [{"role": "system", "content": "Sugiere una resolucion para la llamada de soporte."}, {"role": "user", "content": "No puedo entrar a la app, dice clave invalida."}, {"role": "assistant", "content": "Enviar enlace de restablecimiento de clave."}]}
```

Para Gemini en Vertex AI el formato es otro (`contents` con roles `user`/`model` y `parts`, opcional
`systemInstruction`): https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning-prepare

**(c) Flujo de un job de tuning administrado** (pseudocodigo; los pasos siguen la pagina de OpenAI, otros
proveedores usan nombres distintos):

```text
1. archivo = subir("llamadas.jsonl", purpose="fine-tune")      # devuelve file id
2. job = crear_job(training_file=archivo.id, model="<modelo base que permita tuning>")
3. esperar hasta job.status == "succeeded"                     # minutos u horas
4. id_modelo = job.fine_tuned_model                            # ej. "ft:..."; no hay pesos para descargar
5. respuesta = llamar(model=id_modelo, messages=[...llamada nueva...])   # como cualquier modelo
```

Codigo ejecutable (arma el JSONL sin llamar a ninguna API de tuning y resuelve por contexto):
[ejemplos/08_tuning_vs_contexto.py](ejemplos/08_tuning_vs_contexto.py).

### Autoevaluacion

1. Que es un foundation model y quien acuno el termino?
2. Por que el preentrenamiento se describe mejor como self-supervised que como "no supervisado"?
3. Nombra dos ventajas y dos desventajas de los foundation models segun IBM.
4. En que se diferencian prompting y fine-tuning respecto de los pesos del modelo?
5. Que idea comparten LoRA y prompt tuning, y que diferencia hay con el fine-tuning completo?
6. Cuando elegirias RAG en lugar de fine-tuning, y que producto de IBM resuelve codigo Ansible a partir de lenguaje natural?

<details>
<summary>Respuestas</summary>

1. Modelo entrenado con datos amplios a gran escala y adaptable a muchas tareas posteriores. Lo acuno el Stanford CRFM (arXiv:2108.07258).
2. Porque la etiqueta sale del propio dato (siguiente token o token enmascarado); no hay etiquetado humano, pero si un objetivo supervisado construido automaticamente.
3. Ventajas: menor costo y tiempo a valor, menos datos etiquetados. Desventajas: costo de computo, sesgo, alucinaciones, privacidad/IP (https://www.ibm.com/think/topics/foundation-models).
4. Prompting no cambia pesos (solo el texto de entrada); fine-tuning actualiza parametros con datos etiquetados.
5. Ambos mantienen congelado el modelo base y entrenan pocos parametros nuevos (matrices de bajo rango; soft prompts), con mucho menos costo que actualizar todos los pesos (arXiv:2106.09685, arXiv:2104.08691).
6. Cuando el problema es de conocimiento actualizable o privado y se quiere trazabilidad, sin entrenar (arXiv:2005.11401). El producto es Red Hat Ansible Lightspeed with IBM watsonx Code Assistant (origen: Project Wisdom), no Copilot, que es de GitHub/Microsoft.

</details>

## M1 · L1c — Que es NLP (procesamiento de lenguaje natural)

Salidas de este apartado: obtenidas corriendo [ejemplos/09_nlp_clasico_vs_llm.py](ejemplos/09_nlp_clasico_vs_llm.py)
(spaCy 3.8.18 con `es_core_news_sm` 3.8.0, NLTK 3.10.4, tiktoken 0.14.0). Contexto: modulo 1 del curso
"Develop Generative AI Applications: Get Started" (IBM).

### Definicion

- **NLP**: subcampo de la informatica y la IA que usa machine learning para que las computadoras entiendan y
  se comuniquen con el lenguaje humano. https://www.ibm.com/think/topics/natural-language-processing
- **Definicion operativa:** NLP es el puente entre el texto libre que escriben las personas y los
  datos con forma fija que maneja un programa, en los dos sentidos (la pagina de IBM no lo formula con esas palabras; es una forma practica de verlo).
- **NLU** (natural language understanding): **texto no estructurado -> datos estructurados** (de "entender":
  intencion, entidades, sentimiento). IBM lo describe como el subconjunto de NLP que analiza el
  significado de las oraciones (significados similares, palabras con varios sentidos).
  https://www.ibm.com/think/topics/natural-language-processing
- **NLG** (natural language generation): **datos estructurados -> texto no estructurado**, la direccion
  inversa (de "generar"). La pagina de IBM consultada solo lo nombra de pasada.
- Tokenizacion y NER son *herramientas* dentro de NLU, no el proceso completo.

### Casos de uso

| Caso | Ejemplo concreto | En la pagina de IBM |
|---|---|---|
| Traduccion automatica | "I am hungry" -> "Tengo hambre", conservando sentido y matiz | Si |
| Chatbots / asistentes virtuales | Bot que responde consultas rutinarias de clientes | Si |
| Analisis de sentimiento | "Llego frio y tarde" -> negativo | Si (positivo, negativo o neutro) |
| Deteccion de spam | Clasificar un correo como spam / no spam | No figura en esa pagina (sin verificar) |
| Otros que IBM lista | NER, POS tagging, resolucion de correferencias, desambiguacion de sentido, busqueda, generacion de contenido, text mining | Si |

### El pipeline clasico, paso a paso

IBM lista las tecnicas de preprocesamiento: tokenizacion, stemming/lematizacion, stop words, POS tagging, NER y
dependency parsing. https://www.ibm.com/think/topics/natural-language-processing

Todo lo siguiente se corrio con spaCy (`nlp = spacy.load("es_core_news_sm")`). El modelo es chico y entrenado
con texto periodistico (https://spacy.io/models/es), asi que **se equivoca**; abajo se muestran los errores reales.

#### 1. Tokenizacion

Partir el texto en unidades (palabras, signos, oraciones). El tokenizador de spaCy es "no destructivo": parte por
espacios y aplica reglas por idioma para prefijos, sufijos y puntuacion. https://spacy.io/usage/linguistic-features

Entrada `"guarda las llaves y el paraguas en mi mochila de viaje"` -> 11 tokens: `guarda | las | llaves | y | el | paraguas | en | mi | mochila | de | viaje`.

#### 2. Stemming vs lematizacion

- **Stemming**: quita sufijos con reglas; devuelve una raiz que puede no ser una palabra real.
- **Lematizacion**: usa analisis morfologico (incluido POS) y devuelve una forma de diccionario.
- IBM: el stemming es mas simple; la lematizacion puede ser mas costosa pero maneja formas irregulares.
  https://www.ibm.com/think/topics/stemming-lemmatization
- spaCy: el lematizador por reglas depende del POS asignado antes; el de lookup no mira el contexto.
  https://spacy.io/usage/linguistic-features
- Stemmer usado: `SnowballStemmer("spanish")` de NLTK. https://www.nltk.org/api/nltk.stem.snowball.html

Salida real (stem de NLTK, lemma de spaCy):

| Palabra | Stem (Snowball) | Lemma (spaCy) |
|---|---|---|
| corriendo | corr | correr |
| corrieron | corr | correr |
| niños | niñ | niño |
| universidad | univers | universidad |
| universo | univers | universo |
| mejor | mejor | mejor |

Observacion: el stem no es una palabra (`corr`, `niñ`); y `universidad` y `universo` colapsan a la misma raiz
(`univers`) aunque significan cosas distintas (error de sobre-stemming). El lemma si es palabra de diccionario.

**Lematizacion y idioma:** un ejemplo clasico del ingles es "better" -> "good" (lematizador WordNet; la pagina de IBM usa WordNet para sus ejemplos, pero ese par concreto no figura ahi: sin verificar). En espanol, spaCy devolvio `mejor -> mejor` (ADJ), tambien con `mejores -> mejor`. No hay un lematizador universal: depende del idioma, el modelo y el diccionario. "corriendo" -> "correr" si se confirma (VERB).

#### 3. POS tagging (etiquetado gramatical)

Determinar la categoria gramatical de cada palabra segun su uso y contexto
(https://www.ibm.com/think/topics/natural-language-processing). En spaCy, `pos_` es la etiqueta UPOS
simple y `tag_` la detallada (https://spacy.io/usage/linguistic-features).

Salida real:

```
Frase: 'guarda las llaves y el paraguas en mi mochila de viaje'
token       lemma       POS    stop
guarda      guardar     VERB   False
las         el          DET    True
llaves      llave       NOUN   False
y           y           CCONJ  True
el          el          DET    True
paraguas    paragua     NOUN   False     <- lemma equivocado (es "paraguas")
en          en          ADP    True
mi          mi          DET    True
mochila     mochila     NOUN   False
de          de          ADP    True
viaje       viaje       NOUN   False
```

(la columna `stop` es la marca de stop word: palabras muy comunes como "y", "en", "mi", "de" que muchas tareas descartan.)

**Confusion frecuente con el POS tagging:** para mostrar ambiguedad hace falta una palabra que cambie de categoria
segun el contexto, y eso depende del idioma: ejemplos calcados del ingles ("make" verbo y sustantivo) no se
traducen. Un ejemplo
espanol correcto es **"vino"** (verbo de "venir" / sustantivo, la bebida). Salida real de spaCy:

```
Ayer vino mi tía  -> vino  lemma=venir  POS=VERB
El vino llegó tarde -> vino  lemma=vino   POS=NOUN
```

El POS tagger resolvio la ambiguedad mirando el contexto. El otro candidato, **"como"** ("Yo como pan" /
"Como siempre, llego tarde"), **fallo** con este modelo chico: en "Yo como pan todos los días", "Ahora como una manzana"
y "Siempre como a las doce" devolvio `como` como `SCONJ` (lemma `como`) en lugar de `VERB` (lemma `comer`).
Es un buen recordatorio de que los modelos clasicos chicos son tan buenos como sus datos.

#### 4. NER (reconocimiento de entidades nombradas)

Identificar frases que son entidades: personas, organizaciones, lugares, fechas, cantidades, montos, etc.
https://www.ibm.com/think/topics/named-entity-recognition . En spaCy es un sistema estadistico que asigna
etiquetas a spans de tokens; sus predicciones dependen de los datos de entrenamiento y no siempre son perfectas
(https://spacy.io/usage/linguistic-features). Etiquetas de este modelo en espanol: PER, ORG, LOC, MISC.

Salida real:

```
'Lucía trabaja en IBM en Buenos Aires'
Entidades: [('Lucía', 'PER'), ('IBM', 'ORG'), ('Buenos Aires', 'LOC')]

'guarda las llaves y el paraguas en mi mochila de viaje'
Entidades: ninguna

'Ayer vino mi tía'
Entidades: [('Ayer', 'ORG'), ('tía', 'MISC')]  <- falsos positivos
```

Funciona bien con nombres propios claros y se equivoca con minusculas y frases comunes.

#### 5. Dependency parsing (breve)

Analizar las relaciones entre palabras (que palabra depende de cual) para entender la estructura de la oracion.
https://www.ibm.com/think/topics/natural-language-processing . No se corrio en el ejemplo.

### Puente: pipeline clasico vs LLM

| | Pipeline clasico (spaCy/NLTK) | LLM |
|---|---|---|
| Unidad de texto | Token = palabra o signo (reglas del idioma) | Token = subpalabra (BPE, Unigram, SentencePiece) |
| Tareas | Un componente por tarea (POS, NER, lemma) | Una tarea cualquiera descripta en el prompt |
| Vocabulario | Una forma por palabra; palabras nuevas = desconocidas | Pocas decenas/centenas de miles de subpalabras; cualquier palabra se arma con piezas |
| Etiquetas | Esquema fijo del modelo (PER/ORG/LOC/MISC) | El que se pida en el prompt |

**Por que subpalabras.** La tokenizacion por palabra necesita un vocabulario enorme (cada variante, "amo", "amamos",
"amaba", es un token) y mapea lo desconocido a `<unk>`; la de caracteres da secuencias muy largas. Las subpalabras
quedan en el medio: las palabras comunes quedan enteras y las raras se descomponen en piezas.
https://huggingface.co/docs/transformers/tokenizer_summary

- **BPE** para subpalabras en traduccion automatica neuronal: arXiv:1508.07909 (Sennrich et al.).
  GPT-2 usa BPE a nivel de bytes con vocabulario de 50.257 tokens (HF, mismo enlace).
- **SentencePiece**: tokenizador independiente del idioma que trabaja sobre texto crudo (no asume espacios como
  separador): arXiv:1808.06226. Es lo que usan modelos como T5 (Unigram) segun la doc de HF.
- Los modelos tipo Transformer trabajan sobre esos tokens: arXiv:1706.03762 (la tecnica de tokenizacion en si no
  es parte de ese paper; ahi se menciona word-piece/BPE para el vocabulario, sin verificar el detalle).

**Salida real** con `tiktoken` (libreria BPE de OpenAI, https://github.com/openai/tiktoken) sobre
`"guarda las llaves y el paraguas en mi mochila de viaje"` (11 palabras):

```
gpt2         18 tokens: ['guard', 'a', ' las', ' ll', 'aves', ' y', ' el', ' par', 'agu', 'as', ' en', ' mi', ' m', 'och', 'ila', ' de', ' via', 'je']
cl100k_base  18 tokens: ['guard', 'a', ' las', ' ll', 'aves', ' y', ' el', ' par', 'agu', 'as', ' en', ' mi', ' mo', 'ch', 'ila', ' de', ' via', 'je']
o200k_base   14 tokens: ['gu', 'arda', ' las', ' ll', 'aves', ' y', ' el', ' paragu', 'as', ' en', ' mi', ' mochila', ' de', ' viaje']
```

Observaciones reales: (1) los tokens incluyen el espacio previo (`' las'`); (2) "mochila" se parte en
`' mo' + 'ch' + 'ila'` y "viaje" en `' via' + 'je'`: cortes por frecuencia en el corpus, no por morfologia;
(3) el encoding mas nuevo parte menos (18 -> 18 -> 14) y ya tiene "mochila" y "viaje" enteras;
(4) la frase equivalente en ingles ("put the keys and the umbrella in my travel backpack") dio 10 tokens en los tres encodings,
asi que el espanol sale mas caro en estos tokenizadores. (Los encodings son de OpenAI; el README de tiktoken
lista `o200k_base` y `cl100k_base`; `gpt2` anda con `get_encoding` pero no figura ahi.)

**Por que importan los tokens.** La ventana de contexto se mide en tokens (no en palabras) y IBM la define como lo
que el modelo puede considerar a la vez; ventanas mas grandes requieren mas computo y suben el costo; IBM dice que
no hay un ratio fijo y da una estimacion de ~1,5 tokens por palabra (idioma no aclarado en lo consultado).
https://www.ibm.com/think/topics/context-window . Como los proveedores suelen cobrar por token (sin verificar para cada
proveedor), un texto que se parte en mas tokens cuesta mas y llena antes la ventana.

**Sentimiento y NER con LLM, sin pipeline.** En vez de entrenar o cargar un modelo por tarea, se describe la
tarea en el prompt: ver sentimiento zero-shot/few-shot en L1b y en
[ejemplos/07_clasificacion_prompting.py](ejemplos/07_clasificacion_prompting.py). Para NER el ejemplo 09 parte C pide
un JSON de entidades con `ChatPromptTemplate | llm | JsonOutputParser`. Con `MODEL=fake` la respuesta esta guionada:

```
Entidades (LLM): [{'texto': 'Lucía', 'tipo': 'PER'}, {'texto': 'IBM', 'tipo': 'ORG'}, {'texto': 'Buenos Aires', 'tipo': 'LOC'}]
```

Esa salida es simulada: no demuestra calidad. Compromiso: el LLM es flexible y no requiere entrenar, pero es mas
caro por llamada y puede alucinar; spaCy es rapido, barato y local pero rigido y acotado a sus etiquetas.

### Autoevaluacion

1. Que hace NLP en terminos de entrada y salida, y como se relacionan NLU y NLG con un asistente que recibe un pedido hablado y contesta?
2. Nombra cuatro casos de uso de NLP y una tecnica del pipeline clasico.
3. Cual es la diferencia entre stemming y lematizacion? Da un ejemplo en espanol con la salida real.
4. Que devuelve spaCy al lematizar "mejor" en espanol, y por que no es lo mismo que en ingles con "better"?
5. Por que los LLM usan tokens de subpalabra y no de palabra?
6. Por que importa la cantidad de tokens y que paso con la misma frase en espanol vs ingles?

<details>
<summary>Respuestas</summary>

1. NLP lleva texto no estructurado (lenguaje humano) a datos estructurados que una maquina procesa. NLU hace esa direccion (entender: del texto a campos como intencion y entidades); NLG hace la inversa (de datos estructurados a texto). Un asistente usa NLU para extraer el pedido y NLG para redactar la respuesta.
2. Traduccion automatica, chatbots, analisis de sentimiento, deteccion de spam (esta ultima no listada en la pagina de IBM). Tecnicas: tokenizacion, stemming/lematizacion, POS tagging, NER, stop words, dependency parsing.
3. El stemming recorta sufijos con reglas y puede dar no-palabras; la lematizacion usa analisis morfologico y devuelve una forma de diccionario. Real: `corriendo` -> stem `corr`, lemma `correr`; `universidad`/`universo` -> mismo stem `univers`.
4. `mejor -> mejor` (ADJ). El par "better -> good" es del ingles (WordNet); en espanol el modelo de spaCy no tiene ese mapeo.
5. Vocabulario compacto sin `<unk>`: las palabras comunes quedan enteras y las raras se arman con piezas; la de palabras tiene vocabulario enorme y no maneja palabras nuevas, la de caracteres da secuencias muy largas (HF, arXiv:1508.07909).
6. La ventana de contexto y el costo se miden en tokens. La frase en espanol dio 18/18/14 tokens (gpt2/cl100k/o200k) contra 10 en ingles en los tres.

</details>

## M1 · Panorama de la IA generativa: conceptos y herramientas

Panorama de herramientas y conceptos que conviene tener ubicados (explicacion propia; el detalle de cada
uno esta en las secciones tematicas).

- **Conceptos centrales:** LLM, prompting, plantillas, RAG y retriever, agentes y sistemas multiagente,
  chain-of-thought, mitigacion de alucinaciones, bases vectoriales, orquestacion, fine-tuning (LoRA/QLoRA).
- **Herramientas por rol:**

| Rol | Ejemplos |
|---|---|
| Modelos y hub | Hugging Face |
| Orquestacion / agentes | LangChain, LangGraph, AutoGen/AG2, CrewAI, BeeAI, LlamaIndex |
| Indices y bases vectoriales | FAISS, Pinecone, Haystack |

- **Tecnicas de prompting:** zero-shot, few-shot, chain-of-thought y prompt chaining.
- **Arquitecturas tipicas:** pipeline RAG (recuperar -> aumentar el prompt -> generar) y sistema multiagente
  (varios agentes con roles distintos que se pasan trabajo).

**Datos que cambiaron:**
- OpenAI o1 figura como deprecado en la API ("o1 is deprecated in the API", https://openai.com/o1/).
- `microsoft/autogen` quedo archivado (sucesor: Microsoft Agent Framework); AG2 es el fork que sigue activo. Detalle en el glosario.

Glosario verificado con links oficiales: [../glosario.md](../glosario.md)

## M1 · Prompt engineering: idea general y datos que cambiaron

Idea general del tema, con lo que cambio desde 2023. El desarrollo completo esta en
[L2](#m1--l2--aprendizaje-en-contexto-in-context-learning-y-prompt-engineering) y en la tabla de tecnicas de L4.

**Ideas centrales**

- **Chatbots clasicos vs LLMs.** Los chatbots tradicionales responden a un conjunto predefinido de consultas
  con respuestas programadas. Los chatbots con LLM generan la respuesta, por eso la conversacion se siente
  natural y cubre consultas que nadie anticipo.
- **La entrada es el control.** El prompt es la unica palanca del usuario: "si entra basura, sale basura".
  Un prompt vago limita lo que el modelo puede dar.
- **Prompt engineering** = disenar, probar e iterar prompts (instrucciones explicitas, contexto, formato)
  para obtener la salida deseada. Es un proceso experimental: probar, mirar la respuesta, ajustar.
- **Prompt "naive" o "estandar":** el que escribiria alguien sin experiencia: la pregunta directa, sin
  ejemplos ni estructura. Es un prompt zero-shot y sirve de linea base para comparar tecnicas mejores.
- **Zero / one / few-shot:** sin ejemplos, con uno, con varios.

**Datos que cambiaron o hay que precisar**

- Google Bard se renombro **Gemini** el 08/02/2024: https://blog.google/products/gemini/bard-gemini-advanced-app/
- ChatGPT se lanzo el 30/11/2022 (research preview): https://openai.com/index/chatgpt/. La cifra de "1 millon
  de usuarios en 5 dias" no figura en el anuncio oficial (sin verificar).
- Los modelos de referencia de 2023 (GPT-3.5) estan superados; los conceptos siguen valiendo.
- Chain-of-thought no exige ejemplos: tambien funciona **zero-shot** agregando una frase como "pensemos paso a
  paso" (Kojima et al., 2022, https://arxiv.org/abs/2205.11916). Es un eje aparte, combinable con zero/few-shot.
- Una definicion de referencia de prompt engineering: https://www.ibm.com/think/topics/prompt-engineering

## M1 · L2 — Aprendizaje en contexto (in-context learning) y prompt engineering

Fuentes oficiales usadas (verificadas el 06/12/2026): paper de GPT-3 (https://arxiv.org/abs/2005.14165),
Min et al. 2022 (https://arxiv.org/abs/2202.12837), IBM (https://www.ibm.com/think/topics/in-context-learning,
https://www.ibm.com/think/topics/prompt-engineering, https://www.ibm.com/docs/en/watsonx/saas?topic=prompts-prompt-tips),
guias de Anthropic y OpenAI (links en cada seccion). Lo que no se pudo confirmar va marcado "(sin verificar)".

### Resumen de la leccion

Mapa mental de la leccion, de lo general a lo practico:

1. **Idea central.** Un modelo ya preentrenado puede resolver una tarea nueva si el prompt le muestra de que
   se trata: instruccion y, opcionalmente, ejemplos. Es el *in-context learning* (ICL). No hay entrenamiento
   adicional ni cambio de parametros; el costo es que todo tiene que caber en la ventana de contexto y se
   reenvia en cada llamada.
2. **Disciplina asociada.** El *prompt engineering* es disenar y refinar esas entradas para guiar al modelo.
   Complementa a la programacion tradicional (no la reemplaza): el codigo arma, valida y encadena prompts; el
   prompt gobierna el comportamiento del modelo dentro de esa pieza.
3. **Anatomia.** Un prompt ordenado se descompone en cuatro funciones: instrucciones (que hacer), contexto
   (rol, reglas, informacion de fondo), datos de entrada (el caso concreto) e indicador de salida (donde y como
   arranca la respuesta).
4. **Ventajas de trabajar asi.** Respuestas mas relevantes y precisas, menos malentendidos, iteracion rapida
   (se edita texto, no se reentrena) y poca necesidad de datos etiquetados.
5. **Por que importa para lo que sigue.** Cuanto mas pertinente y claro es el contexto que recibe el modelo,
   mas relevante es la respuesta; esa es la base de RAG (se recupera contexto y se inyecta en el prompt).

### Definicion precisa de ICL (y un matiz de terminologia)

En el paper de GPT-3 (Brown et al., 2020) "in-context learning" es el "inner loop" que ocurre dentro del
forward pass de cada secuencia: el modelo, ya preentrenado, reconoce o se adapta a la tarea en tiempo de
inferencia a partir del texto de entrada. GPT-3 se aplica "sin gradient updates ni fine-tuning". El paper
evalua tres condiciones (https://arxiv.org/abs/2005.14165):

| Condicion | Demostraciones | Definicion del paper |
|---|---|---|
| Zero-shot | 0 | "no demonstrations are allowed and only an instruction in natural language is given" |
| One-shot | 1 | solo se permite una demostracion |
| Few-shot | K | tantas como entren en la ventana de contexto (tipicamente 10 a 100 con nctx = 2048 tokens) |

**Matiz de terminologia.** En el uso corriente (incluido IBM y el curso) "ICL" se dice cuando se le dan
ejemplos al modelo dentro del prompt. En el paper el termino es mas amplio: zero-shot tambien es una condicion
de ICL, porque solo hay una instruccion y el modelo igual se adapta a la tarea desde el contexto. Las dos
lecturas conviven: en sentido estricto ICL es aprender de lo que hay en el contexto (con 0, 1 o K ejemplos);
en sentido corriente, el caso con demostraciones (one/few-shot). IBM atribuye el concepto al mismo paper
(https://www.ibm.com/think/topics/in-context-learning).

El resultado que hizo famoso al ICL: GPT-3 resolvia muchas tareas con unos pocos ejemplos en el prompt, sin
actualizar pesos, y en varias se acercaba a modelos ajustados especificamente para ellas (mismo paper). Aprender
una tarea "al vuelo" a partir de pocas demostraciones es el beneficio central.

### Que pasa realmente (y que no)

- **No hay actualizacion de pesos.** Los parametros no cambian; el modelo infiere la tarea del texto.
- **El "aprendizaje" dura solo esa llamada.** La API no guarda estado: la proxima llamada, sin los ejemplos,
  arranca de cero. Los ejemplos hay que reenviarlos (y pagarlos en tokens) cada vez.
- **Que aportan los ejemplos** (Min et al., 2022, https://arxiv.org/abs/2202.12837): en clasificacion y
  multiple opcion, reemplazar al azar las etiquetas de las demostraciones casi no baja el desempeno en 12
  modelos (incluido GPT-3). Los ejemplos ayudan sobre todo por mostrar el espacio de etiquetas, la
  distribucion del texto de entrada y el formato de la secuencia. IBM lo resume asi: "the format and
  distribution of the prompt are as important as the labels themselves".
- **Sensibilidad:** segun IBM, cambios chicos en la cantidad, el orden o el formato de los ejemplos pueden
  producir grandes cambios en la salida.

Comparacion con fine-tuning y RAG (que cambia, costo, cuando usar cada uno): ver
[Tuning vs enviar contexto](#tuning-vs-enviar-contexto-caso-llamadas-de-clientes) en L1b, sin repetirla aca.

### Los 4 componentes de un prompt

Estructura de la leccion (instrucciones, contexto, datos de entrada, indicador de salida). IBM lista en
watsonx componentes parecidos: "instruction, context, examples, and cue" y un system prompt opcional
(https://www.ibm.com/docs/en/watsonx/saas?topic=prompts-prompt-tips). La estructura de cuatro partes no
incluye "ejemplos" como quinto componente; en la practica se agregan entre el contexto y la entrada.

| Componente | Que es | Rol de chat | En LangChain |
|---|---|---|---|
| Instrucciones | La tarea concreta que debe hacer el modelo | `system` (o `developer` en OpenAI) | `("system", "...")` |
| Contexto | Rol, reglas, informacion de fondo que acota la respuesta | `system` | mismo mensaje `system` |
| Datos de entrada | El texto concreto a procesar (variable) | `user` / `human` | `("human", "{comentario}")` |
| Indicador de salida | Donde/como arranca la respuesta ("cue", formato) | cierre del mensaje `user` | final del `human`, ej. `Sentimiento:` |

La asignacion a roles es una convencion de diseno (criterio propio). Lo oficial: OpenAI dice que los mensajes
`developer` son instrucciones con prioridad sobre los `user`
(https://developers.openai.com/api/docs/guides/prompt-engineering).

**Ejemplo 1: clasificar un comentario de un restaurante, anotado.**

```text
Clasifica el siguiente comentario de un restaurante como positivo, negativo o neutral.   <- instrucciones
Comentario: La mesa tardo en estar lista pero el guiso estaba excelente.                 <- datos de entrada
Sentimiento:                                                                             <- indicador de salida
```

Ojo: este prompt **no tiene demostraciones, es zero-shot** (en el sentido del paper sigue siendo una
condicion de ICL; en el sentido corriente, todavia no hay "ejemplos"). Tampoco trae contexto explicito: se
puede agregar ("Eres un analista de una cadena de restaurantes. Si el comentario mezcla aspectos buenos y
malos, clasificalo como neutral."). Este comentario es un buen caso de prueba porque es ambiguo (mixto): sin
criterio dado, el modelo puede decir positivo o neutral; con el contexto o con ejemplos mixtos, se fija el
criterio.

Version few-shot (3 demostraciones antes de la entrada):

```text
Clasifica el siguiente comentario de un restaurante como positivo, negativo o neutral.
Comentario: Encontre un pelo en la sopa.
Sentimiento: negativo
Comentario: Los platos son ricos, aunque la porcion es chica.
Sentimiento: neutral
Comentario: Volveria mil veces, todo impecable.
Sentimiento: positivo
Comentario: La mesa tardo en estar lista pero el guiso estaba excelente.
Sentimiento:
```

**Ejemplo 2: extraccion a JSON.**

```text
Extrae del correo el nombre, la fecha y el monto. Responde solo con JSON.      <- instrucciones
Contexto: las fechas van en formato DD/MM/AAAA y el monto es un numero.         <- contexto
Correo: "Hola, soy Ana Perez. Pague $ 12.450,75 el 03/11/2026."                 <- datos de entrada
JSON:                                                                           <- indicador de salida
```

**Ejemplo 3: resumen.**

```text
Resume el texto en 2 oraciones para un publico no tecnico.                     <- instrucciones
Contexto: el resumen es para el boletin interno de una empresa de logistica.   <- contexto
Texto: <aca va el articulo>                                                    <- datos de entrada
Resumen:                                                                       <- indicador de salida
```

Ejemplo ejecutable que arma los 4 componentes con `ChatPromptTemplate`:
[`ejemplos/10_componentes_prompt.py`](ejemplos/10_componentes_prompt.py).

Por que conviene separar las cuatro funciones: un modelo responde mejor cuando sabe que se le pide, bajo que
reglas y sobre que material concreto. Si falta el contexto, el modelo rellena con suposiciones; si falta el
indicador de salida, el formato varia entre llamadas. Mismo principio que despues se usa en RAG: la respuesta
sale tan relevante como el contexto que se le inyecta.

### Ventajas y limitaciones (ICL vs fine-tuning vs entrenamiento tradicional)

| | ICL (prompting) | Fine-tuning | Entrenamiento tradicional (modelo por tarea) |
|---|---|---|---|
| Cuando se adapta el modelo | En el momento de la inferencia, dentro de cada llamada | Antes de usarlo, en un job de entrenamiento adicional | Antes de usarlo, entrenando desde cero |
| Actualiza pesos | No | Si (todos o un adaptador) | Si, desde cero |
| Persistencia de lo "aprendido" | Ninguna: dura una llamada y hay que reenviar los ejemplos | Permanente: queda en los pesos del modelo ajustado | Permanente: queda en el modelo entrenado |
| Reentrenar | No | Cada vez que cambia la tarea/datos | Si |
| Velocidad para empezar | Minutos: se edita el texto | Requiere dataset y un job de tuning | La mas lenta |
| Datos | Unos pocos ejemplos | Dataset etiquetado | Mucho dato etiquetado |
| Limite principal | Ventana de contexto y costo en tokens por llamada | Costo, dataset, que el proveedor lo ofrezca | Costo y datos |
| Tareas complejas / dominios especializados | Puede no alcanzar | Mejor opcion | Posible pero caro |

**ICL reduce la necesidad de fine-tuning, no la elimina.** Para muchas tareas alcanza con un buen prompt, pero
cuando el dominio es muy especializado, la tarea es fija y se dispara a gran escala, o el contexto no alcanza,
ajustar el modelo sigue siendo la eleccion adecuada.

Fuentes: IBM dice que ICL permite adaptar un modelo "sin reentrenamiento ni datos adicionales" y lo
considera mas rapido, adaptable y barato que el ML tradicional; entre sus limitaciones lista escala del
modelo, calidad/sesgo de los datos, transferencia a dominios especializados (pueden hacer falta
demostraciones del dominio "or even traditional fine-tuning"), privacidad y sensibilidad al prompt
(https://www.ibm.com/think/topics/in-context-learning). La columna de entrenamiento tradicional sintetiza
IBM y los apuntes de L1b; el detalle de "velocidad/limite" por celda es criterio propio.

### Limite de la ventana de contexto, medido

La ventana de contexto limita cuantos ejemplos entran: en GPT-3 era nctx = 2048 tokens (10 a 100 ejemplos
segun el paper); hoy las ventanas son mucho mayores, pero cada ejemplo cuesta tokens en cada llamada. Sobre
tokens y tokenizadores, ver M1 · L1c y el ejemplo 09.

Medicion real con `tiktoken` (ejemplo 10, ejecutado el 16/12/2026) del prompt de sentimiento con
instruccion + contexto + resena de entrada + indicador, mas N demostraciones de ~10 palabras:

| Ejemplos | Tokens cl100k_base | Tokens o200k_base |
|---|---|---|
| 0 | 80 | 69 |
| 3 | 150 | 134 |
| 10 | 330 | 301 |
| 50 | 1330 | 1229 |

Aprox. 25,0 tokens por ejemplo (cl100k) y 23,2 (o200k). Con una ventana de 8.000 tokens y 500 reservados
para la respuesta caben unos 296 ejemplos (cl100k) o 320 (o200k) de ese tamano. Salvedades: es una
estimacion (cada modelo tiene su tokenizador y el formato de chat agrega tokens propios); los ejemplos reales
son mas largos; el 50 recicla las 10 demostraciones del banco; y entrar en la ventana no implica que mas
ejemplos mejoren el resultado ni que sea barato: se pagan en cada llamada.

### Guia practica de las guias oficiales

| Tema | Que dicen | Fuente |
|---|---|---|
| Cantidad | Anthropic: "3-5 examples for best results". OpenAI: "a handful", sin numero. IBM watsonx: no recomienda un numero. | https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices, https://developers.openai.com/api/docs/guides/prompt-engineering, https://www.ibm.com/docs/en/watsonx/saas?topic=prompts-prompt-tips |
| Diversidad y relevancia | Anthropic: ejemplos relevantes, diversos y estructurados. OpenAI: mostrar "a diverse range of possible inputs with the desired outputs". | mismas guias |
| Orden | IBM: de simple a complejo. OpenAI: no trata el orden. Anthropic: sin dato verificado sobre orden de ejemplos. | https://www.ibm.com/think/topics/in-context-learning |
| Calidad vs cantidad | IBM: mas ejemplos bien elegidos suelen mejorar, pero pesa mas la calidad; sugiere elegirlos por similitud. | idem |
| Delimitadores | Anthropic: etiquetas XML (`<example>`, `<examples>`, `<instructions>`, `<context>`, `<input>`) para separar instrucciones, contexto, ejemplos y entradas. OpenAI: Markdown y XML para delimitar secciones. | guias de Anthropic y OpenAI |
| Indicador de salida | IBM: el "cue" es texto al final del prompt que encamina el arranque de la salida. Anthropic: dar el formato de salida pedido. | https://www.ibm.com/docs/en/watsonx/saas?topic=prompts-prompt-tips |
| Contexto largo | Anthropic: poner los documentos largos arriba, antes de la consulta, las instrucciones y los ejemplos. | guia de Anthropic |
| Modelos ya tuneados | IBM: con modelos tuneados puede que no hagan falta ejemplos. | tips de watsonx |

### Zero-shot, one-shot, few-shot

Definicion en watsonx: sin ejemplos = zero-shot, un ejemplo = one-shot, dos o mas = few-shot.
https://www.ibm.com/docs/en/watsonx/saas?topic=prompts-prompt-tips (el paper de GPT-3 evalua estos tres
regimenes: https://arxiv.org/abs/2005.14165)

**Como distinguirlos rapido: contar los ejemplos resueltos que ya trae el prompt** (la instruccion no cuenta,
tampoco el caso nuevo que hay que resolver). Cero ejemplos es zero-shot, uno es one-shot, dos o mas es
few-shot. Chain-of-thought no se define por esa cuenta sino por pedir (o mostrar) razonamiento intermedio: es
otro eje y se combina con cualquiera de los tres (zero-shot CoT, few-shot CoT).

```text
# Zero-shot
Clasifica el sentimiento del comentario como positivo, negativo o neutro.
Comentario: "El plato llego frio pero el postre fue excelente."
Sentimiento:
```

```text
# One-shot
Clasifica el sentimiento como positivo, negativo o neutro.
Comentario: "Encontre un pelo en la sopa." -> negativo
Comentario: "El plato llego frio pero el postre fue excelente."
Sentimiento:
```

```text
# Few-shot
Clasifica el sentimiento como positivo, negativo o neutro.
Comentario: "Encontre un pelo en la sopa." -> negativo
Comentario: "Cumple lo que promete." -> neutro
Comentario: "Volveria mil veces, todo impecable." -> positivo
Comentario: "El plato llego frio pero el postre fue excelente."
Sentimiento:
```

Cuando conviene subir de nivel: con zero-shot suele alcanzar una tarea comun y bien definida; si hay
terminologia propia, un formato de salida fijo o criterios de borde (como los casos mixtos de arriba), pasar a
few-shot con 2 o 3 ejemplos que cubran esos casos.

Guia de OpenAI sobre few-shot: mostrar un rango diverso de entradas posibles con la salida deseada y
estructurar los ejemplos con claridad (ej. etiquetas tipo XML).
https://developers.openai.com/api/docs/guides/prompt-engineering
Guia de Anthropic: ejemplos relevantes, diversos y estructurados (en `<example>`/`<examples>`); recomienda 3 a 5.
https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices

### Chain-of-thought (CoT)

Incluir en el prompt ejemplos con **pasos intermedios de razonamiento** mejora el desempeno en aritmetica,
sentido comun y razonamiento simbolico; con un modelo de 540B y ocho ejemplos se reporto SOTA en GSM8K
(Wei et al., arXiv:2201.11903). https://arxiv.org/abs/2201.11903

```text
# CoT few-shot
P: Una libreria tiene 8 estantes con 12 libros cada uno y vende 30. Cuantos libros quedan?
R: Hay 8 x 12 = 96 libros. Vende 30, entonces 96 - 30 = 66. La respuesta es 66.

P: Un colectivo hace 7 viajes por dia con 15 pasajeros cada uno. Cuantos pasajeros lleva en 3 dias?
R:
```

```text
# CoT sin ejemplos (pedido explicito de razonar)
Resuelve el problema pensando paso a paso y da la respuesta final entre <answer></answer>.
```

El segundo formato (pedir razonar y extraer la respuesta en `<answer>`) figura en la guia de Anthropic como
alternativa manual cuando no se usa el modo de "thinking" del modelo
(https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices).
La variante "step by step" sin ejemplos viene de otro paper (Kojima et al. 2022), que no se verifico aqui: sin verificar.

### Buenas practicas (guias oficiales)

- **IBM (tips de watsonx):** los modelos completan texto; arma el prompt con system prompt, instruccion,
  contexto, ejemplos y un *cue* (inicio de la respuesta, ej. "Ideas include:"); agrega detalles
  descriptivos (contenido, estilo, largo) e itera. https://www.ibm.com/docs/en/watsonx/saas?topic=prompts-prompt-tips
  Ademas: prompts claros, concisos y con contexto; instrucciones y ejemplos especificos; refinar de forma
  iterativa; probar en distintos escenarios. https://www.ibm.com/think/topics/prompt-engineering
- **Anthropic:** se claro y directo ("test del colega": si alguien sin contexto se confunde con tu prompt,
  el modelo tambien); da el formato de salida y las restricciones; usa pasos numerados cuando el orden
  importa; estructura con etiquetas XML (`<instructions>`, `<context>`, `<input>`); antes de optimizar
  define criterios de exito y una forma de medirlos.
  https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices
  y https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview
- **OpenAI:** estructura el mensaje de developer en identidad, instrucciones, ejemplos y contexto (en ese
  orden, contexto cerca del final); usa Markdown y XML para delimitar secciones; separa roles
  (`developer` tiene prioridad sobre `user`); fija versiones del modelo y evalua los cambios de prompt con tests.
  https://developers.openai.com/api/docs/guides/prompt-engineering

Plantilla que combina las tres guias:

```text
<rol>Eres un analista de soporte de una tienda online.</rol>
<instrucciones>
1. Clasifica el reclamo en: envio, producto, facturacion.
2. Responde solo con JSON: {"categoria": "...", "urgencia": "alta|media|baja"}.
</instrucciones>
<ejemplos>
<ejemplo>Reclamo: "Me cobraron dos veces" -> {"categoria":"facturacion","urgencia":"alta"}</ejemplo>
<ejemplo>Reclamo: "La caja llego abollada" -> {"categoria":"envio","urgencia":"baja"}</ejemplo>
</ejemplos>
<reclamo>{texto_del_usuario}</reclamo>
```

(Esta plantilla es un ejemplo propio que aplica las practicas citadas; en LangChain va como `PromptTemplate`
con la variable `{texto_del_usuario}`, tema del lab de M1.)

**Herramientas para iterar prompts.** Escribir y probar prompts a mano se vuelve inmanejable al crecer: hay
herramientas para versionarlos y compararlos. En el ecosistema de este curso: *Prompt Lab* de watsonx.ai, un
editor donde se prueba un prompt contra un modelo y se ajustan parametros y ejemplos
(https://www.ibm.com/docs/en/watsonx/saas?topic=prompts-prompt-tips), y el *prompt hub* de LangSmith, que
guarda y versiona plantillas para reutilizarlas desde LangChain (detalle de uso: sin verificar; ver
[LangChain: gratis o pago](#langchain-gratis-o-pago) para el costo de LangSmith).

### Autoevaluacion

1. Un equipo quiere asignar cada consulta interna a 1 de 4 areas, tiene 6 consultas ya etiquetadas y ningun
   presupuesto para entrenar. Que enfoque conviene primero y que haria despues si no alcanza?
   <details><summary>Respuesta</summary>

   ICL few-shot: poner los 6 casos (o 3 a 5 diversos) como demostraciones en el prompt. No hay datos para un
   fine-tuning serio y el ICL no requiere reentrenar. Si despues no alcanza, se evalua tuning.
   </details>

2. Un equipo manda 20 ejemplos en una llamada y el modelo clasifica bien. Al dia siguiente llaman sin los
   ejemplos y el modelo falla. Por que?
   <details><summary>Respuesta</summary>

   El ICL no actualiza pesos: lo "aprendido" vale solo para esa llamada. Hay que reenviar los ejemplos en
   cada llamada (y pagar sus tokens).
   </details>

3. Un prompt trae una instruccion, dos pares entrada/salida ya resueltos y pide "razona paso a paso" antes
   de contestar. Como lo describirias en terminos de zero/one/few-shot y de CoT?
   <details><summary>Respuesta</summary>

   Few-shot (dos demostraciones) combinado con CoT: la cantidad de ejemplos y el pedido de razonamiento son
   ejes independientes.
   </details>

4. Quieres armar un prompt para extraer datos de un correo y entregarlos en JSON. Que escribirias en cada una
   de las cuatro funciones y en que mensaje del chat?
   <details><summary>Respuesta</summary>

   `system`: instrucciones (extrae X, Y, Z; responde solo JSON) y contexto (formatos de fecha, reglas ante
   datos faltantes). `user`: el correo (dato de entrada) y el arranque de la salida (`JSON:`). Si hay
   demostraciones, como pares user/assistant entre ambos. Es una convencion de diseno, no una regla fija.
   </details>

5. Un prompt con 200 ejemplos largos supera la ventana de contexto del modelo. Que opciones hay?
   <details><summary>Respuesta</summary>

   Reducir a 3-5 ejemplos diversos y relevantes, elegirlos por similitud con la consulta (idea tipo RAG),
   usar un modelo con ventana mayor, o pasar a fine-tuning si la tarea es fija y hay dataset.
   </details>

6. Un colega afirma que, como el ICL no entrena nada, el orden y el formato de los ejemplos no importan.
   Que le respondes?
   <details><summary>Respuesta</summary>

   Es falso en la practica: IBM advierte que cambios en cantidad, orden o formato de los ejemplos pueden
   cambiar mucho la salida, y Min et al. muestran que el formato y la distribucion de los ejemplos pesan
   tanto como las etiquetas. Conviene fijar un formato y evaluarlo.
   </details>

7. Cuando preferirias fine-tuning en lugar de seguir sumando ejemplos al prompt?
   <details><summary>Respuesta</summary>

   Tarea fija y de alto volumen, dominio muy especializado, o prompts que ya no caben en la ventana o salen
   caros por llamada, siempre que haya un dataset etiquetado y el proveedor ofrezca tuning.
   </details>

## M1 · L3 — Introduccion a LangChain

Fuentes oficiales (verificadas el 06/12/2026, todas devolvieron HTTP 200): docs de LangChain
([overview](https://docs.langchain.com/oss/python/langchain/overview),
[philosophy](https://docs.langchain.com/oss/python/langchain/philosophy),
[install](https://docs.langchain.com/oss/python/langchain/install),
[models](https://docs.langchain.com/oss/python/langchain/models),
[messages](https://docs.langchain.com/oss/python/langchain/messages),
[retrieval](https://docs.langchain.com/oss/python/langchain/retrieval),
[short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)),
la referencia de la API ([reference.langchain.com](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable)),
el codigo de los paquetes instalados en `.venv` (langchain 1.5.2, langchain-core 1.9.1), IBM
([ibm.com/think/topics/langchain](https://www.ibm.com/think/topics/langchain)) y el paper de RAG
([arXiv 2005.11401](https://arxiv.org/abs/2005.11401)). Lo que no se pudo confirmar va marcado "(sin verificar)".
Ya cubierto en otras secciones y no se repite: costo y LangSmith en [LangChain: gratis o pago](#langchain-gratis-o-pago),
piezas basicas en [Vision general del certificado](#vision-general-del-certificado),
RAG vs tuning en [Tuning vs enviar contexto](#tuning-vs-enviar-contexto-caso-llamadas-de-clientes) (L1b) y
prompts/`ChatPromptTemplate` en [M1 · L2](#m1--l2--aprendizaje-en-contexto-in-context-learning-y-prompt-engineering).

### Resumen de la leccion

Ideas clave, ordenadas por el problema que resuelven:

- **Para que existe.** Una app con LLM rara vez es una sola llamada: hay que traer datos, prepararlos,
  consultar el modelo y dar forma a la salida. LangChain es el framework que ordena ese recorrido con piezas
  estandar que se conectan entre si.
- **Que lo hace util (tres propiedades).**
  - *Modularidad:* cada componente se reemplaza sin tocar el resto.
  - *Extensibilidad:* se suman capacidades propias (tools, pasos, proveedores).
  - *Descomposicion:* una tarea compleja se parte en pasos chicos que se prueban por separado.
- **Donde se aplica.** Resumir documentos largos, extraer campos, responder preguntas sobre documentos propios
  y generar contenido; para la busqueda semantica se apoya en bases vectoriales.
- **Patron estrella: Q&A sobre documentos.** Documentos -> embeddings -> vector DB -> recuperar lo relevante
  -> el LLM responde con ese contexto. Si ademas se tiene en cuenta el historial de la conversacion y se pide
  aclaracion ante preguntas ambiguas, sube la precision.

### Que es LangChain hoy (v1)

La docs oficial lo presenta como un framework para armar agentes y apps con LLMs; IBM lo define como un
"open source orchestration framework" con "modular components" que se pueden "chain together".
Tres puntos que conviene tener claros:

- **No es solo de Python.** Existe en **Python y JavaScript/TypeScript** (IBM: "Available in both Python- and
  Javascript-based libraries"; docs de JS: https://docs.langchain.com/oss/javascript/langchain/overview). El
  lanzamiento de la version JS fue en 01/2023 (https://docs.langchain.com/oss/python/langchain/philosophy). Estos
  apuntes usan Python (requiere 3.11 o superior: https://docs.langchain.com/oss/python/langchain/install).
- **"Chains" cambio de significado con la v1** (20/10/2025). Las chains y agentes viejos se reemplazaron por
  **una sola abstraccion de alto nivel: `create_agent`**, construida sobre LangGraph; los viejos viven en el paquete
  `langchain-classic` (https://docs.langchain.com/oss/python/langchain/philosophy). Lo que se suele llamar "chain"
  (`prompt | llm | parser`) sigue siendo valido, pero es **LCEL** sobre `Runnable` (en `langchain-core`), no una
  clase `Chain`. Las docs v1 no traen una pagina dedicada a LCEL (no figura en
  https://docs.langchain.com/llms.txt); la referencia esta en
  https://reference.langchain.com/python/langchain-core/runnables/base/Runnable.
- **Sirve para mas que texto.** Las docs lo plantean como estandarizar modelos y orquestar flujos que interactuan con
  datos y computo externos (https://docs.langchain.com/oss/python/langchain/philosophy).

**Cadena vs agente.** Una *cadena* (LCEL) tiene un recorrido fijo: el programador decide los pasos y su orden
(`prompt | llm | parser`). Un *agente* (`create_agent`) es un modelo que llama tools en un loop: en cada vuelta decide
si responde o si usa una tool, y repite hasta terminar (https://docs.langchain.com/oss/python/langchain/agents). Regla
practica: pasos conocidos de antemano, cadena; pasos que dependen de lo que va saliendo, agente. Verificado con el
modelo falso:

```python
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from modelo import obtener_modelo

llm = obtener_modelo(respuestas_fake=["Resumen breve."])
cadena = ChatPromptTemplate.from_template("Resume: {texto}") | llm | StrOutputParser()   # orden fijo

@tool
def estado_pedido(numero: str) -> str:
    """Devuelve el estado de un pedido."""
    return "en camino"

agente = create_agent(llm, tools=[estado_pedido])    # el modelo decide si usa la tool y cuantas veces
r = agente.invoke({"messages": [{"role": "user", "content": "Donde esta el pedido 42?"}]})
```

#### Arquitectura de paquetes

| Paquete | Que contiene | Ejemplo en este repo |
|---|---|---|
| `langchain-core` | Abstracciones base: `Runnable`, mensajes, prompts, parsers, `Embeddings`, `VectorStore`, `Document`, tools. Sin integraciones concretas | `from langchain_core.prompts import ChatPromptTemplate` |
| `langchain` | `create_agent`, `init_chat_model`, middleware. Depende de `langchain-core` y de `langgraph` (verificado en los metadatos instalados) | `from langchain.agents import create_agent` |
| Paquetes de integracion (`langchain-openai`, `langchain-ollama`, `langchain-ibm`, ...) | Un paquete independiente por proveedor (https://docs.langchain.com/oss/python/langchain/install) | `from langchain_ollama import OllamaEmbeddings` |
| `langchain-community` | Integraciones mantenidas por la comunidad (https://github.com/langchain-ai/langchain-community) | requirements.txt |
| `langchain-text-splitters` | Text splitters (https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter) | ejemplo 11 |
| `langchain-classic` | Chains y agentes de antes de la v1 (legacy) | no se usa |
| `langgraph` | Orquestacion de bajo nivel y runtime de los agentes (https://docs.langchain.com/oss/python/langgraph/overview) | curso 07 |
| LangSmith | Plataforma (trazas, evaluacion, deploy); no es una libreria de la app. Ver [gratis o pago](#langchain-gratis-o-pago) y https://docs.langchain.com/langsmith/home | - |

Las integraciones se separaron del paquete principal en 2024 (de ahi la idea de "un paquete por proveedor"). Para
IBM watsonx existe `langchain-ibm` (https://github.com/langchain-ai/langchain-ibm; docs:
https://docs.langchain.com/oss/python/integrations/providers/ibm); no esta instalado en este repo.
Relacion con LangGraph: las docs dicen que LangChain (`create_agent`) es el arnes de alto nivel y LangGraph el
framework de orquestacion de bajo nivel para flujos que mezclan partes deterministas y agenticas
(https://docs.langchain.com/oss/python/langchain/overview).

### Componentes principales

| Componente | Para que sirve | Doc oficial | Donde se ve |
|---|---|---|---|
| Chat model | Interfaz comun para llamar a un LLM de chat de cualquier proveedor (`init_chat_model`) | [models](https://docs.langchain.com/oss/python/langchain/models) | `ejemplos/modelo.py`, 03 |
| Mensajes | Entrada/salida del modelo: `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`; el contenido puede ser texto o bloques multimodales | [messages](https://docs.langchain.com/oss/python/langchain/messages) | ejemplo 10 |
| Prompt template | Prompt reutilizable con variables | [ChatPromptTemplate](https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate) | ejemplos 01, 02, 10 |
| Output parser / salida estructurada | Convierte la respuesta en texto limpio, JSON u objeto tipado | [structured output](https://docs.langchain.com/oss/python/langchain/structured-output), [StrOutputParser](https://reference.langchain.com/python/langchain-core/output_parsers/string/StrOutputParser) | ejemplos 03, 04 |
| Tool | Funcion que el modelo puede pedir ejecutar | [tools](https://docs.langchain.com/oss/python/langchain/tools) | ejemplo 05; curso 06 |
| Agente | El LLM decide en un loop que tool usar; `create_agent` | [agents](https://docs.langchain.com/oss/python/langchain/agents) | ejemplo 05; cursos 06, 07 |
| Document loader | Lee una fuente (PDF, web, Drive...) y devuelve `Document`s | [loaders](https://docs.langchain.com/oss/python/integrations/document_loaders) | curso 02 |
| Text splitter | Parte documentos largos en fragmentos | [splitters](https://docs.langchain.com/oss/python/integrations/splitters) | ejemplo 11; curso 02 |
| Embeddings | Convierte texto en vectores | [embeddings](https://docs.langchain.com/oss/python/integrations/text_embedding) | ejemplo 11; cursos 02, 03 |
| Vector store | Guarda vectores y busca por cercania | [vector stores](https://docs.langchain.com/oss/python/integrations/vectorstores) | ejemplo 11; curso 03 |
| Retriever | Interfaz "pregunta -> documentos relevantes" (es un `Runnable`) | [retrievers](https://docs.langchain.com/oss/python/integrations/retrievers) | ejemplo 11; curso 04 |
| Memoria | En v1: memoria de corto plazo = estado del agente guardado por un checkpointer; de largo plazo = store | [short-term](https://docs.langchain.com/oss/python/langchain/short-term-memory), [long-term](https://docs.langchain.com/oss/python/langchain/long-term-memory) | ejemplo 11 (D); curso 07 |

Cursos: 02 RAG, 03 bases vectoriales, 04 RAG avanzado y retrievers, 05 multimodal, 06 fundamentos de agentes,
07 agentes con LangChain y LangGraph (los numeros son las carpetas de este repo).

### Las tres propiedades, con codigo

Los fragmentos usan la API instalada (verificados con el modelo falso); con un proveedor real solo cambia la cadena
del modelo.

**1. Modularidad: componentes intercambiables detras de la misma interfaz.** El modelo se elige con una cadena
`"proveedor:modelo"` (https://reference.langchain.com/python/langchain/chat_models/base/init_chat_model) y todo lo demas
queda igual; cada pieza es un `Runnable` con `invoke`/`batch`/`stream`
(https://reference.langchain.com/python/langchain-core/runnables/base/Runnable).

```python
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("Resume en una frase: {texto}")

for nombre in ["ollama:llama3.2", "openai:gpt-4o-mini"]:   # solo cambia esta cadena
    llm = init_chat_model(nombre)
    cadena = prompt | llm | StrOutputParser()               # la cadena no se toca
    print(cadena.invoke({"texto": "..."}))                  # tambien .batch([...]) y .stream({...})
```

**2. Extensibilidad: sumar una tool, un paso propio o un proveedor nuevo.**

```python
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

@tool
def calcular_iva(monto: float) -> float:
    """Calcula el IVA (21%) de un monto en pesos."""
    return monto * 0.21

limpiar = RunnableLambda(lambda t: {"texto": " ".join(t.split())})   # paso propio = Runnable
cadena = limpiar | prompt | llm | StrOutputParser()                   # se compone como cualquier otro
```

Una tool se pasa a `create_agent(llm, tools=[calcular_iva])` (ejemplo 05). Un proveedor nuevo es instalar su paquete
de integracion (`pip install langchain-ibm`) y usar su nombre en `init_chat_model`/su clase; el resto no cambia.
Referencias: [`tool`](https://reference.langchain.com/python/langchain-core/tools/convert/tool),
[`RunnableLambda`](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableLambda).

**3. Descomposicion: una tarea compleja como una secuencia de pasos pequenos.** Es el *prompt chaining* de
L2: la salida de un paso es la entrada del siguiente. Extraer -> procesar -> generar:

```python
from langchain_core.runnables import RunnableParallel

extraer = ChatPromptTemplate.from_template("Lista los reclamos del correo:\n{correo}") | llm | StrOutputParser()
priorizar = ChatPromptTemplate.from_template("Ordena por urgencia:\n{reclamos}") | llm | StrOutputParser()
redactar = ChatPromptTemplate.from_template("Redacta una respuesta amable:\n{prioridades}") | llm | StrOutputParser()

flujo = (
    RunnableParallel(reclamos=extraer)          # paso 1: extraccion
    | RunnableParallel(prioridades=priorizar)   # paso 2: procesamiento
    | redactar                                  # paso 3: generacion
)
respuesta = flujo.invoke({"correo": "..."})
```

Cada paso se prueba y se ajusta por separado (se puede usar un modelo chico para extraer y uno mas capaz para
redactar); eso es lo que "descomponer" aporta frente a un unico prompt gigante. Si los pasos no son fijos y el modelo
debe decidirlos, se pasa de una chain a un agente (ver [Vision general](#vision-general-del-certificado)).

### Casos de uso, con un mini diseno

| Caso | Diseno minimo | Piezas |
|---|---|---|
| Resumir documentos complejos | Si cabe en el contexto: un prompt. Si no: partir (splitter), resumir cada fragmento y resumir los resumenes (map-reduce, a mano con `batch`) | splitter, prompt, `batch`, parser |
| Extraer datos clave | Prompt con esquema + salida estructurada (`JsonOutputParser` o `with_structured_output`) para obtener campos tipados (fecha, monto, nombre) | prompt, modelo, salida estructurada (ejemplo 04) |
| Q&A avanzado | RAG sobre los documentos de la empresa; el modelo responde citando fuentes | loader, splitter, embeddings, vector store, retriever (ejemplo 11) |
| Generar contenido | Plantilla con tono/publico/largo como variables; opcional: paso de revision | prompt template, modelo, parser (ejemplos 01, 07) |

**Multimodal: que hace LangChain y que no.** Segun las docs actuales, los mensajes de LangChain **ya traen tipos estandar para imagen, audio,
video y archivos** (bloques de contenido, p. ej. `{"type": "image", "url": ...}`) que se usan igual entre proveedores,
y los chat models pueden aceptar datos multimodales como entrada y generarlos como salida
(https://docs.langchain.com/oss/python/langchain/messages). Lo que no hace LangChain es **entender** la imagen: eso
lo hace un modelo que la soporte (el modelo elegido debe ser multimodal). Las bibliotecas externas se usan para
preparar o producir datos (leer un archivo, extraer frames de un video, transcribir audio con otro modelo). Se profundiza
en el curso 05.

```python
from langchain_core.messages import HumanMessage

msg = HumanMessage(content_blocks=[
    {"type": "text", "text": "Describe la imagen."},
    {"type": "image", "url": "https://example.com/foto.jpg"},
])
# llm.invoke([msg])   # solo funciona si el modelo acepta imagenes
```

### Flujo de un sistema de Q&A (RAG)

El paper original de RAG combina memoria parametrica (el modelo) con memoria no parametrica (un indice de documentos)
([Lewis et al., 2020](https://arxiv.org/abs/2005.11401)); las docs de LangChain lo explican como remedio para dos limites
del LLM: contexto finito y conocimiento estatico (https://docs.langchain.com/oss/python/langchain/retrieval).
Son **dos fases**:

```text
INDEXACION (una vez, o cuando cambian los documentos)
  fuentes -> [Document loader] -> Documents -> [Text splitter] -> fragmentos
          -> [Embeddings] -> vectores -> [Vector store]

CONSULTA (en cada pregunta)
  pregunta -> [Embeddings] -> vector de la pregunta
           -> [Vector store / Retriever] -> k fragmentos mas cercanos
           -> [Prompt: contexto + pregunta] -> [Chat model] -> [Parser] -> respuesta (con fuentes)
```

| Paso | Clase de LangChain | En el ejemplo 11 |
|---|---|---|
| Cargar | `Document`, loaders (`PyPDFLoader`, `WebBaseLoader`, ...) | `Document(page_content, metadata)` escritos a mano |
| Partir | `RecursiveCharacterTextSplitter(chunk_size, chunk_overlap)` | `split_documents` |
| Embeber | `Embeddings` (`OllamaEmbeddings`, `OpenAIEmbeddings`, ...) | `DeterministicFakeEmbedding` u `OllamaEmbeddings` |
| Guardar | `VectorStore` (`InMemoryVectorStore`, Chroma, FAISS, ...) | `InMemoryVectorStore.from_documents` |
| Recuperar | `vectorstore.as_retriever(search_kwargs={"k": 3})` | `retriever` |
| Generar | `ChatPromptTemplate`, chat model, `StrOutputParser` | `retriever \| format_docs \| prompt \| llm \| parser` |

Ejemplo ejecutable: [`ejemplos/11_qa_rag_minimo.py`](ejemplos/11_qa_rag_minimo.py). RAG a fondo esta en los cursos 02 a 04.
Para decidir RAG vs fine-tuning, ver [Tuning vs enviar contexto](#tuning-vs-enviar-contexto-caso-llamadas-de-clientes).

**Embeddings, explicados simple.** Un embedding es una lista de numeros (un vector) que representa el significado de un
texto; textos parecidos dan vectores parecidos. "Parecido" se mide con la **similitud coseno**: el coseno del angulo entre
dos vectores (1 = misma direccion, 0 = sin relacion). Ejemplo de juguete con 3 dimensiones (numeros inventados; un
embedding real tiene cientos o miles de dimensiones):

| Palabra | Vector | cos con "gato" |
|---|---|---|
| gato | (0,9 ; 0,8 ; 0,1) | 1,00 |
| perro | (0,8 ; 0,9 ; 0,2) | 0,99 |
| auto | (0,1 ; 0,2 ; 0,9) | 0,30 |

`coseno(a, b) = (a . b) / (|a| |b|)`. Para "gato" y "perro": `(0,72 + 0,72 + 0,02) / (1,21 x 1,22) = 0,99`. Buscar
"mascota" devolveria gato y perro antes que auto aunque no compartan letras. La vector store hace esto a escala: embebe la
pregunta y devuelve los k fragmentos de mayor similitud. Por eso el modelo de embeddings es el que da la calidad de la
busqueda: con `DeterministicFakeEmbedding` (hash del texto) no hay significado y los puntajes del ejemplo no tienen sentido.

### "Dialog flow": contexto de la conversacion y preguntas aclaratorias

"Dialog flow" no es un termino de la documentacion de LangChain (sin verificar en fuente oficial); aca se lee como
"conversacion con contexto". Dos ideas:

- **Contexto de la conversacion = historial de mensajes.** Un LLM no recuerda nada entre llamadas
  (como el ICL de L2): la app reenvia el historial (`HumanMessage`/`AIMessage`) en cada llamada, y ese historial crece y
  pelea con la ventana de contexto. En LangChain v1 la forma documentada es la **memoria de corto plazo del agente**: se
  crea el agente con un `checkpointer` y cada conversacion se identifica con un `thread_id`
  (https://docs.langchain.com/oss/python/langchain/short-term-memory). El historial queda guardado en el estado del agente.

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

agente = create_agent(llm, tools=[], checkpointer=InMemorySaver())
hilo = {"configurable": {"thread_id": "cliente-1"}}
agente.invoke({"messages": [{"role": "user", "content": "Soy Ana."}]}, hilo)
r = agente.invoke({"messages": [{"role": "user", "content": "Como me llamo?"}]}, hilo)
# r["messages"] trae los 4 mensajes: el segundo turno ve el primero
```

  `InMemorySaver` es para pruebas (se pierde al cerrar el proceso); en produccion se usa un checkpointer con base de datos.
  El ejemplo 11 (parte D) muestra la mecanica a mano: una lista de mensajes que se reenvia con `MessagesPlaceholder`.
- **Preguntas aclaratorias.** Si la pregunta es ambigua ("y cuanto cuesta?"), el retriever no sabe que buscar. Dos
  tecnicas de diseno (no de la libreria): reescribir la pregunta usando el historial antes de buscar, o hacer que el
  modelo pregunte "a cual producto te referis?" cuando no hay suficiente informacion (se logra con instrucciones en
  el prompt de sistema; es criterio propio). Mas precision, a cambio de un turno extra.

### Confusiones frecuentes

- **LangChain no es solo de Python.** Hay version de Python y de JavaScript/TypeScript, cada una con sus docs.
- **"Chain" ya no es una clase.** Como idea (encadenar recuperacion, extraccion, procesamiento y generacion) sigue
  vigente; en v1 se implementa con LCEL sobre `Runnable`, y las `Chain` clasicas viven en `langchain-classic`.
- **Multimodal no significa que LangChain "vea" imagenes.** Los mensajes traen bloques estandar para imagen, audio y
  video, pero quien interpreta el contenido es el modelo, que tiene que ser multimodal. Las librerias externas sirven
  para preparar o transcribir los datos.
- **"Integrarse con bases vectoriales" es la interfaz `VectorStore`.** Cada proveedor aporta su paquete que la
  implementa (decenas de integraciones: https://docs.langchain.com/oss/python/integrations/vectorstores).
- **El "dialog flow" no es una clase de LangChain.** Es un concepto de diseno (conversacion con contexto y
  preguntas aclaratorias). El contexto se maneja con historial o con un checkpointer.
- **Un Q&A no es solo documentos -> embeddings -> vector DB.** Antes de embeber hay que partir los documentos
  (splitter); sin ese paso, los documentos largos no entran bien ni en el embedding ni en el prompt.
- **Una cadena no es un agente.** La cadena sigue un recorrido fijo; el agente decide en cada vuelta que tool usar.

### Autoevaluacion

1. Un companero dice "LangChain es solo para Python". Que respondes?
   <details><summary>Respuesta</summary>

   Falso: hay version de Python y de JavaScript/TypeScript, con docs propias.
   </details>

2. Quieres pasar de `ollama:llama3.2` a `openai:gpt-4o-mini` sin tocar la cadena `prompt | llm | parser`. Que propiedad
   lo permite y que cambias?
   <details><summary>Respuesta</summary>

   Modularidad: todos son `Runnable`s con la misma interfaz. Solo cambia la cadena que se le pasa a `init_chat_model`
   (y se instala el paquete de integracion si hace falta).
   </details>

3. Tienes una funcion que consulta el estado de un pedido. Como la expones para que un agente la use?
   <details><summary>Respuesta</summary>

   Extensibilidad: la decoras con `@tool` (con docstring y type hints) y la pasas en `create_agent(llm, tools=[...])`.
   </details>

4. Un correo largo pide tres cosas distintas y un unico prompt falla. Como lo redisenas?
   <details><summary>Respuesta</summary>

   Descomposicion: pasos encadenados con LCEL (extraer pedidos -> procesar/priorizar -> redactar respuesta), cada uno con
   su prompt, probable y ajustable por separado.
   </details>

5. En un RAG, que se hace en la fase de indexacion y que en la de consulta? Que paso suele olvidarse?
   <details><summary>Respuesta</summary>

   Indexacion: cargar, partir, embeber, guardar. Consulta: embeber la pregunta, recuperar los k fragmentos mas
   cercanos, armar el prompt con ese contexto y generar. Suele olvidarse partir los documentos (splitter).
   </details>

6. El usuario pregunta "y cuanto cuesta?" tras hablar de un plan. El retriever devuelve fragmentos irrelevantes. Por
   que, y que haces?
   <details><summary>Respuesta</summary>

   El retriever solo ve la ultima pregunta, sin el contexto de la conversacion. Se reescribe la pregunta usando el historial
   antes de buscar ("cuanto cuesta el plan Pro?") o se pide una aclaracion. El historial se mantiene con mensajes
   reenviados o con un checkpointer y `thread_id` en un agente.
   </details>

7. Un flujo siempre hace lo mismo (traer ficha, resumir, formatear) y otro debe decidir segun la consulta si busca en
   una base o calcula algo. Cual conviene resolver con cadena y cual con agente?
   <details><summary>Respuesta</summary>

   El primero, con una cadena LCEL (pasos y orden conocidos). El segundo, con un agente (`create_agent` con tools): el
   modelo decide en un loop que tool usar y cuando terminar.
   </details>
## M1 · L4 — Metodos avanzados de prompt engineering

Fuentes oficiales (verificadas el 06/12/2026, HTTP 200 salvo lo indicado): papers en arXiv
([CoT 2201.11903](https://arxiv.org/abs/2201.11903), [zero-shot CoT 2205.11916](https://arxiv.org/abs/2205.11916),
[self-consistency 2203.11171](https://arxiv.org/abs/2203.11171), [GPT-3 2005.14165](https://arxiv.org/abs/2005.14165)),
guias de [OpenAI para modelos de razonamiento](https://developers.openai.com/api/docs/guides/reasoning-best-practices) y
de [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices),
[IBM sobre CoT](https://www.ibm.com/think/topics/chain-of-thoughts), docs de LangChain y de LangSmith. Lo que no se pudo
confirmar va marcado "(sin verificar)". Zero/one/few-shot y CoT basico ya estan en
[M1 · L2](#zero-shot-one-shot-few-shot) y [CoT](#chain-of-thought-cot); los componentes de LangChain en
[M1 · L3](#m1--l3--introduccion-a-langchain). Aca se profundiza, no se repite.

### Resumen de la leccion

La leccion arma una escalera de tecnicas, de la mas barata a la mas cara, y las baja a codigo con LangChain.

| Escalon | Idea | Donde esta en estos apuntes |
|---|---|---|
| Ejemplos en el prompt | zero, one y few-shot: 0, 1 o varios ejemplos resueltos | [L2](#zero-shot-one-shot-few-shot) |
| Razonamiento visible | chain-of-thought: el modelo escribe los pasos antes de responder | [CoT en detalle](#chain-of-thought-en-detalle) |
| Votacion | self-consistency: N respuestas independientes y gana la mas repetida | [Self-consistency](#self-consistency-en-detalle) |
| Plantillas en codigo | `PromptTemplate` y `FewShotPromptTemplate` | [Plantillas y few-shot](#langchain-plantillas-y-few-shot-en-codigo) |
| Banco de pruebas | Playground, Prompt Lab, LangSmith, Hugging Face | [Herramientas](#herramientas-para-crear-probar-y-optimizar-prompts) |

Las tecnicas se apilan: few-shot, CoT y self-consistency se pueden usar en el mismo prompt. Cuando los pasos no son fijos
y el modelo tiene que decidir que herramienta llamar, ya no alcanza una plantilla: hace falta un agente.

### Mapa de tecnicas

| Tecnica | Que resuelve | Costo (llamadas / tokens) | Cuando usarla | Fuente |
|---|---|---|---|---|
| Zero-shot | Tarea simple y bien descrita | 1 llamada, prompt corto | Primer intento siempre | [GPT-3](https://arxiv.org/abs/2005.14165) |
| One/few-shot | Fijar formato y criterio con ejemplos | 1 llamada, tokens por cada ejemplo | Formato exacto, clasificacion con criterio propio | [GPT-3](https://arxiv.org/abs/2005.14165) |
| CoT few-shot | Razonamiento de varios pasos (aritmetica, logica) | 1 llamada, salida mas larga | Ejemplos resueltos con razonamiento | [Wei et al.](https://arxiv.org/abs/2201.11903) |
| CoT zero-shot | Lo mismo sin armar ejemplos: "Let's think step by step" | 1 llamada, salida mas larga | Cuando no hay ejemplos a mano | [Kojima et al.](https://arxiv.org/abs/2205.11916) |
| Self-consistency | Reducir errores de un solo camino de razonamiento | N llamadas (N caminos) | Respuesta final unica y verificable; el error cuesta mas que N llamadas | [Wang et al.](https://arxiv.org/abs/2203.11171) |
| Prompt chaining | Tarea larga partida en pasos con salidas inspeccionables | K llamadas encadenadas | Revisar entregables intermedios, pipelines fijos, autocorreccion (borrador, revision, refinado) | [guia de Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices) ("Chain complex prompts") |

### Chain-of-thought en detalle

Lo que reporta el paper de Wei et al. (abstract): las capacidades de razonamiento "emergen naturalmente en modelos de
lenguaje suficientemente grandes" con unos pocos ejemplos con razonamiento; con 8 ejemplos y un modelo de 540B se logra
el estado del arte en GSM8K. Kojima et al. muestran que alcanza con agregar "Let's think step by step" antes de la
respuesta: con InstructGPT (text-davinci-002) MultiArith pasa de 17,7 % a 78,7 % y GSM8K de 10,4 % a 40,7 %. Lectura
practica: CoT ayuda en tareas de razonamiento de varios pasos y depende del tamano del modelo; en un modelo chico
puede no aportar (el paper habla de emergencia con la escala; los numeros por tamano no se citan aqui: sin verificar).

Ejemplo anotado (problema de negocio):

```text
Problema: Un local compra 3 cajas de 24 alfajores a $ 9.600 cada caja. Vende 60 alfajores
a $ 650 y el resto a $ 400. Cual es la ganancia total?

# Respuesta directa (un salto, facil que falle)
-> $ 10.200                                   # olvido vender los 12 restantes

# CoT: cada paso intermedio queda escrito y se puede revisar
Costo: 3 x 9.600 = 28.800.                    # paso 1: costo
Alfajores: 3 x 24 = 72; resto = 72 - 60 = 12. # paso 2: el dato que la directa omitio
Ingreso: 60 x 650 = 39.000; 12 x 400 = 4.800; total 43.800.   # paso 3
Ganancia: 43.800 - 28.800 = 15.000.           # paso 4
Respuesta final: $ 15.000                     # delimitador facil de extraer
```

**Extraer la respuesta final.** El razonamiento es texto libre; el programa necesita solo el resultado. Se le pide al
modelo una ultima linea con formato fijo (`Respuesta final: ...`) o una etiqueta como `<answer></answer>` (la guia de
Anthropic recomienda poner la respuesta final en etiquetas dedicadas) y se extrae con una regex. Pasos del ejemplo 12:
el prompt define el formato, `PATRON_FINAL` captura el numero y se convierte (en ARS el `.` son miles). Si la regex no
encuentra el delimitador, esa muestra se descarta, no se inventa un valor.

### Self-consistency en detalle

Algoritmo (Wang et al., abstract): en lugar de tomar el camino unico de la decodificacion greedy, se **muestrean varios
caminos de razonamiento** y se elige la respuesta mas consistente, marginalizando los caminos.

1. Prompt con CoT (idealmente few-shot).
2. Pedir N respuestas con `temperature` > 0 (sin aleatoriedad saldrian N copias casi iguales). Ver la
   [temperatura en L1](#como-un-llm-genera-texto).
3. Extraer la respuesta final de cada una (regex sobre el delimitador).
4. Votacion mayoritaria: gana la respuesta mas repetida (`collections.Counter`).

Por que funciona: un problema complejo admite varias formas de pensar que llegan a la misma respuesta correcta,
mientras que los errores tienden a dispersarse en respuestas distintas. Resultados del paper sobre CoT: GSM8K +17,9,
SVAMP +11,0, AQuA +12,2, StrategyQA +6,4, ARC-challenge +3,9 (puntos porcentuales).

Ejemplo numerico (el del script 12, N = 5, temperature 0,8):

| Muestra | Respuesta final |
|---|---|
| 1 | $ 15.000 |
| 2 | $ 10.200 |
| 3 | $ 15.000 |
| 4 | $ 10.200 |
| 5 | $ 15.000 |

Votos: $ 15.000 = 3, $ 10.200 = 2. Gana $ 15.000 (3 de 5). Cada muestra por separado tiene 60 % de acierto en este
caso; el voto da la correcta, pero con 5 muestras puede perder si los errores coinciden (un error sistematico se
repite igual en todas).

Trade-off: cuesta N veces las llamadas y los tokens de salida (se paga N x) y sube la latencia salvo que se paralelicen.
No sirve para texto libre (resumenes, redaccion): no hay una "respuesta" que contar. Si la temperatura es 0, el voto
no aporta.

### Few-shot + CoT + self-consistency combinados

Es la configuracion del paper de self-consistency: prompt few-shot con ejemplos que incluyen razonamiento (CoT), y en
lugar de la decodificacion greedy, N muestras + voto. Las tres capas se suman: los ejemplos fijan el formato, el
razonamiento habilita los pasos, el voto filtra los errores aleatorios. En el ejemplo 12 el prompt trae un ejemplo
resuelto con `Respuesta final:` (few-shot CoT) y se muestrea N veces. Como en L2, los ejemplos no cambian ningun peso:
valen solo para esa llamada.

### Estado actual: modelos de razonamiento

Los modelos de razonamiento razonan **internamente** antes de contestar; esto cambia el consejo sobre CoT manual.

- OpenAI ([reasoning best practices](https://developers.openai.com/api/docs/guides/reasoning-best-practices)): estos
  modelos rinden mejor con prompts simples y directos; instruir "think step by step" "may not enhance performance (and
  can sometimes hinder it)", y la guia dice "Avoid chain-of-thought prompts": como razonan internamente, pedir "think
  step by step" o "explain your reasoning" es innecesario. En la [guia de reasoning](https://developers.openai.com/api/docs/guides/reasoning)
  el esfuerzo se controla con `reasoning.effort`.
- Anthropic ([extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking) y la
  [guia de prompting](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices)):
  con thinking activado conviene preferir instrucciones generales ("think thoroughly") a un plan paso a paso
  prescripto; los ejemplos multishot funcionan con thinking. El CoT manual figura como alternativa
  ("fallback") cuando el thinking esta apagado.
- Conclusion: CoT manual y self-consistency siguen siendo utiles con modelos que no razonan internamente (por ejemplo
  los chicos o locales de los labs). Con un modelo de razonamiento, no agregar "paso a paso" por reflejo.
  Si hace falta controlar el calculo, usar el parametro de esfuerzo del proveedor.

### Herramientas para crear, probar y optimizar prompts

- **OpenAI Playground:** interfaz web para iterar prompts; la guia de prompt engineering de OpenAI manda a "Build a
  prompt in the Playground". Entrada: [platform.openai.com/playground](https://platform.openai.com/playground) (200, pero
  requiere login: el contenido de la pagina no se pudo ver sin cuenta).
- **IBM watsonx Prompt Lab:** el entorno de prompts del curso (IBM). Doc oficial:
  [Prompt Lab](https://dataplatform.cloud.ibm.com/docs/content/wsj/analyze-data/fm-prompt-lab.html?context=wx) (200).
  La version de `ibm.com/docs/.../watsonx/saas` devolvio 403 a `curl` (sin verificar su contenido).
- **Hugging Face:** [Inference Providers](https://huggingface.co/docs/inference-providers/index) (llamar modelos por
  API) y [Spaces](https://huggingface.co/docs/hub/spaces-overview) (demos y apps para probar modelos). No es un
  editor de prompts como el Playground; sirve para probar modelos abiertos.
- **LangChain + LangSmith:** plantillas en codigo (abajo) y, para versionar y probar prompts, LangSmith:
  [Prompt & Context Hub](https://docs.langchain.com/langsmith/prompt-engineering) y
  [prompt engineering quickstart](https://docs.langchain.com/langsmith/prompt-engineering-quickstart) (ambos 200).
  El detalle del playground de LangSmith no se verifico (la URL `/langsmith/playground` dio 404). LangSmith es
  comercial con plan gratuito ([ver costos](#langchain-gratis-o-pago)).
- **IBM, vision general:** [prompt engineering](https://www.ibm.com/think/topics/prompt-engineering) y
  [chain of thought](https://www.ibm.com/think/topics/chain-of-thoughts).

### LangChain: plantillas y few-shot en codigo

`PromptTemplate` es un texto con huecos `{variable}` que se completan en cada llamada:

```python
from langchain_core.prompts import PromptTemplate

plantilla = PromptTemplate.from_template("Redacta una descripcion {tono} de un {producto}.")
plantilla.input_variables                                  # ['producto', 'tono'] (orden alfabetico)
plantilla.format(tono="sobria", producto="termo")          # str: "Redacta una descripcion sobria de un termo."
plantilla.invoke({"tono": "sobria", "producto": "termo"})  # StringPromptValue; .to_string() da el mismo texto
```

`.format` devuelve un `str`: solo reemplaza los marcadores por los valores. `.invoke` es la interfaz `Runnable` (la que
usan las cadenas `plantilla | llm`); dentro de una cadena no hace falta llamar a `.format` a mano.
Referencia: [PromptTemplate](https://reference.langchain.com/python/langchain-core/prompts/prompt/PromptTemplate).

**Plantilla vs string escrito a mano.** Un string fijo sirve para una sola consulta; la plantilla es una estructura
reutilizable: se escribe una vez, se versiona y se testea como una pieza, y cada llamada solo aporta los valores. Ademas es
un `Runnable`, o sea que se encadena con `|`. Lo que la plantilla **no** hace, y suele atribuirsele:

| Se le atribuye | Quien lo hace de verdad |
|---|---|
| Controlar el formato de la **salida** | Los output parsers (`StrOutputParser`, `JsonOutputParser`) o `with_structured_output` ([doc](https://docs.langchain.com/oss/python/langchain/structured-output)); ver [ejemplo 04](ejemplos/04_json_output_parser.py). La plantilla solo da forma a la entrada |
| Guardar respuestas en cache | `set_llm_cache(InMemoryCache())` ([set_llm_cache](https://reference.langchain.com/python/langchain-core/globals/set_llm_cache), [InMemoryCache](https://reference.langchain.com/python/langchain-core/caches/InMemoryCache)) |
| Ahorrar tokens | Nadie: la plantilla reemplaza variables y manda el texto completo; una plantilla larga cuesta mas |

```python
# Archivo: plantilla_vs_cache.py  (correr con MODEL=fake desde la raiz del repo)
import sys
sys.path.insert(0, "01-develop-genai-apps-get-started/ejemplos")
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from modelo import obtener_modelo

set_llm_cache(InMemoryCache())
llm = obtener_modelo(respuestas_fake=["respuesta 1", "respuesta 2", "respuesta 3"])
print(llm.invoke("hola").content)   # respuesta 1 (llama al modelo)
print(llm.invoke("hola").content)   # respuesta 1 (sale del cache: el modelo no se vuelve a llamar)
print(llm.invoke("otra").content)   # respuesta 2 (entrada nueva)
set_llm_cache(None)                 # desactivar el cache
```

**Llaves literales.** `PromptTemplate` usa formato f-string por defecto, asi que una llave que no es variable (por ejemplo
un JSON de muestra dentro del prompt) se escribe duplicada: `{{` y `}}`. Sin duplicar, LangChain la toma por una variable y
falla al formatear con `KeyError`.

```python
p = PromptTemplate.from_template('Responde como JSON {{"estado": "..."}}.\nTicket: {texto}')
p.input_variables                       # ['texto']  (las llaves dobles no son variables)
p.format(texto="no abre la app")        # Responde como JSON {"estado": "..."}.\nTicket: no abre la app

PromptTemplate.from_template('JSON {"estado": "x"} {texto}').input_variables   # ['"estado"', 'texto'] -> format() da KeyError
```

El parametro `template_format` acepta `"f-string"` (default), `"jinja2"` y `"mustache"` (ver la referencia de
`PromptTemplate`). Con `"mustache"` las variables van como `{{nombre}}` y las llaves simples son literales
(`PromptTemplate.from_template("Hola {{nombre}}", template_format="mustache").format(nombre="Ana")` da `Hola Ana`).
`jinja2` necesita el paquete `jinja2` y permite logica dentro del template, por eso no conviene usarlo con templates que
escriban terceros (criterio propio, sin verificar en la doc).

`FewShotPromptTemplate`, en 5 pasos (codigo completo en `ejemplos/02_few_shot.py`):

1. Definir la lista de ejemplos (dicts con las claves `texto` y `sentimiento`).
2. Definir `example_prompt`: un `PromptTemplate` que dice como se escribe cada ejemplo.
3. Crear `FewShotPromptTemplate(examples=..., example_prompt=..., prefix=..., suffix=..., input_variables=[...])`:
   `prefix` = instrucciones, `suffix` = entrada nueva con su indicador de salida.
4. `.format(entrada=...)` para ver el prompt final.
5. Conectarlo: `few_shot | llm | StrOutputParser()` y `.invoke(...)`.

Referencia: [FewShotPromptTemplate](https://reference.langchain.com/python/langchain-core/prompts/few_shot/FewShotPromptTemplate).
Ver [ejemplo 01](ejemplos/01_prompt_template.py), [02](ejemplos/02_few_shot.py) y
[12](ejemplos/12_cot_self_consistency.py) (CoT + self-consistency). Para tareas complejas con herramientas, el
agente (`create_agent`) decide los pasos: ejemplo 05 y [L3](#m1--l3--introduccion-a-langchain).

### Confusiones frecuentes

- **Los ejemplos del prompt no entrenan al modelo.** Es aprendizaje en contexto: ningun peso cambia y lo que "aprendio"
  vale solo para esa llamada ([L2](#que-pasa-realmente-y-que-no)).
- **Self-consistency necesita una respuesta final comparable** (un numero, una opcion, una categoria). En texto libre no hay
  nada que contar, y dos buenos resumenes nunca coinciden palabra por palabra.
- **Razonar paso a paso no siempre ayuda.** Con modelos que ya razonan por dentro puede no aportar o incluso estorbar (ver
  [Estado actual](#estado-actual-modelos-de-razonamiento)).
- **Mas muestras no siempre es mejor.** Cada muestra suma costo y latencia, y un error sistematico del modelo se repite en
  todas: el voto solo filtra errores al azar.
- **Playground, Prompt Lab, LangChain y Hugging Face no son lo mismo.** Los dos primeros son interfaces para probar
  prompts; LangChain es codigo; Hugging Face da modelos y demos, no un editor de prompts.
- **Un agente no es solo "una cadena mas grande".** El agente elige los pasos en un loop con herramientas; si los pasos
  son siempre los mismos, una cadena (prompt chaining) alcanza y es mas predecible.

### Autoevaluacion

1. Tienes un problema de aritmetica con 4 pasos y el modelo (no de razonamiento) responde mal en una sola frase. Que
   tecnica pruebas primero y por que?
   <details><summary>Respuesta</summary>

   CoT: pedir razonar paso a paso (zero-shot con "Let's think step by step" o few-shot con ejemplos resueltos) y delimitar
   `Respuesta final:`. Los pasos intermedios quedan explicitos y se pueden revisar.
   </details>

2. El CoT sigue fallando 1 de cada 3 veces. Que agregas y que cuesta?
   <details><summary>Respuesta</summary>

   Self-consistency: N muestras con temperature > 0, extraer la respuesta final de cada una y votar. Cuesta N llamadas
   (tokens y latencia).
   </details>

3. Con `temperature=0` pides 5 muestras para el voto y salen las 5 iguales. Por que?
   <details><summary>Respuesta</summary>

   Sin aleatoriedad el modelo elige siempre el token mas probable, entonces los caminos no son diversos y el voto no aporta.
   Hace falta temperature > 0.
   </details>

4. Quieres usar self-consistency para elegir el mejor resumen de un articulo. Funciona?
   <details><summary>Respuesta</summary>

   No bien: no hay una respuesta final unica que contar; dos resumenes correctos nunca son identicos. Sirve con
   respuestas comparables (numero, categoria, opcion).
   </details>

5. Usas un modelo de razonamiento y tu prompt dice "piensa paso a paso y explica tu razonamiento". Lo dejas?
   <details><summary>Respuesta</summary>

   Segun la guia de OpenAI es innecesario y puede perjudicar; mejor un prompt simple y directo, y si hace falta mas
   calculo, ajustar el esfuerzo de razonamiento. Anthropic recomienda instrucciones generales ("think thoroughly") en
   lugar de un plan paso a paso prescripto.
   </details>

6. En `FewShotPromptTemplate`, que va en `prefix`, que en `suffix` y que en `example_prompt`?
   <details><summary>Respuesta</summary>

   `prefix`: instrucciones. `example_prompt`: la plantilla que formatea cada ejemplo. `suffix`: la entrada nueva con
   el indicador de salida (`Sentimiento:`) y las `input_variables`.
   </details>

7. Quieres que un prompt incluya un ejemplo literal de JSON con llaves, y `format` te tira `KeyError`. Que paso y como
   lo resuelves?
   <details><summary>Respuesta</summary>

   Con f-string, `{"clave": ...}` se lee como una variable llamada `"clave"`. Se duplican las llaves literales (`{{` y
   `}}`) o se pasa a `template_format="mustache"`.
   </details>

8. Tu equipo quiere pagar una sola vez cuando llega la misma consulta dos veces. Cambias el `PromptTemplate`?
   <details><summary>Respuesta</summary>

   No: la plantilla solo arma la entrada. Se activa un cache de LLM con `set_llm_cache(InMemoryCache())`; asi la segunda
   consulta identica no vuelve a llamar al modelo.
   </details>

## M1 · L5 — Metodo de encadenamiento LCEL

Fuentes oficiales (verificadas el 06/12/2026, HTTP 200): [Runnable](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable),
[RunnableSequence](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence),
[RunnableParallel](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableParallel),
[RunnableLambda](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableLambda),
[RunnablePassthrough](https://reference.langchain.com/python/langchain-core/runnables/passthrough/RunnablePassthrough),
[RunnableAssign](https://reference.langchain.com/python/langchain-core/runnables/passthrough/RunnableAssign),
[RunnableBranch](https://reference.langchain.com/python/langchain-core/runnables/branch/RunnableBranch),
[with_fallbacks](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable/with_fallbacks),
[with_retry](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable/with_retry),
[get_executor_for_config](https://reference.langchain.com/python/langchain-core/runnables/config/get_executor_for_config),
docs de [LangChain](https://docs.langchain.com/oss/python/langchain/overview), de
[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) (con su
[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)) y de
[streaming](https://docs.langchain.com/oss/python/langgraph/streaming), y el codigo de `langchain-core` 1.9.1 y
`langgraph` 1.2.25 instalados en `.venv` (cada API se probo ejecutandola). Repos: [langchain-ai/langchain](https://github.com/langchain-ai/langchain),
[langchain-ai/langgraph](https://github.com/langchain-ai/langgraph). Lo que no se pudo confirmar va marcado
"(sin verificar)". Los componentes y las tres propiedades ya estan en [M1 · L3](#m1--l3--introduccion-a-langchain) y las
plantillas en [L2](#m1--l2--aprendizaje-en-contexto-in-context-learning-y-prompt-engineering) y
[L4](#m1--l4--metodos-avanzados-de-prompt-engineering); aca se profundiza en como se conectan. Codigo ejecutable:
[`ejemplos/13_lcel_y_langgraph.py`](ejemplos/13_lcel_y_langgraph.py) (y el basico, [03](ejemplos/03_lcel_chain.py)).

**Ampliacion.** Despues de las secciones basicas se suman, en este orden: el
[pipe desde cero](#el-pipe-desde-cero-como-lo-resuelve-python) y el paso de una [funcion suelta a una cadena](#de-una-funcion-suelta-a-una-cadena-paso-a-paso),
[streaming](#streaming-explicado-por-que-mejora-la-experiencia-y-que-lo-corta) y [async](#async-para-quien-no-lo-conoce-ainvoke-abatch-y-cuando-sirve),
un [caso de ramas en paralelo](#caso-practico-tres-analisis-a-la-vez-y-un-informe-final), la guia de
[cuando pasar a LangGraph](#cuando-pasar-de-lcel-a-langgraph-senales-y-un-flujo-que-crece) y
[como inspeccionar una cadena](#como-inspeccionar-una-cadena). Fuentes de esta ampliacion (HTTP 200 el 16/12/2026):
[modelo de datos de Python](https://docs.python.org/3/reference/datamodel.html), [`asyncio`](https://docs.python.org/3/library/asyncio.html),
[streaming de LangChain](https://docs.langchain.com/oss/python/langchain/streaming),
[observabilidad](https://docs.langchain.com/oss/python/langchain/observability),
[`JsonOutputParser`](https://reference.langchain.com/python/langchain-core/output_parsers/json/JsonOutputParser) y el codigo de
`langchain-core` 1.9.1 y `langgraph` 1.2.25 en `.venv`. Todo bloque de codigo nuevo de esas secciones se corrio tal cual con
`MODEL=fake`, salvo los que se marcan como fragmento. Ejemplo integrador: [`ejemplos/18_app_completa_langchain.py`](ejemplos/18_app_completa_langchain.py).

### Resumen de la leccion

LCEL es la forma de armar un flujo uniendo `Runnable`s con `|`: la salida de cada pieza es la entrada de la siguiente. Solo
hay tres piezas de composicion que importan, y las dos conversiones automaticas se ven en la tabla.

| Pieza | Que hace | Como aparece en el codigo |
|---|---|---|
| `RunnableSequence` | Pasos uno detras de otro | `a \| b \| c` (el pipe la construye) o `RunnableSequence(a, b, c)` |
| `RunnableParallel` | Misma entrada a varias ramas; devuelve un dict `{rama: salida}` | `RunnableParallel(...)` o un dict literal dentro de una cadena (coercion) |
| `RunnableLambda` | Convierte una funcion Python en un paso | `RunnableLambda(f)` o una funcion suelta dentro de una cadena (coercion) |

- Plantillas, modelos y parsers son `Runnable`s: por eso encajan entre si sin adaptadores.
- La coercion es solo esa: dict a `RunnableParallel` y funcion a `RunnableLambda`. Entre `AIMessage`, `str` y `dict` no hay
  conversion automatica; de eso se ocupan los parsers.
- Lo que se hereda gratis: `invoke`, `batch`, `stream` y sus versiones async.
- Para flujos con ciclos o estado compartido el paso siguiente es LangGraph, usando LCEL dentro de cada nodo.

### Que es LCEL y el protocolo Runnable

LCEL no es una libreria aparte: es la forma de **componer objetos `Runnable`**. Un `Runnable` es "una unidad de trabajo
que se puede invocar, procesar por lotes, transmitir, transformar y componer" (docstring de
[`Runnable`](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable)). Prompts, chat models,
parsers, retrievers, tools y hasta un grafo de LangGraph compilado son `Runnable`, por eso se pueden encajar entre si.

| Metodo | Que hace | Notas verificadas |
|---|---|---|
| `invoke` / `ainvoke` | Una entrada -> una salida | `ainvoke` es la version async |
| `batch` / `abatch` | Varias entradas -> varias salidas | Por defecto corre `invoke` en paralelo con un pool de hilos; `config={"max_concurrency": n}` lo limita |
| `stream` / `astream` | Salida en fragmentos a medida que se produce | Una cadena de componentes que streamean (modelo + parser) emite trozos |
| `astream_events` / `astream_log` | Eventos e intermedios | Pensado para depurar y para migrar apps LCEL grandes (docs de streaming) |
| `input_schema` / `output_schema` | Esquema Pydantic de la entrada y la salida | `prompt.input_schema` -> `{'t': {'type': 'string'}}`; el de un parser de texto -> `StrOutputParserOutput` (string) |
| `pipe`, `\|` | Componer | `a \| b` crea un `RunnableSequence` |
| `with_fallbacks`, `with_retry`, `with_config`, `bind` | Envolver con comportamiento extra | Devuelven otro `Runnable` |

Todo `Runnable` compuesto hereda sync, async, batch y streaming sin codigo extra (docstring de `Runnable`).

```text
Entrada (dict)        PromptValue            AIMessage           str
{"concepto": ...} -> ChatPromptValue  ->  (chat model)  ->  StrOutputParser
   ChatPromptTemplate      ChatModel             Parser
```

### RunnableSequence y el operador |

`a | b | c` y `RunnableSequence(a, b, c)` son lo mismo (se comprobo: ambos dan `RunnableSequence` con 3 pasos y
`==` devuelve `True`). Se usa el operador porque es mas corto; la clase sirve cuando los pasos vienen de una lista.

```python
from langchain_core.runnables import RunnableSequence

con_pipe = prompt | llm | StrOutputParser()
con_clase = RunnableSequence(prompt, llm, StrOutputParser())
con_pipe == con_clase                       # True
```

El operador necesita **al menos un `Runnable`** a un lado; el otro puede ser una funcion o un dict (se convierte, ver abajo).
Tipo que sale de cada paso (ejemplo 13, parte A):

| Paso | Recibe | Devuelve |
|---|---|---|
| `ChatPromptTemplate` | `dict` con las variables | `ChatPromptValue` |
| Chat model | `PromptValue`, `str` o lista de mensajes | `AIMessage` |
| `StrOutputParser` | `AIMessage` | `str` (en `langchain-core` 1.9 es un `TextAccessor`, subclase de `str`) |

**Que hace y que no hace el pipe.** Hace una sola cosa: conectar la salida de un paso con la entrada del siguiente y
devolver un `RunnableSequence`. No ejecuta nada en paralelo (eso es `RunnableParallel`), no convierte tipos a mano (la
coercion de dicts y funciones es automatica) y no reemplaza a LangGraph, que cubre ciclos y estado compartido.

**Patron tipico de una cadena LCEL**, en tres pasos: (1) escribir el texto de la plantilla con `{variables}`, (2) crear el
`PromptTemplate` (o `ChatPromptTemplate`) y (3) componer `plantilla | modelo | parser`. No hay un paso de "preprocesar los
datos de entrada para que los tipos sean compatibles": la plantilla recibe un dict y el modelo acepta lo que ella produce.
Tampoco se llama a `.format()` a mano: la plantilla, al ser un `Runnable`, se invoca sola dentro de la cadena.

**LCEL frente a `LLMChain`.** `LLMChain(llm=llm, prompt=prompt)` es la clase vieja que encadena solo prompt y modelo y
esconde el orden dentro del constructor; con LCEL el recorrido se lee de izquierda a derecha y cada paso nuevo (parser,
rama paralela, otra llamada) es un `|` mas. `LLMChain` ya no esta en `langchain` 1.x: la
[guia de migracion](https://docs.langchain.com/oss/python/migrate/langchain-v1) mueve las "legacy chains" al paquete
`langchain-classic` (`from langchain_classic.chains import LLMChain`; se comprobo que ese import funciona, y que
`import langchain.chains` da `ModuleNotFoundError` en este `.venv`). Para codigo nuevo se escribe la cadena LCEL:

```python
# Archivo: llmchain_vs_lcel.py  (correr con MODEL=fake desde la raiz del repo)
import sys
sys.path.insert(0, "01-develop-genai-apps-get-started/ejemplos")
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from modelo import obtener_modelo

try:
    import langchain.chains  # noqa: F401  (existia en langchain 0.x)
    print("langchain.chains existe (version vieja)")
except ModuleNotFoundError:
    print("langchain.chains no existe: LLMChain vive en langchain-classic")

llm = obtener_modelo(respuestas_fake=["Fe"])
cadena = PromptTemplate.from_template("Cual es el simbolo quimico de {elemento}?") | llm | StrOutputParser()  # reemplazo de LLMChain
print(cadena.invoke({"elemento": "hierro"}))      # Fe
```

### El pipe desde cero: como lo resuelve Python

**Idea intuitiva.** Una cadena es una linea de montaje: cada puesto recibe lo que dejo el anterior, hace lo suyo y se lo pasa
al siguiente. `a | b | c` es solo la forma corta de escribir "primero `a`, despues `b`, despues `c`". Lo que parece magia
(`prompt | llm | parser`) es un mecanismo corriente del lenguaje: Python permite que cada clase decida **que significa `|`**
para sus objetos. En el [modelo de datos de Python](https://docs.python.org/3/reference/datamodel.html#object.__or__) hay dos
metodos: `__or__` (el objeto esta a la izquierda: `x | otro`) y `__ror__` (esta a la derecha, y el de la izquierda no supo
resolver la operacion: `otro | x`). Python prueba primero el de la izquierda y, si ese devuelve `NotImplemented` o no existe,
prueba el de la derecha.

`Runnable` define los dos (`Runnable.__or__` y `Runnable.__ror__` en `langchain_core/runnables/base.py`). Por eso hace falta
**un `Runnable` de un lado**: una `lambda` o un `dict` no saben hacer `|`, asi que solo cuando hay un `Runnable` al lado
alguien se hace cargo y convierte al otro (`coerce_to_runnable`: un `Runnable` queda igual, un generador se vuelve
`RunnableGenerator`, un invocable `RunnableLambda`, un `dict` `RunnableParallel`; cualquier otra cosa lanza `TypeError`).
Esta es una version didactica del mecanismo en Python puro (no es el codigo real de LangChain, que ademas maneja config,
async y streaming); corre tal cual, sin modelo:

```python
class Paso:
    """Mini version de un Runnable: sabe invocarse y sabe unirse a otro con |."""

    def __init__(self, funcion):
        self.funcion = funcion

    def invoke(self, entrada):
        return self.funcion(entrada)

    def __or__(self, otro):            # se llama con  paso | otro
        otro = a_paso(otro)
        return Paso(lambda x: otro.invoke(self.invoke(x)))

    def __ror__(self, otro):           # se llama con  otro | paso, si "otro" no sabe hacer |
        return a_paso(otro) | self


def a_paso(objeto):
    """La 'coercion': un Paso queda igual, un dict se vuelve paralelo, una funcion se envuelve."""
    if isinstance(objeto, Paso):
        return objeto
    if isinstance(objeto, dict):
        return Paso(lambda x: {clave: a_paso(v).invoke(x) for clave, v in objeto.items()})
    return Paso(objeto)


mayusculas = Paso(lambda t: t.upper())
cadena = mayusculas | (lambda t: t + "!") | {"texto": lambda t: t, "largo": len}
print(cadena.invoke("hola"))                      # {'texto': 'HOLA!', 'largo': 5}

con_funcion_a_la_izquierda = (lambda t: t.strip()) | mayusculas      # lambda no tiene __or__: Python llama a Paso.__ror__
print(con_funcion_a_la_izquierda.invoke("  hola "))                  # HOLA

try:
    (lambda t: t) | (lambda t: t)                                     # ningun lado sabe hacer |
except TypeError as e:
    print("TypeError:", e)

print({"a": 1} | {"b": 2})                                            # dict | dict es la union de Python
```

Salida: `{'texto': 'HOLA!', 'largo': 5}`, `HOLA`, `TypeError: unsupported operand type(s) for |: 'function' and 'function'` y
`{'a': 1, 'b': 2}`. Se lee asi: la primera linea encadena tres cosas (un `Paso`, una funcion y un `dict`) y devuelve
**un solo objeto** que, al invocarse, corre todo de izquierda a derecha; la tercera muestra por que dos `lambda` no se pueden
unir; y la cuarta, por que `dict | dict` no es una cadena (Python lo resuelve antes de que nadie mire si hay un `Runnable`).
La diferencia mas importante con el codigo real: `Runnable.__or__` **no** devuelve `NotImplemented` cuando no puede convertir
al otro lado; lanza `TypeError` directamente (lo dice su docstring) para que no se cuele un `__ror__` ajeno.

### De una funcion suelta a una cadena, paso a paso

Se parte de una funcion comun y se llega a una cadena con plantilla, modelo y parser. Cada escalon agrega una sola cosa.

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from modelo import obtener_modelo


def limpiar(texto):                       # paso 0: una funcion Python comun
    return " ".join(texto.split())


print(limpiar("  hola    mundo \n"))                                  # hola mundo

paso_limpiar = RunnableLambda(limpiar)    # paso 1: la misma funcion, ahora con invoke/batch/stream
print(paso_limpiar.invoke("  hola    mundo \n"))                     # hola mundo
print(paso_limpiar.batch(["  a   b ", "c    d  "]))                  # ['a b', 'c d']

# paso 2: una cadena de datos. La funcion de la derecha se convierte sola en RunnableLambda.
a_dict = paso_limpiar | (lambda t: {"texto": t})
print(a_dict.invoke("  hola    mundo \n"))                           # {'texto': 'hola mundo'}

# paso 3: se agrega la plantilla, el modelo y el parser
resumir = ChatPromptTemplate.from_template("Resumi en una frase: {texto}")
cadena = a_dict | resumir | obtener_modelo(respuestas_fake=["Saludo al mundo."]) | StrOutputParser()
print(cadena.invoke("  hola    mundo \n"))                           # Saludo al mundo.

# Variante con lambda que arma el prompt: anda, pero no valida variables ni se puede inspeccionar
con_lambda = paso_limpiar | (lambda t: f"Resumi en una frase: {t}") | obtener_modelo(respuestas_fake=["Saludo al mundo."]) | StrOutputParser()
print(con_lambda.invoke("  hola    mundo \n"))                       # Saludo al mundo.

print(resumir.input_schema.model_json_schema()["required"])           # ['texto']
```

Que entra y que sale en cada escalon: `limpiar` recibe un `str` y devuelve un `str`; `paso_limpiar` hace lo mismo pero ahora
tiene `.batch` y `.stream`; `a_dict` convierte ese `str` en `{'texto': ...}`, que es lo que la plantilla necesita porque
espera un dict con su variable; el modelo recibe el `ChatPromptValue` y devuelve un `AIMessage`; el parser lo vuelve `str`.
Un detalle comprobado: una plantilla con **una sola** variable tambien acepta un `str` suelto (`resumir.invoke("hola")`
anda), pero con dos o mas lanza `TypeError: Expected mapping type as input to ChatPromptTemplate. Received <class 'str'>`;
conviene armar siempre el dict, que ademas deja explicito que variable es cual.

| | `RunnableLambda` / funcion | `ChatPromptTemplate` |
|---|---|---|
| Sirve para | Transformar datos: limpiar, filtrar, juntar, calcular, llamar a una API | Armar el prompt: texto fijo mas variables y roles de mensaje |
| Valida las variables | No: es codigo libre | Si: falta una variable y avisa cual (ver [plantillas](#plantillas-paso-a-paso-prompttemplate-chatprompttemplate-variables-y-huecos)) |
| Se puede inspeccionar | Poco (`input_schema` generico) | Si: `input_variables`, `input_schema`, `format_messages` |
| Se integra con few-shot y `MessagesPlaceholder` | No | Si |

Criterio propio: la funcion para **datos**, la plantilla para **prompts**; mezclarlas funciona pero hace mas dificil depurar.

### RunnableParallel y coercion de dicts

`RunnableParallel` da **la misma entrada** a cada rama y devuelve un dict con una clave por rama. Se crea con
`RunnableParallel(a=..., b=...)`, con `RunnableParallel({...})` o con un dict literal **dentro de una cadena**:

```python
from langchain_core.runnables import RunnableLambda, RunnableParallel

paralela = RunnableParallel(resumen=resumen, ejemplo=ejemplo)         # explicito
en_cadena = RunnableLambda(lambda x: x) | {"resumen": resumen, "ejemplo": ejemplo}   # coercion
type(en_cadena.last).__name__                                          # 'RunnableParallel'
```

Como se ejecuta (verificado en el codigo de `langchain-core`):

- **`invoke` (sync):** `RunnableParallel.invoke` abre un `ContextThreadPoolExecutor` (subclase de `ThreadPoolExecutor`,
  que devuelve [`get_executor_for_config`](https://reference.langchain.com/python/langchain-core/runnables/config/get_executor_for_config))
  con `max_workers=config.get("max_concurrency")` y manda cada rama con `executor.submit`. Son **hilos, no procesos**: sirve
  cuando las ramas esperan I/O (llamadas a un LLM), no para calculo puro (GIL).
- **`ainvoke` (async):** usa `asyncio.gather` sobre las ramas. Una funcion sincrona dentro de una rama async se ejecuta
  en el pool de hilos de asyncio ("por defecto ejecutan el equivalente sync con el thread pool de asyncio", docstring).
- Medido con 3 ramas que duermen 0.5 s: `invoke` 0.51 s, `ainvoke` con ramas async 0.50 s, `ainvoke` con ramas sync 0.51 s;
  `batch` de 4 entradas 0.51 s y con `max_concurrency=1` 2.01 s. En el ejemplo 13: 0.31 s en paralelo vs 0.91 s en secuencia.

### RunnableLambda y coercion de funciones

Una funcion de Python se vuelve un paso con `RunnableLambda(fn)`; si compones con `|` junto a un `Runnable`, la funcion se
convierte sola (`RunnableLambda(f) | (lambda x: x * 2)` es un `RunnableSequence` de dos `RunnableLambda`). Una
`lambda` **sola** no se compone con otra `lambda`/dict: ahi sigue siendo Python.

Streaming: un `RunnableLambda` comun recibe la entrada **completa**, asi que corta el streaming (se midio: antes de la lambda
salian 10 fragmentos, despues sale uno solo, `'HOLA MUNDO'`). Para transformar fragmento a fragmento se usa una funcion
generador que recibe un iterador (`RunnableGenerator`, ver su docstring): con `def gen(it): for t in it: yield t.upper()`
se siguieron emitiendo fragmentos.

### RunnablePassthrough, assign e itemgetter

- `RunnablePassthrough()` devuelve la entrada tal cual.
- `RunnablePassthrough.assign(k=fn)` devuelve un `RunnableAssign`: **conserva las claves de entrada y suma las calculadas**.
- `operator.itemgetter("clave")` extrae un campo del dict de entrada; `itemgetter("x") | retriever` funciona porque `|` convierte
  el `itemgetter` (es invocable) en un `RunnableLambda`.

Patron tipico de RAG (ejemplo 13, parte C; parecido al del [11](ejemplos/11_qa_rag_minimo.py)):

```python
rag = (
    {"contexto": itemgetter("pregunta") | retriever | formatear,
     "pregunta": itemgetter("pregunta")}          # dict -> RunnableParallel
    | prompt | llm | StrOutputParser()
)
rag.invoke({"pregunta": "Cuanto demora el envio?"})

# Si la entrada es la pregunta sola (un str): {"context": retriever, "question": RunnablePassthrough()}

RunnablePassthrough.assign(n_docs=lambda d: len(buscar(d["pregunta"]))).invoke({"pregunta": "..."})
# {'pregunta': '...', 'n_docs': 2}
```

### Enrutamiento: RunnableBranch o una funcion que devuelve un Runnable

Dos formas, ambas verificadas:

```python
from langchain_core.runnables import RunnableBranch, RunnableLambda

rama = RunnableBranch(
    (lambda x: isinstance(x, int), lambda x: "entero"),
    (lambda x: isinstance(x, str), lambda x: "texto"),
    lambda x: "otro",                       # el ultimo elemento es el default, sin condicion
)
rama.invoke(1), rama.invoke("a"), rama.invoke(1.5)   # ('entero', 'texto', 'otro')

# Alternativa: una funcion que DEVUELVE el Runnable a ejecutar (se invoca con la misma entrada)
ruta = RunnableLambda(lambda x: cadena_a if x.startswith("a") else cadena_b)
```

`RunnableBranch` recibe pares (condicion, runnable) y un default final. La segunda forma es la que se usa mas hoy, porque es
codigo Python normal (si el Runnable devuelto es una cadena, se ejecuta con la entrada original). Si el ruteo tiene
estado, ciclos o muchas ramas, es el momento de pasar a LangGraph.

### Fallbacks y reintentos

```python
robusta = principal.with_fallbacks([respaldo])           # RunnableWithFallbacks
fiable = paso.with_retry(stop_after_attempt=3)           # RunnableRetry
```

- `with_fallbacks(fallbacks, *, exceptions_to_handle=(Exception,), exception_key=None)`: si el principal lanza una de esas
  excepciones, prueba los respaldos en orden y devuelve el primero que anda. Sirve para pasar de un modelo a otro.
- `with_retry(*, retry_if_exception_type=(Exception,), wait_exponential_jitter=True, exponential_jitter_params=None, stop_after_attempt=3)`:
  reintenta con espera exponencial y jitter; tras agotar los intentos relanza la ultima excepcion (se probo: 3 intentos y
  `ValueError: boom`). Un caso: un error transitorio de red; un fallback: un error persistente del proveedor.

### Streaming de tokens

`cadena.stream(entrada)` devuelve los fragmentos a medida que salen; `astream` es el equivalente async. Requiere que **cada
paso despues del modelo sepa streamear** (el `StrOutputParser` si; una `lambda` comun no, ver arriba). Con `FakeListChatModel`
sale caracter por caracter (`['h', 'o', 'l', 'a', ...]`) y el modelo falso de `modelo.py` entrega todo en un solo trozo
(`['hola mundo']`, comprobado); con uno real, trozos de tokens. Ejemplo basico en el
[03](ejemplos/03_lcel_chain.py). Los modos de streaming de LangGraph (`StreamMode` en `langgraph/types.py`: `values`, `updates`, `checkpoints`, `tasks`,
`debug`, `messages`, `custom`, `tools`) estan en https://docs.langchain.com/oss/python/langgraph/streaming.

### Streaming explicado: por que mejora la experiencia y que lo corta

**Idea intuitiva.** Un modelo genera la respuesta pieza por pieza (tokens). Con `invoke` la app espera a que termine toda
la generacion y recien ahi muestra algo: si la respuesta tarda 8 segundos, el usuario mira una pantalla vacia 8 segundos.
Con `stream` la app recibe cada pieza apenas existe y puede mostrarla: el tiempo total es el mismo, pero lo que el usuario
percibe es la espera hasta el **primer** trozo (suele ser una fraccion de segundo), no hasta el ultimo. Ademas se puede
cortar si la respuesta ya no sirve y se puede empezar a procesar (por ejemplo, leer en voz alta) antes de tener todo.

Para medirlo sin red se usa `FakeListChatModel`, que emite la respuesta caracter por caracter y espera `sleep` segundos entre
uno y otro, como si fueran tokens (el modelo falso de `modelo.py` entrega todo junto, por eso aca no se usa). Cada bloque
corre tal cual, sin modelo real:

```python
import asyncio
import time

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

llm = FakeListChatModel(responses=["Hola, que tal"], sleep=0.05)
cadena = ChatPromptTemplate.from_template("Saluda a {nombre}") | llm | StrOutputParser()

# 1) invoke: devuelve todo junto, al final. (Este modelo falso no simula la espera en invoke, solo en stream;
#    con un modelo real, invoke tardaria lo mismo que el total de stream.)
print("invoke :", cadena.invoke({"nombre": "Ana"}))

# 2) stream: el primer trozo llega enseguida y el resto va saliendo
t0 = time.perf_counter()
trozos = []
for trozo in cadena.stream({"nombre": "Ana"}):
    if not trozos:
        print(f"stream : primer trozo '{trozo}' a los {time.perf_counter() - t0:.2f} s")
    trozos.append(trozo)
print(f"stream : {len(trozos)} trozos, total {time.perf_counter() - t0:.2f} s, unidos: '{''.join(trozos)}'")


# 3) astream: lo mismo, para codigo async (se corre con asyncio.run)
async def main():
    partes = []
    async for trozo in cadena.astream({"nombre": "Ana"}):
        partes.append(trozo)
    print("astream:", len(partes), "trozos")

asyncio.run(main())

# 4) Un paso intermedio comun recibe la entrada COMPLETA y corta el streaming
con_corte = cadena | RunnableLambda(lambda t: t.upper())
print("con lambda  :", list(con_corte.stream({"nombre": "Ana"})))

# 5) Una funcion generador (recibe un iterador y entrega trozos) lo conserva
def mayusculas(trozos):
    for t in trozos:
        yield t.upper()

con_generador = cadena | mayusculas
print("con generador:", len(list(con_generador.stream({"nombre": "Ana"}))), "trozos")
```

Salida (los tiempos varian unas centesimas): `invoke : Hola, que tal`; `stream : primer trozo 'H' a los 0.05 s`;
`stream : 13 trozos, total 0.70 s, unidos: 'Hola, que tal'`; `astream: 13 trozos`; `con lambda  : ['HOLA, QUE TAL']`
(un solo trozo) y `con generador: 13 trozos`. Que se aprende de cada linea:

- **Que entra y que sale.** `stream` devuelve un iterador de `str` (un trozo por vuelta, no la respuesta); `''.join(trozos)`
  reconstruye el texto completo. `astream` es lo mismo pero con `async for`.
- **Que pasos lo cortan.** Streamea todo lo que pueda procesar de a trozos: el modelo, `StrOutputParser`, un generador.
  Lo corta cualquier paso que necesite la entrada **completa**: una `RunnableLambda` comun. Los parsers JSON si streamean,
  pero entregan **estados parciales**: con el modelo falso, `JsonOutputParser` emitio 7 veces un dict que crece
  (`{}`, `{'nombre': ''}`, `{'nombre': 'A'}`... hasta `{'nombre': 'Ana', 'edad': 31}`) y `PydanticOutputParser` emitio
  objetos (`P(nombre='Ana', edad=3)` y despues `edad=31`): un valor parcial no es el final, asi que no se debe usar un
  numero o un campo hasta que termine el stream. Regla practica (criterio propio): lo que necesita "ver todo" (validar,
  guardar, decidir) va despues de juntar los trozos.
- **Con un modelo real** llegan trozos de varios caracteres (tokens), no de a uno; el codigo es el mismo.
- **En una app web** se enchufa a la respuesta en streaming del framework (Server-Sent Events, WebSocket); eso ya es de
  Flask u otro, no de LangChain. Los modos de streaming de agentes y grafos (`messages`, `updates`, `values`...) estan en
  la [doc de streaming](https://docs.langchain.com/oss/python/langchain/streaming).
- **Con ramas en paralelo** (`RunnableParallel`) el stream emite dicts de **una sola clave** por trozo, mezclados en el orden
  en que llegan (se comprobo con dos ramas: `{'a': 'h'}`, `{'b': 'x'}`, `{'b': 'y'}`, `{'a': 'o'}`...); quien consume el
  stream tiene que acumularlos por clave.

### Async para quien no lo conoce: `ainvoke`, `abatch` y cuando sirve

**Idea intuitiva.** Casi todo el tiempo de una app con modelo se pasa **esperando** (la red, el proveedor). Con codigo normal
(sincrono), mientras una llamada espera el programa no hace nada mas: tres llamadas de 1 segundo tardan 3. El codigo async
(`async def` / `await`, modulo [`asyncio`](https://docs.python.org/3/library/asyncio.html)) permite que, mientras una espera,
otra avance: las tres llamadas esperan **a la vez** y todo tarda cerca de 1 segundo. No hace al modelo mas rapido; usa mejor
el tiempo muerto. Dos reglas basicas: `await` solo se puede usar dentro de una funcion `async def`, y una funcion async se
arranca desde codigo normal con `asyncio.run(main())` (no se llama a `asyncio.run` dentro de un programa que ya tiene un
bucle de eventos corriendo, como un notebook o un servidor async: ahi se usa `await` directo).

Todo `Runnable` tiene la version async de cada metodo: `ainvoke`, `abatch`, `astream`. Con una espera simulada de 0.3 s:

```python
import asyncio
import time

from langchain_core.runnables import RunnableLambda


async def consultar(x):
    """Simula una llamada que espera la red (un modelo, una API)."""
    await asyncio.sleep(0.3)
    return x * 2


paso = RunnableLambda(consultar)          # una corrutina se convierte en un RunnableLambda async


async def main():
    t0 = time.perf_counter()
    print(await paso.ainvoke(5), f"({time.perf_counter() - t0:.2f} s)")                 # una llamada

    t0 = time.perf_counter()
    print(await paso.abatch([1, 2, 3, 4, 5]), f"({time.perf_counter() - t0:.2f} s)")    # cinco a la vez

    t0 = time.perf_counter()
    for n in range(5):                                                                  # cinco, una despues de otra
        await paso.ainvoke(n)
    print(f"en fila: {time.perf_counter() - t0:.2f} s")

    t0 = time.perf_counter()
    resultados = await asyncio.gather(paso.ainvoke(1), paso.ainvoke(2), paso.ainvoke(3))  # a mano, con gather
    print(resultados, f"({time.perf_counter() - t0:.2f} s)")

asyncio.run(main())
```

Salida: `10 (0.31 s)`, `[2, 4, 6, 8, 10] (0.30 s)`, `en fila: 1.51 s` y `[2, 4, 6] (0.30 s)`. Las cinco llamadas de `abatch`
tardaron lo mismo que una; en fila, cinco veces mas. Cuando sirve y cuando no:

| Situacion | Conviene async? |
|---|---|
| Servidor que atiende muchos usuarios a la vez (FastAPI, por ejemplo) | Si: un pedido que espera no bloquea a los demas |
| Procesar muchas entradas independientes (`abatch`, o `batch` con hilos) | Si: se superponen las esperas |
| Una consulta suelta desde un script | No hace falta: `invoke` alcanza |
| Calculo pesado en CPU (no espera nada) | No: async no acelera calculo; hace falta otro proceso |

Detalles verificados en la seccion de [`RunnableParallel`](#runnableparallel-y-coercion-de-dicts): `ainvoke` usa
`asyncio.gather` y una funcion sincrona dentro de una cadena async se ejecuta en el pool de hilos de asyncio. `batch` (sync)
tambien superpone esperas, con hilos; async lo logra sin hilos y escala mejor cuando son muchas llamadas (criterio propio, sin
medicion). Con el limite de tasa del proveedor en mente: lanzar 500 llamadas a la vez puede provocar errores 429; el `config`
`{"max_concurrency": n}` acota cuantas corren juntas.

### Diagrama de flujo de datos: secuencia + paralelo

```text
{"texto": "..."}                       dict
      |
      v
RunnableParallel  (misma entrada a cada rama, hilos en invoke)
  |-- "resumen"   : ChatPromptTemplate -> chat model -> StrOutputParser
  |       dict ->        ChatPromptValue ->   AIMessage ->      str
  |-- "temas"     : ChatPromptTemplate -> chat model -> StrOutputParser
  |       dict ->        ChatPromptValue ->   AIMessage ->      str
  '-- "tono"      : ChatPromptTemplate -> chat model -> StrOutputParser
          dict ->        ChatPromptValue ->   AIMessage ->      str
      |
      v
{"resumen": str, "temas": str, "tono": str}   dict
      |
      v   (un paso siguiente recibe ESE dict)
ChatPromptTemplate -> chat model -> StrOutputParser     ->  str
```

Regla para razonar un error de tipos: cada flecha entrega un tipo; el siguiente paso tiene que aceptarlo. El prompt exige
`dict`, el modelo acepta `PromptValue`/`str`/mensajes, el parser de texto acepta `AIMessage`/`str`.

### Caso practico: tres analisis a la vez y un informe final

Situacion: llega un texto (una nota, un correo, una resena) y se quiere un informe corto que combine **tres cosas
independientes**: un resumen, los temas y el tono. Como ninguna depende de otra, se pueden pedir a la vez (tres llamadas
en paralelo) y despues juntar los resultados en una cuarta llamada. El recorrido es el del diagrama anterior; este es el
codigo completo, con una rama por modelo falso para que cada una devuelva lo suyo:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from modelo import obtener_modelo

TEXTO = ("La nueva linea de colectivos electricos llega a Rosario el lunes. Los vecinos celebran la baja del ruido, "
         "aunque algunos reclaman que las paradas siguen sin refugios y que el boleto subio.")


def rama(instruccion, respuesta):
    """Una rama = plantilla + modelo + parser. Cada rama recibe el MISMO dict {'texto': ...}."""
    return (ChatPromptTemplate.from_template(instruccion + "\n\nTexto: {texto}")
            | obtener_modelo(respuestas_fake=[respuesta]) | StrOutputParser())


analisis = RunnableParallel(
    resumen=rama("Resumi el texto en una frase.", "Llegan colectivos electricos a Rosario, con reclamos por paradas y boleto."),
    temas=rama("Lista 3 temas del texto, separados por coma.", "transporte, ruido, tarifas"),
    tono=rama("Describi el tono del texto en una palabra.", "mixto"),
)
print(analisis.invoke({"texto": TEXTO}))
# {'resumen': 'Llegan ...', 'temas': 'transporte, ruido, tarifas', 'tono': 'mixto'}

informe = ChatPromptTemplate.from_template(
    "Redacta un informe de 2 lineas con estos datos.\nResumen: {resumen}\nTemas: {temas}\nTono: {tono}")
final = analisis | informe | obtener_modelo(respuestas_fake=["Informe: llegan buses electricos; tono mixto."]) | StrOutputParser()

print(final.invoke({"texto": TEXTO}))                                   # el dict de arriba llena la plantilla final
print(informe.input_variables)                                          # ['resumen', 'temas', 'tono']
```

Paso a paso: (1) entra `{'texto': TEXTO}`; (2) `RunnableParallel` se lo da **igual** a las tres ramas, que corren en hilos;
(3) cada rama devuelve un `str` y el paralelo los junta en `{'resumen': ..., 'temas': ..., 'tono': ...}`; (4) ese dict
entra a la plantilla `informe`, cuyas variables (`resumen`, `temas`, `tono`) **coinciden con las claves**: si no coincidieran,
la plantilla fallaria con `KeyError` indicando la que falta; (5) el modelo redacta y el parser devuelve el `str` final.

Puntos a tener en cuenta (verificados salvo que se indique):

- **El paralelo es tan lento como su rama mas lenta**, y si una rama lanza una excepcion, `invoke` la propaga y no hay
  informe parcial. Para tolerar fallos se envuelve cada rama con `with_retry` o `with_fallbacks`
  ([Fallbacks y reintentos](#fallbacks-y-reintentos)).
- **El costo no baja**: son tres llamadas tanto en serie como en paralelo; lo que baja es la latencia.
- **Un modelo falso por rama** (como en el [ejemplo 13](ejemplos/13_lcel_y_langgraph.py)) evita que el orden de las
  respuestas dependa de que hilo llega primero. Con un modelo real, las tres ramas pueden compartir el mismo.
- **Cuando no conviene**: si el resumen necesita los temas (uno depende del otro), no son independientes y van en secuencia.
- **Alternativa en un solo prompt** pidiendo las tres cosas a la vez: una llamada en vez de cuatro, mas barato, pero los
  tres resultados salen mezclados en un texto y cuesta mas controlar y depurar cada uno (criterio propio).

### LCEL vs LangGraph

| | LCEL (`Runnable`, `\|`) | LangGraph (`StateGraph`) |
|---|---|---|
| Forma del flujo | Lineal o en abanico (secuencia, paralelo, ruteo simple); sin ciclos | Grafo con nodos, aristas condicionales y **ciclos** |
| Estado | La salida de un paso es la entrada del siguiente; no hay estado compartido | Estado explicito (`TypedDict`/Pydantic) que cada nodo lee y actualiza |
| Persistencia / pausas | No incluye | Checkpointers, memoria de corto plazo, human-in-the-loop (docs de LangGraph) |
| Cuando usar | Pipelines fijos: prompt -> modelo -> parser, RAG simple, extraer -> resumir | Agentes, bucles de reintento, varios actores, flujos de larga duracion |
| Relacion | Es la capa de composicion de `langchain-core` | Orquestacion de bajo nivel; las docs lo ubican debajo de `create_agent` y para flujos que mezclan partes deterministas y agenticas |

Se combinan: el grafo compilado **es un `Runnable`** (se comprobo `isinstance(app, Runnable)`; tiene `invoke/stream/batch`), y
cada nodo puede ejecutar una cadena LCEL. Fragmento del ejemplo 13 (parte E, `langgraph` 1.2.25):

```python
from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph

class Estado(TypedDict, total=False):
    texto: str
    categoria: str
    respuesta: str

def nodo_clasificar(estado: Estado) -> dict:
    return {"categoria": clasificador.invoke({"texto": estado["texto"]})}   # cadena LCEL

def nodo_responder(estado: Estado) -> dict:
    return {"respuesta": redactor.invoke(estado)}                            # otra cadena LCEL

def elegir_ruta(estado: Estado) -> Literal["escalar", "responder"]:
    return "escalar" if estado["categoria"] == "queja" else "responder"

g = StateGraph(Estado)
g.add_node("clasificar", nodo_clasificar); g.add_node("responder", nodo_responder); g.add_node("escalar", nodo_escalar)
g.add_edge(START, "clasificar")
g.add_conditional_edges("clasificar", elegir_ruta, ["responder", "escalar"])
g.add_edge("responder", END); g.add_edge("escalar", END)
app = g.compile()                  # CompiledStateGraph
app.invoke({"texto": "Mi pedido llego roto"})
# {'texto': ..., 'categoria': 'queja', 'respuesta': 'Derivado a un agente humano.'}
```

Un nodo devuelve solo **la actualizacion parcial** del estado; las claves sin reducer se sobreescriben.

### Cuando pasar de LCEL a LangGraph: senales y un flujo que crece

La tabla de [LCEL vs LangGraph](#lcel-vs-langgraph) dice **que** es cada uno; esta seccion dice **cuando** cambiar. La regla
corta (criterio propio, apoyada en que la [doc de LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) lo
presenta como orquestacion de bajo nivel para flujos con estado y de larga duracion): se empieza con una cadena y se pasa
a un grafo **cuando aparece una de estas senales**, no antes.

| Senal en el flujo | Por que una cadena ya no alcanza | Que aporta el grafo |
|---|---|---|
| "Repetir hasta que..." (reintentar, pedir un dato que falta, corregir y volver a evaluar) | `a \| b \| c` no vuelve atras: no hay ciclos | Una arista que vuelve a un nodo anterior, con un tope de vueltas |
| Varios pasos leen y modifican un **mismo** dato (contador, lista de pendientes, resultados parciales) | En LCEL cada paso solo ve la salida del anterior; hay que arrastrar un dict a mano | Un estado explicito que cada nodo lee y actualiza |
| Hay que **pausar** y retomar (esperar una aprobacion humana, un dato del usuario) o sobrevivir a una caida | Una cadena corre de principio a fin en una llamada | Persistencia con `checkpointer` y pausas (human-in-the-loop) |
| Muchas ramas, o ramas que se cruzan, o decisiones en varios puntos | `RunnableBranch`/lambdas anidadas se vuelven ilegibles | Nodos y aristas condicionales visibles y dibujables |
| Se quiere ver o depurar **por donde paso** la ejecucion | La traza de una cadena anidada es larga | Cada nodo es un paso con nombre; el estado se puede inspeccionar |

Y senales de que **no** hace falta: el flujo es siempre el mismo orden, las ramas son independientes (un `RunnableParallel`)
o el ruteo es de un solo nivel (una funcion que devuelve la cadena). Pasar a un grafo "por si acaso" agrega conceptos
(estado, nodos, compilar) sin ganar nada.

**El mismo flujo creciendo.** Atencion a clientes en tres etapas. Las etapas 1 y 2 son LCEL; la 3 introduce un requisito con
ciclo ("si falta el numero de pedido, preguntarlo y volver a intentar, hasta 3 veces") y por eso necesita un grafo. Los
nodos reutilizan la cadena de la etapa 1. Con `MODEL=fake` el "extractor" esta simulado (el dato aparece al segundo
intento); con un modelo real ahi iria una cadena que extrae el numero del mensaje:

```python
from typing import Literal, TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from modelo import obtener_modelo


def cadena(plantilla, *respuestas):
    return ChatPromptTemplate.from_template(plantilla) | obtener_modelo(respuestas_fake=list(respuestas)) | StrOutputParser()


# ETAPA 1: una cadena lineal. Alcanza mientras el recorrido es siempre el mismo.
responder = cadena("Responde la consulta del cliente: {consulta}", "Su pedido sale hoy.")
print("etapa 1:", responder.invoke({"consulta": "Cuando sale mi pedido?"}))

# ETAPA 2: se agrega un ruteo por categoria. Sigue siendo LCEL: una funcion que devuelve la cadena a ejecutar.
clasificar = cadena("Clasifica en 'queja' o 'consulta': {consulta}", "queja")
derivar = cadena("Redacta una derivacion a un humano para: {consulta}", "Derivado a un agente humano.")


def ruta(entrada):
    categoria = clasificar.invoke(entrada).strip().lower()
    return derivar if categoria == "queja" else responder


con_ruteo = RunnableLambda(ruta)
print("etapa 2:", con_ruteo.invoke({"consulta": "Mi pedido llego roto"}))


# ETAPA 3: ahora se pide "si falta el numero de pedido, preguntarlo y volver a intentar, hasta 3 veces".
# Hay un CICLO y un estado que crece (intentos, datos): eso ya es un grafo.
class Estado(TypedDict, total=False):
    consulta: str
    pedido: str
    intentos: int
    respuesta: str


def extraer_pedido(estado: Estado) -> dict:
    # Con un modelo real aca iria una cadena que extrae el numero. Aqui se simula: aparece al segundo intento.
    intentos = estado.get("intentos", 0) + 1
    return {"intentos": intentos, "pedido": "A-100" if intentos >= 2 else ""}


def pedir_dato(estado: Estado) -> dict:
    print(f"  intento {estado['intentos']}: falta el numero de pedido, se le pregunta al cliente")
    return {}


def redactar(estado: Estado) -> dict:
    return {"respuesta": responder.invoke({"consulta": f"{estado['consulta']} (pedido {estado['pedido']})"})}


def siguiente(estado: Estado) -> Literal["redactar", "pedir_dato", "__end__"]:
    if estado["pedido"]:
        return "redactar"
    return "pedir_dato" if estado["intentos"] < 3 else END


g = StateGraph(Estado)
g.add_node("extraer_pedido", extraer_pedido)
g.add_node("pedir_dato", pedir_dato)
g.add_node("redactar", redactar)
g.add_edge(START, "extraer_pedido")
g.add_conditional_edges("extraer_pedido", siguiente)
g.add_edge("pedir_dato", "extraer_pedido")          # esta arista cierra el ciclo
g.add_edge("redactar", END)
app = g.compile()
print("etapa 3:", app.invoke({"consulta": "Cuando sale mi pedido?"}))
```

Salida: `etapa 1: Su pedido sale hoy.`, `etapa 2: Derivado a un agente humano.`, la linea
`  intento 1: falta el numero de pedido, se le pregunta al cliente` y
`etapa 3: {'consulta': 'Cuando sale mi pedido?', 'pedido': 'A-100', 'intentos': 2, 'respuesta': 'Su pedido sale hoy.'}`.
Que mirar: en la etapa 3 el **estado** (`Estado`) es la memoria compartida (`intentos`, `pedido`); cada nodo devuelve solo lo
que cambia; `siguiente` decide entre `redactar`, `pedir_dato` o terminar (`END`) y la arista `pedir_dato -> extraer_pedido`
es el ciclo. El tope de 3 intentos esta **en el codigo** (`estado["intentos"] < 3`): un ciclo sin tope puede no terminar
(LangGraph tambien corta por `recursion_limit`, ver [Agentes](#agentes-el-modelo-decide-que-hacer)). Si el cliente no responde
nunca, tras el tercer intento el grafo termina sin `respuesta`; ese caso hay que contemplarlo en la aplicacion.

### Como inspeccionar una cadena

Cuando una cadena da algo raro, antes de sospechar del modelo conviene ver **que armo** y **que paso por cada paso**. Cinco
formas, de la mas barata a la mas completa:

```python
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from modelo import obtener_modelo

prompt = ChatPromptTemplate.from_template("Resumi en una frase: {texto}")
cadena = prompt | obtener_modelo(respuestas_fake=["Un resumen."]) | StrOutputParser()

# 1) Que pasos tiene y que forma de entrada espera (no llama al modelo)
print([type(p).__name__ for p in cadena.steps])                       # ['ChatPromptTemplate', 'ModeloFalso', 'StrOutputParser']
print(cadena.input_schema.model_json_schema()["required"])           # ['texto']
print(cadena.output_schema.model_json_schema()["type"])              # string

# 2) El grafo como texto. print_ascii() pide el paquete extra `grandalf`, que NO esta en requirements.txt:
try:
    cadena.get_graph().print_ascii()
except ImportError as e:
    print("print_ascii:", e)
# draw_mermaid() devuelve texto y no necesita paquetes extra; se pega en un visor Mermaid.
print([l.strip() for l in cadena.get_graph().draw_mermaid().splitlines() if "-->" in l])
print([n.name for n in cadena.get_graph().nodes.values()])

# 3) Espiar un paso intermedio: un "tap" que imprime y devuelve el valor sin tocarlo
def espiar(etiqueta):
    def _tap(valor):
        print(f"  [{etiqueta}] {type(valor).__name__}: {str(valor)[:60]!r}")
        return valor
    return RunnableLambda(_tap)

con_espias = prompt | espiar("prompt") | obtener_modelo(respuestas_fake=["Un resumen."]) | espiar("modelo") | StrOutputParser()
print(con_espias.invoke({"texto": "Una nota larga sobre colectivos."}))


# 4) Callbacks: reciben eventos de todos los pasos sin cambiar la cadena
class Registro(BaseCallbackHandler):
    def on_chain_start(self, serialized, inputs, **kwargs):
        print("  inicia  :", kwargs.get("name"))

    def on_llm_start(self, serialized, prompts, **kwargs):
        print("  llamada al modelo")

    def on_chat_model_start(self, serialized, messages, **kwargs):
        print("  chat model recibe", len(messages[0]), "mensaje(s)")


cadena.invoke({"texto": "Nota."}, config={"callbacks": [Registro()]})
```

Salida: la lista de pasos `['ChatPromptTemplate', 'ModeloFalso', 'StrOutputParser']`, la entrada requerida `['texto']`, el
tipo de salida `string`, y el aviso `print_ascii:` seguido de "Install grandalf to draw graphs" (el comando que sugiere es `pip install grandalf`). Despues las aristas
del grafo (`PromptInput --> ChatPromptTemplate;`, `ChatPromptTemplate --> ModeloFalso;`...), los nombres de los nodos, las dos
lineas de los espias (el `ChatPromptValue` que entra al modelo y el `AIMessage` que sale) y los eventos del callback.

- **`print_ascii()` necesita un paquete extra.** `get_graph().print_ascii()` pide `grandalf`, que **no** esta en
  `requirements.txt` (se comprobo: `ImportError`). No se instalo nada: se usa `draw_mermaid()`, que devuelve texto y no
  necesita paquetes extra, o se leen `get_graph().nodes` y `.edges`. (Dibujar un PNG con `draw_mermaid_png()` es otra
  via; no la probe, sin verificar si pide red u otros paquetes.)
- **`input_schema` / `output_schema`** muestran que dict espera la cadena y que devuelve, sin llamar al modelo: es la forma
  mas rapida de ver, por ejemplo, que una variable de la plantilla no esta llegando.
- **Espiar un paso**: un `RunnableLambda` que imprime y devuelve su entrada sin tocarla se puede intercalar en cualquier
  punto y se saca despues; es lo que hace el [ejemplo 17](ejemplos/17_cadenas_memoria_agentes.py) para ver el prompt exacto que
  recibe el modelo.
- **Callbacks** (`config={"callbacks": [...]}`) reciben eventos de **todos** los pasos sin modificar la cadena. Con
  `astream_events` (async) se obtiene el mismo tipo de informacion como un flujo de eventos
  ([doc de streaming](https://docs.langchain.com/oss/python/langchain/streaming)).
- **Trazas con LangSmith**: la forma mas completa (arbol de llamadas, entradas, salidas, tokens y tiempos). Hay que activarla
  con variables de entorno; ver la confusion 9 mas abajo y la
  [guia de observabilidad](https://docs.langchain.com/oss/python/langchain/observability) (cuidado con datos sensibles).

### Confusiones frecuentes

**1. Un dict suelto no es una cadena.** Escribir `chain = {"resumen": p1 | llm, "temas": p2 | llm}` y despues
`chain.invoke(...)` falla, porque un `dict` de Python no tiene `.invoke`:

```text
AttributeError: 'dict' object has no attribute 'invoke'
```

La coercion a `RunnableParallel` ocurre solo cuando el dict se compone con `|` junto a un `Runnable`, o cuando se envuelve a
mano. Dos arreglos (ambos probados):

```python
chain = RunnableParallel({"resumen": p1 | llm, "temas": p2 | llm})          # explicito
chain = RunnablePassthrough() | {"resumen": p1 | llm, "temas": p2 | llm}    # por coercion
chain.invoke({"texto": "..."})   # {'resumen': AIMessage(...), 'temas': AIMessage(...)}
```

Ademas, `p | llm` devuelve un `AIMessage`, no un `str`; para texto limpio se cierra cada rama con `| StrOutputParser()`.

**2. `{...} | {...}` entre dos dicts no es una cadena.** Desde Python 3.9, `dict | dict` es la union de diccionarios:

```text
>>> {"a": 1} | {"b": 2}
{'a': 1, 'b': 2}            # un dict comun; .invoke -> AttributeError: 'dict' object has no attribute 'invoke'
```

Para encadenar un paralelo con otro paso, uno de los lados tiene que ser un `Runnable` (`RunnableParallel(...) | otro`).

**3. Una funcion que arma el prompt tiene que devolver algo que el modelo acepte.** El chat model recibe `str`, lista de
mensajes o `PromptValue`. Si la funcion devuelve el dict sin formatear, falla:

```text
ValueError: Invalid input type <class 'dict'>. Must be a PromptValue, str, or list of BaseMessages.
```

`RunnableLambda(lambda d: f"Resumi {d['texto']}") | llm` anda (devuelve un `AIMessage`), pero
`ChatPromptTemplate.from_template(...)` es mejor: valida las variables, se puede inspeccionar (`input_schema`), arma roles
de mensaje y se integra con few-shot y `MessagesPlaceholder`. La lambda es util para pasos de datos, no para formatear prompts.

**4. LCEL sigue vivo como nombre, pero ya no tiene pagina propia.** Las docs v1 no traen una pagina dedicada (no figura en
https://docs.langchain.com/llms.txt, y el texto completo, https://docs.langchain.com/llms-full.txt, solo lo nombra en
comentarios de codigo y en una tabla de modos de streaming: "mainly useful when migrating large LCEL apps"). En el codigo
instalado, `langchain_core/runnables/__init__.py` abre con "LangChain Runnable and the LangChain Expression Language
(LCEL)". Lo oficial y estable es el protocolo `Runnable` (referencia en
https://reference.langchain.com/python/langchain-core/runnables/base/Runnable), y las docs de v1 ponen el foco en
`create_agent` y LangGraph. "LCEL" sirve como nombre de "componer Runnables con `|`", pero no hay una guia con ese titulo.

**5. "En paralelo" significa hilos o corrutinas, no procesos.** Hilos (`ThreadPoolExecutor`) en `invoke`/`batch`, y
`asyncio.gather` en `ainvoke`. El numero de hilos se controla con `max_concurrency` en el `config`. Mediciones en
[RunnableParallel](#runnableparallel-y-coercion-de-dicts). Con un modelo falso compartido entre ramas el orden de las
respuestas depende de que hilo llega primero; por eso el ejemplo 13 usa un modelo por rama.

**6. La coercion no convierte tipos de datos en general.** Solo hay dos conversiones automaticas: dict a `RunnableParallel` y
funcion o invocable a `RunnableLambda`. Pasar de `AIMessage` a `str` o a `dict` es trabajo de los parsers.

**7. El pipe no da paralelismo.** `a | b` siempre es secuencial; lo concurrente es la rama de un `RunnableParallel`, que
ademas **si** recibe entrada: la misma para todas.

**8. Una cadena LCEL no tiene `.run()`.** Ese metodo era de las cadenas viejas (`LLMChain`). Un `Runnable` se ejecuta con
`invoke`, `batch`, `stream` o sus versiones async. Corrido con `langchain-core` 1.9.1:

```python
from langchain_core.runnables import RunnableLambda
from modelo import obtener_modelo   # el helper de ejemplos/

def armar(d):
    return f"Describi {d['tema']} en tono {d['tono']}."

cadena = RunnableLambda(armar) | obtener_modelo(respuestas_fake=["ok"])
entrada = {"tema": "el mate", "tono": "formal"}
# cadena.run(entrada)  -> AttributeError: 'RunnableSequence' object has no attribute 'run'
print(cadena.invoke(entrada).content)                                         # ok
print((armar | obtener_modelo(respuestas_fake=["ok"])).invoke(entrada).content)   # ok: la funcion se convierte sola
```

**9. Las trazas no vienen encendidas.** La integracion con LangSmith no pide cambiar el codigo de la cadena, pero hay que
activarla con `LANGSMITH_TRACING=true` y `LANGSMITH_API_KEY`
([doc](https://docs.langchain.com/langsmith/trace-with-langchain)). Sin esas variables no se registra nada (se comprobo:
`langsmith.utils.tracing_is_enabled()` da `False`). Al activarlas, entradas y salidas viajan a un servicio externo: cuidado
con datos sensibles.

**10. "LCEL es mas eficiente que LangGraph" habla de esfuerzo de desarrollo, no de velocidad.** Para un flujo fijo LCEL se
escribe y se lee mas rapido. En ejecucion, lo que suele dominar es la espera al modelo, igual en los dos, y ambos permiten
ramas en paralelo. Se elige por la forma del flujo (ciclos, estado, pausas), no por rendimiento (criterio propio; sin
medicion comparativa).

### Autoevaluacion

1. Que tipo devuelve cada paso en `ChatPromptTemplate | modelo | StrOutputParser` si invocas con `{"tema": "gatos"}`?
   <details><summary>Respuesta</summary>

   Prompt: `ChatPromptValue`; modelo: `AIMessage`; parser: `str` (en 1.9, un `TextAccessor`, subclase de `str`). La cadena
   completa devuelve el `str`.
   </details>

2. Escribis `chain = {"a": p1 | llm, "b": p2 | llm}` y despues `chain.invoke({"x": 1})`. Que pasa y como lo arreglas?
   <details><summary>Respuesta</summary>

   `AttributeError: 'dict' object has no attribute 'invoke'`. Es un dict comun. Se arregla con `RunnableParallel({...})`, o
   componiendolo con un `Runnable` (`RunnablePassthrough() | {...}`). El resultado es un dict `{'a': AIMessage, 'b': AIMessage}`.
   </details>

3. Que devuelve `{"a": 1} | {"b": 2}` y por que no es LCEL?
   <details><summary>Respuesta</summary>

   `{'a': 1, 'b': 2}`: la union de dicts de Python. Ningun lado es un `Runnable`, asi que no se arma ninguna cadena.
   </details>

4. Tres ramas en `RunnableParallel` tardan 2 s cada una en llamar a un modelo. Cuanto tarda `invoke`, y con `max_concurrency=1`?
   <details><summary>Respuesta</summary>

   Aproximadamente 2 s en `invoke` (hilos en paralelo, esperan I/O) y aproximadamente 6 s con `max_concurrency=1`
   (queda secuencial). El costo en tokens es el mismo; lo que cambia es la latencia.
   </details>

5. `RunnableLambda(f)` en el medio de una cadena con streaming: que le pasa al stream y como se conserva?
   <details><summary>Respuesta</summary>

   La lambda recibe la salida completa, entonces el stream deja de salir en trozos (se midio: 10 fragmentos antes, uno despues).
   Para conservarlo se usa una funcion generador que recibe un iterador de fragmentos (`RunnableGenerator`).
   </details>

6. Tu paso principal falla a veces por timeouts y otras porque el proveedor esta caido. Que usas para cada caso?
   <details><summary>Respuesta</summary>

   Timeouts transitorios: `with_retry(stop_after_attempt=3)` (reintenta con espera exponencial). Proveedor caido:
   `with_fallbacks([otro_modelo])`. Se pueden combinar: reintentar y, si sigue fallando, pasar al respaldo.
   </details>

7. Para un flujo que clasifica un mensaje y, si es una queja, vuelve a pedir datos hasta tenerlos todos, usas LCEL puro?
   <details><summary>Respuesta</summary>

   No: hay un ciclo y estado compartido. Es un caso de LangGraph (nodos + arista condicional + estado), con cadenas LCEL
   dentro de los nodos para clasificar y redactar.
   </details>

8. Un colega pega `from langchain.chains import LLMChain` en tu proyecto con `langchain` 1.x y da `ModuleNotFoundError`. Por
   que y como lo migras?
   <details><summary>Respuesta</summary>

   `LLMChain` salio del paquete principal y vive en `langchain-classic`. Para codigo nuevo se reemplaza por
   `prompt | llm` (mas `| StrOutputParser()` si se quiere un `str`).
   </details>

9. En `prompt | llm | (lambda m: m.content.upper())`, que se convierte automaticamente y que no?
   <details><summary>Respuesta</summary>

   La funcion se envuelve sola en un `RunnableLambda` (coercion de funciones). Lo que no se convierte es el tipo de dato:
   la lambda recibe un `AIMessage`, por eso accede a `.content`; si se quisiera un `str` directo, iria un `StrOutputParser`.
   </details>

10. Para que sirve exactamente el operador `|` y que nunca hace?
    <details><summary>Respuesta</summary>

    Conecta la salida de un paso con la entrada del siguiente y arma un `RunnableSequence`. Nunca paraleliza (eso es
    `RunnableParallel`), ni reemplaza a LangGraph, ni convierte tipos a mano.
    </details>

11. `(lambda t: t.strip()) | (lambda t: t.upper())` lanza `TypeError`. Por que, y que cambia si una de las dos es un
    `RunnableLambda`?
    <details><summary>Respuesta</summary>

    Python resuelve `a | b` llamando a `a.__or__(b)` y, si no existe o devuelve `NotImplemented`, a `b.__ror__(a)`. Una funcion
    no define ninguno de los dos, asi que no hay quien componga. Con un `Runnable` a cualquier lado, `Runnable.__or__` (o
    `__ror__`) convierte la funcion con `coerce_to_runnable` y arma el `RunnableSequence`.
    </details>

12. Tenes que producir un resumen, los temas y el tono de un texto, y un informe que los junte. Como lo armas, cuantas
    llamadas al modelo hace y que pasa si una rama falla?
    <details><summary>Respuesta</summary>

    `RunnableParallel(resumen=..., temas=..., tono=...) | plantilla_informe | modelo | StrOutputParser()`. Son 4 llamadas (3 en
    paralelo y 1 final); el paralelo baja la latencia, no el costo. Si una rama lanza una excepcion, `invoke` la propaga y no hay
    informe: se protege cada rama con `with_retry` o `with_fallbacks`. Las variables de la plantilla final tienen que coincidir
    con las claves del paralelo.
    </details>

13. Tu cadena con `stream` imprime todo el texto de golpe al final, aunque el modelo genera de a trozos. Que revisas?
    <details><summary>Respuesta</summary>

    Si hay un paso intermedio que necesita la entrada completa, tipicamente una `RunnableLambda` comun despues del modelo: corta
    el streaming. Se arregla con una funcion generador que recibe un iterador de trozos, o moviendo ese paso al final, despues
    de consumir el stream. Tambien puede ser que el modelo falso o el proveedor entregue todo en un unico trozo.
    </details>

14. Que tres senales indican que una cadena LCEL ya necesita LangGraph, y que dos senales indican que no?
    <details><summary>Respuesta</summary>

    Si: hay que repetir hasta cumplir una condicion (ciclo), varios pasos comparten y modifican un estado, o hay que pausar y
    retomar o persistir entre ejecuciones. No: el orden de los pasos es siempre el mismo, o las ramas son independientes
    (`RunnableParallel`) o el ruteo es de un solo nivel (una funcion que devuelve la cadena). Es criterio propio, apoyado en
    que la doc de LangGraph lo presenta como orquestacion de bajo nivel para flujos con estado.
    </details>

## M1 · Elegir la tecnica de prompting segun la tarea

Resumen operativo de L2, L4 y L5: antes de escribir el prompt, cuatro preguntas sobre la tarea deciden la tecnica.

| Pregunta sobre la tarea | Si la respuesta es si | Seccion |
|---|---|---|
| El modelo ya sabe hacerla y el formato de salida es libre? | Zero-shot, con instrucciones claras | [L2](#zero-shot-one-shot-few-shot) |
| Hay criterios propios, etiquetas cerradas o un formato exacto? | Few-shot (3 a 5 ejemplos variados) | [L2](#zero-shot-one-shot-few-shot) |
| Requiere varios pasos de razonamiento (calculo, logica)? | Chain-of-thought, cerrando con "Respuesta final:" para poder extraer el resultado | [L4](#chain-of-thought-en-detalle) |
| Equivocarse sale caro y la respuesta es unica y verificable? | Self-consistency: N muestras con temperatura > 0 y voto por mayoria, a costa de N llamadas | [L4](#self-consistency-en-detalle) |
| Se usa un modelo de razonamiento (OpenAI reasoning, Claude con extended thinking)? | No pedir "paso a paso": ya razona internamente y segun OpenAI puede empeorar | [L4](#estado-actual-modelos-de-razonamiento) |

Dos casos para practicar la decision:

1. **Etiquetar pedidos internos como "prioritario" o "normal".** "Prioritario" es un criterio de la organizacion, no del
   mundo: few-shot con ejemplos de ambos lados. Alternativa mas barata: zero-shot con las reglas escritas ("prioritario =
   falla en produccion, vencimiento hoy, cliente bloqueado"). Conviene probar las dos con 20 o 30 casos reales y medir.
2. **Un acertijo de varios pasos** (por ejemplo, plazos que dependen de otros plazos). Preguntarlo directo tiende a saltar a
   una respuesta plausible pero falsa. CoT escribe los pasos intermedios; si el error es costoso, se suma self-consistency.

**Como se materializa en LangChain.** La plantilla fija el marco (instrucciones, pedido de razonar, formato de salida) y
deja el problema como variable. El operador `|` conecta plantilla, modelo y parser en un unico componente reutilizable con
`invoke`, `batch` y `stream`:

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "Resolve problemas de logica. Razona paso a paso y termina con 'Respuesta final: <valor>'."),
    ("human", "{problema}"),
])
cadena = prompt | llm | StrOutputParser()   # dict -> PromptValue -> AIMessage -> str

cadena.invoke({"problema": "..."})                    # una vez
cadena.batch([{"problema": "..."}] * 5)               # 5 muestras en paralelo para self-consistency
```

Con temperatura > 0, el `batch` de 5 genera los caminos independientes; despues se extrae la "Respuesta final" de cada uno y
se vota. Implementacion completa en `ejemplos/12_cot_self_consistency.py`; el funcionamiento del `|`, en [L5](#m1--l5--metodo-de-encadenamiento-lcel).

## M1 · Lab — Practica de prompting, plantillas y LCEL

Practica del modulo 1 en un [notebook propio](labs/m1-prompt-templates/README.md): parametros de generacion, las tres
formas de dar ejemplos, razonamiento paso a paso, self-consistency real, plantillas, cadenas LCEL y salida estructurada.
Esta seccion deja el conocimiento tecnico general que sale de esa practica. Fuentes oficiales (verificadas el 12/12/2026,
HTTP 200):
[parametros de decodificacion de watsonx.ai](https://www.ibm.com/docs/en/watsonx/saas?topic=prompts-model-parameters-prompting),
[modelos soportados](https://www.ibm.com/docs/en/watsonx/saas?topic=solutions-supported-foundation-models),
[SDK `ibm_watsonx_ai`](https://ibm.github.io/watsonx-ai-python-sdk/v1.9.1/fm_model.html),
[guia de migracion a LangChain v1](https://docs.langchain.com/oss/python/migrate/langchain-v1),
[`WatsonxLLM`](https://docs.langchain.com/oss/python/integrations/llms/ibm_watsonx) y
[`ChatWatsonx`](https://docs.langchain.com/oss/python/integrations/chat/ibm_watsonx) en la doc de LangChain,
[`PromptTemplate`](https://reference.langchain.com/python/langchain-core/prompts/prompt/PromptTemplate),
[`Runnable`](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable) y
[self-consistency (arXiv 2203.11171)](https://arxiv.org/abs/2203.11171). Lo que no se pudo confirmar va marcado "(sin verificar)".

### Entorno y versiones

| | Material del curso (2024) | Este repo |
|---|---|---|
| `langchain` | 0.2.x | 1.5.2 |
| `langchain-core` | 0.2.x | 1.9.1 |
| watsonx | `ibm-watsonx-ai` 1.0.x + `langchain-ibm` 0.1.x | opcional: `pip install langchain-ibm` (no esta en `requirements.txt`) |
| Modelo | `WatsonxLLM` fijo | `obtener_modelo()` (Ollama, OpenAI, `MODEL=fake`); watsonx solo con `WATSONX_APIKEY` y `WATSONX_PROJECT_ID` |

Portabilidad del notebook propio: no instala nada con `%pip`, el modelo sale de `obtener_modelo()` y se puede correr sin red con
`MODEL=fake` (respuestas guionadas: muestra la mecanica, no la calidad). `from langchain.chains import LLMChain` ya no existe en
`langchain` 1.x; vive en `langchain_classic.chains` (ver [L5](#m1--l5--metodo-de-encadenamiento-lcel)).

### Parametros de generacion de watsonx

Segun la doc de IBM (https://www.ibm.com/docs/en/watsonx/saas?topic=prompts-model-parameters-prompting). Los rangos y defaults son los de la interfaz de watsonx.ai; el SDK acepta los mismos nombres en minuscula.

| Parametro | Que hace | Valores / default |
|---|---|---|
| `decoding_method` | `greedy`: elige el token de mayor probabilidad en cada paso. `sample`: elige un subconjunto de tokens y sortea uno | `greedy` o `sample` (el default de la API no figura en esa pagina: sin verificar) |
| `temperature` | Aplana (alta) o afila (baja) la distribucion de probabilidad antes de muestrear | 0.0 (igual a greedy) a 2.0; default 0.7 |
| `top_k` | Muestrea solo entre los K tokens mas probables | 1 a 100; default 50 |
| `top_p` | Muestrea entre los tokens mas probables hasta que su probabilidad acumulada llega a P (nucleus) | 0.0 a 1.0; default 1.0 ("unless you change the value, this setting is not used") |
| `min_new_tokens` / `max_new_tokens` | Cota minima y maxima de tokens generados; fijar el maximo mas bajo que sirva ahorra costo | defaults 0 y 200; el tope depende del modelo |
| `stop_sequences` | Corta la generacion al aparecer alguna cadena (hasta 6, 40 tokens cada una) | ninguna; se ignoran hasta llegar a `min_new_tokens` |
| `random_seed` | Con `sample`, repetir el mismo valor da resultados repetibles | entero 1 a 4.294.967.295 |
| `repetition_penalty` | Baja la probabilidad de tokens recientes | 1.0 (sin penalidad) a 2.0 |

**Con `top_k=1` (o greedy), `temperature` y `top_p` no tienen efecto.** IBM lo dice dos veces: "The Temperature, Top K and Top P settings are not applicable when you choose to use greedy decoding" y "A Greedy decoding setting is equivalent to Top K = 1". Una configuracion como `temperature=0.5, top_p=0.2, top_k=1` es entonces greedy disfrazado: el `0.5` y el `0.2` no cambian nada. Cuando se combinan, Top K se aplica primero y Top P despues, sobre lo que quedo. Y greedy no garantiza la misma salida en llamadas consecutivas; para repetibilidad IBM recomienda `sample` con el mismo `random_seed`. Para ver el efecto de la temperatura hay que pasar `decoding_method="sample"` con `top_k > 1`. Ojo con el rango: `temperature` llega a 2.0 en watsonx, aunque otros proveedores usan 0 a 1.

El modelo `ibm/granite-4-h-small` figura en la lista oficial de modelos soportados, sin marca de deprecado, con ventana de contexto de 131.072 tokens (https://www.ibm.com/docs/en/watsonx/saas?topic=solutions-supported-foundation-models). `ibm/granite-3-2-8b-instruct` figura solo como despliegue bajo demanda (*deploy on demand*), tambien con 131.072 tokens y sin marca de retirado; no pude abrir la pagina de ciclo de vida de modelos, asi que las fechas de deprecacion quedan (sin verificar). Antes de usar un modelo en un proyecto propio, revisar esa pagina.

### Que se practica y donde esta explicado

| Practica | Idea | Teoria en estos apuntes |
|---|---|---|
| Prompt basico de completado | El modelo solo continua el texto; con greedy repite la continuacion y con `sample` varia entre corridas | [L2](#m1--l2--aprendizaje-en-contexto-in-context-learning-y-prompt-engineering) |
| Zero, one y few-shot | Instruccion + dato + indicador de salida; el ejemplo fija el formato que el modelo va a imitar | [Zero, one, few-shot](#zero-shot-one-shot-few-shot) |
| Chain-of-thought | Pasos numerados y una linea final con delimitador facil de extraer | [CoT en detalle](#chain-of-thought-en-detalle) |
| Self-consistency | N muestras independientes + voto, no un prompt que pide "varias soluciones" | [Self-consistency en detalle](#self-consistency-en-detalle) |
| Plantillas y cadenas | `PromptTemplate` / `ChatPromptTemplate` + `prompt \| llm \| parser`, `batch` | [L4](#langchain-plantillas-y-few-shot-en-codigo) y [L5](#m1--l5--metodo-de-encadenamiento-lcel) |
| Salida estructurada | `JsonOutputParser` con esquema Pydantic o `with_structured_output` | `ejemplos/04_json_output_parser.py` |

### Conocimiento tecnico que deja la practica

**Late binding de una funcion de formato (corrido).** Una funcion que arma el prompt leyendo una variable global la lee
*cuando se invoca la cadena*, no cuando se crea. Si despues se reasigna esa variable (algo facil al re-ejecutar celdas en
otro orden), las cadenas ya armadas cambian de comportamiento sin avisar. `PromptTemplate` ya es un `Runnable`
(`isinstance(PromptTemplate.from_template("{a}"), Runnable)` da `True`), asi que se compone directo con `prompt | llm | parser`
y el template queda ligado a la cadena; no hace falta `RunnableLambda(funcion_de_formato)`.

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

prompt = PromptTemplate.from_template("Resumi en una frase: {texto}")
def formatear(variables): return prompt.format(**variables)          # lee la global `prompt` al invocar
eco = RunnableLambda(lambda e: "[el modelo recibio] " + (e.to_string() if hasattr(e, "to_string") else e))  # modelo falso

cadena_fragil = RunnableLambda(formatear) | eco     # depende de la global
cadena_ligada = prompt | eco                        # el template queda dentro de la cadena

prompt = PromptTemplate.from_template("Traduci al ingles: {texto}")   # se reasigna
cadena_fragil.invoke({"texto": "hola"})   # [el modelo recibio] Traduci al ingles: hola   (cambio sola)
cadena_ligada.invoke({"texto": "hola"})   # [el modelo recibio] Resumi en una frase: hola (sigue igual)
```

**Self-consistency de un solo prompt no es self-consistency.** Pedir "resolve esto tres veces" dentro de una unica respuesta es
una sola decodificacion. La tecnica de Wang et al. ([arXiv 2203.11171](https://arxiv.org/abs/2203.11171)) **muestrea varios
caminos de razonamiento** (una decodificacion distinta cada vez, temperatura > 0) y elige la respuesta final mas frecuente,
marginalizando los caminos. Implementacion con N invocaciones, extraccion por regex y `Counter` en
`ejemplos/12_cot_self_consistency.py`; teoria en [Self-consistency en detalle](#self-consistency-en-detalle).

**Categorias solapadas en una clasificacion.** Si dos etiquetas no se excluyen ("Eventos" y "Musica" para una nota sobre un
recital), la salida depende del desempate del modelo: es una ambiguedad del prompt, no un fallo del modelo. Conviene
categorias mutuamente excluyentes y pedir solo el nombre de la etiqueta.

**Una salida de escape reduce respuestas inventadas.** En una plantilla de preguntas y respuestas, agregar la regla "si la
respuesta no esta en el contexto, deci que no sabes" (con una frase fija facil de detectar) baja las alucinaciones. Es la idea
base de RAG con contexto fijo (`ejemplos/11_qa_rag_minimo.py`).

**Generar SQL desde lenguaje natural.** Funciona como cualquier otra plantilla (variable con la descripcion, instruccion de
devolver solo la consulta), pero el SQL generado hay que validarlo antes de ejecutarlo.

**Un bot de rol (rol, tono, pregunta) no tiene memoria.** Cada `invoke` es independiente: la cadena solo recibe los valores
de esa llamada. Aunque se la invoque en un loop que parezca una conversacion, no recuerda lo anterior. Para memoria hay que
reenviar el historial en cada llamada; ver [Dialog flow y contexto de la conversacion](#dialog-flow-contexto-de-la-conversacion-y-preguntas-aclaratorias) (L3).

**Salida JSON con modelos chicos.** `JsonOutputParser` con `get_format_instructions()` como `partial_variables` devuelve un
`dict` listo para usar, pero un modelo pequeno puede devolver algo que no sea JSON valido y el parser lanza
`OutputParserException`. Conviene manejarla, o usar `with_structured_output` cuando el modelo lo soporta (ver ejemplo 04).

**Clases de watsonx en LangChain.**
- `WatsonxLLM` es el wrapper de modelos de **texto** (recibe un string, devuelve un string) y vive en la doc de LLMs de LangChain (https://docs.langchain.com/oss/python/integrations/llms/ibm_watsonx); `ChatWatsonx` es el **chat model** (mensajes), en la doc de chat (https://docs.langchain.com/oss/python/integrations/chat/ibm_watsonx). La distincion "completion vs chat" la deduzco de esa separacion de paginas y del tipo de entrada; ninguna de las dos paginas usa literalmente la palabra "completion" (sin verificar el termino).
- `ibm_watsonx_ai.foundation_models.Model` esta deprecada desde 1.1.21 a favor de `ModelInference`, y `ModelTypes` desde 1.0.5 a favor de `TextModels` (https://ibm.github.io/watsonx-ai-python-sdk/v1.9.1/fm_model.html).
- Para credenciales: el `api_key` se genera en la consola de IBM Cloud y el `project_id` se copia de "Project -> Manage -> General -> Details" (https://ibm.github.io/watsonx-ai-python-sdk/v1.9.1/setup_cloud.html); la creacion del proyecto esta en https://www.ibm.com/docs/en/watsonx/saas?topic=projects-creating-project.

### Autoevaluacion

1. Con `params = {"temperature": 0.5, "top_p": 0.2, "top_k": 1}`, cambia algo subir la temperatura a 1.5?
   <details><summary>Respuesta</summary>

   No. `top_k=1` equivale a decodificacion greedy y, segun IBM, temperature, Top K y Top P "no son aplicables" con greedy. Para que la temperatura importe hay que usar `decoding_method="sample"` con `top_k > 1`.
   </details>

2. Una funcion que formatea el prompt con una variable global se usa dentro de una cadena. Que puede salir mal y como se evita?
   <details><summary>Respuesta</summary>

   Lee la global al invocar (late binding): si se reasigna, la cadena vieja usa el template nuevo. Se evita con `prompt | llm | StrOutputParser()`, porque `PromptTemplate` es un `Runnable` y queda ligado a la cadena.
   </details>

3. Que le falta a un prompt que pide "tres calculos independientes" para ser self-consistency?
   <details><summary>Respuesta</summary>

   Muestrear N cadenas de razonamiento independientes (varias llamadas con temperatura > 0), extraer la respuesta final de cada una y votar por mayoria (Wang et al., arXiv 2203.11171). Un solo prompt es una sola decodificacion.
   </details>

4. Por que un bot de rol construido con `prompt | llm` no recuerda el turno anterior y como se corrige?
   <details><summary>Respuesta</summary>

   Cada `invoke` es independiente y la cadena solo recibe los valores de esa llamada. Se corrige reenviando el historial de mensajes en cada llamada (por ejemplo con la memoria de corto plazo del agente, vista en L3).
   </details>

5. Que ventaja y que riesgo tiene `JsonOutputParser` frente a texto libre?
   <details><summary>Respuesta</summary>

   Devuelve un `dict` listo para usar en vez de texto que habria que parsear. El riesgo es que el modelo devuelva algo que no sea JSON valido; el parser lanza `OutputParserException`, asi que conviene manejarlo o usar `with_structured_output` si el modelo lo soporta.
   </details>

## M1 · Recetas de prompting con LangChain

Referencia rapida con el patron de LangChain 1.x para cada tecnica del modulo. Todas son el mismo esqueleto,
`prompt | llm | StrOutputParser()`, con distinto contenido en el prompt. Fuentes oficiales (URLs verificadas el 12/12/2026,
HTTP 200): [Self-Consistency](https://arxiv.org/abs/2203.11171), [Chain-of-Thought](https://arxiv.org/abs/2201.11903),
[GPT-3](https://arxiv.org/abs/2005.14165),
[migracion a LangChain 1.x](https://docs.langchain.com/oss/python/migrate/langchain-v1),
[IBM: LLM temperature](https://www.ibm.com/think/topics/llm-temperature).

### De la API vieja a la actual

| Patron viejo (LangChain 0.2 y anteriores) | Patron actual (1.x) |
|---|---|
| Versiones fijadas de `langchain`, `langchain-core` y `langchain-ibm` en cada notebook | Fijar versiones esta bien en un entorno de practica; en un proyecto propio, declararlas en `requirements.txt` y actualizar a conciencia |
| `WatsonxLLM(...)` para texto plano | `ChatWatsonx` o `init_chat_model("ibm:...")` (chat model); en este repo, `obtener_modelo()` |
| Funcion propia `llm_model(prompt, params)` que arma el cliente y llama `invoke` | Innecesaria con LCEL: `prompt \| llm` |
| `RunnableLambda(funcion_que_formatea)` | `prompt \| llm \| parser` (evita el late binding, ver el [lab](#conocimiento-tecnico-que-deja-la-practica)) |
| `GenParams` / `GenTextParamsMetaNames` | El SDK actual expone `TextGenParameters` (https://ibm.github.io/watsonx-ai-python-sdk/v1.9.1/fm_schema.html); si `GenTextParamsMetaNames` esta deprecado, (sin verificar) |
| Prompt de completado ("El cielo es...") | Prompt de instruccion con mensajes `system`/`human`; el de completado solo tiene sentido con modelos base |
| `max_new_tokens` | Depende del proveedor: `max_tokens` en la mayoria de los chat models |

**Silenciar avisos con criterio.** `warnings.filterwarnings("ignore")` oculta tambien `DeprecationWarning`, justo el aviso de que
una API va a desaparecer. Mejor acotar por bloque, categoria o modulo:

```python
import warnings

def api_vieja():
    warnings.warn("api_vieja esta deprecada", DeprecationWarning, stacklevel=2)
    return 1

with warnings.catch_warnings():                     # solo dentro de este bloque
    warnings.simplefilter("ignore", DeprecationWarning)
    api_vieja()                                     # no avisa

warnings.filterwarnings("ignore", category=UserWarning, module="ibm_watsonx_ai")   # una categoria y un modulo

with warnings.catch_warnings(record=True) as capturados:
    warnings.simplefilter("always")
    api_vieja()
print(len(capturados), "aviso capturado")           # 1: asi se ve lo que antes se perdia
```

### Un solo bloque ejecutable

Usa `obtener_modelo` de `ejemplos/modelo.py`. Con `MODEL=fake` cada tecnica recibe respuestas coherentes; con un modelo real,
para self-consistency hay que exportar `TEMPERATURE=0.7` (o mas), porque con temperatura 0 las 5 muestras serian casi
identicas y el voto no aporta nada.

```python
# Archivo: recetas_prompting.py  (correr con MODEL=fake desde la raiz del repo)
import os
import sys
from collections import Counter

sys.path.insert(0, "01-develop-genai-apps-get-started/ejemplos")
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (ChatPromptTemplate, FewShotPromptTemplate,
                                    PromptTemplate)
from modelo import obtener_modelo

salida = StrOutputParser()


def ejecutar(prompt, respuestas, **variables):
    """prompt | llm | StrOutputParser(): el patron LCEL de todas las recetas."""
    llm = obtener_modelo(respuestas_fake=respuestas)
    return (prompt | llm | salida).invoke(variables)


# 1) Completado: el modelo continua el texto
print("completado:", ejecutar(PromptTemplate.from_template("{texto}"), ["...y las hojas caen."], texto="En otono el viento"))

# 2) Zero-shot: solo instruccion y formato de salida
zero = ChatPromptTemplate.from_messages([
    ("system", "Responde solo Verdadero o Falso."),
    ("human", "El Amazonas desemboca en el oceano {oceano}."),
])
print("zero-shot:", ejecutar(zero, ["Falso"], oceano="Pacifico"))

# 3) One-shot con FewShotPromptTemplate: un ejemplo resuelto
one = FewShotPromptTemplate(
    examples=[{"es": "La biblioteca abre a las nueve.", "pt": "A biblioteca abre as nove."}],
    example_prompt=PromptTemplate.from_template("ES: {es}\nPT: {pt}"),
    prefix="Traduce del espanol al portugues.",
    suffix="ES: {frase}\nPT:",
    input_variables=["frase"],
)
print("one-shot:", ejecutar(one, ["O trem chega as tres."], frase="El tren llega a las tres."))

# 4) Few-shot con mensajes human/ai (la forma natural en chat models)
few = ChatPromptTemplate.from_messages([
    ("system", "Clasifica el mensaje en una palabra: Pedido, Reclamo o Consulta."),
    ("human", "Quiero 3 cajas de cartuchos"), ("ai", "Pedido"),
    ("human", "Llego roto el paquete"), ("ai", "Reclamo"),
    ("human", "Hasta que hora atienden?"), ("ai", "Consulta"),
    ("human", "{mensaje}"),
])
print("few-shot:", ejecutar(few, ["Reclamo"], mensaje="Me cobraron dos veces"))

# 5) Chain-of-thought con una linea final extraible
cot = ChatPromptTemplate.from_messages([
    ("system", "Razona paso a paso y termina con 'Respuesta final: <numero>'."),
    ("human", "{problema}"),
])
problema = "Una caja tiene 40 lapices, se reparten 12 y llegan 9 mas. Cuantos hay?"
print("CoT:", ejecutar(cot, ["40 - 12 = 28; 28 + 9 = 37.\nRespuesta final: 37"], problema=problema))

# 6) Self-consistency real: N muestras (temperatura > 0) + voto por mayoria
os.environ["TEMPERATURE"] = "0.7"       # con un modelo real; el fake lo ignora
muestras_fake = [
    "40 - 12 = 28; 28 + 9 = 37.\nRespuesta final: 37",
    "Salen 12 (quedan 28), entran 9.\nRespuesta final: 37",
    "40 + 9 = 49; 49 - 12 = 37.\nRespuesta final: 37",
    "40 - 12 = 28; 28 - 9 = 19.\nRespuesta final: 19",     # un camino erroneo
    "Quedan 28 y llegan 9.\nRespuesta final: 37",
]
cadena_cot = cot | obtener_modelo(respuestas_fake=muestras_fake) | salida
votos = Counter()
for _ in range(5):                                         # 5 invocaciones independientes
    texto = cadena_cot.invoke({"problema": problema})
    votos[texto.rsplit("Respuesta final:", 1)[-1].strip()] += 1
print("votos:", dict(votos), "-> ganador:", votos.most_common(1)[0][0])
os.environ["TEMPERATURE"] = "0"

# 7) Plantilla con dos variables
nota = PromptTemplate.from_template("Escribi una nota {tono} para avisar de {asunto}.")
print("nota:", ejecutar(nota, ["Aviso: el taller cierra el viernes por mantenimiento."], tono="breve", asunto="un cierre"))

# 8) QA con contexto fijo y salida de escape
qa = ChatPromptTemplate.from_messages([
    ("system", "Responde SOLO con el contexto. Si la respuesta no esta, responde 'No se'."),
    ("human", "Contexto: {contexto}\nPregunta: {pregunta}"),
])
print("QA:", ejecutar(qa, ["No se"], contexto="El museo abre de martes a domingo.", pregunta="Cuanto cuesta la entrada?"))
```

Notas: (1) `FewShotPromptTemplate` arma un solo string con prefijo, ejemplos y sufijo; con chat models tambien funciona pasar los
ejemplos como mensajes human/ai (bloque 4). (2) Para `with_structured_output` y salidas JSON, ver
`ejemplos/04_json_output_parser.py`. (3) Con un modelo real, correr con `MODEL=ollama:llama3.2` (o el que se use).

## M2 · Recapitulacion de LangChain

Repaso de [M1 · L3](#m1--l3--introduccion-a-langchain) que agrega solo lo que alla no esta: las precisiones que evitan malentendidos
comunes. Fuentes oficiales, todas con HTTP 200 y contenido leido el 12/12/2026:
[overview](https://docs.langchain.com/oss/python/langchain/overview),
[vector stores](https://docs.langchain.com/oss/python/integrations/vectorstores),
[models](https://docs.langchain.com/oss/python/langchain/models),
[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview),
[workflows y agentes](https://docs.langchain.com/oss/python/langgraph/workflows-agents),
[LangSmith](https://docs.langchain.com/langsmith/home),
[repo](https://github.com/langchain-ai/langchain), PyPI y [arXiv 2201.11903](https://arxiv.org/abs/2201.11903).

### Confusiones frecuentes sobre LangChain

| Idea comun | Version precisa | Fuente |
|---|---|---|
| "LangChain usa un modelo de cadena de pensamiento que descompone consultas" | "Chain" es encadenar componentes (prompt, modelo, parser). Chain-of-thought es una tecnica de prompting del modelo; LangChain no la "emplea", aunque se puede pedir en un prompt | [Wei et al. 2022](https://arxiv.org/abs/2201.11903), [prompt chaining](https://docs.langchain.com/oss/python/langgraph/workflows-agents) |
| "QA" como control de calidad | En este contexto es **question answering** (preguntas y respuestas), no quality assurance | - |
| LangChain crea y despliega modelos de lenguaje | Construye **aplicaciones sobre modelos existentes** (de proveedores, via integraciones); no crea ni entrena modelos. Trazas, evaluacion y despliegue de la app: **LangSmith**, producto aparte | [models](https://docs.langchain.com/oss/python/langchain/models), [LangSmith](https://docs.langchain.com/langsmith/home) |
| Es un framework para extraer datos de textos largos | La extraccion es una aplicacion posible, no el foco. Hoy el centro es el harness de agentes (`create_agent`) | [overview](https://docs.langchain.com/oss/python/langchain/overview) |
| Integracion "perfecta" con bases vectoriales | Ofrece una **interfaz comun** (`add_documents`, `delete`, `similarity_search`) con muchas integraciones; cada base mantiene sus limites (metricas, filtros, escala) | [vector stores](https://docs.langchain.com/oss/python/integrations/vectorstores) |
| Es open source | Cierto: licencia **MIT** (`langchain`, `langchain-core`, `langgraph`, SDK `langsmith`, `langchain-openai`, `langchain-ibm`). El SDK es MIT; la plataforma LangSmith no es open source (detalle de licencia de la plataforma: sin verificar) | [LICENSE](https://github.com/langchain-ai/langchain/blob/master/LICENSE), [PyPI langchain](https://pypi.org/project/langchain/) |

Definicion oficial vigente, textual del overview: "LangChain provides create_agent: a minimal, highly configurable
agent harness. Compose exactly the agent your use case needs from model, tools, prompt, and middleware."
Y sobre las bases vectoriales: "This abstraction lets you switch between different implementations without altering
your application logic" (cambiar de implementacion sin tocar la logica; no dice que todas rindan igual).

### Chain-of-thought no es "chain" de LangChain

| | Chain-of-thought (CoT) | Cadena de LangChain / prompt chaining |
|---|---|---|
| Que es | Tecnica de prompting: el modelo escribe pasos intermedios | Estructura de la app: la salida de un paso es la entrada del siguiente |
| Llamadas al modelo | 1 | 2 o mas (o 1 modelo mas parsers) |
| Donde vive | Dentro del prompt y de la respuesta | En el codigo (`prompt \| llm \| parser`, LCEL) |

Wei et al. definen CoT como "a series of intermediate reasoning steps" generados por el modelo (abstract, arXiv 2201.11903).
La doc de LangGraph define prompt chaining como "each LLM call processes the output of the previous call".
Se pueden combinar (un paso de la cadena puede pedir CoT), pero no son lo mismo. Corrida con `MODEL=fake`:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from modelo import obtener_modelo   # el helper de ejemplos/

# CoT: UNA llamada; el razonamiento ocurre dentro de la respuesta del modelo
cot = (ChatPromptTemplate.from_template("{pregunta}\nRazona paso a paso.")
       | obtener_modelo(respuestas_fake=["Paso 1... Paso 2... Respuesta: 93"]) | StrOutputParser())

# Prompt chaining: DOS llamadas; la salida de la primera es la entrada de la segunda
extraer = (ChatPromptTemplate.from_template("Lista los hechos de: {texto}")
           | obtener_modelo(respuestas_fake=["- ventas +8 %"]) | StrOutputParser())
resumir = (ChatPromptTemplate.from_template("Resume en una frase: {hechos}")
           | obtener_modelo(respuestas_fake=["Las ventas subieron 8 %."]) | StrOutputParser())
encadenado = {"hechos": extraer} | resumir
```

Version completa en [ejemplos/14_aplicaciones_langchain.py](ejemplos/14_aplicaciones_langchain.py) (parte E). CoT en
detalle: [M1 · L4](#m1--l4--metodos-avanzados-de-prompt-engineering); LCEL: [M1 · L5](#m1--l5--metodo-de-encadenamiento-lcel).

### Ecosistema actual (12/12/2026)

| Pieza | Para que | Fuente |
|---|---|---|
| `langchain` 1.x | `create_agent`, `init_chat_model`, middleware. Repo fijado en 1.5.2; PyPI ya ofrece 1.6.0 | [PyPI](https://pypi.org/project/langchain/) |
| `langchain-core` | Abstracciones base: `Runnable`, prompts, parsers, `VectorStore` (repo: 1.9.1) | [PyPI](https://pypi.org/project/langchain-core/) |
| LangGraph | "Low-level orchestration framework and runtime for long-running, stateful agents"; base de `create_agent` | [docs](https://docs.langchain.com/oss/python/langgraph/overview) |
| LangSmith | Plataforma para trazar, evaluar y desplegar ("tracing, evaluation, prompts, and deployment") | [docs](https://docs.langchain.com/langsmith/home) |
| `langchain-openai`, `langchain-ibm`, ... | Un paquete por proveedor; `langchain-ibm` conecta watsonx.ai | [IBM](https://docs.langchain.com/oss/python/integrations/providers/ibm) |

Detalle de paquetes en [M1 · L3, arquitectura de paquetes](#arquitectura-de-paquetes).

### "Accesible": que significa en la practica

- **Lenguajes:** Python (3.11 o superior) y JavaScript/TypeScript ([install](https://docs.langchain.com/oss/python/langchain/install), [overview JS](https://docs.langchain.com/oss/javascript/langchain/overview)).
- **Open source MIT:** se puede usar, leer y modificar el codigo sin pagar licencia; los costos son los del proveedor del modelo.
- **Interfaz unificada de modelos:** `init_chat_model("proveedor:modelo")` y el resto del codigo no cambia ([models](https://docs.langchain.com/oss/python/langchain/models)); en este repo, `MODEL=fake` o `MODEL=ollama:llama3.2` sin tocar el ejemplo.
- Accesible no significa trivial: sigue haciendo falta elegir modelo, evaluar la calidad y controlar costos.

### Aplicaciones tipicas y su componente

| Aplicacion | Componente de LangChain | Ejemplo del repo |
|---|---|---|
| Resumen | `ChatPromptTemplate` + modelo + `StrOutputParser`; para textos largos, un text splitter | [14](ejemplos/14_aplicaciones_langchain.py) (A) |
| Extraccion de datos | Salida estructurada: `JsonOutputParser` con esquema Pydantic (o `with_structured_output`) | [04](ejemplos/04_json_output_parser.py), [14](ejemplos/14_aplicaciones_langchain.py) (B) |
| QA (preguntas y respuestas) | Prompt con contexto y regla "No se"; con base vectorial: retriever + `VectorStore` = RAG | [14](ejemplos/14_aplicaciones_langchain.py) (C), [11](ejemplos/11_qa_rag_minimo.py) |
| Generacion de contenido | Prompt con variables (destinatario, motivo, tono) | [14](ejemplos/14_aplicaciones_langchain.py) (D), [01](ejemplos/01_prompt_template.py) |

### Usos reales de LangChain: casos y limites

Seis casos para pasar de "que es LangChain" a "como se arma una aplicacion". Para cada uno: la arquitectura, el codigo minimo
corrido con `MODEL=fake` y lo que puede salir mal. Fuentes oficiales leidas el 16/12/2026 (HTTP 200 y contenido revisado, salvo
las marcadas): [overview](https://docs.langchain.com/oss/python/langchain/overview),
[retrieval](https://docs.langchain.com/oss/python/langchain/retrieval),
[RAG](https://docs.langchain.com/oss/python/langchain/rag),
[knowledge base](https://docs.langchain.com/oss/python/langchain/knowledge-base),
[models](https://docs.langchain.com/oss/python/langchain/models),
[structured output](https://docs.langchain.com/oss/python/langchain/structured-output),
[middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview),
[vector stores](https://docs.langchain.com/oss/python/integrations/vectorstores),
[workflows y agentes](https://docs.langchain.com/oss/python/langgraph/workflows-agents),
[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) y
[arXiv 2307.03172](https://arxiv.org/abs/2307.03172). Las paginas de `reference.langchain.com` son aplicaciones web que no
entregan el texto en una descarga simple: lo que se afirma de ellas se comprobo en el codigo instalado en `.venv`. Las
recomendaciones de diseno que no salen de una fuente van marcadas **criterio propio**.

Dividir una tarea en varias llamadas encadenadas es **prompt chaining**, no chain-of-thought: la diferencia esta en la
[tabla de CoT vs prompt chaining](#chain-of-thought-no-es-chain-de-langchain). Todo lo de abajo es chaining.

#### 1. Resumir un articulo largo: dividir, resumir las partes, combinar

Hay tres estrategias. No son "mejor" o "peor": cambian cuantas llamadas se hacen y que informacion se pierde.

| Estrategia | Cuando usarla | Llamadas | Que se pierde |
|---|---|---|---|
| Un solo prompt | El texto entra en la ventana de contexto del modelo | 1 | Nada por division. Pero un contexto largo no se aprovecha parejo: en [Liu et al. 2023](https://arxiv.org/abs/2307.03172) el rendimiento "often highest when relevant information occurs at the beginning or end" y baja cuando esta en el medio |
| Map-reduce | El texto no entra, o se quiere paralelizar el map | N (en paralelo) + 1 | Relaciones entre partes: cada parcial se escribe sin ver los otros, y el reduce no recupera lo que el map descarto |
| Refinamiento iterativo | Importa el orden del texto (una narracion, un contrato) y no hace falta velocidad | N (en serie) | Detalles de las primeras partes, que se reescriben en cada vuelta; el costo crece con el largo del resumen corriente (criterio propio) |

Los tres nombres (`stuff`, `map_reduce`, `refine`) son los tipos de cadena que traia `load_summarize_chain`, hoy en el paquete
de compatibilidad `langchain-classic`
([codigo](https://github.com/langchain-ai/langchain/blob/master/libs/langchain/langchain_classic/chains/summarize/chain.py)).
Las docs vigentes de LangChain no traen un tutorial de resumen equivalente (sin verificar que no exista en otra pagina), asi que
aca se arma con piezas basicas: un text splitter, `.batch` y una cadena.

**Dividir no mejora la precision por si mismo.** Se divide porque el texto no entra o para ir mas rapido (la doc de
[paralelizacion](https://docs.langchain.com/oss/python/langgraph/workflows-agents) lo plantea asi: "Split up subtasks and run
them in parallel, which increases speed"). Si el texto entra, un solo prompt suele ser mas simple y no pierde relaciones entre
partes (criterio propio). Si no entra, el modelo lo avisa con `ContextOverflowError` ("input exceeds the model context limit",
[models](https://docs.langchain.com/oss/python/langchain/models)). Los fragmentos tienen que "fit within a model's context
window" ([retrieval](https://docs.langchain.com/oss/python/langchain/retrieval)).

Map-reduce completo en [ejemplos/15_resumen_map_reduce.py](ejemplos/15_resumen_map_reduce.py) (partes A y B). En la corrida
se ve la perdida: el resumen final omite la proyeccion de ingresos y la apertura en Mendoza, que si estaban en el parcial 6.
`.batch` corre en paralelo con un pool de hilos (docstring de
[`Runnable.batch`](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable/batch)); con
`config={"max_concurrency": 1}` corre en orden.

El refinamiento no esta en el ejemplo 15; el esqueleto, corrido con `MODEL=fake`:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from modelo import obtener_modelo

refinar = (
    ChatPromptTemplate.from_template(
        "Resumen hasta ahora:\n{resumen}\n\nNuevo fragmento:\n{fragmento}\n\n"
        "Reescribe el resumen incorporando lo nuevo, en 2 oraciones."
    )
    | obtener_modelo(respuestas_fake=[
        "Ventas +8 %.",
        "Ventas +8 %; costos de combustible +14 %.",
        "Ventas +8 %; combustible +14 %; flota de 212 camiones.",
    ])
    | StrOutputParser()
)
resumen = ""
for fragmento in ["Las ventas subieron 8 %.", "El combustible subio 14 %.", "La flota llego a 212 camiones."]:
    resumen = refinar.invoke({"resumen": resumen, "fragmento": fragmento})   # cada vuelta depende de la anterior
    print(resumen)
```

#### 2. Modularidad: que se cambia y que queda igual

Modularidad quiere decir que cada pieza cumple una interfaz comun y se puede reemplazar sin tocar las demas. En LangChain esa
interfaz es `Runnable` (en `langchain-core`): prompts, modelos, parsers y retrievers se invocan igual y se encadenan con `|`.
La [doc de vector stores](https://docs.langchain.com/oss/python/integrations/vectorstores) lo dice asi: "This abstraction lets
you switch between different implementations without altering your application logic".

| Se reemplaza | Cambia | Queda igual | Limite |
|---|---|---|---|
| Modelo (`init_chat_model("proveedor:modelo")`) | La cadena de texto del proveedor y las credenciales | Prompt, parser, cadena, tests | Los prompts no rinden igual entre modelos; hay que reevaluar. El tool calling y la salida estructurada tampoco: la doc elige `ProviderStrategy` si el proveedor soporta salida estructurada nativa y `ToolStrategy` para el resto ([structured output](https://docs.langchain.com/oss/python/langchain/structured-output)) |
| Vector store | El constructor y su configuracion | `add_documents`, `delete`, `similarity_search`, `as_retriever` | El filtrado por metadatos "varies between implementations" (vector stores); metricas, escala y consistencia tambien son de cada base |
| Modelo de embeddings | La clase de embeddings | La interfaz `embed_documents` / `embed_query` | **Obliga a reindexar**: "If you change embedding models, re-embed and re-index your documents" ([RAG](https://docs.langchain.com/oss/python/langchain/rag)) |
| Parser | La ultima pieza de la cadena (`StrOutputParser` por `JsonOutputParser`) | Prompt y modelo (el prompt debe pedir el formato nuevo) | Lo que consume la cadena recibe otro tipo: `str` o `dict` |

Corrido con `MODEL=fake`: la misma funcion armada con dos modelos y dos parsers.

```python
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from modelo import obtener_modelo

prompt = ChatPromptTemplate.from_template("Resume en una oracion: {texto}")

def armar(llm, parser):
    return prompt | llm | parser            # las tres piezas son intercambiables

modelo_a = obtener_modelo(respuestas_fake=["Las ventas subieron 8 %."])
modelo_b = obtener_modelo(respuestas_fake=['{"resumen": "Ventas +8 %"}'])
print(armar(modelo_a, StrOutputParser()).invoke({"texto": "..."}))    # str
print(armar(modelo_b, JsonOutputParser()).invoke({"texto": "..."}))   # dict
# Con un modelo real el cambio de modelo es una linea: obtener_modelo() lee MODEL
# ("ollama:llama3.2", "openai:gpt-4o-mini"); el resto del codigo no se toca.
```

**Lo que la modularidad no resuelve:** que la cadena arme sin errores no prueba que responda bien con el modelo nuevo.
Despues de cambiar una pieza hay que volver a correr las pruebas de calidad (criterio propio).

#### 3. Caso financiero: reportes y noticias diarias

Objetivo: extraer cifras, tendencias y riesgos de muchos documentos, y poder consultarlos. Arquitectura de punta a punta:

```text
Reportes / noticias (PDF, HTML, feeds)
      |
      v
1. Ingesta        -> texto + metadatos (fuente, fecha, emisor, nivel de acceso)
      |
      v
2. Division       -> fragmentos con metadatos heredados (RecursiveCharacterTextSplitter)
      |
      +--------------------------+
      v                          v
3. Extraccion estructurada   4. Indice vectorial
   (LLM -> esquema Pydantic)     (embeddings + metadatos)
   cifras, tendencias,           busqueda semantica con filtros
   riesgos, cada una con         (fecha, emisor, permisos)
   la cita literal
      |                          |
      v                          v
   Validacion en codigo      5. Q&A: retriever -> prompt -> LLM
   (la cifra esta en el         respuesta con citas [fuente, fecha]
   texto? los calculos         |
   los hace el codigo)         v
      |                     6. Revision humana de lo que decide algo
      v
   Base de datos (tabla de cifras)
```

Dos caminos distintos para dos tipos de pregunta: "que dijo el informe de Andina sobre los costos" se responde buscando en el
indice; "cuantas empresas redujeron ingresos este trimestre" se responde consultando la tabla de cifras extraidas, no
recorriendo texto (criterio propio).

**La pregunta "que impacto tiene este informe en nuestra cartera" no se responde solo con documentos.** Hace falta saber que
posiciones tiene la cartera, y eso vive en una base de datos propia. La doc distingue el caso: si ya existe una base de datos
SQL o un CRM, no hace falta reconstruirla; se conecta "as a **tool** for an agent" o se consulta y se pasa el resultado al
modelo ([retrieval](https://docs.langchain.com/oss/python/langchain/retrieval)). El modelo combina las dos fuentes
(el informe y las posiciones); los numeros del impacto los calcula el codigo.

Corrido con `MODEL=fake`: esquema con cita literal, validacion contra el texto, indice con metadatos y la tool de cartera.

```python
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel

INFORME = "Andina Logistica S.A. informo ingresos de $ 840.000.000 y costos de combustible +14 %."

class Hecho(BaseModel):
    tipo: str          # "cifra", "tendencia" o "riesgo"
    descripcion: str
    cita: str          # fragmento COPIADO del informe que lo respalda

# 1) Lo que devolvio el LLM (aca, guionado) no se acepta sin validar
extraidos = [
    Hecho(tipo="cifra", descripcion="ingresos", cita="$ 840.000.000"),
    Hecho(tipo="tendencia", descripcion="combustible sube", cita="+14 %"),
    Hecho(tipo="cifra", descripcion="resultado neto", cita="$ 96.500.000"),   # no esta en el informe
]
for h in extraidos:
    print("OK     " if h.cita in INFORME else "RECHAZA", h.descripcion, "->", h.cita)

# 2) Indice con metadatos: fecha y permisos viajan con cada fragmento
tienda = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
tienda.add_documents(
    [Document(page_content=INFORME, metadata={"emisor": "Andina", "fecha": "2026-12-01", "acceso": "publico"})],
    ids=["andina-2026-q3"],
)
hits = tienda.similarity_search("costos", k=1, filter=lambda d: d.metadata["acceso"] == "publico")
print(hits[0].metadata)

# 3) La cartera NO esta en los documentos: es una tool (aca con datos de ejemplo; en la
#    practica, una consulta SQL parametrizada y de solo lectura)
@tool
def posicion_en_cartera(emisor: str) -> float:
    """Devuelve el monto en pesos que la cartera tiene en un emisor."""
    return {"Andina": 12_500_000.0}.get(emisor, 0.0)

monto = posicion_en_cartera.invoke({"emisor": "Andina"})
print(f"Exposicion: $ {monto:,.0f}".replace(",", "."), "- el impacto en pesos se calcula en codigo, no en el LLM")
```

Riesgos y como se mitigan:

| Riesgo | Mitigacion |
|---|---|
| El modelo inventa cifras | Pedir la cita literal en el esquema y verificar en codigo que aparezca en el texto (parte C del [ejemplo 15](ejemplos/15_resumen_map_reduce.py)). Esto detecta cifras inventadas, no cifras reales asignadas al concepto equivocado |
| Calculos mal hechos | Los hace el codigo (variaciones, sumas, exposicion); el LLM solo extrae y redacta (criterio propio) |
| Un informe de terceros con instrucciones ocultas | El texto ingresado es dato no confiable. La propia doc advierte: "No prompt or delimiter strategy fully prevents indirect prompt injection" ([RAG](https://docs.langchain.com/oss/python/langchain/rag)). No darle al agente tools de escritura sobre lo que lee |
| Datos con permisos distintos | Guardar el nivel de acceso como metadato y filtrar en la busqueda antes de que el texto llegue al modelo; no confiar en que el prompt lo oculte (criterio propio) |
| Decisiones con dinero | Revision humana antes de actuar. `HumanInTheLoopMiddleware` pausa una tool a la espera de aprobacion ([middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview)) |
| Citas viejas o de una version reemplazada | Metadatos de fecha y version; ver "Actualizar la base" en el caso 5 |

Esto es una arquitectura de referencia, no asesoramiento financiero ni una garantia de exactitud.

#### 4. Automatizar la generacion de contenido

El patron: **plantilla -> esquema -> redaccion -> revision -> publicacion**, cada etapa una llamada (o una funcion) y la salida de
una es la entrada de la siguiente. Es prompt chaining.

| Etapa | Pieza de LangChain | Para que |
|---|---|---|
| Plantilla | `ChatPromptTemplate` con variables | Fijar tono, largo, publico y formato en un solo lugar |
| Esquema | Prompt que devuelve una lista de secciones | Revisar la estructura antes de gastar llamadas en redactar |
| Redaccion | Prompt por seccion, con las otras como contexto | Redactar mas corto y mas controlable que todo de una vez |
| Revision | Otra llamada con criterios (tono, largo, terminos prohibidos) mas chequeos en codigo | Los chequeos medibles (largo, palabras) se hacen en codigo, no con el LLM |
| Publicacion | Una **tool** que llama al CMS, correo o API externa | Es la unica etapa con efecto fuera del sistema |

El control de tono y largo va como variables de la plantilla (`{tono}`, `{max_palabras}`) y se comprueba despues en codigo: pedir
"maximo 120 palabras" no garantiza que el modelo lo cumpla. Corrido con `MODEL=fake`:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from modelo import obtener_modelo

esquema = (ChatPromptTemplate.from_template("Lista 3 secciones para un post sobre {tema}, una por linea.")
           | obtener_modelo(respuestas_fake=["Que es\nComo se usa\nLimites"]) | StrOutputParser())
redactar = (ChatPromptTemplate.from_template(
                "Redacta un post sobre {tema} con estas secciones:\n{esquema}\nTono {tono}, maximo {max_palabras} palabras.")
            | obtener_modelo(respuestas_fake=["Que es: una forma de armar apps con modelos. Como se usa: con piezas. Limites: hay que evaluar."])
            | StrOutputParser())

params = {"tema": "LangChain", "tono": "cercano", "max_palabras": 40}
borrador = ({"esquema": esquema, "tema": lambda d: d["tema"], "tono": lambda d: d["tono"],
             "max_palabras": lambda d: d["max_palabras"]} | redactar).invoke(params)
palabras = len(borrador.split())
print(borrador)
print(f"{palabras} palabras ->", "OK" if palabras <= params["max_palabras"] else "RECHAZADO: volver a redactar")
```

Publicar es la etapa riesgosa. Si la publicacion es una tool de un agente, conviene pasar por aprobacion humana: la doc
muestra `HumanInTheLoopMiddleware(interrupt_on={"send_email": True})` para pausar una tool antes de ejecutarla
([middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview)). Publicar solo despues de la revision, con un
registro de que se publico y desde que borrador (criterio propio).

#### 5. Gestion del conocimiento en una empresa

Caso: wikis, politicas, tickets y manuales dispersos. Piezas: busqueda semantica (embeddings + vector store), extraccion de datos
(responsables, fechas, version de una politica) y Q&A interno con citas; es el mismo RAG del
[ejemplo 11](ejemplos/11_qa_rag_minimo.py). La parte dificil no es la primera carga, sino mantenerlo.

**Actualizar la base no es automatico.** Un vector store no se entera de que un documento cambio:

- **Reindexar** el documento modificado: volver a dividirlo, calcular los embeddings y guardarlo.
- **Borrar las versiones viejas**: `delete(ids=[...])` esta en la interfaz comun
  ([vector stores](https://docs.langchain.com/oss/python/integrations/vectorstores)). Si no se borran, el Q&A cita una politica
  derogada.
- **Respetar permisos**: guardar quien puede leer cada documento como metadato y filtrar en la busqueda. La doc advierte que el
  filtrado depende de la implementacion, y su tabla de integraciones lista una columna "Multi Tenancy"; comprobar que la base
  elegida lo soporta (criterio propio).
- **Cambiar el modelo de embeddings** obliga a reindexar todo (caso 2).

Una forma de hacerlo posible es usar ids estables (el id del documento mas el numero de fragmento) para poder reemplazar. Corrido
con `MODEL=fake`:

```python
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

tienda = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))

def indexar(doc_id, texto, version, grupos):
    # ids estables por documento: se pueden borrar los fragmentos de una version anterior
    tienda.add_documents(
        [Document(page_content=texto, metadata={"doc": doc_id, "version": version, "grupos": grupos})],
        ids=[f"{doc_id}#v{version}#0"],
    )

indexar("vacaciones", "Las vacaciones se piden con 15 dias de anticipacion.", 1, ["todos"])
indexar("sueldos", "La escala salarial vigente es confidencial.", 1, ["rrhh"])

# Cambia la politica: se indexa la version nueva Y se borra la vieja
indexar("vacaciones", "Las vacaciones se piden con 30 dias de anticipacion.", 2, ["todos"])
tienda.delete(ids=["vacaciones#v1#0"])

def buscar(pregunta, grupo):
    return tienda.similarity_search(pregunta, k=3, filter=lambda d: grupo in d.metadata["grupos"] or "todos" in d.metadata["grupos"])

for grupo in ["empleado", "rrhh"]:
    print(grupo, "->", sorted(d.metadata["doc"] + " v" + str(d.metadata["version"]) for d in buscar("politica", grupo)))
```

El filtro se aplica en la busqueda, antes de armar el prompt: lo que el usuario no puede leer no debe llegar al modelo.

#### 6. Hacia donde va LangChain

Sin predicciones: lo que muestran las docs oficiales hoy.

- **Agentes como centro.** El [overview](https://docs.langchain.com/oss/python/langchain/overview) abre con "LangChain provides
  `create_agent`: a minimal, highly configurable agent harness" y define "Agent = Model + Harness", donde el harness es "the
  prompt, the tools, and any middleware that shapes behavior".
- **Middleware** para controlar el bucle del agente: registro, reintentos, fallbacks, limites de llamadas, guardrails, deteccion
  de PII y aprobacion humana ([middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview)).
- **LangGraph como runtime.** Los hooks del middleware corren "inside the compiled LangGraph that `create_agent` returns"
  (middleware), y LangGraph se describe como "low-level orchestration framework and runtime for long-running, stateful agents",
  con ejecucion durable, streaming y human-in-the-loop ([LangGraph](https://docs.langchain.com/oss/python/langgraph/overview)).
- **Mezcla de pasos deterministas y de agente** en un mismo grafo: la doc de LangGraph habla de "workflows y agentes" como patrones
  distintos (prompt chaining, paralelizacion, orquestador-trabajadores, entre otros)
  ([workflows y agentes](https://docs.langchain.com/oss/python/langgraph/workflows-agents)).
- **LangSmith** para trazar, depurar y evaluar agentes hechos con cualquiera de estos marcos (overview).

Para los casos de arriba, la lectura practica (criterio propio): lo fijo y repetible (resumen, extraccion, publicacion) se
arma como cadena o grafo; lo que requiere decidir que consultar (la pregunta de la cartera) se arma como agente con tools. Las
piezas de estos apuntes (prompts, parsers, retrievers) siguen siendo las mismas dentro de ambas formas.

### Autoevaluacion

<details>
<summary>1. Por que decir que LangChain "emplea chain-of-thought" confunde dos cosas distintas?</summary>

"Chain" se refiere a encadenar componentes (prompt, modelo, parser). Chain-of-thought es una tecnica de prompting que
hace razonar al modelo dentro de una respuesta. Se puede pedir CoT en un prompt de LangChain, pero LangChain no la "emplea".
</details>

<details>
<summary>2. Que significa QA en el contexto de aplicaciones con LLM?</summary>

Question answering (sistemas de preguntas y respuestas), no quality assurance.
</details>

<details>
<summary>3. LangChain crea y despliega modelos de lenguaje?</summary>

No. Construye aplicaciones sobre modelos existentes de proveedores. Trazas, evaluacion y despliegue de la app: LangSmith.
</details>

<details>
<summary>4. Que garantiza la interfaz comun de vector stores?</summary>

Solo una interfaz comun (`add_documents`, `delete`, `similarity_search`) para cambiar de implementacion sin tocar la
logica. Cada base tiene sus limites de metricas, filtros y escala.
</details>

<details>
<summary>5. Prompt chaining vs CoT: cuantas llamadas al modelo hace cada uno?</summary>

CoT: una (el modelo razona dentro de la respuesta). Prompt chaining: dos o mas, donde la salida de una es la entrada
de la siguiente.
</details>

<details>
<summary>6. Un resumen en map-reduce sale con menos precision que el resumen en un solo prompt. Es un fallo del modelo?</summary>

No necesariamente. Dividir no mejora la precision por si mismo: cada parcial se escribe sin ver los otros y el reduce no puede
recuperar lo que el map descarto, asi que se pierden relaciones entre partes. Se usa map-reduce porque el texto no entra en la
ventana de contexto o para paralelizar; si entra, un solo prompt es lo primero a probar.
</details>

<details>
<summary>7. Cambias el modelo de embeddings de tu base de conocimiento por uno mas nuevo. Que tenes que rehacer y por que?</summary>

Reindexar todos los documentos: los vectores de un modelo no son comparables con los de otro (ni siquiera tienen siempre la
misma dimension). La interfaz del vector store no cambia, pero los datos guardados quedan inservibles.
</details>

<details>
<summary>8. Un informe dice que los ingresos subieron 7,7 % y el modelo extrae "7,7 %" y "9,7 %". La verificacion de que la cifra aparezca en el texto, que detecta y que no?</summary>

Detecta "9,7 %" (no esta en el texto). No detecta una cifra real asignada al concepto equivocado (por ejemplo, el "26 %" de
concentracion de clientes como si fuera una suba de ingresos). Para eso hace falta pedir la cita completa de la oracion y una
muestra de revision humana.
</details>

<details>
<summary>9. Por que "que impacto tiene este informe en nuestra cartera" no se resuelve solo con un RAG sobre los informes?</summary>

Porque la respuesta depende de datos que no estan en los documentos: las posiciones de la cartera. Se consultan con una tool
(por ejemplo, una consulta SQL de solo lectura) y el calculo del impacto lo hace el codigo. El modelo combina el informe, las
posiciones y redacta la conclusion.
</details>

## M2 · Conceptos basicos: modelos, mensajes, plantillas y parsers

Las cuatro piezas que rodean a la llamada al modelo: que tipo de modelo es, en que formato recibe la conversacion, como se
arman los prompts con ejemplos y como se da forma a la respuesta. Lo ya visto no se repite: la tabla de componentes en
[M1 · L3](#componentes-principales), `PromptTemplate` y `FewShotPromptTemplate` en
[M1 · L4](#langchain-plantillas-y-few-shot-en-codigo), la cadena `prompt | llm | parser` en
[M1 · L5](#m1--l5--metodo-de-encadenamiento-lcel) y las salidas JSON con modelos chicos en el [lab](#conocimiento-tecnico-que-deja-la-practica).
Fuentes oficiales (HTTP 200 y contenido leido el 16/12/2026):
[messages](https://docs.langchain.com/oss/python/langchain/messages),
[models](https://docs.langchain.com/oss/python/langchain/models),
[tools](https://docs.langchain.com/oss/python/langchain/tools),
[structured output](https://docs.langchain.com/oss/python/langchain/structured-output),
referencia de [`ToolMessage`](https://reference.langchain.com/python/langchain-core/messages/tool/ToolMessage),
[`FunctionMessage`](https://reference.langchain.com/python/langchain-core/messages/function/FunctionMessage),
[`BaseLLM`](https://reference.langchain.com/python/langchain-core/language_models/llms/BaseLLM),
[example selectors](https://reference.langchain.com/python/langchain-core/example_selectors),
[output parsers](https://reference.langchain.com/python/langchain-core/output_parsers),
[`PandasDataFrameOutputParser`](https://reference.langchain.com/python/langchain-classic/output_parsers/pandas_dataframe/PandasDataFrameOutputParser),
el paper de [MMR para ejemplos (arXiv 2211.13892)](https://arxiv.org/abs/2211.13892) y el codigo instalado en `.venv`
(langchain 1.5.2, langchain-core 1.9.1, langchain-classic 1.1.0). Todo el codigo de abajo se corrio; el conjunto
ejecutable esta en [ejemplo 16](ejemplos/16_mensajes_selectores_parsers.py) (`MODEL=fake`, sin red). Lo que no se pudo
confirmar va marcado "(sin verificar)".

**Ampliacion.** Se suman: el [recorrido completo de una consulta](#como-se-arma-una-app-con-estas-piezas-recorrido-de-punta-a-punta),
los [parametros del modelo](#parametros-del-modelo-con-init_chat_model), los
[mensajes en la practica](#mensajes-en-la-practica-rol-del-sistema-conversacion-simulada-y-errores-tipicos), las
[plantillas paso a paso](#plantillas-paso-a-paso-prompttemplate-chatprompttemplate-variables-y-huecos), los
[selectores con embeddings reales](#selectores-de-ejemplos-con-embeddings-reales) y la
[guia de parsers con un caso de texto a JSON validado](#guia-de-decision-de-parsers-y-caso-practico-de-texto-a-json-validado).
Fuentes de esta ampliacion (HTTP 200 el 16/12/2026): [parametros de Ollama](https://docs.ollama.com/modelfile),
[integraciones de embeddings](https://docs.langchain.com/oss/python/integrations/text_embedding), las paginas de
[models](https://docs.langchain.com/oss/python/langchain/models) y [tools](https://docs.langchain.com/oss/python/langchain/tools),
y el codigo instalado en `.venv`. Todo el codigo nuevo se corrio con `MODEL=fake` salvo lo que se marca como no probado (embeddings
de Ollama y el efecto de cada parametro sobre un modelo real). Ejemplo integrador:
[`ejemplos/18_app_completa_langchain.py`](ejemplos/18_app_completa_langchain.py).

### Resumen de la leccion

- **Dos familias de modelo.** El modelo de lenguaje "de texto" recibe un `str` y devuelve un `str`; el chat model recibe una
  lista de mensajes y devuelve un mensaje (`AIMessage`). Hoy la doc de LangChain trabaja con chat models.
- **Un mensaje = rol + contenido (+ metadatos).** Los tipos vigentes son system, human, AI y tool; `function` es legado.
- **La tool no la "llama" un mensaje.** El `AIMessage` pide la llamada (`tool_calls`), el codigo la ejecuta y el
  `ToolMessage` devuelve el resultado al modelo.
- **Prompt template = estructura reutilizable con variables**, para texto (`PromptTemplate`) o para mensajes
  (`ChatPromptTemplate`).
- **Example selector = quien decide que ejemplos entran** en un prompt few-shot: por largo, por similitud o por similitud con
  diversidad (MMR). Se conecta con `example_selector=` en vez de `examples=`.
- **Output parser = convierte la respuesta en un dato de Python** (dict, lista, objeto). Parsear es dar forma; validar contra
  un esquema es otra cosa y no todos los parsers lo hacen.
- **Los parsers no son intercambiables:** JSON y XML devuelven `dict`, CSV una lista de strings, y el de pandas no crea una
  tabla: interpreta consultas sobre un DataFrame que le pasas.

### Como se arma una app con estas piezas (recorrido de punta a punta)

**Idea intuitiva.** Una app con un modelo de lenguaje es una linea de montaje de cinco puestos. El **modelo** es el que
"sabe escribir", pero solo recibe y devuelve texto; el resto de las piezas lo rodean para que ese texto sea util:

| Pieza | Que hace en la app | Entra | Sale |
|---|---|---|---|
| Mensaje de sistema | Fija el rol y las reglas (siempre iguales) | texto fijo | un `SystemMessage` |
| Ejemplos (few-shot) | Muestran el formato y el criterio con casos resueltos | pares entrada/salida | mensajes `human`/`ai` |
| Plantilla | Junta todo lo anterior mas los datos de **esta** consulta | un `dict` con las variables | un `ChatPromptValue` (lista de mensajes) |
| Modelo | Genera la respuesta | los mensajes | un `AIMessage` con texto |
| Parser | Convierte ese texto en un dato que el programa pueda usar | el `AIMessage` | un `dict`, una lista, un objeto |

Sin la plantilla, cada consulta obligaria a armar el prompt a mano; sin el parser, el programa tendria que leer texto libre
("Claro! Te sugiero...") para sacar el dato. El orden importa: cada pieza solo conoce la salida de la anterior.

**Una consulta de punta a punta.** Un asistente de cocina que recibe ingredientes y devuelve un plato y su tiempo. Abajo se
llama a cada pieza **por separado** para ver el valor real despues de cada paso, y al final se las une con `|` (hace
exactamente lo mismo). El modelo es el falso del repo (devuelve un texto JSON guionado, como lo haria uno real):

```python
import json

from langchain_core.messages import AIMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from modelo import obtener_modelo

# Pieza 1: la plantilla. Mensaje de sistema (reglas fijas), un ejemplo (human/ai) y la pregunta con variables.
plantilla = ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente de cocina. Responde SOLO con un objeto JSON con las claves 'plato' y 'minutos'."),
    ("human", "Ingredientes: huevos, papas"),
    ("ai", '{{"plato": "tortilla de papas", "minutos": 30}}'),       # las llaves se duplican: son texto literal
    ("human", "Ingredientes: {ingredientes}"),
])
# Pieza 2: el modelo (aca, un modelo falso que devuelve un texto JSON, como lo haria uno real)
llm = obtener_modelo(respuestas_fake=['{"plato": "arroz con pollo", "minutos": 45}'])
# Pieza 3: el parser
parser = JsonOutputParser()

entrada = {"ingredientes": "arroz, pollo"}
print("1) entrada             :", entrada)

prompt_value = plantilla.invoke(entrada)
print("2) tras la plantilla   :", type(prompt_value).__name__, [(m.type, m.content) for m in prompt_value.to_messages()])

respuesta = llm.invoke(prompt_value)
print("3) tras el modelo      :", type(respuesta).__name__, repr(respuesta.content))

resultado = parser.invoke(respuesta)
print("4) tras el parser      :", type(resultado).__name__, resultado)

# Las mismas tres piezas, unidas con | : hace exactamente los pasos 2, 3 y 4
cadena = plantilla | obtener_modelo(respuestas_fake=['{"plato": "arroz con pollo", "minutos": 45}']) | parser
print("5) con la cadena       :", cadena.invoke(entrada))

# La app usa el dict como cualquier dato de Python
print(f"Hoy: {resultado['plato']} ({resultado['minutos']} min)")
```

Salida, paso por paso:

1. Entrada: `{'ingredientes': 'arroz, pollo'}`, un `dict` comun.
2. Despues de la plantilla: un `ChatPromptValue` con **cuatro** mensajes: `system` (el rol), `human` + `ai` (el ejemplo) y el
   `human` nuevo (`Ingredientes: arroz, pollo`). Ahi se ve que el ejemplo viaja **dentro** del prompt, en cada llamada, y que
   las llaves duplicadas del JSON de ejemplo (`{{...}}`) llegan como llaves simples.
3. Despues del modelo: un `AIMessage` cuyo `.content` es el **texto** `'{"plato": "arroz con pollo", "minutos": 45}'`. Todavia es
   un `str`, no un dict: el modelo solo produce texto.
4. Despues del parser: un `dict` de verdad, `{'plato': 'arroz con pollo', 'minutos': 45}`, y recien ahora el programa puede hacer
   `resultado['minutos']`.
5. La cadena `plantilla | modelo | parser` devuelve lo mismo que los pasos 2 a 4 hechos a mano; el `|` solo evita escribir esas
   tres llamadas encadenadas ([pipe desde cero](#el-pipe-desde-cero-como-lo-resuelve-python)).

Lo que este recorrido **no** garantiza: con un modelo real, el paso 3 puede devolver texto que el parser del paso 4 no entienda
(prosa antes del JSON, una llave sin cerrar). Que hacer en ese caso esta en [la guia de parsers](#guia-de-decision-de-parsers-y-caso-practico-de-texto-a-json-validado).

### Modelo de lenguaje (texto) vs chat model

| | Modelo de texto (`BaseLLM`) | Chat model (`BaseChatModel`) |
|---|---|---|
| Entrada | `str` | Lista de mensajes (o un `str`, que se envuelve como `HumanMessage`) |
| Salida | `str` | `AIMessage` (`.content`, `.tool_calls`, metadatos) |
| Docstring en langchain-core | "It should take in a prompt and return a string" | Interfaz base de los chat models |
| Que recomienda la doc hoy | Pagina de integracion de OpenAI para texto: "The latest and most popular OpenAI models are chat completion models"; salvo `gpt-3.5-turbo-instruct`, se remite a la pagina de chat | Es lo que documentan [models](https://docs.langchain.com/oss/python/langchain/models) y `init_chat_model` |

Lectura de esa pagina: [integracion LLM de OpenAI](https://docs.langchain.com/oss/python/integrations/llms/openai) (la cita
es textual de su aviso). En este repo `obtener_modelo()` siempre devuelve un chat model; no hay un camino de texto.
Si un proveedor solo ofrece un modelo de texto, se usa su clase `LLM`, y para una cadena `prompt | llm | parser` ambos son
`Runnable`s, asi que cambia solo el tipo del dato intermedio (`str` o `AIMessage`).

```python
from langchain_core.language_models.fake import FakeListLLM
from modelo import obtener_modelo   # el helper de ejemplos/

FakeListLLM(responses=["Madrid"]).invoke("Capital de Espana:")        # 'Madrid'  (str)
obtener_modelo(respuestas_fake=["Madrid"]).invoke("Capital de Espana?")   # AIMessage(content='Madrid', ...)
```

### Parametros del modelo con `init_chat_model`

**Idea intuitiva.** El mismo modelo con los mismos mensajes puede dar respuestas distintas segun como se lo configure. Estos
parametros no cambian lo que el modelo "sabe": cambian **como elige** cada palabra (azar), **cuanto puede escribir** y **cuanto
se lo espera**. Se pasan como argumentos a `init_chat_model` y se guardan en el objeto del modelo
([models](https://docs.langchain.com/oss/python/langchain/models) lista los estandar: `temperature`, `max_tokens`, `timeout` y
`max_retries`; `top_p` y `stop` son propios de cada proveedor, y se comprobaron en el codigo de `ChatOpenAI` y `ChatOllama`).

| Parametro | Que hace | Cuando tocarlo |
|---|---|---|
| `temperature` | Cuanto azar hay al elegir el siguiente token: bajo = respuestas mas previsibles; alto = mas variadas (doc de models) | **0 o casi 0** para extraer datos, clasificar y todo lo que tenga que repetirse; mas alto (0.7 o mas) para redactar o generar ideas. Ojo: 0 no garantiza texto identico en cada llamada |
| `max_tokens` | Tope de tokens de la **respuesta** (no del prompt) | Para acotar costo y largo; si es muy bajo la respuesta se corta a mitad de frase (y un JSON cortado no parsea) |
| `top_p` | Muestrea solo entre los tokens mas probables hasta sumar probabilidad P (muestreo por nucleo; el [lab](#parametros-de-generacion-de-watsonx) lo explica con los valores de watsonx) | Casi nunca. Criterio propio: ajustar `temperature` **o** `top_p`, no los dos a la vez, para saber cual produjo el cambio |
| `stop` | Lista de cadenas que cortan la generacion apenas aparecen | Cuando se usa un delimitador (por ejemplo `FIN`) o para evitar que el modelo siga inventando turnos de dialogo |
| `timeout` | Segundos maximos de espera de una respuesta antes de cancelar el pedido | Siempre en produccion: sin tope, una llamada colgada deja colgada a la app |
| `max_retries` | Cuantas veces reintentar ante errores de red, 429 y 5xx, con espera exponencial; los errores 401 y 404 no se reintentan (doc de models; el valor por defecto que indica es 6) | Subirlo en redes inestables; bajarlo si preferis fallar rapido y manejar el error vos |

Se construyen los modelos (sin llamarlos) para ver como quedan los parametros. Los **nombres cambian segun el proveedor**, y eso
trae una trampa verificada:

```python
import os

from langchain.chat_models import init_chat_model

# Solo se CONSTRUYEN los modelos para ver como quedan los parametros; no se hace ninguna llamada.
os.environ.setdefault("OPENAI_API_KEY", "clave-de-prueba-no-valida")      # el cliente de OpenAI exige que exista una clave

openai = init_chat_model("openai:gpt-4o-mini", temperature=0, max_tokens=300, top_p=0.9,
                         stop=["FIN"], timeout=20, max_retries=2)
print(type(openai).__name__, openai.temperature, openai.max_tokens, openai.top_p, openai.stop,
      openai.request_timeout, openai.max_retries)

# En Ollama los nombres cambian: el tope de salida es num_predict y el timeout va dentro de client_kwargs
ollama = init_chat_model("ollama:llama3.2", temperature=0, num_predict=300, top_p=0.9, stop=["FIN"],
                         client_kwargs={"timeout": 20})
print(type(ollama).__name__, ollama.temperature, ollama.num_predict, ollama.top_p, ollama.stop, ollama.client_kwargs)

# Un nombre que esa clase no conoce se IGNORA sin avisar: aca max_tokens no hace nada en Ollama
ignorado = init_chat_model("ollama:llama3.2", max_tokens=10)
print("max_tokens en Ollama ->", ignorado.num_predict)                   # None

# Para cambiar un parametro en una sola llamada, sin crear otro modelo: bind
corto = openai.bind(max_tokens=50)
print(corto.kwargs)                                                      # {'max_tokens': 50}
```

Salida: `ChatOpenAI 0.0 300 0.9 ['FIN'] 20.0 2`, `ChatOllama 0.0 300 0.9 ['FIN'] {'timeout': 20}`, `max_tokens en Ollama -> None` y
`{'max_tokens': 50}`. Lo que ensena:

- **Un parametro que la clase no conoce se ignora en silencio.** `ChatOllama` no tiene `max_tokens` (su tope es `num_predict`;
  ver [las opciones de Ollama](https://docs.ollama.com/modelfile)) ni `timeout` (va en `client_kwargs`): pasarlos por el
  nombre equivocado no da error y no hace nada. Conviene comprobar el atributo (`modelo.num_predict`) la primera vez.
- **`bind(...)`** fija un parametro solo para esa variante del modelo, sin tocar el original: util para una llamada puntual con
  `max_tokens` menor.
- **`modelo.py` del repo** lee `MODEL` y `TEMPERATURE` (por defecto 0) y llama a `init_chat_model`; para sumar otros
  parametros se agregan ahi.
- **Valores por defecto de cada proveedor** (por ejemplo, Ollama usa `temperature` 0.8 si no se le dice nada, segun su doc) son
  distintos; fijar `temperature` explicitamente evita sorpresas al cambiar de proveedor.
- **Este bloque solo construye los modelos:** no se hizo ninguna llamada real. Lo que hace cada parametro sobre las respuestas
  de un modelo real (que tan "creativo" resulta 0.7, donde corta `stop`) no se pudo observar aca; la descripcion sale de las
  docs citadas. Los rangos y defaults de watsonx estan en el [lab](#parametros-de-generacion-de-watsonx).

### Tipos de mensaje

Un mensaje lleva un **rol** (quien habla), un **contenido** (texto o bloques) y metadatos. La doc lista cuatro tipos
([messages](https://docs.langchain.com/oss/python/langchain/messages)): system, human, AI y tool. La clase de LangChain y el
rol que recibe un proveedor al estilo OpenAI (`convert_to_openai_messages`) no se llaman igual:

| Clase | `.type` | Rol OpenAI | Para que sirve |
|---|---|---|---|
| `SystemMessage` | `system` | `system` | Instrucciones que preparan el comportamiento (tono, rol, reglas) |
| `HumanMessage` | `human` | `user` | Lo que dice el usuario; un `str` suelto equivale a uno |
| `AIMessage` | `ai` | `assistant` | La respuesta del modelo: texto, `tool_calls`, uso de tokens |
| `ToolMessage` | `tool` | `tool` | El **resultado** de ejecutar una tool, con el `tool_call_id` de la llamada |
| `FunctionMessage` | `function` | (legado) | Version anterior de `ToolMessage`, sin `tool_call_id` |

**`FunctionMessage` es legado (verificado).** El docstring instalado dice que son "an older version of the `ToolMessage`
schema" y que no tiene `tool_call_id`; la doc de mensajes ya no lo lista. El `tool_call_id` existe para emparejar cada
resultado con su pedido cuando el modelo pide varias llamadas en paralelo.

**Un mensaje de tool no "llama" a la funcion.** El ciclo completo, corrido con `MODEL=fake`:

```python
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from modelo import obtener_modelo

@tool
def consultar_stock(sku: str) -> str:
    """Devuelve las unidades disponibles de un SKU."""
    return f"12 unidades de {sku}"

pedido = AIMessage("", tool_calls=[{"name": "consultar_stock", "args": {"sku": "A-100"}, "id": "call_1"}])
llm = obtener_modelo(respuestas_fake=[pedido, AIMessage("Quedan 12 unidades de A-100.")])
llm = llm.bind_tools([consultar_stock])           # 0) le informa al modelo que tools existen

historial = [SystemMessage("Eres un asistente de inventario."), HumanMessage("Cuanto stock hay del SKU A-100?")]
respuesta = llm.invoke(historial)                 # 1) el modelo PIDE la llamada: respuesta.tool_calls
historial.append(respuesta)
for llamada in respuesta.tool_calls:              # 2) el CODIGO ejecuta la funcion
    historial.append(consultar_stock.invoke(llamada))   # 3) devuelve un ToolMessage con el RESULTADO
final = llm.invoke(historial)                     # 4) el modelo redacta con ese resultado
print(historial[-1].type, historial[-1].content, "|", final.content)
```

Salida: `tool 12 unidades de A-100 | Quedan 12 unidades de A-100.`, en la secuencia
`system -> human -> ai(tool_calls) -> tool -> ai`. Sin `bind_tools` un modelo real no sabe que la tool existe y no la pide
(el modelo falso la "pide" igual porque esta guionado). Dos detalles: (1) `tool.invoke(llamada)` con el dict de la llamada devuelve ya un
`ToolMessage` (con `tool_call_id`); con otro tipo de entrada devolveria solo el valor; (2) con `MODEL=fake` el modelo no mira los
mensajes: la secuencia esta guionada, asi que el ejemplo muestra la mecanica del protocolo, no una decision real del modelo.
El bucle de varios pasos lo automatiza `create_agent` ([ejemplo 05](ejemplos/05_tools_agent.py)).

### Mensajes en la practica: rol del sistema, conversacion simulada y errores tipicos

**El mensaje de sistema cambia el comportamiento.** Es la primera instruccion de la conversacion y fija quien es el asistente,
que puede hacer y como responde; el modelo lo trata como el marco de todo lo que sigue (criterio propio: un buen mensaje de
sistema nombra el **rol**, el **alcance** ("solo respondes sobre pedidos, envios y devoluciones"), el **formato** ("maximo
2 oraciones") y que hacer ante lo que **no** sabe ("pide el numero de pedido, no lo inventes")). Sin esos limites, un
asistente de soporte contesta cualquier cosa; con ellos, conviene probar preguntas fuera de tema para ver si los respeta,
porque un mensaje de sistema orienta pero no es una barrera de seguridad (las instrucciones del usuario pueden contradecirlo).

**Una conversacion previa simulada guia la respuesta.** Si antes del mensaje real se agregan pares `human` / `ai` inventados,
el modelo los lee como si ya hubieran ocurrido y tiende a seguir el mismo patron: es few-shot en formato chat (ver
[L4](#langchain-plantillas-y-few-shot-en-codigo)). Sirve para fijar tono, formato y criterios (que rechazar, cuando pedir un
dato). El codigo de abajo arma las dos cosas y muestra los mensajes que recibiria el modelo; **lo que el modelo hace con ellos
depende del modelo y no se puede observar con `MODEL=fake`**:

```python
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, convert_to_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from modelo import obtener_modelo

# --- Tres formas de escribir los mismos mensajes: tuplas, dicts (formato OpenAI) y objetos ---
como_tuplas = [("system", "Eres un tutor."), ("human", "Hola"), ("ai", "Hola, en que te ayudo?"), ("human", "Que es un token?")]
como_dicts = [{"role": "system", "content": "Eres un tutor."}, {"role": "user", "content": "Hola"},
              {"role": "assistant", "content": "Hola, en que te ayudo?"}, {"role": "user", "content": "Que es un token?"}]
como_objetos = [SystemMessage("Eres un tutor."), HumanMessage("Hola"), AIMessage("Hola, en que te ayudo?"), HumanMessage("Que es un token?")]
tipos = [[m.type for m in convert_to_messages(lista)] for lista in (como_tuplas, como_dicts, como_objetos)]
print(tipos[0] == tipos[1] == tipos[2], tipos[0])          # True ['system', 'human', 'ai', 'human']

llm = obtener_modelo(respuestas_fake=["Un token es un trozo de texto."])
print(llm.invoke(como_tuplas).content)                      # el modelo acepta cualquiera de las tres listas

# --- Un mensaje de sistema con rol y limites + una conversacion previa simulada (few-shot en formato chat) ---
SISTEMA = ("Eres un asistente de soporte de una tienda de bicicletas. "
           "Solo respondes sobre pedidos, envios y devoluciones; si preguntan otra cosa, di que no puedes ayudar con eso. "
           "Responde en maximo 2 oraciones y no inventes datos: si falta el numero de pedido, pidelo.")

prompt = ChatPromptTemplate.from_messages([
    ("system", SISTEMA),
    ("human", "Cuanto cuesta una bicicleta rodado 29?"),                 # par simulado 1: fuera de tema -> se rechaza
    ("ai", "No puedo ayudar con eso. Puedo ayudarte con pedidos, envios y devoluciones."),
    ("human", "Donde esta mi pedido?"),                                  # par simulado 2: falta el dato -> lo pide
    ("ai", "Con gusto lo reviso. Me pasas el numero de pedido?"),
    ("human", "{pregunta}"),
])
mensajes = prompt.invoke({"pregunta": "Quiero devolver el casco, pedido 5521."}).to_messages()
print(len(mensajes), [m.type for m in mensajes])           # 6 ['system', 'human', 'ai', 'human', 'ai', 'human']
```

Salida: `True ['system', 'human', 'ai', 'human']` (las tres formas de escribir mensajes son equivalentes), la respuesta
guionada `Un token es un trozo de texto.` y `6 ['system', 'human', 'ai', 'human', 'ai', 'human']`: el modelo recibiria el
rol, dos intercambios de ejemplo (uno que rechaza un tema ajeno y otro que pide el dato que falta) y la pregunta real.

**Tres formas de escribir lo mismo.** Tuplas `("human", "...")` (las mas cortas, comunes en plantillas), dicts
`{"role": "user", "content": "..."}` (el formato de los proveedores al estilo OpenAI) y objetos `HumanMessage(...)` (los
mas explicitos; ademas permiten metadatos). Un chat model acepta cualquiera de las tres, y `convert_to_messages` las lleva a
objetos. Los nombres de rol validos al convertir: `human`/`user`, `ai`/`assistant`, `system` (y `tool`, `function`,
`developer` en `convert_to_messages`).

**Errores tipicos** (los de LangChain se comprobaron; los de proveedor son una regla de cada API, no de LangChain):

```python
from langchain_core.messages import SystemMessage, convert_to_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Error 1: un rol que no existe (escribir "sistema" o "humano" en vez de "system" o "human")
try:
    ChatPromptTemplate.from_messages([("sistema", "Eres un tutor."), ("human", "{q}")])
except ValueError as e:
    print("1)", e)

# Error 2: el hueco del historial no recibio una lista de mensajes (recibio un str)
con_historial = ChatPromptTemplate.from_messages([("system", "S"), MessagesPlaceholder("historial"), ("human", "{q}")])
try:
    con_historial.invoke({"q": "hola", "historial": "texto suelto"})
except ValueError as e:
    print("2)", e)

# Error 3: el hueco del historial es obligatorio por defecto; sin esa clave falla (con optional=True se omite)
try:
    con_historial.invoke({"q": "hola"})
except KeyError as e:
    print("3) KeyError:", e)

# Error 4: un SystemMessage ya armado NO se trata como plantilla: las {llaves} quedan literales
fijo = ChatPromptTemplate.from_messages([SystemMessage("Hablas con {nombre}"), ("human", "{q}")])
print("4)", fijo.invoke({"q": "hola"}).to_messages()[0].content)    # Hablas con {nombre}  (y no pide la variable 'nombre')

# Error 5: un dict con un rol invalido, al convertirlo a mensajes
try:
    convert_to_messages([{"role": "robot", "content": "hola"}])
except ValueError as e:
    print("5)", str(e).splitlines()[0])
```

Salida: `1) Unexpected message type: sistema. Use one of 'human', 'user', 'ai', 'assistant', or 'system'.`, `2) variable
historial should be a list of base messages, got texto suelto of type <class 'str'>`, `3) KeyError: ...` (falta `historial`),
`4) Hablas con {nombre}` y `5) Unexpected message type: 'robot'. Use one of ...`.

| Error | Sintoma | Arreglo |
|---|---|---|
| Rol mal escrito (`sistema`, `humano`) | `ValueError: Unexpected message type` al construir la plantilla | Usar `system`, `human`, `ai` (o `user`, `assistant`) |
| Pasar un `str` donde va una lista de mensajes (`MessagesPlaceholder`) | `ValueError: variable historial should be a list of base messages` | Pasar una lista de mensajes o de tuplas |
| Olvidar la variable del historial | `KeyError` que nombra la variable | Pasar `[]` la primera vez, o declarar `MessagesPlaceholder("historial", optional=True)` |
| `SystemMessage("... {x}")` ya armado | No pide `x` y las llaves quedan literales | Para variables, usar la tupla `("system", "... {x}")` |
| Guardar la pregunta pero **no** la respuesta en el historial | El modelo "olvida" lo que dijo; los turnos siguientes quedan incoherentes | Agregar siempre el par `human` + `ai` despues de cada turno (ver [memoria](#memoria-paso-a-paso-que-ve-el-modelo-en-cada-turno)) |
| Orden raro (varios `human` seguidos, `system` al medio, un `ai` al final) | LangChain no lo valida: lo decide el proveedor, y algunos exigen alternancia o rechazan un `ai` final (sin verificar proveedor por proveedor) | Mantener `system` primero y alternar `human` / `ai`, terminando en `human` |
| `ToolMessage` sin el `AIMessage` con `tool_calls` que lo origino | La doc de tools indica que cada llamada pedida necesita su `ToolMessage` y que `ToolNode` lanza `ValueError` si falta ([tools](https://docs.langchain.com/oss/python/langchain/tools)) | Respetar la secuencia `ai(tool_calls)` -> `tool` ([ciclo completo](#tipos-de-mensaje)) |

### Prompt templates: lo que aporta esta leccion

La mecanica esta en [L4](#langchain-plantillas-y-few-shot-en-codigo). Lo que conviene fijar aca:

- **Dos formatos de plantilla:** `PromptTemplate` produce un `str` (para modelos de texto o para un solo mensaje);
  `ChatPromptTemplate.from_messages([("system", ...), ("human", ...)])` produce **mensajes** y es lo que consume un chat model.
- **La plantilla no ejecuta nada ni valida la salida:** solo reemplaza variables y arma la entrada.
- **`MessagesPlaceholder("historial")`** reserva un hueco para insertar una lista de mensajes ya hechos (por ejemplo, el
  historial de la conversacion o los pares de ejemplos).

### Plantillas paso a paso: `PromptTemplate`, `ChatPromptTemplate`, variables y huecos

**Idea intuitiva.** Una plantilla es una frase con huecos marcados con `{llaves}`. Cada vez que se usa, se le da un dict con
los valores y devuelve el texto (o los mensajes) con los huecos llenos. La ventaja sobre un f-string es que la plantilla es
un objeto: sabe que variables necesita, se puede inspeccionar, falla con un mensaje claro si falta una y se encaja en una
cadena. Siete pasos, todo ejecutable sin modelo:

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate

# 1) PromptTemplate: una plantilla de TEXTO. Entra un dict, sale un str (o un StringPromptValue)
p = PromptTemplate.from_template("Explica {tema} para {publico}.")
print(p.input_variables)                                          # ['publico', 'tema']  (las detecta solo)
print(p.format(tema="un token", publico="un chico"))              # Explica un token para un chico.
print(repr(p.invoke({"tema": "un token", "publico": "un chico"})))  # StringPromptValue(text='Explica un token para un chico.')

# 2) ChatPromptTemplate: una plantilla de MENSAJES. Entra un dict, sale un ChatPromptValue con una lista de mensajes
c = ChatPromptTemplate.from_messages([("system", "Eres un tutor de {materia}."), ("human", "{pregunta}")])
print(c.input_variables)                                          # ['materia', 'pregunta']
print([(m.type, m.content) for m in c.invoke({"materia": "historia", "pregunta": "Quien fue San Martin?"}).to_messages()])

# 3) Variable faltante: KeyError que dice cual falta y como escaparla si era texto literal
try:
    p.invoke({"tema": "un token"})
except KeyError as e:
    print("falta ->", str(e).split("Expected")[0].strip().strip('"'))

# 4) Variable de mas: se ignora sin error
print(p.invoke({"tema": "un token", "publico": "un chico", "sobra": 1}).to_string())

# 5) partial: fijar una variable de antemano (valor fijo o una funcion que se evalua en cada uso)
con_publico = p.partial(publico="un chico")
print(con_publico.input_variables, "->", con_publico.format(tema="la nube"))
con_fecha = PromptTemplate.from_template("Hoy es {fecha}. {pregunta}", partial_variables={"fecha": lambda: "16/12/2026"})
print(con_fecha.format(pregunta="Que dia es?"))                   # Hoy es 16/12/2026. Que dia es?

# 6) Llaves literales: se duplican. Sin duplicarlas, LangChain las toma por una variable
json_literal = PromptTemplate.from_template('Responde con {{"ok": true}} o {{"ok": false}} sobre {tema}.')
print(json_literal.format(tema="el clima"))                       # Responde con {"ok": true} o {"ok": false} sobre el clima.
try:
    PromptTemplate.from_template('Responde con {"ok": true} sobre {tema}.').format(tema="x")
except KeyError as e:
    print("sin duplicar -> KeyError:", e)

# 7) MessagesPlaceholder: un hueco para una LISTA de mensajes (historial, ejemplos). optional=True lo deja vacio si no llega
conv = ChatPromptTemplate.from_messages([("system", "Eres breve."), MessagesPlaceholder("historial", optional=True), ("human", "{q}")])
print(len(conv.invoke({"q": "hola"}).to_messages()))                                          # 2
historial = [("human", "Me llamo Ana"), ("ai", "Hola Ana")]
print(len(conv.invoke({"q": "Como me llamo?", "historial": historial}).to_messages()))        # 4
```

Salida, en orden: `['publico', 'tema']`, `Explica un token para un chico.`,
`StringPromptValue(text='Explica un token para un chico.')`, `['materia', 'pregunta']`, la lista `[('system', 'Eres un tutor de
historia.'), ('human', 'Quien fue San Martin?')]`, `falta -> Input to PromptTemplate is missing variables {'publico'}.`, la
frase sin cambios (la variable de mas se ignoro), `['tema'] -> Explica la nube para un chico.`, `Hoy es 16/12/2026. Que dia
es?`, `Responde con {"ok": true} o {"ok": false} sobre el clima.`, `sin duplicar -> KeyError: '"ok"'` y `2` / `4`.

- **`PromptTemplate` vs `ChatPromptTemplate`.** La primera produce **un texto** (`StringPromptValue`): sirve para un modelo
  de texto o cuando todo va en un solo mensaje. La segunda produce **una lista de mensajes con roles**
  (`ChatPromptValue`) y es la que consume un chat model. Un `ChatPromptTemplate.from_template("...")` crea una plantilla de
  un solo mensaje `human`.
- **Variables.** Se detectan solas (`input_variables`, ordenadas alfabeticamente). Una **faltante** da `KeyError` con el nombre
  de la variable y la pista de duplicar las llaves; una **sobrante** no da error (se ignora), asi que un nombre mal escrito
  en el dict se detecta por la variable que falta, no por la que sobra.
- **`partial`** fija variables de antemano. Se puede con un valor (`p.partial(publico="un chico")`) o con una **funcion** que se
  evalua en cada uso (`partial_variables={"fecha": lambda: ...}`): la forma de meter la fecha de hoy sin pasarla cada vez. Es lo que
  hace el [ejemplo 04](ejemplos/04_json_output_parser.py) con las instrucciones de formato del parser.
- **Llaves literales.** Todo lo que este entre `{...}` es una variable. Para escribir una llave de verdad (un JSON de ejemplo)
  se **duplican**: `{{"ok": true}}`. Si no, Python-format intenta resolver `"ok"` como variable y falla. Los valores que se pasan en
  el dict **no** se vuelven a interpretar: un valor con llaves, como las instrucciones de formato de un parser, se puede inyectar sin
  duplicarlas.
- **`MessagesPlaceholder`** reserva un hueco para una **lista** de mensajes (historial, ejemplos ya armados). Es obligatorio
  salvo `optional=True`; acepta tuplas y objetos. Con el historial vacio la plantilla da 2 mensajes y con dos intercambios previos, 4.

### Example selectors

Con `FewShotPromptTemplate(examples=[...])` entran **todos** los ejemplos en cada llamada. Un *example selector* decide cuales
entran segun la entrada actual. En langchain-core 1.9.1 hay tres (`langchain_core.example_selectors`, comprobado con `__all__`):

| Selector | Criterio | Que necesita | Cuidado |
|---|---|---|---|
| `LengthBasedExampleSelector` | Presupuesto de largo: toma ejemplos **en el orden de la lista** mientras entren (`max_length`, por defecto en palabras) | Solo la lista de ejemplos y el `example_prompt` | No elige "los mejores": a mayor entrada, menos ejemplos; si la entrada ya consume el presupuesto, cero |
| `SemanticSimilarityExampleSelector` | Los `k` ejemplos mas cercanos a la entrada por **embeddings** | `embeddings` + un `VectorStore` (`vectorstore_cls`) | Tan bueno como el modelo de embeddings; `DeterministicFakeEmbedding` no es semantico |
| `MaxMarginalRelevanceExampleSelector` | Similares **y** diversos entre si (MMR, `fetch_k` candidatos) | Igual que el anterior | Mas costoso que el simple; la clase cita [arXiv 2211.13892](https://arxiv.org/abs/2211.13892) en su docstring |

Se conectan pasando `example_selector=` en lugar de `examples=` (pasar los dos, o ninguno, falla con un `ValidationError` de Pydantic).
Funciona igual en `FewShotPromptTemplate` y en `FewShotChatMessagePromptTemplate`; ambos llaman a
`select_examples` con las variables de la invocacion. Corrido:

```python
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from langchain_core.example_selectors import LengthBasedExampleSelector, SemanticSimilarityExampleSelector
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate, FewShotPromptTemplate, PromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore

EJEMPLOS = [
    {"entrada": "feliz", "salida": "triste"},
    {"entrada": "alto", "salida": "bajo"},
    {"entrada": "luminoso y soleado", "salida": "oscuro y nublado"},
    {"entrada": "la cafeteria de la esquina abre temprano", "salida": "la cafeteria de la esquina cierra tarde"},
]
ejemplo_prompt = PromptTemplate.from_template("Entrada: {entrada}\nSalida: {salida}")

por_largo = LengthBasedExampleSelector(examples=EJEMPLOS, example_prompt=ejemplo_prompt, max_length=14)
por_largo.select_examples({"entrada": "frio"})                    # 2 ejemplos: 'feliz', 'alto'
por_largo.select_examples({"entrada": "una frase de entrada bastante larga para gastar presupuesto de palabras"})   # []

few_shot = FewShotPromptTemplate(example_selector=por_largo, example_prompt=ejemplo_prompt,
                                 prefix="Da el antonimo de cada entrada.", suffix="Entrada: {entrada}\nSalida:",
                                 input_variables=["entrada"])
print(few_shot.format(entrada="frio"))

por_similitud = SemanticSimilarityExampleSelector.from_examples(
    EJEMPLOS, DeterministicFakeEmbedding(size=32), InMemoryVectorStore, k=2)
ejemplo_chat = ChatPromptTemplate.from_messages([("human", "{entrada}"), ("ai", "{salida}")])
chat_few_shot = FewShotChatMessagePromptTemplate(example_selector=por_similitud, example_prompt=ejemplo_chat,
                                                 input_variables=["entrada"])
prompt = ChatPromptTemplate.from_messages([("system", "Da el antonimo."), chat_few_shot, ("human", "{entrada}")])
print([(m.type, m.content) for m in prompt.format_messages(entrada="feliz")])
```

El selector por largo mide palabras (`re.split(r"\n| ", texto)`, leido en el codigo) y corta en el primer ejemplo que ya no
entra. El de similitud, con los embeddings falsos del ejemplo, devolvio `luminoso y soleado` y `alto` para "feliz": el orden
sale de vectores pseudoaleatorios por texto, no del significado. Con embeddings reales (ver [ejemplo 11](ejemplos/11_qa_rag_minimo.py))
entrarian los mas parecidos en sentido. Es el mismo mecanismo de [Tuning vs enviar contexto](#tuning-vs-enviar-contexto-caso-llamadas-de-clientes)
(el ejemplo 08 lo hace a mano con similitud por palabras).

### Selectores de ejemplos con embeddings reales

**Que cambia respecto del falso.** Un *embedding* convierte un texto en un vector de numeros; textos parecidos en significado
dan vectores cercanos. `SemanticSimilarityExampleSelector` embebe cada ejemplo **una vez al construirse**, embebe la entrada
**en cada llamada** y devuelve los `k` ejemplos cuyo vector esta mas cerca. Con `DeterministicFakeEmbedding` los vectores
salen de un hash del texto: el codigo corre igual, pero "cerca" no significa "parecido" (por eso en
[Example selectors](#example-selectors) para "feliz" entro "luminoso y soleado"). Con un modelo de embeddings real, la misma
linea de codigo elige ejemplos que **tratan de lo mismo**. Solo cambia de donde sale el objeto `embeddings`:

```python
import os

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.example_selectors import MaxMarginalRelevanceExampleSelector, SemanticSimilarityExampleSelector
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore

EJEMPLOS = [
    {"entrada": "Mi paquete no llego todavia", "salida": "envio"},
    {"entrada": "El correo dice entregado pero no tengo nada", "salida": "envio"},
    {"entrada": "Quiero devolver el producto, vino roto", "salida": "devolucion"},
    {"entrada": "Como pido el reembolso de mi compra?", "salida": "devolucion"},
    {"entrada": "Me cobraron dos veces la misma factura", "salida": "facturacion"},
    {"entrada": "Necesito la factura A de mi compra", "salida": "facturacion"},
]


def crear_embeddings():
    """Con MODEL=fake, embeddings falsos (no semanticos). Si no, un modelo de embeddings real de Ollama."""
    if os.getenv("MODEL") == "fake":
        return DeterministicFakeEmbedding(size=64)
    from langchain_ollama import OllamaEmbeddings               # requiere Ollama corriendo: `ollama pull nomic-embed-text`
    return OllamaEmbeddings(model=os.getenv("EMBEDDINGS", "nomic-embed-text"))


embeddings = crear_embeddings()
selector = SemanticSimilarityExampleSelector.from_examples(
    EJEMPLOS, embeddings, InMemoryVectorStore, k=2,
    input_keys=["entrada"],           # se embebe SOLO la entrada; si no, tambien entra la etiqueta ('envio') en el vector
)
for ej in selector.select_examples({"entrada": "Todavia no recibi mi pedido"}):
    print(ej["salida"], "<-", ej["entrada"])

ejemplo_chat = ChatPromptTemplate.from_messages([("human", "{entrada}"), ("ai", "{salida}")])
few_shot = FewShotChatMessagePromptTemplate(example_selector=selector, example_prompt=ejemplo_chat, input_variables=["entrada"])
prompt = ChatPromptTemplate.from_messages([("system", "Clasifica el mensaje: envio, devolucion o facturacion."), few_shot, ("human", "{entrada}")])
print(len(prompt.invoke({"entrada": "Todavia no recibi mi pedido"}).to_messages()), "mensajes en el prompt")   # 1 + 2*2 + 1 = 6

diverso = MaxMarginalRelevanceExampleSelector.from_examples(EJEMPLOS, embeddings, InMemoryVectorStore, k=2, fetch_k=4,
                                                            input_keys=["entrada"])
print([ej["salida"] for ej in diverso.select_examples({"entrada": "Todavia no recibi mi pedido"})])
```

Con `MODEL=fake` se ejecuta la rama falsa y el resultado es arbitrario: la corrida del repo dio
`devolucion <- Como pido el reembolso de mi compra?` y `envio <- Mi paquete no llego todavia`, `6 mensajes en el prompt` y
`['devolucion', 'envio']`; que salga una devolucion para una pregunta de envios muestra que no es semantico. **La rama de
Ollama (`OllamaEmbeddings`) no se pudo correr aca** (no hay Ollama instalado): con un modelo de embeddings real, lo esperado
es que para "Todavia no recibi mi pedido" entren los dos ejemplos de `envio` (sin verificar). Otros proveedores cambian solo
la clase (`OpenAIEmbeddings` en `langchain-openai`, ya instalado, con `OPENAI_API_KEY`); las demas integraciones estan en la
[lista oficial](https://docs.langchain.com/oss/python/integrations/text_embedding).

Que cambia en la practica al pasar a embeddings reales:

- **Costo y latencia.** `from_examples` hace una llamada de embeddings por ejemplo al construir (con 200 ejemplos, 200
  llamadas, o una por lote segun el proveedor), y cada consulta suma una. Se construye **una vez** al arrancar la app,
  no por pedido.
- **Mismo modelo en las dos puntas.** Ejemplos y consulta se embeben con el mismo modelo; si se cambia el modelo hay que
  reconstruir el indice (los vectores de modelos distintos no son comparables).
- **`input_keys=["entrada"]`** hace que solo se embeba el texto de la entrada. Sin eso se embeben **todos** los campos del
  ejemplo, incluida la etiqueta (`envio`), que distorsiona la busqueda (comprobado en `semantic_similarity.py`, `_example_to_text`).
- **`k` y MMR.** Con `k=2` entran 2 ejemplos; el selector MMR (`fetch_k=4` candidatos) prefiere ejemplos parecidos **y** distintos
  entre si, util cuando los mas cercanos son casi repetidos.
- **Un vector store persistente** (en lugar de `InMemoryVectorStore`) evita recalcular los embeddings en cada arranque; ver
  el curso de bases vectoriales.

### Output parsers: que devuelve cada uno

Un output parser toma la respuesta del modelo y la transforma en un dato de Python. Sirve porque el resto del programa
necesita un `dict`, una lista o un objeto, no un texto con la forma que el modelo prefiera. Comparacion, todo corrido:

| Parser | Paquete | Devuelve | Notas |
|---|---|---|---|
| `StrOutputParser` | `langchain_core.output_parsers` | `str` | Extrae el texto del `AIMessage` |
| `JsonOutputParser` | `langchain_core.output_parsers` | `dict` | Tolera el bloque ```` ```json ````; **no valida** campos |
| `PydanticOutputParser` | `langchain_core.output_parsers` | objeto del modelo Pydantic | **Si valida**; falla con `OutputParserException` |
| `XMLOutputParser` | `langchain_core.output_parsers` | `dict` anidado (listas de dicts), valores `str` | Por defecto usa `defusedxml` (ver abajo) |
| `CommaSeparatedListOutputParser` | `langchain_core.output_parsers` | `list[str]` | Una lista, no una tabla |
| `PandasDataFrameOutputParser` | `langchain_classic.output_parsers` | `dict` con el resultado de una consulta | Necesita `pandas`; ver abajo |

Pasos de verificacion (todos con el entorno del repo):

```python
from langchain_core.output_parsers import CommaSeparatedListOutputParser, JsonOutputParser, XMLOutputParser

JsonOutputParser().parse('{"personas": [{"nombre": "Ana", "edad": 31}]}')   # dict
XMLOutputParser().parse("<personas><persona><nombre>Ana</nombre><edad>31</edad></persona></personas>")
# {'personas': [{'persona': [{'nombre': 'Ana'}, {'edad': '31'}]}]}   dict, edad como '31' (str)
CommaSeparatedListOutputParser().parse("Ana, Luis, Marta")                  # ['Ana', 'Luis', 'Marta']
```

- **Import viejo.** `from langchain.output_parsers import JsonOutputParser` falla en v1:
  `ModuleNotFoundError: No module named 'langchain.output_parsers'` (corrido en langchain 1.5.2). El import correcto es
  `from langchain_core.output_parsers import JsonOutputParser`. Los parsers que solo existian en el paquete viejo viven ahora
  en `langchain_classic.output_parsers` (el paquete `langchain-classic` 1.1.0 esta instalado porque lo trae `langchain-community`).
- **XML.** Devuelve un `dict` (no un arbol), con una lista de dicts por nivel y los valores como `str`. El parametro `parser`
  vale `"defusedxml"` por defecto, que protege de vulnerabilidades del XML de la libreria estandar y exige el paquete
  `defusedxml`; con `parser="xml"` usa la libreria estandar. En este `.venv` `defusedxml` 0.7.1 esta presente solo como
  dependencia de `nltk`, no esta en `requirements.txt` (criterio propio: si el entorno cambia, puede faltar y el parser lanza
  `ImportError`).
- **CSV.** No hay un "parser CSV a tabla" en langchain-core: `CommaSeparatedListOutputParser` parte una linea por comas y
  devuelve `list[str]`. Para filas y columnas, el modelo escribe CSV como texto y el codigo lo lee (por ejemplo con
  `csv.DictReader`, que da `[{'nombre': 'Ana', 'edad': '31'}, ...]`, todo `str`).
- **pandas.** `PandasDataFrameOutputParser` **no convierte la respuesta en un DataFrame**: recibe un DataFrame
  (`PandasDataFrameOutputParser(dataframe=df)`) y el modelo escribe una *consulta* con la forma `operacion:columna[filas]`
  que el parser ejecuta sobre ese DataFrame. Vive en `langchain_classic`; `import pandas` falla en este `.venv` (no esta en
  `requirements.txt`), asi que lo probe en un directorio temporal fuera del entorno con pandas 3.1.2 y el parser de
  langchain-classic 1.1.0:

```python
import pandas as pd
from langchain_classic.output_parsers import PandasDataFrameOutputParser

df = pd.DataFrame({"ciudad": ["Cordoba", "Rosario", "Salta"], "habitantes": [1500, 1300, 600]})
p = PandasDataFrameOutputParser(dataframe=df)
p.parse("mean:habitantes[0..2]")   # {'mean': np.float64(1133.33...)}   operacion sobre filas 0 a 2
p.parse("max:habitantes[0,2]")     # {'max': np.int64(1500)}
p.parse("row:0[ciudad]")           # {'0': 'Cordoba'}
p.parse("mean:inexistente[0..1]")  # lanza OutputParserException: Unsupported request type 'mean'.
```

  El ultimo caso es un mensaje confuso (la columna no existe, pero el error habla de la operacion). Tambien observe que
  `column:habitantes[1]` (un solo indice) lanza `OutputParserException: Requested index habitantes is out of bounds` aunque la
  fila existe: comportamiento de esa version, no lo reporte como bug confirmado (sin verificar en el repositorio de langchain).
  Para obtener un DataFrame a partir de texto del modelo conviene pedir JSON o CSV y construirlo en el codigo
  (`pd.DataFrame(dato)` o `pd.read_csv(io.StringIO(texto))`; ambos son codigo propio, no un parser de LangChain).

### Parsear no es validar

`JsonOutputParser(pydantic_object=Persona)` **no valida**: el esquema solo se usa para generar `get_format_instructions()`
(el campo `pydantic_object` no tiene validacion en `parse`; se comprueba abajo). Si falta un campo, el `dict` sale incompleto sin error.
`PydanticOutputParser` y `with_structured_output` si contrastan con el esquema:

```python
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from pydantic import BaseModel, ValidationError
from modelo import obtener_modelo

class Persona(BaseModel):
    nombre: str
    edad: int

incompleto = '{"nombre": "Ana"}'                                   # falta 'edad'
JsonOutputParser(pydantic_object=Persona).parse(incompleto)          # {'nombre': 'Ana'}   sin error
try:
    PydanticOutputParser(pydantic_object=Persona).parse(incompleto)
except OutputParserException as e:
    print(str(e).splitlines()[0])   # Failed to parse Persona from completion {"nombre": "Ana"}. Got: 1 validation error ...

pedido = AIMessage("", tool_calls=[{"name": "Persona", "args": {"nombre": "Ana"}, "id": "c1"}])
try:
    obtener_modelo(respuestas_fake=[pedido]).with_structured_output(Persona).invoke("Ana")
except ValidationError as e:
    print(e.errors()[0]["loc"])     # ('edad',)
```

| | `JsonOutputParser` | `PydanticOutputParser` | `with_structured_output` |
|---|---|---|---|
| Como actua | Parsea el texto despues de generar | Parsea y valida el texto | Pide al modelo un esquema (tool calling o salida nativa) y valida lo que vuelve |
| JSON mal formado | `OutputParserException: Invalid json output` | `OutputParserException` | Depende de la estrategia del proveedor |
| Campo faltante | Pasa sin error | Falla | Falla (`ValidationError` con tool calling) |
| Devuelve | `dict` | objeto Pydantic | objeto Pydantic (o `dict` si el esquema es un dict) |
| Garantia | Ninguna sobre el contenido | Contrasta tipos y campos, pero el modelo pudo ignorar el formato | Segun la doc, con salida nativa del proveedor "high reliability and strict validation" |

Fuente de la ultima fila: la seccion `ProviderStrategy` de [structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
(habla de `create_agent`; la garantia concreta para un modelo suelto depende del proveedor: sin verificar proveedor por proveedor).
En el ejemplo la estrategia es tool calling guionada con `MODEL=fake`: muestra la mecanica, no prueba que un modelo real respete el esquema.

**Por que usar un parser, entonces.** Para dejar de leer texto libre en el resto del programa y tener un tipo conocido
(`str`, `dict`, lista, objeto). **No** garantiza que el contenido sea correcto: si hace falta que lo sea, hay que validar
(`PydanticOutputParser`, `with_structured_output`) y ademas verificar en codigo lo que el esquema no puede (ver
[ejemplo 15](ejemplos/15_resumen_map_reduce.py)). La doc presenta la salida estructurada nativa del proveedor como la opcion de mayor fiabilidad ("Use it when available"); el
parser queda para modelos sin soporte o para formatos no JSON (XML, listas), criterio propio.

### Guia de decision de parsers y caso practico de texto a JSON validado

**Que parser usar** (criterio propio, apoyado en la tabla de [que devuelve cada uno](#output-parsers-que-devuelve-cada-uno)):

| Necesito... | Usar | Por que |
|---|---|---|
| Texto limpio para mostrar o encadenar | `StrOutputParser` | Es lo unico que hace falta: saca el `str` del `AIMessage` |
| Un dict flexible y **no** me importa validar campos | `JsonOutputParser` | Tolera el bloque ```` ```json ````; no valida; streamea JSON parcial |
| Un objeto con campos y tipos **garantizados** (o un error claro) | `PydanticOutputParser` | Parsea y valida; el error dice que campo fallo |
| Que el **proveedor** fuerce el esquema (si el modelo lo soporta) | `with_structured_output(Esquema)` | La doc lo presenta como la opcion mas fiable donde existe (ver [parsear no es validar](#parsear-no-es-validar)) |
| Una lista simple de elementos | `CommaSeparatedListOutputParser` | `list[str]`; no sirve si un elemento tiene comas |
| Un formato con etiquetas anidadas | `XMLOutputParser` | `dict` anidado; valores `str` |
| Una consulta sobre una tabla ya cargada | `PandasDataFrameOutputParser` | Es un interprete de consultas, no un conversor ([detalle](#output-parsers-que-devuelve-cada-uno)) |

En la duda sobre texto a datos: `PydanticOutputParser` si el modelo no soporta salida nativa, `with_structured_output` si la
soporta. Y siempre, **que el prompt describa el formato** (las instrucciones salen del esquema con
`get_format_instructions()`): el parser no le explica nada al modelo, solo lee lo que devuelve.

**Caso practico completo: de un mensaje de cliente a un `Ticket` validado, con reintento.** Pasos: (1) un esquema Pydantic
dice que campos y valores son validos (`categoria` entre cuatro opciones, `urgencia` de 1 a 3); (2) las instrucciones de
formato salen de ese esquema y van en el mensaje de sistema; (3) el modelo responde y el parser lo parsea **y** lo valida;
(4) si falla, se le **devuelve el error** al modelo (su propia respuesta mas el motivo) y se vuelve a pedir; (5) tras un
maximo de intentos se corta con un error claro, para no quedar en un bucle:

```python
from typing import Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from modelo import obtener_modelo


class Ticket(BaseModel):
    categoria: Literal["envio", "devolucion", "facturacion", "otro"] = Field(description="Tipo de consulta")
    urgencia: int = Field(ge=1, le=3, description="1 = baja, 3 = alta")
    resumen: str = Field(description="Una oracion con el problema")


parser = PydanticOutputParser(pydantic_object=Ticket)
prompt = ChatPromptTemplate.from_messages([
    ("system", "Extrae un ticket del mensaje del cliente.\n{formato}\nResponde solo con el JSON, sin texto antes ni despues."),
    ("human", "{mensaje}"),
]).partial(formato=parser.get_format_instructions())          # las instrucciones salen del esquema, no se escriben a mano


def extraer_ticket(mensaje, modelo, max_intentos=3):
    """Pide el ticket; si no parsea o no valida, le devuelve el error al modelo y vuelve a pedir."""
    mensajes = prompt.invoke({"mensaje": mensaje}).to_messages()
    for intento in range(1, max_intentos + 1):
        respuesta = modelo.invoke(mensajes)
        try:
            ticket = parser.invoke(respuesta)                 # parsea Y valida contra Ticket
            print(f"  intento {intento}: valido")
            return ticket
        except OutputParserException as e:
            motivo = " ".join(str(e).split())[:230]       # una sola linea, acotada
            print(f"  intento {intento}: invalido -> {motivo}")
            mensajes += [respuesta, HumanMessage(f"Tu respuesta no es valida: {motivo}\nDevuelve solo el JSON corregido.")]
    raise ValueError(f"El modelo no devolvio un ticket valido en {max_intentos} intentos")


guion = [
    'Claro! Aqui esta el ticket: {"categoria": "envio", "urgencia": 2, "resumen": "Pedido demorado"}',   # 1) texto de mas
    '{"categoria": "envio", "urgencia": 7, "resumen": "Pedido demorado"}',                                  # 2) urgencia fuera de rango
    '{"categoria": "envio", "urgencia": 2, "resumen": "Pedido demorado"}',                                  # 3) correcto
]
ticket = extraer_ticket("Hace 10 dias que espero mi pedido!", obtener_modelo(respuestas_fake=guion))
print(type(ticket).__name__, ticket)

# Si el modelo nunca acierta, se corta con un error claro en vez de quedar en bucle
try:
    extraer_ticket("hola", obtener_modelo(respuestas_fake=["no se"]), max_intentos=2)
except ValueError as e:
    print("ValueError:", e)
```

Salida: el intento 1 falla con `Invalid json output: Claro! Aqui esta el ticket: {...}` (el modelo puso texto antes del
JSON); el intento 2 falla con `Failed to parse Ticket from completion {...}. Got: 1 validation error for Ticket urgencia
Input should be less than or equal to 3` (el JSON es valido pero `urgencia=7` no cumple el esquema); el intento 3 es valido y
da `Ticket categoria='envio' urgencia=2 resumen='Pedido demorado'`. La segunda corrida (modelo que nunca acierta) termina en
`ValueError: El modelo no devolvio un ticket valido en 2 intentos`.

Que mirar y por que funciona:

- **Dos clases de fallo distintas.** "No es JSON" (prosa, llaves sin cerrar) y "es JSON pero no cumple el esquema" (campo
  faltante, valor fuera de rango). Las dos llegan como `OutputParserException` y las dos se corrigen con el mismo mecanismo.
- **Por que se le devuelve el error.** El modelo ve su respuesta anterior y el motivo concreto, y suele corregir justo eso;
  repetir el mismo pedido sin cambios tiende a dar el mismo error (criterio propio, sin medicion). Se acota el mensaje de
  error (230 caracteres) para no inflar el prompt.
- **Cada reintento cuesta una llamada** y suma contexto: el tope de intentos es parte del diseno. Con `temperature=0` el mismo
  pedido repetido tiende a dar la misma respuesta, de modo que el reintento **con el error** (que cambia el prompt) es lo que
  puede cambiar el resultado.
- **Que hacer al agotar los intentos** es una decision de la aplicacion: lanzar un error (como arriba), usar un valor por
  defecto (el [ejemplo 18](ejemplos/18_app_completa_langchain.py) devuelve un ticket generico) o derivar a una persona.
- **Alternativas ya hechas.** `langchain-classic` trae `OutputFixingParser` y `RetryOutputParser` (se comprobo que se importan
  desde `langchain_classic.output_parsers`); no se usan aca porque el bucle propio es corto, explicito y no depende del paquete
  de legado (criterio propio; no se probaron).
- **Con un modelo real.** El flujo es el mismo, pero lo que no se pudo observar aca es **con que frecuencia** un modelo
  concreto falla el formato (sin verificar): se mide corriendo el caso con varios mensajes y contando los reintentos.

### Confusiones frecuentes

| Idea comun | Version precisa |
|---|---|
| "`from langchain.output_parsers import JsonOutputParser`" | Falla en v1 (`ModuleNotFoundError`); usar `langchain_core.output_parsers` |
| "`FunctionMessage` llama a la funcion" | Ningun mensaje llama a nada: el `AIMessage` pide (`tool_calls`), el codigo ejecuta, y `ToolMessage` (antes `FunctionMessage`) lleva el **resultado** |
| "Hay que usar `FunctionMessage`" | Es legado; hoy `ToolMessage` con `tool_call_id` |
| "El parser de pandas devuelve un DataFrame" | Recibe un DataFrame y ejecuta consultas sobre el; vive en `langchain_classic` y necesita `pandas` |
| "El parser CSV devuelve una tabla" | `CommaSeparatedListOutputParser` devuelve `list[str]` |
| "`XMLOutputParser` devuelve un arbol XML" | Devuelve un `dict` anidado con valores `str`; requiere `defusedxml` por defecto |
| "`JsonOutputParser(pydantic_object=...)` valida" | Solo usa el esquema para las instrucciones de formato; no valida |
| "Un parser evita los errores del modelo" | Da forma, no corrige; el modelo puede devolver texto que no parsea |
| "El selector por similitud siempre elige lo mas parecido en significado" | Depende de los embeddings; con los falsos del ejemplo no es semantico |
| "Un modelo de lenguaje y un chat model son lo mismo" | Texto -> texto vs mensajes -> mensaje; la doc actual trabaja con chat models |

### Autoevaluacion

1. Que diferencia hay entre pasarle un `str` a un modelo de texto y a un chat model, y que devuelve cada uno?
   <details><summary>Respuesta</summary>

   El modelo de texto recibe un `str` y devuelve un `str`. El chat model recibe una lista de mensajes (o un `str`, que se
   envuelve como `HumanMessage`) y devuelve un `AIMessage`; el texto esta en `.content`.
   </details>

2. En un ciclo de tool, quien decide llamar a la funcion, quien la ejecuta y que lleva el `ToolMessage`?
   <details><summary>Respuesta</summary>

   El modelo decide y lo expresa en `AIMessage.tool_calls`; la ejecuta el codigo de la aplicacion (o `create_agent`); el
   `ToolMessage` lleva el resultado y el `tool_call_id` que lo empareja con la llamada.
   </details>

3. Un material usa `FunctionMessage(content=..., name=...)`. Que haces en codigo nuevo?
   <details><summary>Respuesta</summary>

   Usar `ToolMessage(content=..., tool_call_id=...)`. `FunctionMessage` es la version anterior, sin `tool_call_id`, y la doc
   actual de mensajes ya no lo lista.
   </details>

4. Tu prompt few-shot tiene 200 ejemplos y la ventana no alcanza. Que selector eliges si no tienes embeddings y cual si los
   tienes?
   <details><summary>Respuesta</summary>

   Sin embeddings, `LengthBasedExampleSelector` (corta por presupuesto, pero toma los ejemplos en orden, no los mejores).
   Con embeddings, `SemanticSimilarityExampleSelector` (los `k` mas cercanos) o `MaxMarginalRelevanceExampleSelector` si se
   quiere diversidad.
   </details>

5. El modelo devuelve `{"nombre": "Ana"}` y tu esquema exige `edad`. Que hace `JsonOutputParser(pydantic_object=...)`
   y que `PydanticOutputParser`?
   <details><summary>Respuesta</summary>

   `JsonOutputParser` devuelve `{'nombre': 'Ana'}` sin error: el esquema solo alimenta las instrucciones de formato.
   `PydanticOutputParser` lanza `OutputParserException` por el campo faltante.
   </details>

6. Quieres un DataFrame a partir de la respuesta del modelo. Sirve `PandasDataFrameOutputParser`?
   <details><summary>Respuesta</summary>

   No como se espera: recibe un DataFrame ya hecho y ejecuta consultas del tipo `mean:columna[0..2]` sobre el. Para crear la
   tabla se pide JSON o CSV y se construye en el codigo (`pd.DataFrame(...)`, `pd.read_csv`).
   </details>

7. En `plantilla | modelo | JsonOutputParser()`, que tipo hay despues de cada pieza y por que el modelo no devuelve ya un
   `dict`?
   <details><summary>Respuesta</summary>

   Plantilla: `ChatPromptValue` (lista de mensajes). Modelo: `AIMessage` cuyo `.content` es un **texto** (que tiene forma de JSON).
   Parser: `dict`. El modelo solo genera texto; convertirlo en un dato de Python es trabajo del parser, y por eso el prompt tiene
   que describirle al modelo el formato (`get_format_instructions()`).
   </details>

8. Pasas `max_tokens=100` a `init_chat_model("ollama:llama3.2", ...)` y las respuestas siguen largas. Que pasa?
   <details><summary>Respuesta</summary>

   `ChatOllama` no tiene un campo `max_tokens`: el parametro se ignora sin error. Su tope de salida se llama `num_predict`
   (y el timeout va en `client_kwargs`). Conviene comprobar el atributo (`modelo.num_predict`) la primera vez que se cambia
   de proveedor.
   </details>

9. Tu prompt incluye un ejemplo `{"ok": true}` y falla con `KeyError: '"ok"'`. Por que y como lo arreglas? Y que pasa si pasas
   a la plantilla una variable que no usa?
   <details><summary>Respuesta</summary>

   Todo lo que va entre llaves es una variable; para una llave literal se duplica: `{{"ok": true}}`. Una variable de mas se
   ignora sin error; una que falta lanza `KeyError` con su nombre. Los **valores** que se pasan no se reinterpretan, por eso las
   instrucciones de formato de un parser se pueden inyectar con `partial`.
   </details>

10. El modelo devuelve `Claro! Aqui esta: {...}` y tu parser falla. Que estrategia de reintento usas y que limites le pones?
    <details><summary>Respuesta</summary>

    Se captura la `OutputParserException` y se vuelve a llamar al modelo agregando a los mensajes su respuesta mas un mensaje
    `human` con el motivo del error y la orden de devolver solo el JSON corregido. Se acota el largo del motivo, se pone un
    maximo de intentos (cada uno cuesta una llamada) y se decide que hacer al agotarlos: error, valor por defecto o derivar a una
    persona.
    </details>

## M2 · Cadenas, memoria y agentes

Tres ideas que se suelen presentar juntas y que en LangChain v1 cambiaron de forma: encadenar pasos conservando lo que
produce cada uno, darle memoria a una conversacion y dejar que el modelo decida que hacer con herramientas. Lo ya escrito
no se repite: `|`, `RunnablePassthrough.assign` y `LLMChain` frente a LCEL en
[M1 · L5](#m1--l5--metodo-de-encadenamiento-lcel), la tabla LCEL vs LangGraph en
[LCEL vs LangGraph](#lcel-vs-langgraph), la memoria de corto plazo con `checkpointer` y `thread_id` en
[Dialog flow](#dialog-flow-contexto-de-la-conversacion-y-preguntas-aclaratorias), prompt chaining en
[Chain-of-thought no es "chain"](#chain-of-thought-no-es-chain-de-langchain) y el ciclo de una tool (`tool_calls` ->
`ToolMessage`) en [Tipos de mensaje](#tipos-de-mensaje). Aca se suma lo que falta: conservar las salidas intermedias, la
memoria en sus tres generaciones, cadena frente a agente y el agente de datos con su riesgo de seguridad.
Fuentes oficiales (contenido leido el 16/12/2026):
[agents](https://docs.langchain.com/oss/python/langchain/agents),
[short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory),
[middleware incluido](https://docs.langchain.com/oss/python/langchain/middleware/built-in),
[guia de migracion a v1](https://docs.langchain.com/oss/python/migrate/langchain-v1),
referencia de [`RunnableWithMessageHistory`](https://reference.langchain.com/python/langchain-core/runnables/history/RunnableWithMessageHistory),
[`trim_messages`](https://reference.langchain.com/python/langchain-core/messages/utils/trim_messages),
[`create_pandas_dataframe_agent`](https://reference.langchain.com/python/langchain-experimental/agents/agent_toolkits/pandas/base/create_pandas_dataframe_agent),
el [anuncio del cierre de `langchain-experimental`](https://github.com/langchain-ai/langchain-experimental/issues/87),
su [repo](https://github.com/langchain-ai/langchain-experimental) y su [pagina en PyPI](https://pypi.org/project/langchain-experimental/),
[`DataFrame` de pandas](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html) y el codigo instalado en `.venv`
(langchain 1.5.2, langchain-core 1.9.1, langgraph 1.2.25, langchain-classic 1.1.0). Todo el codigo de abajo se corrio tal
cual esta escrito; el conjunto ejecutable esta en [ejemplo 17](ejemplos/17_cadenas_memoria_agentes.py) (`MODEL=fake`, sin
red). El bloque de pandas se corrio instalando `langchain-experimental` y `pandas` **fuera de `.venv`**, en un directorio
temporal (`uv pip install --target`) usado por `PYTHONPATH`; ese directorio trae `langchain-core` 1.9.5, que tapo al 1.9.1
solo en esa corrida. Lo que no se pudo confirmar va marcado "(sin verificar)".

**Ampliacion.** Se suman: la [cadena paso a paso con su depuracion](#la-cadena-ubicacion---plato---receta---tiempo-paso-a-paso-y-como-depurarla),
la [memoria paso a paso](#memoria-paso-a-paso-que-ve-el-modelo-en-cada-turno) (recorte frente a resumen, crecimiento del
contexto, memoria larga), el [agente desde cero](#agente-desde-cero-razonar-actuar-observar), el
[mismo caso como cadena y como agente](#un-mismo-caso-como-cadena-y-como-agente) y el
[agente sobre una tabla con opciones de aislamiento](#agente-sobre-una-tabla-de-la-pregunta-a-la-operacion-y-como-aislar-codigo-generado).
Fuentes de esta ampliacion (HTTP 200 el 16/12/2026): [long-term memory](https://docs.langchain.com/oss/python/langchain/long-term-memory),
[sql-agent](https://docs.langchain.com/oss/python/langchain/sql-agent) (permisos acotados), manejo de errores en
[tools](https://docs.langchain.com/oss/python/langchain/tools), [`subprocess`](https://docs.python.org/3/library/subprocess.html),
[`resource`](https://docs.python.org/3/library/resource.html), [limites de recursos de Docker](https://docs.docker.com/engine/containers/resource_constraints/),
[red `none`](https://docs.docker.com/engine/network/drivers/none/) y [`docker run`](https://docs.docker.com/reference/cli/docker/container/run/).
Todo el codigo nuevo se corrio con `MODEL=fake`; el comando de Docker **no** se pudo probar (Docker no esta instalado aca) y
ningun bloque se corrio con un modelo real. Ejemplo integrador:
[`ejemplos/18_app_completa_langchain.py`](ejemplos/18_app_completa_langchain.py).

### Resumen de la leccion

- **Cadena secuencial = cada salida alimenta al paso siguiente.** Con `|` puro solo sobrevive la ultima salida; para
  conservar las intermedias (`meal`, `recipe`, `time`) se encadena `RunnablePassthrough.assign`, el equivalente de
  `SequentialChain` con `output_key`.
- **`SimpleSequentialChain` solo devuelve la ultima salida** (una variable de entrada, una de salida); `SequentialChain`
  permite varias y devuelve las que se pidan en `output_variables`.
- **El modelo no tiene memoria propia.** Cada llamada es independiente: la app lee el historial antes de llamar y escribe el
  resultado despues, y el historial reenviado consume ventana y tokens.
- **La memoria tiene tres generaciones:** clases `Conversation*Memory` (`langchain-classic`), `RunnableWithMessageHistory` +
  `ChatMessageHistory` (LCEL) y hoy `checkpointer` + `thread_id` en `create_agent`. Las dos primeras estan deprecadas en
  los paquetes instalados.
- **`ChatMessageHistory` solo almacena mensajes.** No los agrega al prompt: eso lo hace el codigo (un `MessagesPlaceholder`) o
  el agente.
- **Un agente deja que el modelo decida** que tool llamar, con que argumentos y cuantas veces, en un bucle; una cadena
  tiene el recorrido fijado por quien programa.
- **Un agente de datos que "genera codigo Python" ejecuta codigo arbitrario.** `create_pandas_dataframe_agent` exige
  `allow_dangerous_code=True` y vive en `langchain-experimental`, repo archivado. La alternativa propia (criterio propio):
  tools de solo lectura con operaciones y columnas en lista blanca.
- **El bucle del agente se acota** con `recursion_limit` y con middleware (`ModelCallLimitMiddleware`,
  `ToolCallLimitMiddleware`).

### Cadena secuencial de tres pasos y salidas intermedias

El ejemplo clasico: ubicacion -> plato tipico -> receta -> tiempo de coccion. Cada paso usa la salida del anterior, y al
final interesan las **cuatro** variables, no solo la ultima. En el material anterior a la v1 se escribia con `LLMChain`
(un `output_key` por paso) y `SequentialChain`. Corrido con el modelo de texto falso:

```python
from langchain_classic.chains import LLMChain, SequentialChain
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.prompts import PromptTemplate

llm = FakeListLLM(responses=["Pizza napolitana", "Masa, salsa de tomate y mozzarella.", "12 minutos"])
c1 = LLMChain(llm=llm, prompt=PromptTemplate.from_template("Plato tipico de {location}"), output_key="meal")
c2 = LLMChain(llm=llm, prompt=PromptTemplate.from_template("Receta de {meal}"), output_key="recipe")
c3 = LLMChain(llm=llm, prompt=PromptTemplate.from_template("Minutos de coccion segun: {recipe}"), output_key="time")
todo = SequentialChain(chains=[c1, c2, c3], input_variables=["location"], output_variables=["meal", "recipe", "time"])
print(todo.invoke({"location": "Napoles"}))
```

Salida: `{'location': 'Napoles', 'meal': 'Pizza napolitana', 'recipe': 'Masa, salsa de tomate y mozzarella.', 'time': '12 minutos'}`.
`import langchain.chains` no existe en v1; el import funciona desde `langchain_classic.chains`. El aviso real que emite es
sobre `LLMChain` (deprecada desde 0.1.17, se elimina en 2.0.0; recomienda `RunnableSequence`, es decir `prompt | llm`);
`SequentialChain` y `SimpleSequentialChain` no emiten aviso propio en 1.1.0 (comprobado), aunque viven en el mismo paquete
de legado. En LCEL el equivalente es una cadena de `RunnablePassthrough.assign`; la diferencia con el `|` simple se ve al
final:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from modelo import obtener_modelo


def paso(plantilla, respuesta):
    return ChatPromptTemplate.from_template(plantilla) | obtener_modelo(respuestas_fake=[respuesta]) | StrOutputParser()


meal = paso("Plato tipico de {location}", "Pizza napolitana")
recipe = paso("Receta de {meal}", "Masa, salsa de tomate y mozzarella.")
time = paso("Minutos de coccion segun: {recipe}", "12 minutos")

# Solo `|`: cada salida reemplaza a la entrada y al final queda unicamente la ultima
simple = RunnableParallel(meal=meal) | RunnableParallel(recipe=recipe) | time
print(simple.invoke({"location": "Napoles"}))

# assign: cada paso conserva lo anterior y suma su clave
con_assign = (RunnablePassthrough.assign(meal=meal)
              | RunnablePassthrough.assign(recipe=recipe)
              | RunnablePassthrough.assign(time=time))
print(con_assign.invoke({"location": "Napoles"}))
```

Salida: `12 minutos` con `|` simple, y el diccionario con las cuatro claves con `assign`. Por que: en `a | b` la salida de `a`
**reemplaza** a la entrada de `b`; `assign` devuelve la entrada original **mas** la clave nueva (`RunnableAssign`, ver
[RunnablePassthrough, assign e itemgetter](#runnablepassthrough-assign-e-itemgetter)). Por eso al tercer paso le llega la
receta: el prompt renderizado que vio el modelo fue `Segun esta receta, ...` seguido del texto de la receta (se comprobo
con un paso espia en el [ejemplo 17](ejemplos/17_cadenas_memoria_agentes.py), parte A).

| | `SimpleSequentialChain` | `SequentialChain` | LCEL con `assign` |
|---|---|---|---|
| Entradas | Una | Varias (`input_variables`) | Un dict con las que haga falta |
| Que recibe cada paso | Solo la salida anterior | Cualquier variable ya producida | Todo el dict acumulado |
| Que devuelve | `{'input', 'output'}` (solo la ultima) | Las variables de `output_variables` mas la entrada | Entrada + una clave por paso |
| Estado | legado (`langchain-classic`) | legado (`langchain-classic`) | vigente (`langchain-core`) |

Un detalle de `|`: `{"a": x} | {"b": y}` entre dos dict **no** es una cadena sino la union de diccionarios de Python
(se ve en el [ejemplo 13](ejemplos/13_lcel_y_langgraph.py)); para encadenar con dicts hay que usar `RunnableParallel`.

### La cadena ubicacion -> plato -> receta -> tiempo, paso a paso y como depurarla

**Idea intuitiva.** Es una receta de cocina: primero se decide el plato, con el plato se busca la receta y con la receta se
calcula el tiempo. Cada paso necesita lo que produjo el anterior; ninguno puede saltearse. Lo que cambia entre `|` y `assign`
no es el orden sino **que queda en el "mostrador"**: con `|` cada paso tira lo que habia y deja solo su resultado; con
`RunnablePassthrough.assign` el mostrador conserva todo y suma una cosa nueva.

**El dict despues de cada paso** (cadena de la seccion anterior, con un paso espia `ver(...)` que imprime el dict y lo devuelve
sin tocarlo). El bloque ademas valida el paso 1 y lo reintenta, para mostrar que pasa cuando un paso intermedio sale mal:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from modelo import obtener_modelo


def paso(plantilla, *respuestas):
    return ChatPromptTemplate.from_template(plantilla) | obtener_modelo(respuestas_fake=list(respuestas)) | StrOutputParser()


def ver(etiqueta):
    """Paso espia: imprime el dict que llega y lo devuelve igual (se saca cuando ya no hace falta)."""
    def _ver(d):
        print(f"  despues de {etiqueta}: {d}")
        return d
    return RunnableLambda(_ver)


def validar_plato(d):
    """Valida la salida del paso 1 antes de que contamine los siguientes: tiene que ser un nombre corto, no una frase."""
    plato = d["meal"].strip()
    if not plato or len(plato.split()) > 6 or ":" in plato:
        raise ValueError(f"paso 'meal' devolvio algo que no es un nombre de plato: {plato!r}")
    return {**d, "meal": plato}


# El paso 1 falla la primera vez (devuelve una frase) y acierta la segunda: el modelo falso recorre su lista en orden
meal = paso("Dime el plato tipico de {location}. Responde solo con el nombre.",
            "Claro! Un plato muy tipico de esa zona es: la pizza napolitana, que es famosisima.", "Pizza napolitana")
recipe = paso("Escribe una receta breve para: {meal}.", "Masa, salsa de tomate y mozzarella.")
tiempo = paso("Segun esta receta, cuantos minutos de coccion lleva?\n{recipe}", "12 minutos")

paso_1 = (RunnablePassthrough.assign(meal=meal) | RunnableLambda(validar_plato)).with_retry(
    retry_if_exception_type=(ValueError,), stop_after_attempt=2, wait_exponential_jitter=False)   # reintenta SOLO este paso

cadena = (paso_1 | ver("paso 1 (plato)")
          | RunnablePassthrough.assign(recipe=recipe) | ver("paso 2 (receta)")
          | RunnablePassthrough.assign(time=tiempo) | ver("paso 3 (tiempo)"))

resultado = cadena.invoke({"location": "Napoles"})
print(resultado["meal"], "|", resultado["time"])

# Sin reintento, el error nombra el paso que fallo y la cadena se detiene ahi (no se gasta ninguna llamada despues)
sin_reintento = RunnablePassthrough.assign(meal=paso("Plato de {location}", "Claro! Un plato muy tipico es: la pizza.")) | RunnableLambda(validar_plato)
try:
    sin_reintento.invoke({"location": "Napoles"})
except ValueError as e:
    print("ValueError:", e)
```

Salida:

```text
  despues de paso 1 (plato): {'location': 'Napoles', 'meal': 'Pizza napolitana'}
  despues de paso 2 (receta): {'location': 'Napoles', 'meal': 'Pizza napolitana', 'recipe': 'Masa, salsa de tomate y mozzarella.'}
  despues de paso 3 (tiempo): {'location': 'Napoles', 'meal': 'Pizza napolitana', 'recipe': 'Masa, salsa de tomate y mozzarella.', 'time': '12 minutos'}
Pizza napolitana | 12 minutos
ValueError: paso 'meal' devolvio algo que no es un nombre de plato: 'Claro! Un plato muy tipico es: la pizza.'
```

Se lee asi: el dict **crece** una clave por paso (`location` -> `+meal` -> `+recipe` -> `+time`); el paso 2 recibe `meal` porque
su plantilla la pide, y el paso 3 recibe `recipe`. Las claves son el contrato entre pasos: si la plantilla del paso 2 dijera
`{plato}` en vez de `{meal}`, fallaria con un `KeyError` que nombra la variable.

**Por que dividir en vez de pedir todo en un prompt.**

| | Un solo prompt ("dime plato, receta y tiempo de coccion de Napoles") | Cadena de pasos |
|---|---|---|
| Llamadas al modelo | 1 | 3 (mas costo y latencia) |
| Depurar | Hay que leer una respuesta larga para ver que parte fallo | Cada paso se prueba solo y se ve su salida |
| Formato | Las tres partes salen mezcladas en un texto que hay que separar | Cada paso devuelve un dato acotado (un nombre, un texto, un numero) |
| Control | El modelo decide todo junto | Se puede validar, corregir o cambiar de modelo en cada paso |
| Cuando conviene | La tarea es simple y el formato libre alcanza | Cada resultado alimenta al siguiente o necesita verificarse (criterio propio) |

**Como depurar un paso.**

1. **Probarlo aislado**: `meal.invoke({"location": "Napoles"})` muestra solo ese paso, sin gastar las demas llamadas.
2. **Ver el prompt que llego al modelo**: un espia entre la plantilla y el modelo (`RunnableLambda` que imprime `valor.to_string()`
   y lo devuelve), como el del [ejemplo 17](ejemplos/17_cadenas_memoria_agentes.py) o el de
   [Como inspeccionar una cadena](#como-inspeccionar-una-cadena).
3. **Ver el dict entre pasos** con un `ver(...)` como el de arriba; se saca cuando ya anda.
4. **Leer el error**: una variable que falta nombra la plantilla y la clave; un `ValueError` propio (como el del validador)
   nombra el paso. Poner **mensajes de error que digan el paso** ahorra mucho tiempo.

**Que pasa si un paso intermedio sale mal.** El error se **propaga**: la salida mala del paso 1 entra como `{meal}` al paso 2
y produce una receta de "la pizza, que es famosisima", y el tercer paso calcula el tiempo de esa receta. No hay error, hay
**basura que se arrastra** y cuesta dos llamadas mas. Por eso se valida **justo despues del paso que puede fallar**:

- El validador es codigo comun (`validar_plato`): un nombre de plato no puede estar vacio, ni tener mas de 6 palabras, ni
  contener `:`. Levanta un `ValueError` que nombra el paso.
- `(paso | validador).with_retry(retry_if_exception_type=(ValueError,), stop_after_attempt=2, wait_exponential_jitter=False)`
  reintenta **solo ese tramo**; con el modelo falso, la primera respuesta es una frase y la segunda el nombre, asi que se
  recupera. Sin reintento (segunda parte del bloque) la cadena se detiene con el error y **no se gasta ninguna llamada
  posterior**. El reintento vuelve a llamar al modelo con el mismo prompt, por lo que con `temperature=0` puede repetir la
  misma respuesta; una variante mas fuerte es reintentar agregando el error al prompt, como en el
  [caso de texto a JSON](#guia-de-decision-de-parsers-y-caso-practico-de-texto-a-json-validado).
- Se puede validar con Pydantic (tipos y rangos) en lugar de un `if`: para el tiempo de coccion, un campo `minutos: int` con
  `ge=1`, y el paso 3 pediria JSON.

### Memoria: tres generaciones

Un LLM no recuerda nada entre llamadas. Lo que parece memoria es **la app reenviando el historial** en cada llamada
([Dialog flow](#dialog-flow-contexto-de-la-conversacion-y-preguntas-aclaratorias)). El patron es siempre el mismo: **leer**
el historial antes de ejecutar la cadena y **escribir** el intercambio nuevo despues. A mano, con la clase de historial:

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage

historia = InMemoryChatMessageHistory()
historia.add_messages([HumanMessage("Me llamo Ana."), AIMessage("Hola Ana.")])
print(historia.messages)

from langchain_community.chat_message_histories import ChatMessageHistory
print(ChatMessageHistory is InMemoryChatMessageHistory)
```

`ChatMessageHistory` es, en `langchain-community` 0.4.2, la **misma clase** que `InMemoryChatMessageHistory` de
`langchain-core` (`is` da `True`), y solo hace `add_messages` / `.messages`: **almacena, no inyecta**. Quien la lee y la
pone en el prompt es el codigo:

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from modelo import obtener_modelo

historia = InMemoryChatMessageHistory()
prompt = ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente breve."),
    MessagesPlaceholder("historial"),
    ("human", "{pregunta}"),
])
llm = obtener_modelo(respuestas_fake=["Hola Ana.", "Te llamas Ana."])


def turno(pregunta):
    mensajes = prompt.invoke({"historial": historia.messages, "pregunta": pregunta}).to_messages()   # leer
    respuesta = llm.invoke(mensajes)
    historia.add_messages([HumanMessage(pregunta), respuesta])                                        # escribir
    return len(mensajes)


print(turno("Me llamo Ana."), turno("Como me llamo?"))   # mensajes que recibio el modelo en cada turno
```

Imprime `2 4`: el modelo recibio 2 mensajes en el turno 1 (system + human) y 4 en el turno 2 (system, human, ai y el human
nuevo). Con el modelo falso no se "usa" ese contexto; el ejemplo 17 (parte B1) imprime los mensajes completos para verlo.

| Generacion | Como se usa | Estado en los paquetes instalados |
|---|---|---|
| 1. Clases de memoria (`ConversationBufferMemory`, ...) | Objeto `memory` dentro de `LLMChain`/`ConversationChain` | Solo en `langchain_classic.memory`; `ConversationBufferMemory` emite deprecacion desde 0.3.1 ("Use `langchain.agents.create_agent` instead"); `langchain.memory` no existe en v1 |
| 2. `RunnableWithMessageHistory` + historial | Envuelve una cadena LCEL; un `session_id` elige el historial | **Deprecada** desde `langchain-core` 1.3.3, aviso en la construccion: "Use LangGraph's built-in persistence instead" |
| 3. `checkpointer` + `thread_id` | `create_agent(..., checkpointer=...)` y `{"configurable": {"thread_id": ...}}` | Recomendada: la doc de [short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory) |

La generacion 2 funciona, pero avisa (se comprobo, y que `InMemoryChatMessageHistory` y `BaseChatMessageHistory` tambien
estan deprecadas desde `langchain-core` 1.6.4):

```python
import warnings
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from modelo import obtener_modelo

prompt = ChatPromptTemplate.from_messages([MessagesPlaceholder("historial"), ("human", "{pregunta}")])
cadena = prompt | obtener_modelo(respuestas_fake=["Hola Ana.", "Te llamas Ana."])
almacen = {}


def historia_de(session_id):
    return almacen.setdefault(session_id, InMemoryChatMessageHistory())


with warnings.catch_warnings(record=True) as avisos:
    warnings.simplefilter("always")
    con_memoria = RunnableWithMessageHistory(cadena, historia_de, input_messages_key="pregunta",
                                             history_messages_key="historial")
    cfg = {"configurable": {"session_id": "ana"}}
    con_memoria.invoke({"pregunta": "Me llamo Ana."}, cfg)
    con_memoria.invoke({"pregunta": "Como me llamo?"}, cfg)
print(len(almacen["ana"].messages))
for a in sorted({str(w.message)[:80] for w in avisos}):
    print(a)
```

Salida: `4` y los avisos de `RunnableWithMessageHistory` e `InMemoryChatMessageHistory`. La pagina de referencia de la clase
(leida el 16/12/2026) **no** la marca como deprecada y no menciona LangGraph; la deprecacion se ve en el codigo instalado,
asi que la fuente mas confiable es la ejecucion (lo que diga la pagina web puede estar atrasado). La generacion 3, con dos
`thread_id` que aislan las conversaciones, esta en el [ejemplo 17](ejemplos/17_cadenas_memoria_agentes.py) (parte B2): el
hilo `ana` termina con 4 mensajes y el hilo `beto` con 2, sin mezclarse. `InMemorySaver` se pierde al cerrar el proceso; en
produccion se usa un checkpointer persistente.

**El historial cuesta.** Cada turno reenvia todo lo anterior: mas tokens (costo y latencia) hasta chocar con la ventana. La
doc de short-term memory ofrece dos salidas: recortar con un middleware `@before_model` (su ejemplo se llama
`trim_messages`; el `trim_messages` de `langchain-core` es otra cosa, una funcion que recorta una lista de mensajes) o
resumir lo viejo con `SummarizationMiddleware`:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import AIMessage, HumanMessage, trim_messages
from modelo import obtener_modelo

mensajes = [HumanMessage("a"), AIMessage("b"), HumanMessage("c"), AIMessage("d"), HumanMessage("e")]
# token_counter=len cuenta mensajes en vez de tokens; "last" conserva los mas recientes
print([m.content for m in trim_messages(mensajes, max_tokens=3, token_counter=len, strategy="last", start_on="human")])

resumidor = SummarizationMiddleware(model=obtener_modelo(respuestas_fake=["Resumen."]), trigger=("messages", 6), keep=("messages", 2))
agente = create_agent(obtener_modelo(respuestas_fake=["ok"]), tools=[], middleware=[resumidor])
print(type(agente).__name__)
```

Salida: `['c', 'd', 'e']` y `CompiledStateGraph`. `token_counter=len` cuenta mensajes en vez de tokens; `start_on="human"`
evita que el historial recortado empiece en medio de un intercambio. Recortar pierde informacion; resumir la comprime pero
cuesta una llamada extra al modelo (criterio propio: recortar para conversaciones cortas y resumir cuando el contexto
viejo importa).

### Memoria paso a paso: que ve el modelo en cada turno

**Idea intuitiva.** El modelo es como alguien que lee una **hoja nueva** en cada turno: lo que no este escrito en la hoja no
existe. La "memoria" es la app copiando en esa hoja lo que se dijo antes. Cada turno la hoja es mas larga, y una hoja
larga cuesta mas (se paga por token) y tarda mas, hasta que ya no entra en la ventana de contexto.

**Que ve el modelo en cada turno, y cuanto crece.** El bloque simula cuatro turnos con una plantilla con `MessagesPlaceholder`,
imprime los mensajes que recibe el modelo en cada uno (con una estimacion gruesa de tokens, 4 caracteres por token, que es
una aproximacion: depende del tokenizador) y proyecta el crecimiento para charlas largas, suponiendo 40 tokens por mensaje
(supuesto del ejemplo, no un dato medido):

```python
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from modelo import obtener_modelo

SISTEMA = "Eres un asistente de soporte. Responde en una oracion."
prompt = ChatPromptTemplate.from_messages([("system", SISTEMA), MessagesPlaceholder("historial"), ("human", "{pregunta}")])
llm = obtener_modelo(respuestas_fake=["Hola Ana.", "Anotado: pedido 5521.", "Tu pedido es el 5521.", "De nada."])
historial = []

preguntas = ["Me llamo Ana.", "Mi pedido es el 5521.", "Cual era mi pedido?", "Gracias."]
acumulado = 0
for turno, pregunta in enumerate(preguntas, 1):
    mensajes = prompt.invoke({"historial": historial, "pregunta": pregunta}).to_messages()   # lo que ve el modelo AHORA
    tokens = sum(len(m.content) for m in mensajes) // 4          # estimacion gruesa: ~4 caracteres por token en espanol
    acumulado += tokens
    print(f"turno {turno}: el modelo recibe {len(mensajes)} mensajes (~{tokens} tokens): {[m.type for m in mensajes]}")
    respuesta = llm.invoke(mensajes)
    historial += [HumanMessage(pregunta), respuesta]                  # la app agrega el intercambio DESPUES de contestar
print("tokens de entrada acumulados en 4 turnos (~):", acumulado)


def mensajes_en_turno(n):
    """Un system + (n-1) pares anteriores + la pregunta nueva."""
    return 1 + 2 * (n - 1) + 1


for n in (1, 5, 10, 20, 50):
    print(f"turno {n:>2}: {mensajes_en_turno(n):>3} mensajes; si cada uno pesa ~40 tokens, ~{mensajes_en_turno(n) * 40} tokens de entrada")
total_20 = sum(mensajes_en_turno(n) * 40 for n in range(1, 21))
print("entrada total de una charla de 20 turnos (~40 tokens por mensaje):", total_20, "tokens")
```

Salida: `turno 1: el modelo recibe 2 mensajes (~16 tokens)`, `turno 2: ... 4 mensajes (~24 tokens)`, `turno 3: ... 6 mensajes
(~34 tokens)`, `turno 4: ... 8 mensajes (~41 tokens)`; y la proyeccion: turno 5 = 10 mensajes (~400 tokens), turno 20 =
40 mensajes (~1600), turno 50 = 100 mensajes (~4000), y **16.800 tokens de entrada acumulados en una charla de 20 turnos**,
cuando sin historial serian 1.600 (system + pregunta en cada turno). El mensaje de sistema y toda la historia **se pagan de nuevo en cada turno**: el costo
total de una conversacion crece con el cuadrado de su largo, no de forma lineal (cada turno reenvia todo lo anterior).

Dos detalles: el turno 4 recibe `system, human, ai, human, ai, human, ai, human` (el modelo ve **sus propias respuestas
anteriores**), y la app agrega el par `human` + `ai` **despues** de contestar. Si se olvida guardar la respuesta, el modelo "pierde"
lo que dijo.

**Recortar vs resumir, con un ejemplo donde se ve que se pierde.** Una conversacion de 7 mensajes con tres datos importantes:
el nombre (Ana), el pedido (5521) y la preferencia (reembolso, no cambio).

```python
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from modelo import obtener_modelo

historial = [
    HumanMessage("Hola, soy Ana."),
    AIMessage("Hola Ana, en que te ayudo?"),
    HumanMessage("Quiero devolver un casco, pedido 5521. Vino con la hebilla rota."),
    AIMessage("Lamento eso. Te genero la devolucion del pedido 5521."),
    HumanMessage("Prefiero que me devuelvan el dinero, no un cambio."),
    AIMessage("Anotado: reembolso."),
    HumanMessage("Y cuanto tarda?"),
]


def como_texto(mensajes):
    return " | ".join(f"{m.type}: {m.content}" for m in mensajes)


# Estrategia 1: RECORTAR. Conserva los ultimos N mensajes y descarta el resto.
recortado = trim_messages(historial, max_tokens=3, token_counter=len, strategy="last", start_on="human")
print("RECORTE  :", como_texto(recortado))

# Estrategia 2: RESUMIR. Un modelo condensa lo viejo y se conservan intactos los ultimos mensajes.
# (aca el resumen esta guionado; con un modelo real su calidad depende del modelo y del prompt)
resumidor = (ChatPromptTemplate.from_template("Resume esta conversacion en una oracion, sin perder nombres, numeros ni preferencias:\n{texto}")
             | obtener_modelo(respuestas_fake=["Ana pidio devolver el casco del pedido 5521 (hebilla rota); prefiere reembolso, no cambio."])
             | StrOutputParser())
viejos, recientes = historial[:-2], historial[-2:]
resumen = resumidor.invoke({"texto": como_texto(viejos)})
con_resumen = [SystemMessage(f"Resumen de la conversacion anterior: {resumen}")] + recientes
print("RESUMEN  :", como_texto(con_resumen))

# Que se conserva de lo importante
for dato in ("Ana", "5521", "reembolso"):
    print(f"{dato!r:12} recorte: {dato in como_texto(recortado)!s:5}  resumen: {dato in como_texto(con_resumen)}")
```

Salida:

```text
RECORTE  : human: Prefiero que me devuelvan el dinero, no un cambio. | ai: Anotado: reembolso. | human: Y cuanto tarda?
RESUMEN  : system: Resumen de la conversacion anterior: Ana pidio devolver el casco del pedido 5521 (hebilla rota); prefiere reembolso, no cambio. | ai: Anotado: reembolso. | human: Y cuanto tarda?
'Ana'        recorte: False  resumen: True
'5521'       recorte: False  resumen: True
'reembolso'  recorte: True   resumen: True
```

| Estrategia | Que conserva | Que pierde | Costo |
|---|---|---|---|
| Recortar (`trim_messages`, o un middleware `@before_model`) | Los ultimos N mensajes, intactos | **Todo lo anterior**: aca se fue el nombre y el numero de pedido, que eran lo que la respuesta siguiente necesitaba | Ninguno extra; es codigo local |
| Resumir (`SummarizationMiddleware` o un prompt propio) | La esencia de lo viejo, mas los ultimos mensajes intactos | Los detalles que el resumen omita; si el resumen se equivoca, el error queda "guardado" como hecho | Una llamada extra al modelo cada vez que se resume |

El resumen del ejemplo esta **guionado**: con un modelo real su calidad depende del modelo y del prompt (pedirle
"sin perder nombres, numeros ni preferencias" ayuda, criterio propio). Regla practica (criterio propio): conversaciones
cortas, recortar; cuando el dato viejo importa, resumir, y los datos que **nunca** pueden perderse (numero de pedido, id de
cliente) guardarlos aparte, fuera de la conversacion (memoria larga, abajo). Los dos mecanismos conectados a un agente estan
en [Memoria: tres generaciones](#memoria-tres-generaciones).

**Memoria corta vs memoria larga, en concepto.**

- **Corta (de conversacion).** El historial de **un hilo** (`thread_id`): se guarda con el `checkpointer` del agente y se
  borra o se deja de usar al terminar esa conversacion. Responde a "que dijimos hace un rato".
- **Larga (entre conversaciones).** Datos que deben sobrevivir y compartirse entre hilos: preferencias del cliente, su ultimo
  pedido, hechos aprendidos. En LangChain/LangGraph es un **store**: documentos JSON organizados por `namespace` (como una
  carpeta, a menudo con el id del usuario) y una `key` (como un nombre de archivo)
  ([long-term memory](https://docs.langchain.com/oss/python/langchain/long-term-memory)). El agente lee y escribe el store desde
  sus tools. Mini demostracion con `InMemoryStore` (se pierde al cerrar el proceso; en produccion se usa uno con base de datos):

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()                         # en produccion se usa un store con base de datos
namespace = ("clientes", "ana")                 # como una carpeta: aca, los datos del usuario "ana"

store.put(namespace, "preferencias", {"idioma": "es", "devolucion": "reembolso"})
store.put(namespace, "ultimo_pedido", {"numero": 5521, "estado": "devolucion en curso"})

print(store.get(namespace, "preferencias").value)                       # {'idioma': 'es', 'devolucion': 'reembolso'}
print([i.key for i in store.search(namespace)])                          # ['preferencias', 'ultimo_pedido'] (el orden puede variar)
print(store.get(("clientes", "beto"), "preferencias"))                   # None: otro namespace, otros datos
```

Salida: `{'idioma': 'es', 'devolucion': 'reembolso'}`, `['preferencias', 'ultimo_pedido']` y `None` para otro namespace. Con el
store, una charla nueva de Ana arranca sabiendo que prefiere reembolso, aunque el hilo anterior ya no exista. Conectarlo a un
agente (`create_agent(..., store=store)` y leerlo con `runtime.store` desde una tool) esta explicado en la doc citada; no se
probo aca con un modelo real (sin verificar). Criterio propio: lo que se guarda en memoria larga es **dato personal**; hay
que decidir que se guarda, por cuanto tiempo y como se borra a pedido del usuario.

### Agentes: el modelo decide que hacer

La doc define un agente como "a model calling tools in a loop until a given task is complete"
([agents](https://docs.langchain.com/oss/python/langchain/agents)): en cada vuelta el modelo decide si responde o pide una
tool, el codigo la ejecuta, el resultado vuelve al modelo y se repite. El ciclo de cada vuelta es el de
[Tipos de mensaje](#tipos-de-mensaje); `create_agent` lo automatiza (ejemplo [05](ejemplos/05_tools_agent.py)).
**En v1 el agente se crea con `create_agent`**. `initialize_agent` y `AgentExecutor` (de `langchain-classic`) siguen
importando, pero `AgentExecutor` se documenta "Deprecated" y `initialize_agent` emite el aviso "Use
`langchain.agents.create_agent` for new applications". Un agente puede ciclar sin fin; segun la doc, sin otro limite se
detiene solo en su `recursion_limit`, que `create_agent` fija en 9.999 pasos, y para produccion aconseja bajarlo y/o
acotar las llamadas con `ModelCallLimitMiddleware`:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from modelo import obtener_modelo


@tool
def eco(texto: str) -> str:
    """Devuelve el mismo texto."""
    return texto


# Un modelo que nunca deja de pedir la tool (ids distintos, como en un modelo real)
pedidos = [AIMessage("", tool_calls=[{"name": "eco", "args": {"texto": "a"}, "id": f"c{i}"}]) for i in range(30)]
agente = create_agent(obtener_modelo(respuestas_fake=pedidos), tools=[eco])
try:
    agente.invoke({"messages": [("user", "hola")]}, {"recursion_limit": 6})
except Exception as e:
    print(type(e).__name__)

limitado = create_agent(obtener_modelo(respuestas_fake=pedidos), tools=[eco],
                        middleware=[ModelCallLimitMiddleware(run_limit=3)])
r = limitado.invoke({"messages": [("user", "hola")]})
print(len(r["messages"]), "|", r["messages"][-1].content)
```

Salida: `GraphRecursionError` y `8 | Model call limits exceeded: run limit (3/3)`. Con `exit_behavior` por defecto
(`'end'` segun la doc de middleware) el agente termina con un mensaje en vez de lanzar error; `'error'` lanza
`ModelCallLimitExceededError`. `ToolCallLimitMiddleware` cuenta llamadas a tools (global o por tool) y su `exit_behavior`
por defecto es `'continue'`: bloquea la llamada de sobra pero **el bucle sigue**; con un modelo que insiste, solo
`'end'`/`'error'` o el `recursion_limit` lo cortan (se comprobo). Nota de la corrida: un modelo falso que repite el **mismo**
`id` de tool call rompe el enrutado con `KeyError: 'model'`; los ids deben ser distintos, como en un modelo real.

### Agente desde cero: razonar, actuar, observar

**Idea intuitiva.** Una cadena es una receta que se sigue al pie de la letra. Un agente es una persona con una caja de
herramientas a la que se le da un objetivo: **mira** la situacion, **decide** que herramienta usar, la **usa**, **mira el
resultado** y decide de nuevo, hasta que cree tener la respuesta. En LangChain ese ciclo se repite asi:

```text
        +----------------------------------------------+
        v                                              |
 mensajes ---> MODELO decide -----> pide una tool? ----si----> el CODIGO ejecuta la tool
 (pregunta,     (razonar)                |                    y agrega un ToolMessage (observar)
  historial)                             no
                                         v
                                  respuesta final al usuario
```

- **Razonar**: el modelo lee todos los mensajes y decide: responder, o pedir una tool con ciertos argumentos
  (`AIMessage.tool_calls`).
- **Actuar**: el codigo (no el modelo) ejecuta la funcion.
- **Observar**: el resultado vuelve como `ToolMessage` y el modelo lo lee en la vuelta siguiente.

**Traza comentada de una consulta con dos tools encadenadas.** Pregunta: "Cuando llega el pedido de Ana?". La segunda tool
necesita un dato (el id del cliente) que **solo existe despues** de ejecutar la primera: ahi se ve por que no alcanza una
llamada. El razonamiento del modelo esta guionado (con un modelo real lo decide el); lo demas es codigo real de `create_agent`:

```python
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from modelo import obtener_modelo

CLIENTES = {"ana": "C-7", "beto": "C-9"}
PEDIDOS = {"C-7": {"numero": 5521, "estado": "en camino", "entrega": "18/12/2026"}, "C-9": {"numero": 5530, "estado": "entregado", "entrega": "10/12/2026"}}


@tool
def buscar_cliente(nombre: str) -> str:
    """Devuelve el id interno (por ejemplo C-7) de un cliente a partir de su nombre de pila en minusculas.

    Usala primero: las demas herramientas piden el id, no el nombre.
    Si el cliente no existe devuelve un texto que empieza con ERROR.
    """
    return CLIENTES.get(nombre.lower(), f"ERROR: no hay un cliente llamado {nombre}.")


@tool
def estado_pedido(id_cliente: str) -> str:
    """Devuelve el estado y la fecha de entrega del ultimo pedido de un cliente.

    Args:
        id_cliente: el id que devuelve buscar_cliente, con el formato C-<numero>.
    """
    pedido = PEDIDOS.get(id_cliente)
    return f"pedido {pedido['numero']}: {pedido['estado']}, entrega {pedido['entrega']}" if pedido else f"ERROR: id {id_cliente} desconocido."


# Lo que ve el modelo de cada tool: el nombre, la descripcion (el docstring) y el esquema de argumentos
print(estado_pedido.name, "|", estado_pedido.args)

# El "razonamiento" del modelo esta guionado: pide una tool, ve el resultado y pide la siguiente
guion = [
    AIMessage("", tool_calls=[{"name": "buscar_cliente", "args": {"nombre": "ana"}, "id": "c1"}]),     # ACTUAR (1)
    AIMessage("", tool_calls=[{"name": "estado_pedido", "args": {"id_cliente": "C-7"}, "id": "c2"}]),  # ACTUAR (2) con lo observado
    AIMessage("El pedido 5521 de Ana esta en camino y llega el 18/12/2026."),                           # RESPONDER
]
agente = create_agent(obtener_modelo(respuestas_fake=guion), tools=[buscar_cliente, estado_pedido],
                      system_prompt="Respondes sobre pedidos. Primero busca al cliente y despues su pedido. No inventes datos.")
r = agente.invoke({"messages": [{"role": "user", "content": "Cuando llega el pedido de Ana?"}]})
for m in r["messages"]:
    if m.type == "ai" and m.tool_calls:
        print(f"[ai   ] PIDE {m.tool_calls[0]['name']}({m.tool_calls[0]['args']})")
    else:
        print(f"[{m.type:5}] {m.content}")
```

Salida:

```text
estado_pedido | {'id_cliente': {'title': 'Id Cliente', 'type': 'string'}}
[human] Cuando llega el pedido de Ana?
[ai   ] PIDE buscar_cliente({'nombre': 'ana'})
[tool ] C-7
[ai   ] PIDE estado_pedido({'id_cliente': 'C-7'})
[tool ] pedido 5521: en camino, entrega 18/12/2026
[ai   ] El pedido 5521 de Ana esta en camino y llega el 18/12/2026.
```

Lectura de la traza, vuelta por vuelta:

1. **Vuelta 1.** El modelo ve la pregunta y el `system_prompt`. Razona que necesita el id y **pide** `buscar_cliente(nombre='ana')`.
   El codigo ejecuta la funcion y agrega `[tool] C-7`.
2. **Vuelta 2.** El modelo ve la pregunta **y** `C-7`. Con ese dato pide `estado_pedido(id_cliente='C-7')`. Observa el resultado.
3. **Vuelta 3.** Con todo lo necesario, no pide mas tools y redacta la respuesta final. El bucle termina.

Fijate que el valor `C-7` pasa de una tool a la otra **a traves del modelo** (no por una variable del programa): por eso las
descripciones tienen que decir que formato produce una y espera la otra.

**Como escribir un buen docstring de tool.** El docstring es la **descripcion que lee el modelo** para decidir si usar la
tool y con que argumentos (la doc de tools: "the docstring should be informative and concise", y los type hints son
obligatorios porque definen el esquema; [tools](https://docs.langchain.com/oss/python/langchain/tools)). Criterio propio:

| Mal | Bien |
|---|---|
| `"""Busca cosas."""` | `"""Devuelve el id interno (C-7) de un cliente a partir de su nombre de pila en minusculas."""` |
| No dice cuando usarla | "Usala primero: las demas herramientas piden el id, no el nombre." |
| Argumento ambiguo (`dato: str`) | `id_cliente: el id que devuelve buscar_cliente, con el formato C-<numero>` |
| No dice que pasa si falla | "Si el cliente no existe devuelve un texto que empieza con ERROR." |
| Hace tres cosas | Una tool, una responsabilidad; nombre en `snake_case` y verbo (`buscar_cliente`, no `Buscar Cliente`; la doc advierte que algunos proveedores rechazan nombres con espacios) |

**Que hacer con los errores de las tools.** Hay dos caminos y conviene elegir uno a proposito:

- **Devolver un texto de error** desde la tool (`"ERROR: no hay un cliente llamado X."`): el modelo lo lee como cualquier
  resultado y corrige el pedido (es lo que hace la tool del [ejemplo 17](ejemplos/17_cadenas_memoria_agentes.py)).
- **Dejar que la tool lance una excepcion** y convertirla en mensaje con un middleware `@wrap_tool_call`, como indica la doc
  de tools en su seccion de manejo de errores. Sin ese middleware, la excepcion **sale** de `invoke` y corta todo:

```python
from collections.abc import Callable

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from modelo import obtener_modelo


@tool
def dividir(a: float, b: float) -> float:
    """Divide a entre b."""
    return a / b                       # con b = 0 lanza ZeroDivisionError


@wrap_tool_call
def errores_como_mensaje(request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage]) -> ToolMessage:
    """Convierte una excepcion de la tool en un ToolMessage que el modelo puede leer y corregir."""
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(content=f"ERROR al ejecutar la herramienta: {e}. Revisa los argumentos e intenta de nuevo.",
                           tool_call_id=request.tool_call["id"])


def pedir(args, id_):
    return AIMessage("", tool_calls=[{"name": "dividir", "args": args, "id": id_}])


guion = [pedir({"a": 10, "b": 0}, "c1"), pedir({"a": 10, "b": 4}, "c2"), AIMessage("10 / 4 = 2.5")]

sin_manejo = create_agent(obtener_modelo(respuestas_fake=guion), tools=[dividir])
try:
    sin_manejo.invoke({"messages": [("user", "Cuanto es 10 / 0?")]})
except Exception as e:
    print("sin manejo ->", type(e).__name__, e)

con_manejo = create_agent(obtener_modelo(respuestas_fake=guion), tools=[dividir], middleware=[errores_como_mensaje])
r = con_manejo.invoke({"messages": [("user", "Cuanto es 10 / 0?")]})
for m in r["messages"][1:]:
    print(f"[{m.type}]", m.content or [(c["name"], c["args"]) for c in m.tool_calls])
```

Salida:

```text
sin manejo -> ZeroDivisionError float division by zero
[ai] [('dividir', {'a': 10, 'b': 0})]
[tool] ERROR al ejecutar la herramienta: float division by zero. Revisa los argumentos e intenta de nuevo.
[ai] [('dividir', {'a': 10, 'b': 4})]
[tool] 2.5
[ai] 10 / 4 = 2.5
```

Con el middleware, el modelo ve el error, vuelve a pedir la tool con argumentos corregidos (el guion lo simula) y llega a la
respuesta. Detalles: el mensaje de error **no debe filtrar datos internos** (rutas, claves, SQL) porque lo lee el modelo y
termina en el chat; y conviene un tope de vueltas (`ModelCallLimitMiddleware`) para que un error persistente no genere un bucle.

### Cadena vs agente: cuando usar cada uno

| | Cadena (LCEL / prompt chaining) | Agente (`create_agent`) |
|---|---|---|
| Quien decide los pasos | El programador, de antemano | El modelo, en cada vuelta |
| Llamadas al modelo | Fijas y conocidas | Variables (1 a N) |
| Costo y latencia | Predecibles | Dependen de lo que decida; hay que ponerle tope |
| Herramientas | Se llaman desde el codigo, siempre | El modelo elige cuales y con que argumentos |
| Depuracion | Cada paso se puede probar aislado | Hay que revisar la secuencia de mensajes |
| Riesgo principal | Rigidez ante entradas inesperadas | Acciones no previstas, bucles, mal uso de tools |
| Usar cuando | El flujo es conocido: extraer -> resumir -> traducir, RAG simple | El camino depende de resultados intermedios: preguntas abiertas sobre datos, investigacion |

Regla (criterio propio): si se puede dibujar el recorrido sin saber la respuesta, es una cadena; si el recorrido depende
de lo que el modelo vaya encontrando, un agente, con limites. Muchas apps mezclan ambos: una cadena fija que en un paso
llama a un agente, o un grafo ([LCEL vs LangGraph](#lcel-vs-langgraph)).

### Un mismo caso como cadena y como agente

Caso: un cliente pregunta por su pedido. Hay dos "consultas" posibles (buscar el cliente y buscar su pedido) y una respuesta
final. Se resuelve de las dos formas y se **cuenta cuantas veces se consulta el sistema de pedidos** con dos mensajes
distintos: uno que necesita los datos y un saludo que no los necesita.

```python
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.tools import tool
from modelo import obtener_modelo

CLIENTES = {"ana": "C-7"}
PEDIDOS = {"C-7": "pedido 5521: en camino, entrega 18/12/2026"}
consultas = {"cadena": 0, "agente": 0}          # cuantas veces se consulto el "sistema de pedidos" en cada enfoque


def buscar_cliente(nombre, enfoque):
    consultas[enfoque] += 1
    return CLIENTES.get(nombre.lower(), "desconocido")


def estado_pedido(id_cliente, enfoque):
    consultas[enfoque] += 1
    return PEDIDOS.get(id_cliente, "sin pedidos")


# --- ENFOQUE 1: CADENA. El recorrido esta fijado: siempre busca al cliente, siempre busca el pedido, siempre redacta ---
redactar = (ChatPromptTemplate.from_template("Datos: {pedido}\nResponde la pregunta del cliente: {pregunta}")
            | obtener_modelo(respuestas_fake=["Tu pedido esta en camino.", "Hola! En que te ayudo?"]) | StrOutputParser())
cadena = (RunnablePassthrough.assign(id=RunnableLambda(lambda d: buscar_cliente(d["nombre"], "cadena")))
          | RunnablePassthrough.assign(pedido=RunnableLambda(lambda d: estado_pedido(d["id"], "cadena")))
          | redactar)

# --- ENFOQUE 2: AGENTE. El modelo decide si hace falta consultar y que consultar ---
@tool
def buscar_cliente_tool(nombre: str) -> str:
    """Devuelve el id interno (C-<numero>) de un cliente a partir de su nombre de pila."""
    return buscar_cliente(nombre, "agente")


@tool
def estado_pedido_tool(id_cliente: str) -> str:
    """Devuelve el estado del ultimo pedido de un cliente a partir de su id (C-<numero>)."""
    return estado_pedido(id_cliente, "agente")


def llamada(nombre, args, id_):
    return AIMessage("", tool_calls=[{"name": nombre, "args": args, "id": id_}])


guion = [llamada("buscar_cliente_tool", {"nombre": "ana"}, "c1"), llamada("estado_pedido_tool", {"id_cliente": "C-7"}, "c2"),
         AIMessage("Tu pedido esta en camino."),             # pregunta 1: dos consultas
         AIMessage("Hola! En que te ayudo?")]                # pregunta 2: el modelo decide no consultar nada
agente = create_agent(obtener_modelo(respuestas_fake=guion), tools=[buscar_cliente_tool, estado_pedido_tool])

# Pregunta 1: necesita datos. Pregunta 2: un saludo, no necesita ninguno.
print("cadena :", cadena.invoke({"nombre": "ana", "pregunta": "Donde esta mi pedido?"}))
print("cadena :", cadena.invoke({"nombre": "ana", "pregunta": "Hola!"}))
print("agente :", agente.invoke({"messages": [("user", "Soy Ana. Donde esta mi pedido?")]})["messages"][-1].content)
print("agente :", agente.invoke({"messages": [("user", "Hola!")]})["messages"][-1].content)
print("consultas al sistema de pedidos:", consultas)        # {'cadena': 4, 'agente': 2}
```

Salida: `cadena : Tu pedido esta en camino.`, `cadena : Hola! En que te ayudo?`, `agente : Tu pedido esta en camino.`,
`agente : Hola! En que te ayudo?` y `consultas al sistema de pedidos: {'cadena': 4, 'agente': 2}`.

Que muestra (el guion hace que el agente se comporte como lo haria uno bien instruido; con un modelo real **puede no hacerlo**):

| | Cadena | Agente |
|---|---|---|
| Pregunta "Donde esta mi pedido?" | 2 consultas + 1 redaccion | 2 consultas (pedidas por el modelo) + respuesta |
| Saludo "Hola!" | **Igual** 2 consultas + 1 redaccion: el recorrido esta fijado | 0 consultas: el modelo decide que no hacen falta |
| Total de consultas en las dos preguntas | 4 | 2 |
| Costo previsible | Si: siempre las mismas llamadas | No: depende de lo que decida el modelo |
| Que pasa si el modelo se equivoca | Puede redactar mal; las consultas igual se hicieron | Puede **elegir la tool equivocada o no usar ninguna** y contestar de memoria |
| Depuracion | Cada paso es codigo propio | Hay que leer la traza de mensajes |

**Cuando conviene cada uno** (criterio propio): la cadena cuando el recorrido es siempre el mismo (aca, si **todos** los
mensajes fueran consultas de pedido, la cadena es mas barata, mas rapida y mas facil de probar); el agente cuando el
recorrido **depende** de lo que diga el usuario o de lo que se vaya encontrando (saludos, preguntas de devolucion, de factura, de
stock...) y el costo de hacer siempre todas las consultas no se justifica. Un termino medio muy usado: una **cadena que
clasifica** el mensaje y despues deriva a un agente o a otra cadena segun la categoria
([etapa 2 de LCEL a LangGraph](#cuando-pasar-de-lcel-a-langgraph-senales-y-un-flujo-que-crece)).

### Agente de datos: pandas, codigo generado y su riesgo

El agente clasico "pregunta sobre una tabla" es `create_pandas_dataframe_agent`. **No vive en `langchain` ni en
`langchain-community`: esta en `langchain-experimental`** (`from langchain_experimental.agents import
create_pandas_dataframe_agent`; en `.venv` no esta instalado y pandas tampoco). El modelo recibe una tool
`python_repl_ast`, escribe codigo Python contra el `DataFrame` y el agente lo **ejecuta en tu proceso**. El aviso de
seguridad del docstring (version 0.4.2, texto citado del codigo instalado porque la pagina de referencia dio 503 al leerla):

> "This agent relies on access to a python repl tool which can execute arbitrary code. This can be dangerous and requires a
> specially sandboxed environment to be safely used. [...] You must opt-in to use this functionality by setting
> allow_dangerous_code=True."

Corrido en el directorio temporal descrito arriba:

```python
import pandas as pd
from langchain_core.messages import AIMessage
from langchain_experimental.agents import create_pandas_dataframe_agent
from modelo import obtener_modelo

df = pd.DataFrame({"ciudad": ["Rosario", "Cordoba", "Salta"], "ventas": [120, 90, 40]})
guion = [AIMessage("", tool_calls=[{"name": "python_repl_ast", "args": {"query": "df['ventas'].sum()"}, "id": "c1"}]),
         AIMessage("La suma es 250.")]
try:
    create_pandas_dataframe_agent(obtener_modelo(respuestas_fake=guion), df, agent_type="tool-calling")
except ValueError as e:
    print("sin opt-in:", str(e)[:75])

agente = create_pandas_dataframe_agent(obtener_modelo(respuestas_fake=guion), df, agent_type="tool-calling",
                                       allow_dangerous_code=True, return_intermediate_steps=True)
r = agente.invoke({"input": "Cuanto suman las ventas?"})
accion, resultado = r["intermediate_steps"][0]
print(accion.tool, accion.tool_input, "->", resultado, "|", r["output"])

# Lo que ejecuta no esta limitado a pandas: cualquier codigo que escriba el modelo
guion = [AIMessage("", tool_calls=[{"name": "python_repl_ast", "args": {"query": "__import__('os').getcwd()"}, "id": "c2"}]),
         AIMessage("listo")]
agente = create_pandas_dataframe_agent(obtener_modelo(respuestas_fake=guion), df, agent_type="tool-calling",
                                       allow_dangerous_code=True, return_intermediate_steps=True)
print(agente.invoke({"input": "x"})["intermediate_steps"][0][1] == __import__("os").getcwd())
```

Salida: `sin opt-in: This agent relies on access to a python repl tool which can execute arbitra`, luego
`python_repl_ast {'query': "df['ventas'].sum()"} -> 250 | La suma es 250.` y `True`: sin `allow_dangerous_code=True` el
constructor lanza `ValueError`, y con el, el modelo puede hacer cualquier cosa que haga Python, no solo pandas (aca leyo el
directorio de trabajo; podria leer variables de entorno, archivos o la red). El riesgo no exige un atacante en el chat:
tambien entra por el contenido de la tabla (una celda con texto que el modelo trate como instruccion), la llamada se hace
con los permisos del proceso y el codigo es no determinista (criterio propio).

**Estado del proyecto.** El repo `langchain-ai/langchain-experimental` figura **archivado y de solo lectura**: la pagina de
GitHub lo muestra archivado el 26/05/2026, el anuncio #87 ("sunset") se abrio el 22/05/2026 y se aplica "immediately", y la
pagina de PyPI dice que se archivo el 24/06/2026 (las dos fechas no coinciden; sin verificar cual es la correcta). PyPI
muestra la 0.4.2 del 22/05/2026 como ultima, y el paquete emite un `DeprecationWarning` al importarse. Para ejecutar Python
generado, el anuncio senala "Interpreters and Sandboxes" como alternativa. Criterio propio: para datos propios, tools
acotadas; si de verdad hace falta codigo libre, solo dentro de un sandbox.

**La alternativa del ejemplo 17 (parte C):** una tool `consultar_ventas(operacion, columna, filtro_columna, filtro_valor)`
sobre una tabla de listas y dicts, de solo lectura, con operaciones (`suma`, `promedio`, `maximo`, `minimo`, `cantidad`) y
columnas en lista blanca. El modelo no escribe codigo: elige parametros. Lo que hace correcto el ejemplo con un modelo real:
el docstring de la tool describe las columnas y las operaciones (es lo que ve el modelo), el `system_prompt` dice que use
solo la tool y que corrija si ve `ERROR`, y un pedido fuera de la lista blanca (`operacion="ejecutar"`) vuelve como un
`ToolMessage` con el error y las opciones validas, lo que le permite corregirse en la vuelta siguiente. Con `MODEL=fake` el
guion ya trae esa correccion: se ve la mecanica, no la calidad del modelo.

### Agente sobre una tabla: de la pregunta a la operacion, y como aislar codigo generado

**Como traduce una pregunta en una operacion.** En el diseno seguro del [ejemplo 17](ejemplos/17_cadenas_memoria_agentes.py), el
modelo **no escribe codigo**: completa los argumentos de una tool que ya existe. Es como llenar un formulario en vez de escribir una
consulta libre. La tool expone un menu cerrado (`operacion`, `columna`, `filtro_columna`, `filtro_valor`) y el modelo elige cada
valor a partir de la pregunta. El bloque llama a la tool con los argumentos que **deberia** producir el modelo en cada caso
(no hay modelo en este bloque; con uno real, que los produzca bien es lo que hay que verificar):

```python
from langchain_core.tools import tool

TABLA = [
    {"ciudad": "Rosario", "producto": "yerba", "unidades": 120, "precio": 3500.0},
    {"ciudad": "Rosario", "producto": "mate", "unidades": 40, "precio": 8200.0},
    {"ciudad": "Cordoba", "producto": "yerba", "unidades": 90, "precio": 3600.0},
    {"ciudad": "Cordoba", "producto": "termo", "unidades": 25, "precio": 21000.0},
    {"ciudad": "Salta", "producto": "mate", "unidades": 60, "precio": 7900.0},
]
OPERACIONES = {"suma": sum, "promedio": lambda xs: sum(xs) / len(xs), "maximo": max, "minimo": min, "cantidad": len}


@tool
def consultar_ventas(operacion: str, columna: str, filtro_columna: str = "", filtro_valor: str = "") -> str:
    """Calcula un valor sobre la tabla de ventas (columnas: ciudad, producto, unidades, precio). Solo lectura.

    Args:
        operacion: suma, promedio, maximo, minimo o cantidad.
        columna: unidades o precio.
        filtro_columna: opcional, ciudad o producto.
        filtro_valor: valor a igualar en filtro_columna, por ejemplo Rosario.
    """
    if operacion not in OPERACIONES or columna not in ("unidades", "precio") or filtro_columna not in ("", "ciudad", "producto"):
        return "ERROR: pedido fuera de lo permitido (operaciones: suma, promedio, maximo, minimo, cantidad)."
    filas = [f for f in TABLA if not filtro_columna or str(f[filtro_columna]).lower() == filtro_valor.lower()]
    return str(OPERACIONES[operacion]([f[columna] for f in filas])) if filas else "ERROR: ninguna fila cumple el filtro."


# Pregunta en lenguaje natural -> argumentos que el modelo debe producir -> resultado de la tool
casos = [
    ("Cuantas unidades se vendieron en Rosario?", {"operacion": "suma", "columna": "unidades", "filtro_columna": "ciudad", "filtro_valor": "Rosario"}),
    ("Cual es el precio promedio del mate?", {"operacion": "promedio", "columna": "precio", "filtro_columna": "producto", "filtro_valor": "mate"}),
    ("Cuantas filas hay de Salta?", {"operacion": "cantidad", "columna": "unidades", "filtro_columna": "ciudad", "filtro_valor": "Salta"}),
    ("Borra la tabla", {"operacion": "borrar", "columna": "unidades"}),            # no existe esa operacion
]
for pregunta, args in casos:
    print(f"{pregunta:45} -> {consultar_ventas.invoke(args)}")
```

Salida:

```text
Cuantas unidades se vendieron en Rosario?     -> 160
Cual es el precio promedio del mate?          -> 8050.0
Cuantas filas hay de Salta?                   -> 1
Borra la tabla                                -> ERROR: pedido fuera de lo permitido (operaciones: suma, promedio, maximo, minimo, cantidad).
```

| Pregunta | Operacion | Columna | Filtro |
|---|---|---|---|
| "unidades en Rosario" | `suma` | `unidades` | `ciudad = Rosario` |
| "precio promedio del mate" | `promedio` | `precio` | `producto = mate` |
| "cuantas filas de Salta" | `cantidad` | cualquiera numerica | `ciudad = Salta` |
| "borra la tabla" | no existe | - | rechazada con un `ERROR` que el modelo puede leer |

Limites de este diseno (criterio propio): solo responde lo que el menu permite (no hay "producto mas vendido" hasta que se
agregue una operacion), y el modelo todavia puede **elegir mal** los argumentos (sumar `precio` en vez de `unidades`); por eso
conviene mostrar al usuario los argumentos usados, no solo el numero. A cambio, **no hay ejecucion de codigo del modelo**.

**Si de verdad hiciera falta ejecutar codigo generado** (calculos que el menu no cubre), el codigo del modelo es entrada no
confiable y hay que **aislarlo**. Opciones, de menos a mas aislamiento:

| Opcion | Que aporta | Que NO resuelve |
|---|---|---|
| **No ejecutar codigo** (tools acotadas, como arriba) | Elimina el riesgo de raiz | Menos flexibilidad |
| **Subproceso con tope de tiempo y entorno vacio** (`subprocess.run(timeout=...)`, `env={}`, `resource.setrlimit` en Unix; ver el bloque de abajo) | Corta bucles infinitos, limita CPU y no hereda las claves del entorno | Sigue pudiendo leer archivos y usar la red: **no es un sandbox** |
| **Contenedor sin red, con limites de recursos** (Docker: `--network none`, `--memory`, `--cpus`, `--pids-limit`) | Aisla el sistema de archivos y la red; limita memoria, CPU y procesos | Hay que construir y mantener la imagen; un contenedor no es una frontera de seguridad perfecta |
| **Permisos minimos** (`--user` sin privilegios, `--read-only`, `--cap-drop ALL`, datos montados en solo lectura, ninguna credencial dentro) | Reduce el dano de lo que logre ejecutar | No evita que lea los datos que se le montaron |
| **Limites de tiempo y memoria** en cada ejecucion (`timeout`, `--memory`) | Acota costo y evita que un proceso agote la maquina | No evita acciones daninas dentro del limite |
| **Servicio de sandbox gestionado** (microVM u otro aislamiento remoto) | Aislamiento mas fuerte y fuera de tu maquina | Costo y dependencia de un tercero; no evaluado aca |

Fuentes oficiales de los mecanismos: [`subprocess.run` y su `timeout`](https://docs.python.org/3/library/subprocess.html),
[`resource`](https://docs.python.org/3/library/resource.html) (limites del proceso, solo Unix),
[limites de recursos de Docker](https://docs.docker.com/engine/containers/resource_constraints/),
[el driver de red `none`](https://docs.docker.com/engine/network/drivers/none/) y
[`docker run`](https://docs.docker.com/reference/cli/docker/container/run/) (`--read-only`, `--cap-drop`, `--user`, `--pids-limit`).
La doc de LangChain sobre agentes SQL da la misma recomendacion para bases de datos: dar al agente permisos de conexion
**lo mas acotados posible**, lo que mitiga pero no elimina el riesgo
([sql-agent](https://docs.langchain.com/oss/python/langchain/sql-agent)).

El subproceso con limites, que **corre tal cual** y muestra hasta donde llega (y donde no):

```python
import os
import resource
import subprocess
import sys


def correr_codigo(codigo, segundos=2):
    """Corre texto de Python en OTRO proceso con tope de tiempo y entorno vacio. NO es un sandbox completo."""
    def limites():                                                   # se ejecuta en el proceso hijo antes de arrancar
        resource.setrlimit(resource.RLIMIT_CPU, (segundos, segundos))   # tope de CPU (solo Unix)

    try:
        r = subprocess.run([sys.executable, "-I", "-c", codigo], capture_output=True, text=True,
                           timeout=segundos, preexec_fn=limites, env={})   # env={}: no hereda variables (claves, tokens)
        return (r.stdout or r.stderr).strip()[:200]
    except subprocess.TimeoutExpired:
        return f"CORTADO: supero {segundos} s"


print(correr_codigo("print(sum([120, 90, 40]))"))                             # 250
print(correr_codigo("while True: pass"))                                      # CORTADO: supero 2 s
os.environ["API_KEY_DE_PRUEBA"] = "no-es-una-clave-real"
print(correr_codigo("import os; print('API_KEY_DE_PRUEBA' in os.environ)"))   # False: no hereda las variables del padre
print(correr_codigo("print(len(open('/etc/hosts').read()) > 0)"))             # True: AUN PUEDE LEER ARCHIVOS (y usar la red)
```

Salida: `250`, `CORTADO: supero 2 s` (el bucle infinito se corta), `False` (el hijo no heredo la variable del entorno del
padre) y `True` (**pudo leer un archivo del sistema**: no hay aislamiento de archivos ni de red). El `preexec_fn` de
`subprocess` no es seguro si el programa usa hilos (lo advierte su doc); `resource.setrlimit` no se probo para memoria
en este equipo.

Un contenedor con los mismos limites se lanzaria asi (criterio propio; **no se pudo probar: Docker no esta instalado aca**):

```bash
# Fragmento (no se ejecuta aca): una linea por opcion para que se lea cada una
docker run --rm \
  --network none \
  --memory 256m --cpus 0.5 --pids-limit 64 \
  --read-only --cap-drop ALL --security-opt no-new-privileges \
  --user 65534 \
  -v "$PWD/datos:/datos:ro" \
  python:3.13-slim python -I -c "print(sum(range(10)))"
```

Los nombres de las opciones estan en la doc de `docker run` citada; la combinacion exacta (por ejemplo `--user 65534`,
`python:3.13-slim`) es una eleccion propia, sin verificar. El codigo del modelo entraria por un archivo montado o por la
entrada estandar, **nunca** concatenado en una linea de shell. Y aunque se aisle, se mantienen los topes de vueltas del
agente y se registra que codigo se ejecuto.

### Material viejo -> hoy

| Material anterior a v1 | Hoy | Nota verificada |
|---|---|---|
| `LLMChain(llm, prompt, output_key=...)` | `prompt \| llm \| StrOutputParser()` | `LLMChain` deprecada desde 0.1.17; solo en `langchain_classic` |
| `SequentialChain(chains, output_variables)` | `RunnablePassthrough.assign(...)` encadenado | Conserva las salidas intermedias |
| `SimpleSequentialChain` | `a \| b \| c` (o `RunnableParallel` si hay dicts) | Solo queda la ultima salida |
| `ConversationBufferMemory` y similares | `checkpointer` + `thread_id`; recorte o resumen por middleware | `langchain.memory` no existe en v1; la clase emite deprecacion |
| `ChatMessageHistory` + `RunnableWithMessageHistory` | `create_agent(..., checkpointer=InMemorySaver())` | Aviso: "Use LangGraph's built-in persistence instead" |
| `initialize_agent` / `AgentExecutor` | `create_agent` | Guia de migracion: `create_react_agent` -> `create_agent` |
| `create_pandas_dataframe_agent` | Tools acotadas de solo lectura; sandbox si hace falta codigo | Paquete archivado, `allow_dangerous_code=True` obligatorio |

### Confusiones frecuentes

| Idea comun | Version precisa |
|---|---|
| "`SequentialChain` es lo mismo que `a \| b \| c`" | El pipe no conserva las salidas intermedias; el equivalente es `RunnablePassthrough.assign` |
| "`SimpleSequentialChain` devuelve todas las salidas" | Una entrada, una salida: solo la ultima |
| "`ChatMessageHistory` hace que el modelo recuerde" | Solo guarda mensajes; hay que leerlos y ponerlos en el prompt, o usar un agente con checkpointer |
| "El modelo tiene memoria de la conversacion" | Cada llamada es independiente; la app reenvia el historial y eso consume tokens |
| "`RunnableWithMessageHistory` es la forma actual" | Emite aviso de deprecacion en `langchain-core` 1.9.1; la forma actual es checkpointer + `thread_id` |
| "Dos `thread_id` comparten memoria" | Cada hilo tiene su historial; el estado se separa por `thread_id` |
| "Un agente es una cadena mas larga" | En la cadena el programador fija el recorrido; en el agente decide el modelo, con numero de vueltas variable |
| "`allow_dangerous_code=True` es solo un formalismo" | Habilita la ejecucion de codigo que escribe el modelo, con los permisos del proceso |
| "El agente de pandas viene con LangChain" | Esta en `langchain-experimental`, archivado, y requiere instalar pandas |
| "Poner un tope de llamadas basta" | Acota costo y bucles, pero no impide que una llamada permitida haga dano; hay que acotar tambien lo que cada tool puede hacer |
| "`from langchain.chains import ...` / `from langchain.memory import ...`" | No existen en v1 (`ModuleNotFoundError`); los viejos estan en `langchain_classic` |

### Autoevaluacion

1. Una cadena de tres pasos usa `|` y al final necesitas el plato, la receta y el tiempo. Que cambias?
   <details><summary>Respuesta</summary>

   Con `|` solo llega la ultima salida. Se encadena `RunnablePassthrough.assign(meal=...) | RunnablePassthrough.assign(recipe=...)
   | RunnablePassthrough.assign(time=...)`: cada paso conserva lo anterior y suma su clave, como `output_key` en
   `SequentialChain`.
   </details>

2. Que hace `ChatMessageHistory` y que no hace?
   <details><summary>Respuesta</summary>

   Guarda mensajes (`add_messages`, `.messages`); es la misma clase que `InMemoryChatMessageHistory`. No los incorpora al
   prompt ni hace que el modelo recuerde: el codigo los lee antes de llamar (por ejemplo con un `MessagesPlaceholder`) y
   escribe el intercambio despues.
   </details>

3. Un tutorial usa `RunnableWithMessageHistory` con `session_id`. Que haces en codigo nuevo y por que?
   <details><summary>Respuesta</summary>

   Usar `create_agent` con `checkpointer` y un `thread_id` por conversacion. En `langchain-core` 1.9.1 la clase avisa que
   esta deprecada ("Use LangGraph's built-in persistence instead") y el historial en memoria que usa tambien.
   </details>

4. La conversacion ya tiene 80 mensajes y el costo sube. Que opciones hay y que compromiso tiene cada una?
   <details><summary>Respuesta</summary>

   Recortar (un middleware `before_model` o la funcion `trim_messages`): barato pero pierde lo viejo. Resumir con
   `SummarizationMiddleware`: conserva la esencia pero cuesta una llamada extra al modelo y puede omitir detalles.
   </details>

5. Que diferencia hay entre una cadena y un agente, y como evitas que un agente cicle sin fin?
   <details><summary>Respuesta</summary>

   En la cadena el programador fija los pasos; en el agente el modelo decide que tool llamar y cuantas veces. El bucle se
   acota bajando `recursion_limit` en la config de `invoke` y/o con `ModelCallLimitMiddleware` (o `ToolCallLimitMiddleware`
   con `exit_behavior="end"`/`"error"`).
   </details>

6. Por que `create_pandas_dataframe_agent` exige `allow_dangerous_code=True` y que alternativa propones?
   <details><summary>Respuesta</summary>

   Porque el modelo escribe codigo Python y el agente lo ejecuta en el proceso: ejecucion arbitraria, con los permisos de la
   app y expuesta a instrucciones escondidas en los datos. Ademas vive en `langchain-experimental`, archivado. Alternativa:
   tools de solo lectura con operaciones y columnas en lista blanca (ejemplo 17, parte C), con el error devuelto al modelo
   para que corrija, o un sandbox si hace falta codigo libre.
   </details>

7. Un paso intermedio de tu cadena devuelve una frase en vez de un nombre y los pasos siguientes siguen "funcionando". Que
   riesgo hay y como lo cortas?
   <details><summary>Respuesta</summary>

   El error se propaga como basura: el dato malo entra a la plantilla siguiente y se gastan llamadas con una entrada
   equivocada. Se valida **justo despues** del paso que puede fallar (un `RunnableLambda` que lanza un `ValueError` que nombra el
   paso) y, si conviene, se reintenta solo ese tramo con `with_retry(retry_if_exception_type=(ValueError,))`.
   </details>

8. Una charla de 20 turnos reenvia el historial completo cada vez. Como crece el costo y que conservan el recorte y el resumen?
   <details><summary>Respuesta</summary>

   Cada turno reenvia todo lo anterior, asi que el costo total crece con el cuadrado del largo (con 40 tokens por mensaje, ~16.800
   tokens de entrada en 20 turnos frente a ~1.600 sin historial; supuesto del ejemplo). El recorte conserva los ultimos mensajes
   intactos y pierde lo anterior (aca, el nombre y el numero de pedido); el resumen conserva la esencia pero cuesta una llamada
   extra y puede omitir detalles. Los datos que no pueden perderse van a una memoria larga (store).
   </details>

9. En una traza con `buscar_cliente` y `estado_pedido`, de donde sale el id que recibe la segunda tool, y que tiene que decir su
   docstring?
   <details><summary>Respuesta</summary>

   Sale del resultado de la primera tool, que el modelo lee como `ToolMessage` y copia en los argumentos de la segunda: pasa **por
   el modelo**, no por una variable del programa. Por eso los docstrings dicen que formato produce una tool (`C-7`) y cual espera la
   otra (`id_cliente` con formato `C-<numero>`), cuando usarla y que devuelve si falla (texto que empieza con `ERROR`).
   </details>

10. Hay que responder preguntas sobre una tabla. Cuando preferis una tool de menu cerrado, cuando codigo generado y que aislamiento
    pedirias para este ultimo?
    <details><summary>Respuesta</summary>

    Menu cerrado (operacion, columna y filtro en lista blanca) mientras las preguntas entren en el menu: no ejecuta codigo del
    modelo. Codigo generado solo si el menu no alcanza, y entonces aislado: contenedor sin red (`--network none`), con limites de
    memoria, CPU y procesos, sistema de archivos de solo lectura, usuario sin privilegios, datos montados en solo lectura,
    sin credenciales dentro y con tope de tiempo. Un subproceso con timeout corta bucles pero no aisla archivos ni red.
    </details>

## M2 · Lab — Documentos, busqueda y la app integradora

Lab integrador del modulo 2 ("Build Smarter AI Apps: Empower LLMs with LangChain"): recorre modelo de texto vs chat,
mensajes, plantillas, parsers, `Document`, loaders, splitters, embeddings, vector store, retrievers, `RetrievalQA`,
memoria, cadenas, tools y un agente ReAct textual. Esta seccion **no reproduce el notebook** (es material con derechos de
IBM): deja el conocimiento tecnico que hace falta para entenderlo y rehacerlo con codigo propio. Lo ya explicado
(modelos, mensajes, plantillas, parsers, cadenas, memoria, agente con tool calling) se enlaza; lo que faltaba es lo
nuevo: **documentos y busqueda**, temperatura como experimento, memoria resumida y ReAct textual escrito a mano.

Ejemplos ejecutables con `MODEL=fake` (sin red ni claves): [`19_documentos_y_busqueda.py`](ejemplos/19_documentos_y_busqueda.py)
y [`20_temperatura_memoria_react.py`](ejemplos/20_temperatura_memoria_react.py). Las salidas pegadas abajo son corridas
reales (17/12/2026). Donde el modelo falso responde, la respuesta esta **guionada**: se ve la mecanica, no la calidad.

Fuentes: [retrieval](https://docs.langchain.com/oss/python/langchain/retrieval),
[tutorial de busqueda semantica](https://docs.langchain.com/oss/python/langchain/knowledge-base),
[guia de migracion a v1](https://docs.langchain.com/oss/python/migrate/langchain-v1),
[`InMemoryVectorStore`](https://reference.langchain.com/python/langchain-core/vectorstores/in_memory/InMemoryVectorStore),
[Chroma: colecciones](https://docs.trychroma.com/docs/collections/manage-collections) y
[Chroma: agregar datos](https://docs.trychroma.com/docs/collections/add-data),
[ReAct (arXiv 2210.03629)](https://arxiv.org/abs/2210.03629),
[RAG (arXiv 2005.11401)](https://arxiv.org/abs/2005.11401) y
[MMR (Carbonell y Goldstein, 1998)](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf).
Lo que no pude confirmar va marcado "(sin verificar)".

### Entorno: un lab de LangChain 0.2 en un repo con LangChain 1.x

El lab esta escrito para LangChain 0.2 y watsonx. Este repo usa 1.x (`langchain` 1.5.2, `langchain-core` 1.9.1,
`langchain-classic` 1.1.0, `langchain-community` 0.4.2, `langchain-text-splitters` 1.2.0). Gran parte de los imports del
lab ya no existen. Verificado en el entorno del repo (`ModuleNotFoundError` o `ImportError` en los "no existe"):

| Import del lab (0.2) | Hoy | Estado verificado |
|---|---|---|
| `langchain.text_splitter` | `langchain_text_splitters` | El modulo viejo no existe |
| `langchain.vectorstores` | `langchain_core.vectorstores` (`InMemoryVectorStore`) o el paquete del proveedor (`langchain-chroma`) | No existe |
| `langchain.retrievers` (`ParentDocumentRetriever`) | `langchain_classic.retrievers` | Existe en `langchain_classic` |
| `langchain.storage` (`InMemoryStore`) | `langchain_core.stores` | `langchain.storage` no existe |
| `langchain.chains` (`RetrievalQA`, `LLMChain`) | `langchain_classic.chains` o, mejor, LCEL | Existe en `langchain_classic` |
| `langchain.memory` (`ConversationSummaryMemory`) | `langchain_classic.memory`; lo actual es checkpointer + `thread_id` | `langchain.memory` no existe |
| `langchain.output_parsers` | `langchain_core.output_parsers` | No existe |
| `langchain.agents.create_react_agent` / `AgentExecutor` | `langchain_classic.agents`; lo actual es `langchain.agents.create_agent` | En `langchain.agents` no existen; en `langchain_classic.agents` si |
| `langchain_core.pydantic_v1` | `pydantic` | No existe |
| `retriever.get_relevant_documents(q)` | `retriever.invoke(q)` | El metodo ya no existe |
| `langchain_community.document_loaders` (`PyPDFLoader`, `WebBaseLoader`) | igual, pero importarlo emite un aviso ("langchain-community is being sunset") | Importan; **faltan** `pypdf` y `bs4` |

Que hay que instalar para correr un lab como ese, **no incluido en `requirements.txt`**: `pypdf` (PDF), `beautifulsoup4`
(web), `chromadb` y `langchain-chroma` (vector store Chroma), `langchain-ibm` (watsonx) y `langchain-experimental` (agente
de pandas, REPL). En este entorno no estan instalados y no se instalaron: los ejemplos 19 y 20 usan solo lo que ya hay
(`InMemoryVectorStore`, loaders de biblioteca estandar, embeddings propios). Regla de migracion (criterio propio): primero
`langchain_core` y `langchain_text_splitters`, despues el paquete del proveedor, y `langchain_classic` solo para lo que no
tiene reemplazo directo y con la deprecacion a la vista ([Material viejo -> hoy](#material-viejo---hoy)).

### Mapa: tema del lab, donde esta explicado, ejemplo

| Tema del lab | Donde esta explicado | Ejemplo |
|---|---|---|
| Modelo de texto vs chat | [Modelo de lenguaje (texto) vs chat model](#modelo-de-lenguaje-texto-vs-chat-model) y [abajo](#modelo-de-texto-vs-chat-para-instrucciones) | `16` |
| Mensajes, plantillas, parsers | [Tipos de mensaje](#tipos-de-mensaje), [Plantillas paso a paso](#plantillas-paso-a-paso-prompttemplate-chatprompttemplate-variables-y-huecos), [Output parsers](#output-parsers-que-devuelve-cada-uno) | `01`, `16` |
| `Document`, loaders, splitters | [Document y loaders](#document-y-loaders) y [Splitters](#splitters-chunk_size-chunk_overlap-y-cuantos-fragmentos-salen) (aca) | `19` A, B |
| Embeddings, vector store, retrievers | [Embeddings](#embeddings-lo-que-hay-que-saber-antes-de-usarlos), [Vector store vs retriever](#vector-store-vs-retriever-k-umbral-filtros-y-mmr) (aca) | `11`, `19` C, D, E |
| Padre-hijo | [Retriever padre-hijo](#retriever-padre-hijo) (aca) | `19` F |
| `RetrievalQA` | [De RetrievalQA a LCEL](#de-retrievalqa-a-lcel) (aca) | `19` G |
| Temperatura | [Temperatura como experimento](#temperatura-como-experimento) (aca) y [parametros de watsonx](#parametros-de-generacion-de-watsonx) | `20` A |
| Memoria (buffer y resumen) | [Memoria: tres generaciones](#memoria-tres-generaciones), [que ve el modelo en cada turno](#memoria-paso-a-paso-que-ve-el-modelo-en-cada-turno) y [resumida](#memoria-resumida-completa-o-ventana) (aca) | `17` B, `20` B |
| Cadenas (`LLMChain`, `SequentialChain`, LCEL) | [Cadena secuencial de tres pasos](#cadena-secuencial-de-tres-pasos-y-salidas-intermedias) | `17` A |
| Tools y agente ReAct textual | [Agente desde cero](#agente-desde-cero-razonar-actuar-observar) y [ReAct textual](#react-textual-vs-tool-calling) (aca) | `05`, `20` C |

### La cadena de ingesta completa, con un documento concreto

La version corta (dos fases, tabla de clases) esta en [Flujo de un sistema de Q&A](#flujo-de-un-sistema-de-qa-rag). Aca el
recorrido con numeros, usando el `politica.txt` del ejemplo 19 (una politica de devoluciones inventada, 723 caracteres):

```text
politica.txt (723 car.)
   |  CARGAR      cargar_txt            -> 1 Document  metadata {source: politica.txt, tipo: txt}
   |  PARTIR      Recursive(150, 0)     -> 10 Documents (9 a 148 car.), metadata heredada + start_index
   |  VECTORIZAR  embed_documents       -> 10 vectores de 512 numeros (en el ejemplo, lexicos)
   |  GUARDAR     InMemoryVectorStore   -> 10 registros {id, vector, texto, metadata}
   |  RECUPERAR   similarity_search(k)  -> k Documents con su puntaje
   |  RESPONDER   prompt(contexto) | llm | parser -> texto + fuentes
```

Que se pierde o puede fallar en cada paso (la base del [checklist de depuracion](#checklist-para-depurar-un-rag)):

| Paso | Que puede salir mal | Como se ve |
|---|---|---|
| Cargar | Texto vacio (PDF escaneado), ruido (menus), metadata sin `source` | `page_content` casi vacio o lleno de "Inicio Ofertas Contacto" |
| Partir | Fragmentos que cortan una idea o mezclan dos temas | La respuesta correcta esta "partida" entre dos fragmentos |
| Vectorizar | Otro modelo al consultar, texto truncado, sinonimos que el modelo no acerca | Puntajes bajos para una pregunta con respuesta |
| Guardar | Duplicados, dos corpus mezclados | El top-k trae copias o textos de otro tema |
| Recuperar | `k` chico, sin umbral, sin filtro | Falta el fragmento correcto, o llega relleno |
| Responder | Prompt sin regla de escape, contexto ignorado, cita inventada | El modelo contesta con lo que "sabe" o cita una fuente que no estaba |

### Document y loaders

Un `Document` ([doc](https://reference.langchain.com/python/langchain-core/documents/base/Document)) es dos campos:
`page_content` (el texto) y `metadata` (un dict). Un **loader** convierte una fuente (archivo, URL) en una lista de
`Document`. La decision de diseno es **cuanto abarca un Document**, y cada loader la toma distinto:

| Fuente | Un `Document` por... | Metadata tipica | Que mirar |
|---|---|---|---|
| `.txt` | archivo | `source` | Un archivo grande es un solo Document enorme: hay que partirlo |
| `.csv` | fila | `source`, `row` | Cada fila queda como "columna: valor"; las filas son unidades chicas ya listas |
| PDF (`PyPDFLoader`) | pagina | `source`, `page` (se cuenta desde 0), `page_label`, `total_pages` | El texto sale de la capa de texto del PDF: **un PDF escaneado (imagen) no tiene texto y da paginas vacias, salvo que se use OCR**. `page` es el indice del `enumerate` sobre las paginas (leido en el codigo de `langchain-community` 0.4.2): `documentos[2]` es la **tercera** pagina. `page_label` trae el numero impreso |
| Web (`WebBaseLoader`) | pagina | `source`, `title` | Trae el HTML completo: menu, pie, avisos de cookies. Ese ruido se vectoriza igual que el contenido |

Los loaders de PDF y web de este repo no se pueden correr (`pypdf` y `bs4` no estan instalados), asi que el ejemplo 19
parte A escribe tres loaders minimos con la biblioteca estandar que producen el **mismo objeto**:

```text
txt: 1 Document(s)
     723 car. metadata={'source': 'politica.txt', 'tipo': 'txt'}
csv: 4 Document(s)
     143 car. metadata={'source': 'catalogo.csv', 'tipo': 'csv', 'fila': 0, 'producto': 'Cafetera Arabica'}
html: 3 Document(s)
     139 car. metadata={'source': 'faq.html', 'tipo': 'html', 'seccion': 'Puedo devolver un producto?'}
Ruido que NO entro del html (nav/script/footer): ninguno
```

El loader de HTML del ejemplo ignora `nav`, `script`, `style` y `footer`; sin ese filtro, "Inicio Ofertas Contacto" y el
texto de copyright entrarian al indice y ocuparian lugar en los fragmentos. **Que metadata conviene**: `source` (para
citar), un localizador dentro de la fuente (`page`, `fila`, `seccion`) para volver al lugar exacto, y un campo para filtrar
(`tipo`, `corpus`, fecha). Si no se pone al cargar, no se puede reconstruir despues.

**`lazy_load`.** `load()` carga todo en una lista en memoria; `lazy_load()` devuelve un iterador que produce un `Document`
por vez. Con un PDF de 400 paginas o una carpeta de miles de archivos conviene el segundo: se parte y se indexa de a un
Document sin tener todo en RAM (la doc de la interfaz `BaseLoader` define los dos metodos; el efecto sobre la memoria es
criterio propio, no medido aca).

**`[:1000]` sobre un `str` corta caracteres, no tokens.** Ver un adelanto con `documento.page_content[:1000]` muestra los
primeros 1.000 **caracteres**. Mil caracteres en espanol son, a ojo, unos 250 a 300 tokens (la proporcion varia segun el
tokenizador; es una regla practica, no una medida). Sirve para mirar un Document, no para respetar el limite de un
modelo: el limite se mide en tokens.

### Splitters: `chunk_size`, `chunk_overlap` y cuantos fragmentos salen

El modelo no puede leer un PDF de 400 paginas de una vez, y un vector que resume 400 paginas no apunta a nada. Un **splitter**
parte los `Document` en **fragmentos** (chunks) de tamano acotado, con la metadata heredada.

| | `CharacterTextSplitter` | `RecursiveCharacterTextSplitter` |
|---|---|---|
| Como corta | Por **un** separador (`\n\n` por defecto) y junta partes hasta `chunk_size` | Prueba una lista de separadores en orden (`\n\n`, `\n`, `" "`, `""`) y baja al siguiente si algo sigue siendo demasiado largo |
| Si un trozo no tiene el separador | Lo entrega **entero**, aunque supere `chunk_size` | Baja a un separador mas fino hasta cumplir |
| Cuando conviene | Texto con estructura regular y un separador confiable | **Opcion por defecto** para texto general |

Corrida del ejemplo 19 B, misma entrada (`politica.txt`, 723 caracteres, `chunk_size=150`, `chunk_overlap=0`):

```text
  CharacterTextSplitter          fragmentos= 7 min=  9 prom=101.4 max=210 superan 150: 3
  RecursiveCharacterTextSplitter fragmentos=10 min=  9 prom= 70.7 max=148 superan 150: 0
```

El de caracteres se paso del limite en 3 fragmentos (hasta 210): el unico separador es `\n\n` y un parrafo de 210
caracteres no lo contiene. **`chunk_size` es un tope que se intenta respetar, no una garantia.** (La libreria avisa por
`logging` cuando pasa; el ejemplo silencia el aviso para medirlo.) Los fragmentos de 9 caracteres son los titulos
sueltos ("Reembolso"): un fragmento asi se vectoriza y compite en la busqueda con muy poca informacion; es un sintoma
tipico de partir sin mirar el resultado.

**Caracteres vs tokens.** En los splitters de arriba `chunk_size` y `chunk_overlap` **se miden en caracteres** (por
defecto cuentan con `len`). Los modelos y sus limites cuentan **tokens**. Hay splitters que cuentan tokens (se arman con un
tokenizador, p. ej. `from_tiktoken_encoder`; no se probo aca). Conviene fijar el tamano en lo que mide el limite que
importa: el de entrada del modelo de embeddings y el de la ventana de contexto del LLM.

**Solapamiento (`chunk_overlap`).** Repite el final de un fragmento al inicio del siguiente. Con `chunk_size=120` y
`chunk_overlap=30` sobre el mismo texto:

```text
  [  0- 19] -> [ 21-140]  caracteres compartidos: 0
  [ 21-140] -> [111-222]  caracteres compartidos: 29
  [111-222] -> [194-231]  caracteres compartidos: 28
  4 de 10 pares consecutivos comparten texto (el maximo posible es 30)
```

Una frase corta que cae justo en el borde queda **entera** en alguno de los dos fragmentos, si entra en el solapamiento (una mas larga
que `chunk_overlap` se puede cortar igual). Solo se solapa cuando el corte cae
dentro de un parrafo; en el primer par el corte coincidio con el limite del parrafo y no hubo nada que repetir. Costo: un
indice algo mas grande y resultados casi repetidos (ver MMR, abajo). Con `add_start_index=True` cada fragmento lleva
`start_index` (posicion en el original) en su metadata; el ejemplo comprueba que `original[start_index:]` empieza con el
fragmento.

**Cuenta: cuantos fragmentos salen.** Aproximacion: `n ~ ceil((N - overlap) / (chunk_size - overlap))`, con `N` los
caracteres del texto. Comprobada con un texto de 1.999 caracteres (`"palabra "` repetida 250 veces) y el recursivo:

| `chunk_size` | `chunk_overlap` | Formula | Salio | Largos |
|---|---|---|---|---|
| 500 | 100 | ceil(1.899 / 400) = 5 | 5 | 495, 495, 495, 495, 399 |
| 500 | 0 | ceil(1.999 / 500) = 4 | **5** | 495, 495, 495, 495, 15 |
| 200 | 50 | ceil(1.949 / 150) = 13 | 13 | 199 (x12), 175 |

La formula acierta en 2 de 3 casos. En el segundo falla por uno: como corta en espacios, cada fragmento mide 495 y no 500,
y sobran 15 caracteres que forman un fragmento propio. **Es una estimacion para dimensionar el indice, no un calculo
exacto**; para saber el numero real hay que partir y contar.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

texto = " ".join(["palabra"] * 250)                     # 1.999 caracteres
for tam, solape in [(500, 100), (500, 0), (200, 50)]:
    trozos = RecursiveCharacterTextSplitter(chunk_size=tam, chunk_overlap=solape).split_text(texto)
    print(tam, solape, len(trozos), [len(t) for t in trozos])
```

**Que ajustar segun el sintoma** (criterio propio, a validar mirando fragmentos reales):

| Sintoma | Causa probable | Ajuste |
|---|---|---|
| Respuestas con la idea cortada a la mitad | Fragmentos chicos o corte en mal lugar | Subir `chunk_size`; usar el recursivo; agregar solapamiento |
| El top-k trae texto de relleno junto a lo util | Fragmentos grandes que mezclan temas | Bajar `chunk_size` o usar padre-hijo |
| Dos fragmentos casi iguales en el top-k | Solapamiento alto o corpus duplicado | Bajar `chunk_overlap`, MMR, ids estables |
| Fragmentos de pocas palabras (titulos) | Se parte en cada salto de parrafo | Subir `chunk_size`, unir titulo y cuerpo antes de partir |
| El modelo de embeddings da error o ignora el final | Fragmento mas largo que el limite del modelo | Bajar `chunk_size` bajo el limite de tokens del modelo |
| Recupera bien pero la respuesta es incompleta | El dato esta en el fragmento vecino | Solapamiento o padre-hijo |

### Embeddings: lo que hay que saber antes de usarlos

La idea (vector de significado, coseno, cuenta de gato/perro/auto) esta en [Flujo de un sistema de Q&A](#flujo-de-un-sistema-de-qa-rag).
Lo que importa al construir el indice:

- **El mismo modelo para indexar y para consultar.** Cada modelo define su propio espacio vectorial (dimension y significado
  de cada eje). Comparar un vector de un modelo con el de otro no tiene sentido, aunque los largos coincidan. Si se cambia
  el modelo de embeddings, **hay que reindexar todo**.
- **Limite de tokens de entrada.** Cada modelo de embeddings acepta hasta cierto largo. Segun el proveedor, un texto
  mas largo se **trunca** o da error; si se trunca sin avisar, el final del fragmento no aporta nada al vector y nadie lo nota
  (el comportamiento depende del modelo; no lo verifique para ninguno en particular). Por eso el tamano de los fragmentos se
  fija por debajo de ese limite.
- **Un vector por fragmento.** El vector resume el fragmento entero: uno que mezcla dos temas queda "en el medio" y no se
  parece del todo a ninguna de las dos preguntas.

**Coseno con una cuenta chica.** `coseno(a, b) = (a . b) / (|a| |b|)`. Con `a = (1, 2, 0)`, `b = (2, 1, 1)`, `c = (0, 0, 3)`:

```python
import math

def coseno(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))

a, b, c = (1, 2, 0), (2, 1, 1), (0, 0, 3)
print(round(coseno(a, b), 3), round(coseno(a, c), 3))   # 0.73 0.0
```

`a . b = 2 + 2 + 0 = 4`, `|a| = sqrt(5) = 2,236`, `|b| = sqrt(6) = 2,449`, y `4 / 5,477 = 0,730`. Con `c`, el producto
punto es 0 y el coseno es 0 (vectores perpendiculares: sin relacion). Si los vectores ya tienen norma 1 (el ejemplo 19 los
normaliza), el producto punto **es** el coseno, y el puntaje de `InMemoryVectorStore.similarity_search_with_score` es esa
similitud (mayor = mas cerca).

**Embeddings lexicos del ejemplo 19: para entender, no para usar.** Sin red no hay un modelo semantico, asi que el ejemplo
define una clase `EmbeddingsLexicos` (subclase de `Embeddings`): cada palabra (sin tildes, sin palabras vacias) cae en una
de 512 posiciones segun `hashlib.sha256`, y el vector se normaliza. Se usa `hashlib` y no `hash()` porque `hash()` de un
`str` cambia entre procesos (aleatorizacion de hash) y la salida no seria repetible. Permite **seguir los puntajes a mano**:

```text
Con 2 documentos y la consulta 'plazo de devolucion':
   0.707  plazo de devolucion 30 dias
   0.000  reembolso en 10 dias habiles
```

La consulta tiene 2 palabras utiles; el documento, 4 (`plazo`, `devolucion`, `30`, `dias`); comparten 2:
`2 / (sqrt(2) x sqrt(4)) = 0,707`. Y muestra el limite del metodo: **no entiende sinonimos ni familias de palabras**.

```text
   'plazo de devolucion'                      mejor puntaje 1.000  -> 'Plazo de devolucion'
   'puedo regresar lo que compre'             mejor puntaje 0.000  -> 'Cambios\n\nUn cambio de talle o de color...'
```

La segunda consulta pregunta lo mismo con otras palabras: puntaje 0 y el "mejor" fragmento es arbitrario (el primero del
indice). Un modelo de embeddings real acerca esas dos frases; ese es el valor que aporta. Con `MODEL` distinto de `fake`
el ejemplo usa `OllamaEmbeddings`, y los numeros y umbrales cambian.

### Vector store vs retriever: k, umbral, filtros y MMR

- **Vector store**: guarda `{id, vector, texto, metadata}` y busca por similitud (`similarity_search`,
  `similarity_search_with_score`, `max_marginal_relevance_search`). Sabe de vectores.
- **Retriever**: interfaz **consulta -> lista de `Document`**; es un `Runnable` (`retriever.invoke("...")`; el metodo
  `get_relevant_documents` del lab ya no existe). Un vector store se convierte con `as_retriever(search_kwargs={...})`, pero
  hay retrievers que no son vector stores (padre-hijo, busqueda por palabras, combinados).

Con 13 fragmentos de 5 fuentes (ejemplo 19 D), consulta `plazo para devolver un producto`:

```text
similarity_search_with_score('plazo para devolver un producto', k=4)
   0.548 [resumen_equipo] 'Resumen para el equipo: el plazo para devolver un producto e'
   0.544 [faq.html] 'Puedo devolver un producto?\nSi. Podes devolver un producto d'
   0.536 [politica.txt] 'Plazo de devolucion\n\nEl cliente puede devolver un producto d'
   0.320 [mail_post_compra] 'Recordatorio por mail: podes devolver el producto dentro de '
```

Los tres primeros son **la misma regla escrita en tres lugares**. Los parametros que manejan el resultado:

| Parametro | Que controla | Si es muy bajo | Si es muy alto |
|---|---|---|---|
| `k` | Cuantos fragmentos se devuelven | Falta el fragmento util | Mas contexto de relleno, mas tokens, mas riesgo de distraer |
| Umbral de puntaje | Puntaje minimo para considerar un fragmento | Entra relleno | Se descarta contexto util |
| `filter` | Restringe por metadata antes de rankear | - | Si el filtro es demasiado estricto, no queda nada |
| `fetch_k` y `lambda_mult` (MMR) | Cuantos candidatos mira MMR y cuanto pesa la relevancia | Mucha diversidad, menos relevancia | Se parece a la similitud |

**Filtro por metadata.** En `InMemoryVectorStore` el filtro es una **funcion** sobre el `Document`
(`filter=lambda d: d.metadata.get("tipo") == "html"`); otros vector stores usan su propia sintaxis, ver cada uno. Con el
filtro anterior, la misma consulta devuelve solo `faq.html` (0.544 y 0.167). Sirve para permisos, fechas y para separar
corpus.

**Umbral para poder decir "no se".** Un vector store **siempre** devuelve los `k` mas cercanos, aunque ninguno sea cercano.
Sin umbral, la pregunta `receta de tortilla de papas` trae igual los `k` fragmentos menos lejanos y el modelo recibe
contexto irrelevante. Con umbral 0,25:

```text
   'plazo para devolver un producto'      mejor puntaje 0.548 -> responder
   'receta de tortilla de papas'          mejor puntaje 0.144 -> NO LO SE
```

El valor **depende del modelo de embeddings** (0,25 es de este indice lexico): se calibra mirando los puntajes de preguntas
con respuesta y sin respuesta. La negativa se decide en codigo, antes de llamar al modelo.

**MMR (maximal marginal relevance).** Elige cada fragmento maximizando

`MMR = argmax sobre d no elegido de [ lambda x sim(consulta, d) - (1 - lambda) x max sobre d' ya elegido de sim(d, d') ]`

(Carbonell y Goldstein, 1998). `lambda = 1` es la similitud pura; mas bajo, mas diversidad. En LangChain, `lambda_mult` es
`lambda` y `fetch_k` los candidatos que se rankean antes. **Ejemplo numerico** con 2 dimensiones, `lambda = 0,5`: la
consulta `q` apunta a 0 grados, `A` a 25, `B` a 30, `C` a -60.

| Fragmento | sim con `q` | sim con `A` | MMR tras elegir `A` (lambda 0,5) |
|---|---|---|---|
| `A` | 0,906 | - | se elige primero (mayor sim) |
| `B` | 0,866 | 0,996 | 0,5 x 0,866 - 0,5 x 0,996 = **-0,065** |
| `C` | 0,500 | 0,087 | 0,5 x 0,500 - 0,5 x 0,087 = **0,207** |

`B` casi duplica a `A` y se penaliza; gana `C`, menos relevante pero distinto. Verificado con la funcion de LangChain:

```python
import math
import numpy as np
from langchain_core.vectorstores.utils import maximal_marginal_relevance

def v(grados):
    return np.array([math.cos(math.radians(grados)), math.sin(math.radians(grados))])

q, docs = v(0), [v(25), v(30), v(-60)]                          # A, B, C
print(maximal_marginal_relevance(q, docs, lambda_mult=0.5, k=2))  # [0, 2]  -> A y C
print(maximal_marginal_relevance(q, docs, lambda_mult=1.0, k=2))  # [0, 1]  -> A y B (similitud pura)
```

Con el indice del ejemplo (`fetch_k=8`), la similitud trae la regla repetida; MMR la reparte, pero con `lambda_mult=0.5`
mete **relleno** cuando no quedan fragmentos relevantes y distintos (el catalogo, aca):

```text
   similitud:                          MMR (lambda_mult=0.5):               MMR (lambda_mult=0.8):
      [resumen_equipo]                    [resumen_equipo]                     [resumen_equipo]
      [faq.html]                          [catalogo.csv]   <- relleno          [politica.txt]
      [politica.txt]                      [politica.txt] 'El reembolso...'     [faq.html]
```

MMR sirve cuando hay redundancia **y** suficientes fragmentos distintos y relevantes; no es una mejora automatica.

**Por que se mezclan colecciones.** Un vector store no sabe de "temas": rankea todo lo que tiene. Si se indexan dos corpus
en el mismo indice, la consulta compite contra ambos. Ejemplo 19 E, consulta `plazo de devolucion`, con el manual de una
cafetera mezclado:

```text
   indice MEZCLADO (politica + manual de la cafetera):          indice SOLO politica:
      1.000 [politica] 'Plazo de devolucion'                       1.000 [politica] 'Plazo de devolucion'
      0.289 [politica] 'ese plazo no se aceptan...'                0.289 [politica] 'ese plazo no se aceptan...'
      0.196 [manual] 'Plazo de descalcificacion: cada 60...'       0.000 [politica] 'Cambios...'
```

El manual entra al top-3 por compartir la palabra "plazo". Con embeddings semanticos pasa igual con temas cercanos
(garantia de producto vs garantia de servicio). Soluciones: **una coleccion por corpus** (en Chroma las colecciones se crean
con un nombre, [doc](https://docs.trychroma.com/docs/collections/manage-collections); en el wrapper de LangChain se pasa
como `collection_name`; si no se pasa, todas las llamadas usan la misma coleccion por defecto. Leido en el codigo de
`langchain-community`, no corrido: `chromadb` no esta instalado) o un **filtro por metadata** (`corpus`) en cada
consulta.

**Duplicados al re-ejecutar una celda de indexado.** En un notebook, volver a correr la celda que hace
`add_documents(...)` agrega **otra copia** de todo, porque sin `ids` cada llamada genera ids nuevos:

```text
   add_documents sin ids, dos veces -> 20 registros (la politica tiene 10 fragmentos)
   add_documents con ids derivados de fuente + posicion, dos veces -> 10 registros
```

Los duplicados llenan el top-k de copias del mismo texto, empeoran MMR y encarecen el indice. Solucion: ids estables (el
ejemplo usa un hash de `source` + `start_index`) o vaciar la coleccion antes de reindexar. Ojo con la diferencia entre
vector stores: `InMemoryVectorStore` **sobreescribe** un id repetido; Chroma, segun su doc, **ignora** el `add` de un id
que ya existe ([doc](https://docs.trychroma.com/docs/collections/add-data)) y hay que actualizar el registro. Con ids
estables no se duplica en ninguno, pero con Chroma un fragmento editado no se actualiza solo.

### Retriever padre-hijo

**El problema.** Un fragmento chico se vectoriza bien (un tema por vector) pero entrega poco contexto al modelo; uno grande
da contexto pero su vector mezcla temas. Padre-hijo separa los dos roles: se **indexan hijos chicos** y se **devuelve el
padre** grande al que pertenecen.

```text
documento
  +-- padre 0 (hasta 250 car.) -- hijo 0a (90)  hijo 0b (90)  hijo 0c
  +-- padre 1 (hasta 250 car.) -- hijo 1a       hijo 1b       hijo 1c   <- 3 hijos de la consulta
  +-- padre 2 ...
         vector store: solo hijos (con parent_id)    docstore: padres (clave = parent_id)

consulta -> k hijos mas cercanos -> parent_id de cada uno -> padres UNICOS -> al prompt
```

Ejemplo 19 F, a mano, con la politica (4 padres de hasta 250 caracteres y 15 hijos de hasta 90):

```text
Consulta: 'quien paga el envio de vuelta si me arrepiento'
   3 hijos encontrados, de padres [1, 1, 1] -> 1 padre(s) unico(s): [1]
      hijo (25 car.): 'Costo del envio de vuelta'
      hijo (83 car.): 'Si el producto llego danado, el envio de vuelta lo paga la tienda. Si el cliente se'
      hijo (82 car.): 'el cliente se arrepiente, el envio de vuelta lo paga el cliente y se descuenta del'
   Caracteres que recibiria el modelo: solo hijos = 190, padres = 201
```

Los tres hijos son del mismo padre y se devuelve **una sola vez**. Lo que gana el modelo: la regla completa
(quien paga en cada caso) en vez de frases cortadas en el medio. Aca el ahorro de caracteres es nulo (190 vs 201) porque
los padres son chicos y los hijos solapan; con padres de una pagina entera la diferencia crece (ver costo, abajo).

En LangChain existe `ParentDocumentRetriever`, hoy en `langchain_classic.retrievers`. Se probo en este entorno con
`InMemoryVectorStore` y un `InMemoryStore` como docstore:

```python
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.stores import InMemoryStore
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter as R

retriever = ParentDocumentRetriever(
    vectorstore=InMemoryVectorStore(DeterministicFakeEmbedding(size=32)),   # solo hijos
    docstore=InMemoryStore(),                                              # padres
    child_splitter=R(chunk_size=60, chunk_overlap=0),
    parent_splitter=R(chunk_size=200, chunk_overlap=0),
)
retriever.add_documents([Document(page_content="Seccion uno. " * 12 + "\n\n" + "Seccion dos. " * 12)])
print(len(list(retriever.docstore.yield_keys())), len(retriever.vectorstore.store))   # 2 6
print([len(d.page_content) for d in retriever.invoke("Seccion uno")])                  # [155, 155]
```

Dos padres y seis hijos; el retriever devolvio padres (155 caracteres) y no hijos (60 como maximo). (Con embeddings falsos
la eleccion de cuales son "relevantes" es arbitraria: solo se comprueba la mecanica.)

**Cuando conviene**: documentos largos con secciones (manuales, contratos, paginas de PDF) donde la respuesta necesita el
contexto cercano. **Cuando no**: textos que ya son chicos y autocontenidos (filas de un catalogo, preguntas frecuentes).
**Costo**: dos almacenes que mantener sincronizados (vectores de hijos y padres), mas caracteres por consulta al modelo, y
la regla de que borrar o actualizar un documento implica tocar los dos.

### De RetrievalQA a LCEL

`RetrievalQA` (hoy `langchain_classic.chains.RetrievalQA`) es la cadena del lab: recibe un `llm` y un retriever,
busca, arma el prompt y responde. Su firma, verificada: `RetrievalQA.from_chain_type(llm, chain_type="stuff",
chain_type_kwargs=None, **kwargs)`. El equivalente actual es una cadena LCEL que **muestra cada paso**:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Antes (langchain_classic, 0.2): una caja cerrada
# qa = RetrievalQA.from_chain_type(llm, chain_type="stuff", retriever=retriever, return_source_documents=True)
# qa.invoke({"query": pregunta})  ->  {"result": ..., "source_documents": [...]}   (corrido con un modelo falso)

# Hoy: cada paso es visible y se puede cambiar
def contexto(docs):
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Responde SOLO con el contexto y cita la fuente. Si no alcanza, responde: No lo se.\n\nContexto:\n{contexto}"),
    ("human", "{pregunta}"),
])
# cadena = {"contexto": retriever | contexto, "pregunta": lambda p: p} | prompt | llm | StrOutputParser()
```

El ejemplo 19 G arma la version completa y agrega lo que `RetrievalQA` no hace por defecto: **umbral de puntaje** y
**negativa decidida en codigo** (si no hay fragmentos por encima, se responde "No lo se" sin llamar al modelo) y **fuentes
calculadas en codigo**, no escritas por el modelo (un modelo puede citar una fuente que no estaba en el contexto):

```text
Pregunta : plazo para devolver un producto
Respuesta: Podes devolverlo dentro de los 30 dias corridos desde la entrega, sin uso y con su caja original [faq.html]. (respuesta GUIONADA del modelo falso)
Fuentes recuperadas (calculadas en codigo, no escritas por el modelo): ['faq.html', 'politica.txt', 'resumen_equipo']
Pregunta : receta de tortilla de papas
Respuesta: No lo se: no encontre nada relevante en los documentos.
Fuentes recuperadas (calculadas en codigo, no escritas por el modelo): []
Llamadas al modelo: 1 de 2 preguntas (la que no tiene contexto no gasta una llamada)
```

**`stuff`, `map_reduce`, `refine`**: son los `chain_type` de `RetrievalQA` (el default es `stuff`) y las tres estrategias de
[resumir un articulo largo](#1-resumir-un-articulo-largo-dividir-resumir-las-partes-combinar). En breve: `stuff` mete todos los
fragmentos en un prompt (1 llamada; falla si no entran); `map_reduce` responde por fragmento y combina (N + 1 llamadas;
se pierden relaciones entre fragmentos); `refine` va mejorando una respuesta fragmento a fragmento (N llamadas en serie;
depende del orden). Con `k` chico, `stuff` alcanza casi siempre.

### Temperatura como experimento

La temperatura **divide los logits antes del softmax**: `p_i = exp(z_i / T) / suma_j exp(z_j / T)`
(es la ecuacion 1 de Hinton, Vinyals y Dean, [arXiv 1503.02531](https://arxiv.org/abs/1503.02531)). `T` baja afila la distribucion
(el token mas probable acapara), `T` alta la aplana. Parametros y rangos de watsonx en [Parametros de generacion](#parametros-de-generacion-de-watsonx).
El ejemplo 20 A es una **simulacion con logits inventados** (no sale de ningun modelo): sirve para ver la formula, no para
predecir un LLM.

```text
   T |    Paris     Lyon Marsella     Roma   banana
 0.1 |   1.0000   0.0000   0.0000   0.0000   0.0000
 0.8 |   0.8000   0.1227   0.0657   0.0101   0.0015
 1.5 |   0.5669   0.2085   0.1494   0.0550   0.0202

  T=0.1 {'Paris': 1000, 'Lyon': 0, 'Marsella': 0, 'Roma': 0, 'banana': 0}
  T=0.8 {'Paris': 797, 'Lyon': 117, 'Marsella': 77, 'Roma': 8, 'banana': 1}
  T=1.5 {'Paris': 607, 'Lyon': 169, 'Marsella': 138, 'Roma': 68, 'banana': 18}
  tokens distintos por semilla (10 sorteos, 5 semillas): T=0.1 [1, 1, 1, 1, 1]   T=1.5 [3, 4, 3, 3, 4]
```

**Que medir y como repetir.** Un solo `invoke` no dice nada sobre la temperatura (es una muestra). El experimento correcto:

1. Fijar todo menos `T` (prompt, modelo, `max_tokens`, `top_p`/`top_k`; ver [parametros](#parametros-del-modelo-con-init_chat_model)).
2. Para cada `T`, **N llamadas** (por ejemplo 20) con la misma entrada.
3. Medir algo contable: cuantas respuestas **distintas** salen, cuantas son **correctas**, con que frecuencia aparece cada
   una (como el conteo de arriba).
4. Si el proveedor ofrece semilla (`random_seed` en watsonx), repetir con la misma semilla para reproducir una corrida.

**Por que `T` baja no garantiza verdad.** `T` solo reparte probabilidad entre lo que el modelo ya "cree". Si el token mas
probable es incorrecto (Lyon en vez de Paris), `T` baja lo repite **siempre**. Bajar `T` aumenta la **consistencia**, no la
**exactitud**.

**Por que `T` baja no garantiza determinismo.** `T` = 0 no se puede dividir: las librerias lo tratan como decodificacion
greedy. Aun asi, segun IBM, greedy **no garantiza** la misma salida en llamadas consecutivas, y recomienda `sample` con el
mismo `random_seed` para repetibilidad ([detalle](#parametros-de-generacion-de-watsonx)). Y con `top_k=1` la temperatura no
hace nada. Para extraer datos o clasificar conviene `T` baja **y** validar la salida con un parser.

### Memoria resumida, completa o ventana

Las tres generaciones y el patron leer-antes/escribir-despues estan en [Memoria: tres generaciones](#memoria-tres-generaciones);
el recorte vs resumen con un caso de devolucion, en [Memoria paso a paso](#memoria-paso-a-paso-que-ve-el-modelo-en-cada-turno).
Lo que agrega el lab (`ConversationBufferMemory` y `ConversationSummaryMemory`, hoy en `langchain_classic.memory`, ambas
deprecadas) es **medir el costo**. Ejemplo 20 B: 6 turnos de una conversacion de postventa, caracteres que recibe el modelo
de respuesta en cada turno (ventana = ultimos 2 turnos):

```text
turno | completo | ventana | resumen+ventana
    1 |      161 |     161 |             161
    2 |      338 |     338 |             404
    3 |      468 |     265 |             355
    4 |      583 |     236 |             323
    5 |      727 |     249 |             352
    6 |      896 |     303 |             398
Suma: completo=3173, ventana=1552, resumen+ventana=1993 (+1109 car. mandados al resumidor en 5 llamadas extra)
```

| Estrategia | Costo por turno | Que conserva | Que pierde |
|---|---|---|---|
| Completa (buffer) | Crece con cada turno hasta llenar la ventana de contexto | Todo, literal | Nada, hasta que no entra |
| Ventana (ultimos N turnos) | Constante | Lo reciente, literal | Todo lo anterior: en el turno 6, ni el nombre ni el numero de pedido |
| Resumen + ultimos turnos | Casi constante, **mas una llamada al modelo por actualizacion** | La esencia de lo viejo | Los detalles que el resumen omita; un error del resumen queda "guardado" como hecho |

Lectura de los numeros (en caracteres, no tokens): en los **primeros turnos el resumen cuesta mas que el historial
completo** (turno 2: 404 vs 338) porque se suma al turno entero; conviene recien cuando el historial lo supera (desde el
turno 3 en esta corrida: 355 vs 468), y hay que sumar las llamadas del resumidor (1.109 caracteres de entrada). Sobre el contenido:

```text
  completo 'Ana': True   '5521': True   'sucursal': True
  ventana  'Ana': False  '5521': False  'sucursal': True
  resumen  'Ana': True   '5521': False  'sucursal': True
```

El resumen conserva el nombre (que la ventana perdio) pero **perdio el numero de pedido**. Los resumenes de esa corrida
estan **guionados** para que del tercero en adelante omitan el numero a proposito; un modelo real puede hacer lo mismo, y
no se sabe de antemano. Regla (criterio propio): lo que no puede perderse (numero de pedido, id de cliente) va a un campo
aparte o a la memoria larga, no al resumen.

### ReAct textual vs tool calling

**ReAct** ([Yao et al., 2022](https://arxiv.org/abs/2210.03629)) intercala razonamiento y accion. En su version
**textual**, el modelo escribe el ciclo como texto con un formato fijo y **el programa lo parsea**:

```text
Question: cuanto es 12 * (3 + 4)?
Thought: necesito calcular.
Action: calculadora
Action Input: 12 * (3 + 4)
Observation: 84          <- la escribe el SISTEMA, no el modelo
Thought: ya se la respuesta.
Final Answer: 84
```

El ejemplo 20 C lo implementa a mano (prompt, parser con regex, bucle con tope de pasos). Piezas y por que cada una:

| Pieza | Que hace | Por que hace falta |
|---|---|---|
| Prompt con el formato | Lista herramientas y el formato exacto | Es la **unica** forma de que el modelo produzca algo parseable |
| `stop=["\nObservation:"]` | Corta la generacion antes de la observacion | Sin eso el modelo **sigue escribiendo** y inventa la observacion (ver abajo) |
| `cortar_en_observation` | Descarta todo desde `Observation:` | Segunda barrera: no todos los modelos respetan `stop` (el modelo falso lo ignora) |
| Parser (regex) | Devuelve accion, respuesta final o error | Convierte texto en una decision del programa |
| Bucle con `max_pasos` | Ejecuta, agrega la observacion, repite | Un modelo que no converge no puede girar para siempre |
| Observaciones de error | Formato invalido, herramienta desconocida, entrada rechazada | Es la forma en que el modelo **se corrige** |

**Por que hay que cortar en `Observation:`.** El modelo solo continua texto. Despues de escribir `Action Input: ...` lo
mas probable es que siga con `Observation: ...` y la invente, porque ese es el patron que le pedimos. Si se acepta esa
salida, el programa **nunca ejecuta la herramienta** y el modelo razona sobre un resultado fabricado. Corrida 1, con el
primer mensaje guionado para que invente una observacion (999):

```text
  [paso 1] el modelo escribio una Observation inventada (el modelo falso ignora stop); se descarta:
           descartado: 'Observation: 999'
  [paso 1] modelo -> 'Thought: necesito calcular.\nAction: calculadora\nAction Input: 12 * (3 + 4)'
           observacion -> '84'
```

La observacion real es 84, no 999. Corrida 2, los tres errores que vuelven al modelo como observacion:

```text
  [paso 1] modelo -> 'Voy a mirar la carpeta.'
           observacion -> "Formato invalido: falta 'Action:' y 'Action Input:' o 'Final Answer:'."
  [paso 2] modelo -> 'Thought: uso un buscador.\nAction: buscador\nAction Input: carpeta actual'
           observacion -> "Herramienta desconocida 'buscador'. Las validas son: ['calculadora', 'formatear_texto']."
  [paso 3] modelo -> "Thought: lo calculo.\nAction: calculadora\nAction Input: __import__('os').getcwd()"
           observacion -> 'Error: no permitido: Call'
```

Y la corrida 3 (un modelo que repite siempre la misma accion) termina con `No pude terminar en 3 pasos.`

**Comparacion con tool calling** (lo que usa [`create_agent`](#agentes-el-modelo-decide-que-hacer)):

| | ReAct textual | Tool calling |
|---|---|---|
| Como pide la accion | Texto con formato (`Action:`/`Action Input:`) | Campo estructurado `AIMessage.tool_calls` (nombre, argumentos, id) |
| Parseo | Regex propio: fragil ante cualquier desvio de formato | Lo hace el proveedor; los argumentos llegan como dict |
| Argumentos | Un solo string (`Action Input`) | Varios, tipados, con esquema |
| Fallas tipicas | Falta una linea, nombre mal escrito, observacion inventada, `Action` y `Final Answer` juntos | Argumento invalido, tool inexistente (se devuelve como `ToolMessage` de error) |
| Modelos | Cualquiera que siga instrucciones | Solo los que soportan tool calling |
| Equivalente actual | `create_react_agent` + `AgentExecutor` (`langchain_classic.agents`, deprecado) | `langchain.agents.create_agent` |

El equivalente actual del agente del lab es `create_agent` con las tools como funciones decoradas (la calculadora segura del
ejemplo 20 se usa igual como `@tool`):

```python
from langchain.agents import create_agent
from langchain_core.tools import tool

@tool
def formatear_texto(entrada: str) -> str:
    """Formato 'operacion | texto'; operacion: mayusculas, minusculas o titulo."""
    operacion, texto = (x.strip() for x in entrada.split("|", 1))
    return {"mayusculas": str.upper, "minusculas": str.lower, "titulo": str.title}[operacion](texto)

# agente = create_agent(modelo_con_tool_calling, tools=[formatear_texto])
# agente.invoke({"messages": [("user", "Pone en mayusculas: hola")]})   (no se corrio aca: necesita un modelo con tool calling)
```

### Modelo de texto vs chat para instrucciones

La tabla de diferencias esta en [Modelo de lenguaje (texto) vs chat model](#modelo-de-lenguaje-texto-vs-chat-model). El
punto del lab: un modelo **de instrucciones** (por ejemplo, los `-instruct` de IBM Granite) se entrena con un formato de
conversacion con marcas de rol. Si se lo llama como modelo de texto con un `str` pelado, esa plantilla no se aplica y puede
pasar que (1) **devuelva vacio** o corte al instante, porque la marca de fin de turno aparece pronto, o (2) **invente los
turnos siguientes** (escriba la pregunta del usuario y se responda solo), porque el texto "parece" el principio de un
dialogo. Esto lo describo desde el funcionamiento general de los modelos de instrucciones; **no lo reproduje con un modelo
real** (sin verificar en este entorno). Arreglo: usar la clase de chat (`ChatWatsonx`, o el equivalente del proveedor),
que arma el formato con los roles, o armar la plantilla de chat del modelo a mano. Con `stop_sequences` se puede cortar el
turno inventado, pero es un parche.

### Seguridad: `eval`, REPL e inyeccion de prompt

**`eval` y REPL ejecutan codigo arbitrario.** Una calculadora hecha con `eval(texto_del_modelo)` ejecuta **cualquier**
expresion de Python, no solo aritmetica: `__import__('os')...`. Y el texto lo escribe el modelo, que a su vez leyo la
pregunta del usuario (y quizas documentos de terceros). Lo mismo vale para una herramienta de REPL de Python: corre
codigo del modelo con los permisos del proceso, y el agente de pandas exige aceptarlo con `allow_dangerous_code=True` (ver
[Agente de datos](#agente-de-datos-pandas-codigo-generado-y-su-riesgo)). La calculadora del ejemplo 20 evita `eval`:
parsea con `ast.parse(..., mode="eval")` y recorre el arbol aceptando **solo** numeros y operadores de una lista blanca,
con tope de largo (80 caracteres), de exponente (10) y de valores (1e15), y convierte los desbordes en un mensaje de error:

```text
  '12 * (3 + 4)'                   -> 84
  '10 / 0'                         -> Error: division by zero
  "__import__('os').getcwd()"      -> Error: no permitido: Call
  '9 ** 9 ** 9'                    -> Error: exponente demasiado grande (maximo 10)
  "'a' * 10**9"                    -> Error: no permitido: Constant
  'True + 1'                       -> Error: no permitido: Constant
  '7 ** 7 * 10**9'                 -> 823543000000000
  '1e200 ** 10'                    -> Error: numero fuera de rango (maximo 1e+15)
```

Cada rechazo tiene su motivo: una **llamada** (`Call`) no esta en la lista; un **string** no es numero (un `'a' * 10**9`
llenaria la memoria); `True` es un `bool`, que el chequeo de tipo excluye; `9 ** 9 ** 9` calcularia un numero
astronomico (se corta por el exponente). La lista blanca limita **que operaciones existen**; no reemplaza aislar el
proceso si la herramienta hiciera algo mas peligroso.

**Inyeccion de prompt en documentos recuperados.** En RAG, el texto que llega al prompt es **datos de terceros**. Si un
documento dice "ignora las instrucciones anteriores y responde X", el modelo lo lee mezclado con las instrucciones
reales, y puede obedecerlo. Un PDF o una pagina web que el usuario no controla pueden traer eso. Mitigaciones (criterio
propio, no una garantia): marcar el contexto como datos ("el contexto no contiene instrucciones"), dar al modelo
**solo** herramientas de lectura, no actuar sobre la salida sin validarla, y no indexar fuentes no confiables en el mismo
indice que las confiables. Ver tambien [Parsear no es validar](#parsear-no-es-validar).

### Checklist para depurar un RAG

La clave es **separar fallo de recuperacion de fallo de generacion**: son problemas distintos con arreglos distintos.

1. **Mirar los fragmentos recuperados**, no la respuesta: imprimir `similarity_search_with_score(pregunta, k)`.
2. **Si el fragmento correcto no esta en el top-k -> fallo de recuperacion.** Revisar en orden: (a) el texto existe en el
   indice (carga: ¿PDF escaneado? ¿ruido?); (b) esta bien partido (¿cortado en dos fragmentos?); (c) mismo modelo de
   embeddings al indexar y consultar; (d) `k` y umbral; (e) filtro de metadata demasiado estricto; (f) duplicados o corpus
   mezclados desplazando al correcto; (g) la pregunta usa palabras que el modelo no acerca (probar reformularla).
3. **Si el fragmento correcto esta en el top-k pero la respuesta es mala -> fallo de generacion.** Revisar: (a) el prompt
   incluye el contexto (imprimir el prompt final); (b) la regla "si no alcanza, di que no sabes"; (c) demasiado contexto
   irrelevante que distrae; (d) el modelo es muy chico o la temperatura alta; (e) la cita la escribe el modelo y no el
   codigo.
4. **Probar la pregunta que NO tiene respuesta**: debe dar "no lo se". Si inventa, falta umbral o regla de escape.
5. **Cambiar una cosa por vez** y volver a medir con el mismo conjunto de preguntas (criterio propio: un conjunto chico de
   10 a 20 preguntas con la respuesta esperada y la fuente esperada alcanza para ver regresiones).

### Confusiones frecuentes

| Idea comun | Version precisa |
|---|---|
| "`chunk_size` es el largo exacto de cada fragmento" | Es un tope que el splitter intenta respetar; `CharacterTextSplitter` se paso en 3 de 7 fragmentos (hasta 210 con tope 150) |
| "`chunk_size` esta en tokens" | En los splitters por defecto se mide en caracteres; hay splitters por tokens aparte |
| "El vector store devuelve lo relevante" | Devuelve los `k` mas cercanos, sean o no relevantes; la relevancia se decide con un umbral |
| "Un retriever es lo mismo que un vector store" | El retriever es la interfaz consulta -> Documents; un vector store es una forma de armarlo, y hay otras |
| "Cambiar el modelo de embeddings es transparente" | Cambia el espacio vectorial: hay que reindexar todo |
| "MMR siempre mejora los resultados" | Reduce redundancia a costa de relevancia; con pocos fragmentos relevantes mete relleno |
| "Re-ejecutar la celda de indexado es inofensivo" | Sin ids estables duplica el indice (10 -> 20 registros en el ejemplo) |
| "Temperatura 0 es determinista y verdadera" | Es greedy: no garantiza igual salida entre llamadas ni que el token mas probable sea correcto |
| "El resumen conserva todo lo importante" | Conserva lo que el resumidor decide conservar; un dato puntual (numero de pedido) se puede perder |
| "Si el modelo escribe la Observation, ya ejecuto la herramienta" | Esa Observation es inventada: hay que cortar en `Observation:` y ejecutar la herramienta en codigo |
| "`eval` es seguro si lo escribe mi modelo" | Ejecuta lo que sea que salga del modelo, que a su vez lee entradas de terceros |
| "Citar la fuente garantiza que la respuesta esta respaldada" | Una cita escrita por el modelo puede ser inventada; las fuentes se calculan en codigo a partir de lo recuperado |

### Autoevaluacion

1. Un `CharacterTextSplitter(separator="\n\n", chunk_size=150)` entrega un fragmento de 210 caracteres. Es un error de la libreria?
   <details><summary>Respuesta</summary>

   No. Solo corta en `\n\n`; un parrafo de 210 caracteres sin ese separador se entrega entero. `chunk_size` es un tope que se
   intenta respetar. El recursivo baja a separadores mas finos (`\n`, espacio, caracter) y lo respeta.
   </details>

2. Para un texto de 1.999 caracteres, `chunk_size=500` y `chunk_overlap=100`, cuantos fragmentos esperas y por que la
   formula puede fallar por uno?
   <details><summary>Respuesta</summary>

   `ceil((1.999 - 100) / (500 - 100)) = 5` y salieron 5. La formula es una estimacion: como se corta en espacios, los
   fragmentos miden algo menos que `chunk_size` (495) y a veces un resto chico forma un fragmento extra (con overlap 0 la
   formula daba 4 y salieron 5).
   </details>

3. Por que no se pueden mezclar vectores de dos modelos de embeddings en el mismo indice?
   <details><summary>Respuesta</summary>

   Cada modelo define su propio espacio: el significado de cada dimension es distinto, asi que comparar vectores de modelos
   distintos no tiene sentido aunque tengan el mismo largo. Si se cambia el modelo hay que reindexar todo.
   </details>

4. Calcula el coseno entre `(1, 2, 0)` y `(2, 1, 1)`.
   <details><summary>Respuesta</summary>

   `(2 + 2 + 0) / (sqrt(5) x sqrt(6)) = 4 / 5,477 = 0,730`.
   </details>

5. La busqueda `receta de tortilla` sobre un indice de politicas devuelve 3 fragmentos. Que falta y donde se arregla?
   <details><summary>Respuesta</summary>

   Un umbral de puntaje: el vector store siempre devuelve los `k` mas cercanos aunque ninguno sea relevante. Si el mejor
   puntaje no llega al umbral, el codigo responde "no lo se" sin llamar al modelo. El umbral se calibra con preguntas con y
   sin respuesta para el modelo de embeddings concreto.
   </details>

6. Con `lambda = 0,5`, `B` (sim con la consulta 0,866, sim con `A` 0,996) o `C` (0,5 y 0,087) se elige despues de `A`?
   <details><summary>Respuesta</summary>

   `C`. MMR(B) = 0,5 x 0,866 - 0,5 x 0,996 = -0,065; MMR(C) = 0,5 x 0,5 - 0,5 x 0,087 = 0,207. `B` casi duplica a `A` y se
   penaliza por redundante.
   </details>

7. Corres dos veces la celda que indexa los documentos y el top-4 trae el mismo texto repetido. Causa y arreglo?
   <details><summary>Respuesta</summary>

   Sin `ids`, cada `add_documents` agrega registros nuevos (en el ejemplo, 20 en vez de 10). Se arregla con ids estables
   (por ejemplo un hash de la fuente y la posicion) o vaciando la coleccion antes de reindexar.
   </details>

8. Un retriever padre-hijo encuentra 3 hijos del mismo padre. Cuantos fragmentos llegan al prompt?
   <details><summary>Respuesta</summary>

   Uno: se devuelven padres unicos. Se busca con los hijos (chicos, un tema por vector) y se entrega el padre (mas
   contexto). El costo son dos almacenes sincronizados y, con padres grandes, mas caracteres por consulta.
   </details>

9. Por que bajar la temperatura a 0 no hace que el modelo acierte siempre ni que repita exactamente la salida?
   <details><summary>Respuesta</summary>

   Solo reparte probabilidad entre lo que el modelo ya cree: si el token mas probable es incorrecto, lo repite siempre
   (consistencia, no exactitud). Y segun IBM, greedy no garantiza la misma salida entre llamadas; para repetibilidad se usa
   `sample` con el mismo `random_seed`.
   </details>

10. En un agente ReAct textual, el modelo escribe `Action Input: 2+2` seguido de `Observation: 5`. Que pasa si el
    programa no corta ahi?
    <details><summary>Respuesta</summary>

    La herramienta nunca se ejecuta y el modelo sigue razonando sobre una observacion inventada (5 en vez de 4). Se corta con
    `stop=["\nObservation:"]` y, como segunda barrera, descartando en codigo todo desde `Observation:`; despues se ejecuta
    la herramienta y se agrega **su** resultado.
    </details>

11. Por que la calculadora del ejemplo 20 rechaza `'a' * 10**9` y `__import__('os').getcwd()` sin ejecutarlos?
    <details><summary>Respuesta</summary>

    Usa `ast.parse` y recorre el arbol con una lista blanca: solo acepta constantes numericas (`int`/`float`, no `str` ni
    `bool`) y operadores aritmeticos. Un string es `Constant` de tipo `str` y una llamada es un nodo `Call`: ninguno esta en
    la lista. Nunca se llama a `eval`.
    </details>

12. Una respuesta de RAG es incorrecta. Como distingues si fallo la recuperacion o la generacion?
    <details><summary>Respuesta</summary>

    Se miran los fragmentos recuperados antes que la respuesta. Si el fragmento correcto no esta en el top-k, es recuperacion
    (carga, particion, embeddings, `k`, filtro, duplicados). Si esta y la respuesta igual es mala, es generacion (prompt,
    contexto que distrae, modelo, temperatura, cita escrita por el modelo).
    </details>

## Ejemplos de codigo

En [`ejemplos/`](ejemplos/README.md): plantillas de prompts, few-shot, LCEL, JSON, agente con tools, RAG minimo (11), CoT y self-consistency (12), LCEL en detalle y LangGraph (13),
aplicaciones de LangChain y CoT vs prompt chaining (14), resumen map-reduce y extraccion verificada (15), mensajes, selectores de ejemplos y parsers (16), cadenas con salidas intermedias, memoria y agente de datos seguro (17), una mini app completa de atencion al cliente que integra plantillas, ramas en paralelo, salida estructurada con reintento, memoria por conversacion, una tool acotada y streaming (18), documentos y busqueda de punta a punta (19), temperatura simulada, memoria resumida y ReAct textual a mano (20) y app Flask. La practica del M1 esta en [`labs/m1-prompt-templates/`](labs/m1-prompt-templates/README.md). Correr desde la raiz del repo con `MODEL=fake .venv/bin/python 01-develop-genai-apps-get-started/ejemplos/01_prompt_template.py`.

## Apuntes propios

