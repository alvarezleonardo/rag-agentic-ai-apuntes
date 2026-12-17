"""19 - Documentos y busqueda: cargar, partir, vectorizar, guardar, recuperar y responder.

Docs oficiales:
- Retrieval y RAG: https://docs.langchain.com/oss/python/langchain/retrieval
- Tutorial de busqueda semantica (loaders, splitters, vector stores): https://docs.langchain.com/oss/python/langchain/knowledge-base
- Document: https://reference.langchain.com/python/langchain-core/documents/base/Document
- CharacterTextSplitter: https://reference.langchain.com/python/langchain-text-splitters/character/CharacterTextSplitter
- RecursiveCharacterTextSplitter: https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter
- Embeddings (interfaz base): https://reference.langchain.com/python/langchain-core/embeddings/embeddings/Embeddings
- InMemoryVectorStore: https://reference.langchain.com/python/langchain-core/vectorstores/in_memory/InMemoryVectorStore
- OllamaEmbeddings: https://docs.langchain.com/oss/python/integrations/text_embedding/ollama
- Chroma (colecciones por nombre): https://docs.trychroma.com/docs/collections/manage-collections
- Chroma (add con un id existente se ignora): https://docs.trychroma.com/docs/collections/add-data
- MMR (Carbonell y Goldstein, 1998): https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf
- RAG (paper original, Lewis et al. 2020): https://arxiv.org/abs/2005.11401

Siete partes, todas sin red con MODEL=fake y sin paquetes fuera de requirements.txt:
  A) Cargar: txt, csv y html propios (archivos temporales) a Document con metadata util.
  B) Partir: CharacterTextSplitter vs RecursiveCharacterTextSplitter con la misma entrada.
  C) Embeddings lexicos propios (bolsa de palabras con hash estable): explicables, pero sin sinonimos.
  D) InMemoryVectorStore: puntajes, filtro por metadata, MMR vs similitud, umbral de puntaje.
  E) Dos corpus: mezclados en un indice y en indices separados; y duplicados al re-indexar.
  F) Padre-hijo a mano: se busca con fragmentos chicos y se entrega el fragmento grande.
  G) RAG en LCEL (reemplazo de RetrievalQA) con fuentes y negativa cuando no hay contexto.

Que NO usa a proposito: PyPDFLoader (pide pypdf), WebBaseLoader (pide bs4 y red) y Chroma (pide chromadb); no estan
en requirements.txt. Los loaders de langchain-community ademas emiten un aviso de deprecacion al importarse
("langchain-community is being sunset"), asi que aca se escriben loaders minimos con la biblioteca estandar que
producen el mismo objeto (Document).

Variables de entorno:
  MODEL        igual que en modelo.py ("fake" = sin red ni claves).
  EMBEDDINGS   modelo de embeddings de Ollama (default "nomic-embed-text"). Solo si MODEL != fake; en ese caso la
               parte C usa OllamaEmbeddings y los numeros de las partes D a G cambian (y los umbrales hay que recalibrarlos).

OJO: los embeddings lexicos de la parte C comparan PALABRAS, no significados. Con MODEL=fake las respuestas del
modelo estan guionadas: se ve la mecanica, no la calidad del modelo.
"""
import hashlib
import logging
import math
import os
import re
import tempfile
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

from modelo import obtener_modelo

ES_FAKE = os.getenv("MODEL", "ollama:llama3.2") == "fake"

# CharacterTextSplitter avisa por logging cuando un fragmento se pasa de chunk_size. Lo medimos nosotros (parte B),
# asi que se silencia el aviso para que la salida sea la misma en todas las corridas.
logging.getLogger("langchain_text_splitters.base").setLevel(logging.ERROR)

# --- Contenido de los archivos de ejemplo (ficticio, escrito para este ejemplo) ---------------
POLITICA_TXT = """Plazo de devolucion

El cliente puede devolver un producto dentro de los 30 dias corridos desde la entrega. El producto debe estar sin uso y con su caja original. Pasado ese plazo no se aceptan devoluciones, salvo falla de fabrica.

Costo del envio de vuelta

Si el producto llego danado, el envio de vuelta lo paga la tienda. Si el cliente se arrepiente, el envio de vuelta lo paga el cliente y se descuenta del reembolso.

Reembolso

El reembolso se acredita en el mismo medio de pago, entre 5 y 10 dias habiles despues de que la tienda recibe el producto. Si se pago con transferencia, se devuelve a la misma cuenta.

Cambios

Un cambio de talle o de color se gestiona sin costo una sola vez por pedido, sujeto a stock.
"""

CATALOGO_CSV = """producto,categoria,precio,garantia_meses,descripcion
Cafetera Arabica,cocina,89000,12,Cafetera de filtro para 12 tazas con jarra de vidrio
Molinillo Manual,cocina,24000,6,Molinillo de cafe con muelas de ceramica y regulacion de molienda
Termo Acero 1L,outdoor,31000,24,Termo de acero inoxidable que mantiene el calor 12 horas
Mochila Trekking 40L,outdoor,67000,12,Mochila con cubre lluvia y soporte lumbar para caminatas largas
"""

FAQ_HTML = """<html><head><title>Ayuda</title><style>.x{color:red}</style></head><body>
<nav><a href="/">Inicio</a> <a href="/ofertas">Ofertas</a> <a href="/contacto">Contacto</a></nav>
<script>var rastreo = "no es contenido";</script>
<main>
<h2>Puedo devolver un producto?</h2>
<p>Si. Podes devolver un producto dentro de los 30 dias corridos desde la entrega, sin uso y con su caja original.</p>
<h2>Cuanto tarda el reembolso?</h2>
<p>Entre 5 y 10 dias habiles despues de que recibimos el producto, en el mismo medio de pago.</p>
<h2>Hacen envios al exterior?</h2>
<p>Por ahora solo enviamos dentro del pais. Los envios a otras provincias demoran de 3 a 7 dias habiles.</p>
</main>
<footer>Copyright Tienda Ejemplo. Todos los derechos reservados. Terminos y condiciones.</footer>
</body></html>
"""

MANUAL_CAFETERA = [
    "Garantia de la cafetera: 12 meses contra defectos de fabricacion del motor y de la bomba. No cubre golpes ni sarro.",
    "Plazo de descalcificacion: cada 60 dias de uso se debe correr el ciclo de limpieza con vinagre blanco diluido.",
    "Para preparar cafe, colocar el filtro, medir una cucharada rasa por taza y llenar el deposito con agua fria.",
]


# --- Loaders minimos con la biblioteca estandar ----------------------------------------------
def cargar_txt(ruta: Path) -> list[Document]:
    """Un Document por archivo (como TextLoader). La metadata dice de donde salio."""
    texto = ruta.read_text(encoding="utf-8")
    return [Document(page_content=texto, metadata={"source": ruta.name, "tipo": "txt"})]


def cargar_csv(ruta: Path) -> list[Document]:
    """Un Document por fila (como CSVLoader): 'columna: valor' por linea, y el numero de fila en la metadata."""
    import csv

    docs = []
    with ruta.open(encoding="utf-8", newline="") as f:
        for n, fila in enumerate(csv.DictReader(f)):
            texto = "\n".join(f"{col}: {val}" for col, val in fila.items())
            docs.append(
                Document(
                    page_content=texto,
                    metadata={"source": ruta.name, "tipo": "csv", "fila": n, "producto": fila["producto"]},
                )
            )
    return docs


class _ExtractorHTML(HTMLParser):
    """Se queda con h2 y p de <main>; ignora nav, script, style y footer (el ruido de una pagina web)."""

    IGNORAR = {"nav", "script", "style", "footer", "head"}

    def __init__(self):
        super().__init__()
        self.secciones: list[dict] = []
        self._pila: list[str] = []
        self._buffer: list[str] = []
        self._etiqueta_texto = None

    def handle_starttag(self, tag, attrs):
        self._pila.append(tag)
        if tag in ("h2", "p") and not self._ignorado():
            self._etiqueta_texto = tag
            self._buffer = []

    def handle_endtag(self, tag):
        if tag in ("h2", "p") and self._etiqueta_texto == tag:
            texto = " ".join("".join(self._buffer).split())
            if tag == "h2":
                self.secciones.append({"titulo": texto, "texto": []})
            elif self.secciones:
                self.secciones[-1]["texto"].append(texto)
            self._etiqueta_texto = None
        if tag in self._pila:
            while self._pila and self._pila.pop() != tag:
                pass

    def handle_data(self, data):
        if self._etiqueta_texto and not self._ignorado():
            self._buffer.append(data)

    def _ignorado(self) -> bool:
        return any(t in self.IGNORAR for t in self._pila)


def cargar_html(ruta: Path) -> list[Document]:
    """Un Document por seccion (h2 + sus parrafos). El menu, el script y el footer no entran."""
    extractor = _ExtractorHTML()
    extractor.feed(ruta.read_text(encoding="utf-8"))
    return [
        Document(
            page_content=s["titulo"] + "\n" + " ".join(s["texto"]),
            metadata={"source": ruta.name, "tipo": "html", "seccion": s["titulo"]},
        )
        for s in extractor.secciones
    ]


# =====================================================================================
# A) Cargar
# =====================================================================================
print("=== A) Cargar: archivos -> Document con metadata ===")
with tempfile.TemporaryDirectory() as carpeta:
    base = Path(carpeta)
    (base / "politica.txt").write_text(POLITICA_TXT, encoding="utf-8")
    (base / "catalogo.csv").write_text(CATALOGO_CSV, encoding="utf-8")
    (base / "faq.html").write_text(FAQ_HTML, encoding="utf-8")
    docs_txt = cargar_txt(base / "politica.txt")
    docs_csv = cargar_csv(base / "catalogo.csv")
    docs_html = cargar_html(base / "faq.html")

for etiqueta, lote in [("txt", docs_txt), ("csv", docs_csv), ("html", docs_html)]:
    print(f"{etiqueta}: {len(lote)} Document(s)")
    for d in lote[:2]:
        print(f"    {len(d.page_content):4d} car. metadata={d.metadata}")
texto_html = " ".join(d.page_content for d in docs_html)
print("Ruido que NO entro del html (nav/script/footer):",
      [p for p in ("Inicio", "Ofertas", "rastreo", "Copyright") if p in texto_html] or "ninguno")
print("Metadata util: source (de donde sale, para citar), fila o seccion (donde dentro del archivo) y tipo (para filtrar).")
print("Sin 'source' no se puede citar; sin 'fila'/'seccion' no se puede volver al lugar exacto.")

# =====================================================================================
# B) Partir
# =====================================================================================
print("\n=== B) Partir: CharacterTextSplitter vs RecursiveCharacterTextSplitter ===")
LIMITE = 150


def estadisticas(nombre: str, fragmentos: list[Document], limite: int) -> None:
    largos = [len(f.page_content) for f in fragmentos]
    pasados = sum(1 for x in largos if x > limite)
    print(
        f"  {nombre:<30} fragmentos={len(largos):2d} min={min(largos):3d} prom={sum(largos) / len(largos):5.1f} "
        f"max={max(largos):3d} superan {limite}: {pasados}"
    )


char = CharacterTextSplitter(separator="\n\n", chunk_size=LIMITE, chunk_overlap=0, add_start_index=True)
recu = RecursiveCharacterTextSplitter(chunk_size=LIMITE, chunk_overlap=0, add_start_index=True)
f_char = char.split_documents(docs_txt)
f_recu = recu.split_documents(docs_txt)
print(f"Misma entrada: politica.txt ({len(docs_txt[0].page_content)} caracteres), chunk_size={LIMITE}, overlap=0")
estadisticas("CharacterTextSplitter", f_char, LIMITE)
estadisticas("RecursiveCharacterTextSplitter", f_recu, LIMITE)
mayor = max(f_char, key=lambda f: len(f.page_content))
print(f"  El fragmento mas largo de CharacterTextSplitter ({len(mayor.page_content)} car.) arranca en: "
      f"{mayor.page_content[:50]!r}")
print("  Motivo: solo corta en '\\n\\n'; un parrafo mas largo que chunk_size se entrega entero (chunk_size es un TOPE")
print("  que el splitter intenta respetar, no una garantia). El recursivo baja a '\\n', ' ' y '' hasta cumplir.")

print("\nSolapamiento (chunk_overlap) con el recursivo, chunk_size=120, overlap=30:")
recu_ov = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=30, add_start_index=True)
f_ov = recu_ov.split_documents(docs_txt)
pares_ov = list(zip(f_ov, f_ov[1:]))
compartidos = []
for a, b in pares_ov:
    fin_a = a.metadata["start_index"] + len(a.page_content)
    compartidos.append(max(0, fin_a - b.metadata["start_index"]))
for (a, b), comun in list(zip(pares_ov, compartidos))[:3]:
    print(f"  [{a.metadata['start_index']:3d}-{a.metadata['start_index'] + len(a.page_content):3d}] -> "
          f"[{b.metadata['start_index']:3d}-{b.metadata['start_index'] + len(b.page_content):3d}]  caracteres compartidos: {comun}")
print(f"  {sum(1 for c in compartidos if c)} de {len(compartidos)} pares consecutivos comparten texto "
      f"(el maximo posible es 30; solo se solapa cuando el corte cae dentro de un parrafo)")
print("  El solapamiento repite el final de un fragmento al principio del siguiente: una frase corta que cae en el borde")
print("  queda entera en alguno de los dos si entra en el solapamiento. Cuesta indice mas grande y resultados casi repetidos (parte D).")

print("\nLa metadata se hereda y add_start_index agrega la posicion:")
print("  ", f_ov[3].metadata)
assert docs_txt[0].page_content[f_ov[3].metadata["start_index"]:].startswith(f_ov[3].page_content)
print("  (comprobado: el texto original en start_index empieza con el fragmento)")

# =====================================================================================
# C) Embeddings lexicos propios
# =====================================================================================
print("\n=== C) Embeddings ===")
STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "de", "del", "en", "y", "o", "a", "al", "con", "sin", "por", "para", "que",
    "se", "es", "si", "lo", "su", "sus", "mi", "me", "te", "como", "cual", "cuanto", "cuanta", "hay", "puedo", "ya",
    "este", "esta", "ese", "esa", "no", "mas", "pero", "son", "ser",
}


def tokenizar(texto: str) -> list[str]:
    """minusculas, sin tildes, solo letras y numeros, sin palabras vacias."""
    sin_tildes = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()
    return [t for t in re.findall(r"[a-z0-9]+", sin_tildes) if t not in STOPWORDS and len(t) > 1]


class EmbeddingsLexicos(Embeddings):
    """Bolsa de palabras con hash ESTABLE y norma 1. Sirve para ver la mecanica sin red.

    - hashlib.sha256 en vez de hash(): hash() de un str cambia entre procesos (PYTHONHASHSEED), asi que la
      salida cambiaria en cada corrida.
    - Cada palabra cae en una de `dim` posiciones (colisiones posibles, pocas con dim=512 y un vocabulario chico).
    - Normalizado a norma 1: el producto punto entre dos vectores ya ES el coseno.
    - NO entiende significado: "devolver" y "reembolso" son dos posiciones sin relacion, y "devolver" no coincide
      con "devolucion". Un modelo de embeddings real si acerca esos textos.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vector(self, texto: str) -> list[float]:
        v = [0.0] * self.dim
        for t in tokenizar(texto):
            v[int(hashlib.sha256(t.encode()).hexdigest()[:8], 16) % self.dim] += 1.0
        norma = math.sqrt(sum(x * x for x in v))
        return [x / norma for x in v] if norma else v

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


if ES_FAKE:
    embeddings = EmbeddingsLexicos()
    print("AVISO: MODEL=fake -> embeddings LEXICOS propios (palabras en comun), no semanticos.")
else:
    from langchain_ollama import OllamaEmbeddings

    embeddings = OllamaEmbeddings(model=os.getenv("EMBEDDINGS", "nomic-embed-text"))
    print("Embeddings reales de Ollama: los numeros de abajo cambian y los umbrales hay que recalibrarlos.")

# Un chunk bien chico por seccion para que los puntajes se puedan seguir a mano.
indice_chico = InMemoryVectorStore(embeddings)
indice_chico.add_documents([
    Document(page_content="reembolso en 10 dias habiles", metadata={"source": "a"}),
    Document(page_content="plazo de devolucion 30 dias", metadata={"source": "b"}),
])
print("Con 2 documentos y la consulta 'plazo de devolucion':")
for d, p in indice_chico.similarity_search_with_score("plazo de devolucion", k=2):
    print(f"   {p:.3f}  {d.page_content}")
if ES_FAKE:
    print("Cuenta a mano: la consulta queda {plazo, devolucion} (2 palabras) y el doc b {plazo, devolucion, 30, dias} (4).")
    print("Comparten 2: cos = 2 / (sqrt(2) * sqrt(4)) = 0.707. El doc a no comparte ninguna palabra: 0.")

print("\nLimite del metodo lexico: consulta con sinonimos")
indice_pol = InMemoryVectorStore.from_documents(f_recu, embeddings)
for consulta in ["plazo de devolucion", "puedo regresar lo que compre"]:
    res = indice_pol.similarity_search_with_score(consulta, k=1)
    d, p = res[0]
    print(f"   {consulta!r:<42} mejor puntaje {p:.3f}  -> {d.page_content[:48]!r}")
if ES_FAKE:
    print("   La segunda consulta quiere decir lo mismo pero no comparte palabras: puntaje ~0 y el 'mejor' fragmento es")
    print("   arbitrario. Un embedding semantico real la acerca a 'plazo de devolucion'.")

# =====================================================================================
# D) Vector store: puntajes, filtro, MMR, umbral
# =====================================================================================
print("\n=== D) InMemoryVectorStore ===")
# Corpus con fragmentos casi duplicados (misma regla escrita en tres lugares, como pasa en la vida real)
f_d = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=0, add_start_index=True).split_documents(docs_txt)
corpus_d = f_d + docs_html + docs_csv + [
    Document(
        page_content="Recordatorio por mail: podes devolver el producto dentro de los 30 dias corridos desde la entrega, sin uso y con su caja.",
        metadata={"source": "mail_post_compra", "tipo": "txt"},
    ),
    Document(
        page_content="Resumen para el equipo: el plazo para devolver un producto es de 30 dias corridos desde la entrega.",
        metadata={"source": "resumen_equipo", "tipo": "txt"},
    ),
]
tienda = InMemoryVectorStore.from_documents(corpus_d, embeddings)
print(f"Indice con {len(corpus_d)} fragmentos de {len({d.metadata['source'] for d in corpus_d})} fuentes.")

PREG = "plazo para devolver un producto"
print(f"\nsimilarity_search_with_score({PREG!r}, k=4)")
for d, p in tienda.similarity_search_with_score(PREG, k=4):
    print(f"   {p:.3f} [{d.metadata['source']}] {d.page_content[:60]!r}")

print("\nCon filtro por metadata (solo tipo == 'html'): el filtro es una funcion sobre el Document")
for d, p in tienda.similarity_search_with_score(PREG, k=2, filter=lambda doc: doc.metadata.get("tipo") == "html"):
    print(f"   {p:.3f} [{d.metadata['source']}] {d.page_content[:60]!r}")

print("\nSimilitud vs MMR (k=3): la similitud devuelve la misma regla repetida; MMR resta redundancia")
print("   similitud:")
for d in tienda.similarity_search(PREG, k=3):
    print(f"      [{d.metadata['source']}] {d.page_content[:60]!r}")
print("   MMR (fetch_k=8, lambda_mult=0.5):")
for d in tienda.max_marginal_relevance_search(PREG, k=3, fetch_k=8, lambda_mult=0.5):
    print(f"      [{d.metadata['source']}] {d.page_content[:60]!r}")
print("   MMR (fetch_k=8, lambda_mult=0.8):")
for d in tienda.max_marginal_relevance_search(PREG, k=3, fetch_k=8, lambda_mult=0.8):
    print(f"      [{d.metadata['source']}] {d.page_content[:60]!r}")
print("   Con lambda_mult bajo MMR prioriza diversidad y, si no hay mas fragmentos relevantes, mete relleno (aca, el")
print("   catalogo); con 0.8 casi no se aparta de la similitud. No hay valor universal: se ajusta mirando resultados.")
print("   MMR elige cada fragmento maximizando  lambda * sim(consulta, d) - (1 - lambda) * max sim(d, ya elegidos).")

UMBRAL = 0.25
print(f"\nUmbral de puntaje ({UMBRAL}): sin fragmento por encima, la respuesta es 'no lo se' y ni se llama al modelo")
for pregunta in [PREG, "receta de tortilla de papas"]:
    mejor = tienda.similarity_search_with_score(pregunta, k=1)[0][1]
    print(f"   {pregunta!r:<38} mejor puntaje {mejor:.3f} -> {'responder' if mejor >= UMBRAL else 'NO LO SE'}")
print("   El umbral depende del modelo de embeddings: se calibra mirando puntajes de preguntas con y sin respuesta.")

# =====================================================================================
# E) Dos corpus: mezclados vs separados, y duplicados
# =====================================================================================
print("\n=== E) Colecciones separadas y re-indexado ===")
manual = [Document(page_content=t, metadata={"source": "manual_cafetera.txt", "corpus": "manual"}) for t in MANUAL_CAFETERA]
politica = [Document(page_content=d.page_content, metadata={**d.metadata, "corpus": "politica"}) for d in f_recu]

mezclado = InMemoryVectorStore.from_documents(politica + manual, embeddings)
solo_politica = InMemoryVectorStore.from_documents(politica, embeddings)
P2 = "plazo de devolucion"
print(f"Consulta {P2!r}")
print("   indice MEZCLADO (politica + manual de la cafetera):")
for d, p in mezclado.similarity_search_with_score(P2, k=3):
    print(f"      {p:.3f} [{d.metadata['corpus']}] {d.page_content[:55]!r}")
print("   indice SOLO politica:")
for d, p in solo_politica.similarity_search_with_score(P2, k=3):
    print(f"      {p:.3f} [{d.metadata['corpus']}] {d.page_content[:55]!r}")
print("   En el mezclado el 'plazo de descalcificacion' compite por la palabra 'plazo'. Solucion: un indice por corpus")
print("   (en Chroma, un 'collection_name' distinto por corpus) o un filtro por metadata en cada consulta.")

print("\nRe-ejecutar la celda de indexado:")
dup = InMemoryVectorStore(embeddings)
for _ in range(2):
    dup.add_documents(politica)  # sin ids: cada corrida genera ids nuevos (uuid)
print(f"   add_documents sin ids, dos veces -> {len(dup.store)} registros (la politica tiene {len(politica)} fragmentos)")
estable = InMemoryVectorStore(embeddings)
ids = [hashlib.sha256((d.metadata["source"] + str(d.metadata["start_index"])).encode()).hexdigest()[:16] for d in politica]
for _ in range(2):
    estable.add_documents(politica, ids=ids)  # mismos ids: la segunda vez sobreescribe
print(f"   add_documents con ids derivados de fuente + posicion, dos veces -> {len(estable.store)} registros")
print("   Los duplicados llenan el top-k de copias del mismo texto. Ids estables (o vaciar la coleccion) lo evitan.")
print("   Ojo: InMemoryVectorStore SOBREESCRIBE un id repetido; Chroma, segun su doc, IGNORA el add de un id existente")
print("   (hay que actualizar). Con ids estables el indice no se duplica en ninguno, pero el contenido nuevo no entra igual.")

# =====================================================================================
# F) Padre-hijo a mano
# =====================================================================================
print("\n=== F) Padre-hijo a mano ===")
padres_split = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=0)
hijos_split = RecursiveCharacterTextSplitter(chunk_size=90, chunk_overlap=15)
padres = padres_split.split_documents(docs_txt)
for i, p in enumerate(padres):
    p.metadata["parent_id"] = i
hijos = []
for p in padres:
    for h in hijos_split.split_documents([p]):
        h.metadata["parent_id"] = p.metadata["parent_id"]
        hijos.append(h)
print(f"{len(padres)} padres (hasta 250 car.) -> {len(hijos)} hijos (hasta 90 car.), cada hijo con su parent_id")
indice_hijos = InMemoryVectorStore.from_documents(hijos, embeddings)


def recuperar_padres(consulta: str, k_hijos: int = 3) -> list[Document]:
    """Busca entre los hijos y devuelve los padres, sin repetir y en orden de aparicion."""
    vistos: list[int] = []
    for h in indice_hijos.similarity_search(consulta, k=k_hijos):
        if h.metadata["parent_id"] not in vistos:
            vistos.append(h.metadata["parent_id"])
    return [padres[i] for i in vistos]


CONSULTA_F = "quien paga el envio de vuelta si me arrepiento"
hijos_hallados = indice_hijos.similarity_search(CONSULTA_F, k=3)
devueltos = recuperar_padres(CONSULTA_F)
print(f"Consulta: {CONSULTA_F!r}")
print(f"   3 hijos encontrados, de padres {[h.metadata['parent_id'] for h in hijos_hallados]} "
      f"-> {len(devueltos)} padre(s) unico(s): {[p.metadata['parent_id'] for p in devueltos]}")
for h in hijos_hallados:
    print(f"      hijo ({len(h.page_content)} car.): {h.page_content!r}")
print(f"      padre 1 ({len(padres[1].page_content)} car.): {padres[1].page_content!r}")
car_hijos = sum(len(h.page_content) for h in hijos_hallados)
car_padres = sum(len(p.page_content) for p in devueltos)
print(f"   Caracteres que recibiria el modelo: solo hijos = {car_hijos}, padres = {car_padres}")
print("   Tres hijos del mismo padre colapsan en un padre (sin repetidos). Aca los hijos solapan y cubren casi todo el")
print("   padre, asi que el ahorro de caracteres es nulo; la ganancia es que el modelo recibe el texto completo y no")
print("   frases cortadas. Con padres mucho mas grandes que los hijos (paginas de un PDF, secciones largas) el costo en")
print("   caracteres sube, y hay que guardar los padres aparte (en LangChain, un docstore).")
print("   (ParentDocumentRetriever vive hoy en langchain_classic.retrievers; este es el mismo mecanismo.)")

# =====================================================================================
# G) RAG en LCEL (reemplazo de RetrievalQA) con fuentes y negativa
# =====================================================================================
print("\n=== G) RAG en LCEL con fuentes y negativa ===")
llamadas = {"modelo": 0}


def recuperar(pregunta: str) -> list[tuple[Document, float]]:
    return [(d, p) for d, p in tienda.similarity_search_with_score(pregunta, k=3) if p >= UMBRAL]


def armar_contexto(pares) -> str:
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d, _ in pares)


prompt = ChatPromptTemplate.from_messages([
    ("system", "Responde SOLO con el contexto y cita la fuente entre corchetes. Si el contexto no alcanza, "
               "responde exactamente: No lo se.\n\nContexto:\n{contexto}"),
    ("human", "{pregunta}"),
])
llm = obtener_modelo(respuestas_fake=[
    "Podes devolverlo dentro de los 30 dias corridos desde la entrega, sin uso y con su caja original [faq.html]."
])


def contar_llamada(x):
    llamadas["modelo"] += 1
    return x


generar = prompt | RunnableLambda(contar_llamada) | llm | StrOutputParser()


def responder(pregunta: str) -> dict:
    pares = recuperar(pregunta)
    if not pares:  # la negativa se decide en codigo: no se le pide al modelo que se contenga
        return {"respuesta": "No lo se: no encontre nada relevante en los documentos.", "fuentes": []}
    texto = generar.invoke({"contexto": armar_contexto(pares), "pregunta": pregunta})
    return {"respuesta": texto, "fuentes": sorted({d.metadata["source"] for d, _ in pares})}


for pregunta in ["plazo para devolver un producto", "receta de tortilla de papas"]:
    r = responder(pregunta)
    marca = " (respuesta GUIONADA del modelo falso)" if ES_FAKE and r["fuentes"] else ""
    print(f"Pregunta : {pregunta}")
    print(f"Respuesta: {r['respuesta']}{marca}")
    print(f"Fuentes recuperadas (calculadas en codigo, no escritas por el modelo): {r['fuentes']}")
print(f"Llamadas al modelo: {llamadas['modelo']} de 2 preguntas (la que no tiene contexto no gasta una llamada)")
