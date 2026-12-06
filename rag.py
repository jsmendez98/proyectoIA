#path es para manejar rutas de carpetas y archivos
from pathlib import Path

#convierte los textos en vectores numericos
from sklearn.feature_extraction.text import TfidfVectorizer
#funcion que evalua que tan similares son dos vectores
from sklearn.metrics.pairwise import cosine_similarity

CARPETA_DOCS = Path(__file__).parent / "docs"

#lista de palabras vacias en español que aporta poco significado y se filtran para mejorar relvancia
STOPWORDS = [
    "de", "la", "que", "el", "en", "y", "a", "los", 
    "se", "del", "las", "un", "por", "con", "no", 
    "una", "su", "para", "es", "al", "lo", "como", 
    "mas", "o", "pero","sus", "le", "ya", "muy", "sin", 
    "sobre", "tambien", "me", "hasta", "hay", "donde",
    "este", "esta", "son", "entre", "cuando", "todo", 
    "esto", "ser", "puede", "cada",
]


def cargar_fragmentos():
    #lee los archvos txt de la carpeta "docs" en el mismo proyecto
    fragmentos = []
    for archivo in sorted(CARPETA_DOCS.glob("*.txt")):
        for parrafo in archivo.read_text(encoding="utf-8").split("\n\n"):
            if parrafo.strip():
                fragmentos.append({"fuente": archivo.name, "texto": parrafo.strip()})
    return fragmentos

class Buscador:
    def __init__(self):
        #carga y guarda los parrafos
        self.fragmentos = cargar_fragmentos()
        #crea el vectorizador
        self.vectorizador = TfidfVectorizer(strip_accents="unicode", stop_words=STOPWORDS)
        #aprende de los fragmentos y los connvierte en una matriz numerica
        self.matriz = self.vectorizador.fit_transform([f["texto"] for f in self.fragmentos])

    #recibe los resultados de busqueda y da 4 resultados (k=4)    
    def buscar(self, consulta, k=4):
        #transforma la consulta a un espacio vectorial
        vector_consulta = self.vectorizador.transform([consulta])
        #consulta la similitud coseno
        similitudes = cosine_similarity(vector_consulta, self.matriz)[0]
        #ordena las similitudes de mayor a menor
        mejores = similitudes.argsort()[::-1][:k]
        #crea la lista con los resultados
        return [{**self.fragmentos[i], "similitud": round(float(similitudes[i]), 3)} for i in mejores]