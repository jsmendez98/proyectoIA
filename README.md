💰 ¿Voy a ahorrar este mes?

Aplicación web que predice si una persona logrará ahorrar al final del mes a partir de su ingreso y sus gastos, y le muestra guías de educación financiera recuperadas de documentos locales mediante un módulo de recuperación con TF-IDF y similitud coseno.

Proyecto Integrador de Aula — Inteligencia Artificial 1.

🔗 App en vivo: (pegar aquí la URL de Streamlit Cloud)

1. Problema

En Colombia, muchos hogares llegan al final del mes sin ahorro. Eso los deja sin colchón para imprevistos y los empuja a endeudarse, a veces con préstamos informales ("gota a gota"). Casi nadie lleva un presupuesto, así que no sabe en qué categoría se le va el dinero.

Objetivo: dado el ingreso y los gastos de una persona, predecir si ahorrará al final del mes y mostrarle guías relevantes según los rubros donde más gasta.

2. Arquitectura

Usuario (Streamlit)
   │  ingreso, gastos, estrato, personas en el hogar
   ▼
[1] Modelo ML (regresión logística) ──► probabilidad de ahorrar
   │
[2] Comparación con límites recomendados ──► gastos "altos"
   │
[3] Recuperación local (RAG)
     └─ TF-IDF + similitud coseno sobre docs/*.txt (rag.py)
   ▼
Predicción + tabla de gastos + fragmentos de guías recomendadas


3. Dataset

datos.csv: 1.000 personas sintéticas generadas con generar_datos.py, con rangos inspirados en hogares colombianos.

Columna

Descripción

ingreso

Ingreso mensual (COP)

arriendo, comida, transporte, servicios, ocio, deudas

Gasto mensual por categoría (COP)

personas_hogar

Personas en el hogar (1–5)

estrato

Estrato socioeconómico (1–6)

ahorra

Objetivo: 1 si le sobró dinero al final del mes, 0 si no

El ahorro real incluye un gasto de imprevistos que no aparece en el dataset. Así el modelo no puede simplemente restar ingreso menos gastos y tiene que aprender patrones, como pasa en la vida real.

4. Modelo

En entrenar.ipynb se comparan dos modelos con una partición 80/20:

Modelo

Accuracy (prueba)

Regresión logística (con StandardScaler)

0.90

Árbol de decisión (max_depth=4)

0.74

Se eligió la regresión logística porque tiene mejor accuracy, da una probabilidad y sus coeficientes son interpretables: el ingreso sube la probabilidad de ahorrar, mientras que el arriendo y las deudas son los gastos que más la reducen. El modelo se guarda en modelo.pkl.

5. Recuperación de documentos (RAG)

Base de conocimiento: docs/ contiene documentos de educación financiera (presupuesto, vivienda, deudas, comida, ocio, transporte, ahorro, etc.) en archivos .txt.

Fragmentación: cada párrafo no vacío separado por líneas en blanco se toma como un fragmento con su archivo de origen (fuente).

Recuperación local: en rag.py, los fragmentos se vectorizan con TfidfVectorizer (sin tildes y filtrando stopwords en español) y se ordenan según la cosine_similarity frente a una consulta armada con los gastos por encima del límite recomendado.

Visualización: app.py muestra los 4 fragmentos más parecidos junto con el nombre del documento y su puntaje de similitud.

6. Sesgo y ética

Datos sintéticos: el modelo hereda los supuestos con los que se generaron los datos, así que no representa a la población real.

Desempeño por estrato: la exactitud varía según el estrato socioeconómico, y los estratos con menor representación tienen menos ejemplos de evaluación.

Variables sensibles: el estrato es un indicador socioeconómico. Usarlo en decisiones reales (por ejemplo, para aprobar créditos) podría discriminar a ciertos grupos.

Recuperación basada en texto: los resultados dependen de las palabras clave y del contenido de los archivos .txt en docs/, sin generación externa ni APIs de terceros.

7. Marco legal

Ley 1581 de 2012 (Habeas Data): la app no guarda los datos que ingresa el usuario.

Política Nacional de Inteligencia Artificial (CONPES): principios de transparencia y uso responsable.

Referencia internacional, Reglamento Europeo de IA (AI Act): los sistemas que evalúan la solvencia de personas se consideran de alto riesgo. Por eso la app es solo orientativa y lo dice explícitamente.

La app muestra un aviso de que no es asesoría financiera profesional.

8. Estructura del repositorio

├── app.py                 # App web en Streamlit
├── rag.py                 # Recuperación local con TF-IDF + similitud coseno
├── generar_datos.py       # Genera datos.csv
├── datos.csv              # Dataset
├── entrenar.ipynb         # Exploración, entrenamiento, evaluación y exportación
├── modelo.pkl             # Modelo entrenado
├── docs/                  # Documentos de educación financiera (.txt)
└── requirements.txt


9. Cómo ejecutarlo

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py


Para regenerar los datos y el modelo: python generar_datos.py y ejecuta entrenar.ipynb.

10. Despliegue (Streamlit Community Cloud)

Sube el repositorio a GitHub.

En https://share.streamlit.io → Create app → elige el repositorio y app.py.

Haz clic en Deploy (no requiere variables secretas ni claves de API externas).