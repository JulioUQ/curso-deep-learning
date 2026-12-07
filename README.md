<div align="center">

![Curso](https://img.shields.io/badge/CURSO-6A1B9A?style=for-the-badge) ![Ruta de ciencia de datos 3/3](https://img.shields.io/badge/RUTA_DE_CIENCIA_DE_DATOS-3%2F3-8E24AA?style=for-the-badge)

# Deep Learning con Python

Curso de deep learning con Python, escrito como libro web: seis módulos de teoría y práctica, un proyecto integrador, seis apéndices y un paquete propio con tests. Todo funciona en CPU, sin descargas de datos ni de pesos.

[![Curso en vivo: Abrir el libro](https://img.shields.io/badge/CURSO_EN_VIVO-Abrir_el_libro-2EA043?style=for-the-badge&logo=googlechrome&logoColor=white)](https://juliouq.github.io/curso-deep-learning/)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![Quarto](https://img.shields.io/badge/Quarto-39729E?style=flat-square&logo=quarto&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)

<sub>Ruta de ciencia de datos: [1. Estadística básica](https://github.com/JulioUQ/Curso-de-Estadistica-Basica) → [2. Aprendizaje automático](https://github.com/JulioUQ/curso-aprendizaje-automatico) → **3. Deep learning**</sub>

<img src="docs/captura-curso.png" alt="Portada del curso publicado: menú de módulos y presentación del curso con sus accesos" width="100%" />

</div>

---

## Descripción general

Curso práctico para aprender deep learning con PyTorch, de la neurona a los modelos generativos. Cada módulo combina un capítulo de teoría (intuición, definiciones, ejemplos y una autoevaluación) con un cuaderno de práctica con ejercicios y soluciones. El hilo conductor es una planta industrial **sintética**: un simulador incluido en el repositorio genera en memoria, con semilla fija, una instantánea de las máquinas, imágenes de inspección de piezas, series horarias de sensores y partes de mantenimiento escritos en español. Sobre esos datos se comparan arquitecturas con reglas fijadas de antemano, y cada modelo se evalúa con datos que no intervinieron en ninguna decisión.

Es el tercer y último paso de la ruta de ciencia de datos, después de [estadística básica](https://github.com/JulioUQ/Curso-de-Estadistica-Basica) y [aprendizaje automático](https://github.com/JulioUQ/curso-aprendizaje-automatico).

## Contenido

| Módulo | Temas | Caso práctico |
| --- | --- | --- |
| [1. Fundamentos de las redes neuronales](notebooks/01_fundamentos_redes/teoria.qmd) | Tensores, diferenciación automática, la neurona, de la neurona a la red, pérdidas, ciclo de entrenamiento, entrenamiento, validación y prueba | [Máquinas en riesgo](notebooks/01_fundamentos_redes/practica.ipynb): un perceptrón multicapa frente a una referencia y una regresión logística, sobre una instantánea sintética de la planta |
| [2. Entrenamiento y regularización](notebooks/02_entrenamiento_redes/teoria.qmd) | Curvas de entrenamiento, tasa de aprendizaje, tamaño de lote, inicialización, SGD con momento y Adam, *dropout*, penalización de los pesos, BatchNorm, comparación de configuraciones | [La misma tarea con pocos datos](notebooks/02_entrenamiento_redes/practica.ipynb): optimizadores, BatchNorm y regularización frente a parada temprana, con cinco semillas |
| [3. Redes convolucionales](notebooks/03_redes_convolucionales/teoria.qmd) | Imágenes como tensores, filtros, paso, relleno y *pooling*, capa densa frente a convolución, resolución, aumento de datos | [Imágenes sintéticas de inspección de 32 × 32](notebooks/03_redes_convolucionales/practica.ipynb): referencia, logística sobre píxeles, MLP y CNN, con partición por pieza |
| [4. Secuencias y redes recurrentes](notebooks/04_redes_recurrentes/teoria.qmd) | Ventana, horizonte e instante de pronóstico, referencias sencillas, estado recurrente, retropropagación en el tiempo, LSTM y GRU, validación cronológica | [Pronóstico de la temperatura de las 24 horas siguientes](notebooks/04_redes_recurrentes/practica.ipynb) con series sintéticas de sensores: persistencia, referencia estacional, Ridge, MLP, RNN, LSTM y GRU |
| [5. Atención y transformadores](notebooks/05_transformadores/teoria.qmd) | TF-IDF, consultas, claves y valores, atención multicabeza, codificación posicional, máscaras, bloque Transformer, límites de los pesos de atención | [Partes de mantenimiento sintéticos en español](notebooks/05_transformadores/practica.ipynb): TF-IDF con logística, bolsa de *embeddings*, GRU y un Transformer pequeño con y sin posiciones, con partición por plantilla y tres semillas |
| [6. Modelos generativos](notebooks/06_modelos_generativos/teoria.qmd) | Reconstruir, representar y generar, PCA y autoencoder, GAN, modelos de difusión, evaluación de muestras generadas | [Imágenes de inspección reducidas a 16 × 16](notebooks/06_modelos_generativos/practica.ipynb): PCA frente a un autoencoder, una GAN pequeña y un modelo de difusión didáctico, evaluados con una muestra fijada de antemano |

Además:

- Un [**proyecto integrador**](notebooks/07_proyecto_integrador/practica.ipynb): ¿qué máquinas necesitarán mantenimiento correctivo en las próximas 24 horas? Combina sensores, partes escritos e imágenes de inspección, elige el procedimiento con un lote de desarrollo de 120 máquinas y lo evalúa una sola vez con un lote final de 40 máquinas nuevas, generado con otra semilla del mismo simulador.
- Seis **apéndices**: [¿Qué arquitectura usar?](apendices/que_arquitectura_usar.qmd), [lectura crítica](apendices/lectura_critica.qmd) (aplicada a «Attention Is All You Need»), [datos de la planta](apendices/datos_planta.qmd), [ampliaciones](apendices/ampliaciones.qmd), [notación](apendices/notacion.qmd) y [glosario](apendices/glosario.qmd).
- El apéndice de **ampliaciones** (transferencia, ajuste de modelos preentrenados, destilación y búsqueda de hiperparámetros) es material de consulta: sus requisitos (torchvision, Hugging Face Transformers, descargas de pesos, a veces GPU) quedan fuera de los archivos de requisitos, y ni las prácticas ni la integración continua lo ejecutan.

Todos los datos son sintéticos: los genera `src/dl_toolkit/synthetic_plant.py` durante la ejecución, sin leer ni guardar archivos. Las relaciones entre variables se eligieron para que haya algo que aprender, así que los resultados ilustran cómo se entrena y se evalúa una red, no cómo se comportan las máquinas de una planta real. El esquema, las unidades y las limitaciones se describen en el apéndice [Datos de la planta](apendices/datos_planta.qmd).

## Tecnologías y herramientas

| Ámbito | Herramientas |
| --- | --- |
| Publicación | Quarto (libro web), Mermaid, GitHub Pages |
| Modelado | PyTorch (compilación solo CPU), scikit-learn |
| Datos y cálculo | Python, NumPy, pandas |
| Visualización | matplotlib |
| Cuadernos | Jupyter, ipykernel, nbclient |
| Calidad | pytest, ejecución de las prácticas y comprobación del sitio con GitHub Actions |

## Estructura del proyecto

```text
.
├── _quarto.yml                  # Configuración del libro: páginas que se renderizan y menú
├── index.qmd                    # Portada
├── references.bib               # Bibliografía de los apéndices
├── styles.css, assets/          # Estilos, logotipo, navegación y script de cuestionarios
├── docs/                        # Captura de la portada para este README
├── notebooks/
│   ├── 01_fundamentos_redes/ … 06_modelos_generativos/   # teoria.qmd + practica.ipynb
│   └── 07_proyecto_integrador/  # practica.ipynb
├── apendices/                   # Los seis apéndices
├── src/dl_toolkit/              # Paquete del curso: simulador, particiones y ciclo de entrenamiento
├── tests/                       # Tests de dl_toolkit
├── requirements-cpu.txt         # PyTorch para CPU (índice oficial de PyTorch)
├── requirements.txt             # Resto de la vía obligatoria
├── requirements-dev.txt         # pytest
├── .github/workflows/           # ci-check.yml (valida cada pull request) y deploy.yml (publica)
├── .github/scripts/             # comprobar_sitio.py: revisa el sitio generado
└── Módulo 1 - … / … / Módulo 6 - …, Referencias/, utils/   # Material anterior, excluido del libro Quarto
```

Las carpetas `Módulo *`, `Referencias/` y `utils/` conservan el material con el que empezó el repositorio: cuadernos con TensorFlow/Keras y PyTorch sobre conjuntos públicos (UC Merced, Electricity Transformer Dataset, WikiText-2 y MNIST), elaborados durante el máster. El curso nuevo no los usa: `_quarto.yml` declara una a una las páginas que se publican, y `comprobar_sitio.py` verifica que el sitio no incluye nada de esas carpetas. Este repositorio no declara una licencia general; los libros de `Referencias/` pertenecen a sus autores y editoriales.

## Instalación y uso

Requisitos: [Python](https://www.python.org/downloads/) 3.12, la versión que usa la integración continua, y [Quarto CLI](https://quarto.org/docs/get-started/) para renderizar el libro (comprobado con Quarto 1.10.18). No hacen falta GPU, cuentas, conjuntos de datos ni pesos preentrenados.

El curso está en la rama `main` y se puede leer publicado en [GitHub Pages](https://juliouq.github.io/curso-deep-learning/). El `.gitattributes` del material anterior envía a Git LFS los `.zip`, `.mp4` y `.tif`; hoy no hay ninguno versionado y el curso no los necesita, así que se clona sin descargar objetos LFS.

Los comandos llaman siempre al Python del entorno por su ruta, `.\venv\Scripts\python.exe`, para que se vea qué intérprete ejecuta cada paso. PyTorch se instala primero, en su propia orden, desde el índice oficial para CPU que declara `requirements-cpu.txt`; ese índice se usa solo para torch. En Windows PowerShell:

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/JulioUQ/curso-deep-learning.git
cd curso-deep-learning
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
.\venv\Scripts\python.exe -m pip check
```

`GIT_LFS_SKIP_SMUDGE` es una precaución: si algún archivo LFS llega a versionarse, Git LFS deja solo su puntero en lugar de descargarlo; sin Git LFS instalado, el clon queda igual. `py -3.12` usa el lanzador de Python para Windows y crea el entorno con esa versión aunque haya otras instaladas.

Para confirmar el intérprete y la variante de PyTorch (`torch.version.cuda` debe ser `None`) y pasar los tests:

```powershell
.\venv\Scripts\python.exe -c "import sys, torch; print(sys.executable); print(torch.__version__, torch.version.cuda)"
.\venv\Scripts\python.exe -m pytest
```

Para ver el libro, Quarto necesita saber qué Python usar para las páginas:

```powershell
$env:QUARTO_PYTHON = (Resolve-Path .\venv\Scripts\python.exe).Path
quarto preview
```

`quarto preview` renderiza el libro y lo abre en el navegador con recarga automática; `quarto render` genera el sitio en `_book/`, y `.\venv\Scripts\python.exe .github\scripts\comprobar_sitio.py` lo revisa.

**Ejecutar los cuadernos con el Python del entorno.** Jupyter tiene que arrancar desde el venv y el cuaderno tiene que usar un kernel que apunte a ese mismo intérprete. Evita `jupyter lab` o `.\venv\Scripts\python.exe -m jupyter …` si hay otro Jupyter instalado en el sistema: la orden `jupyter` busca sus subcomandos en el `PATH` y puede acabar usando el Jupyter global y su kernel `python3`, con otra versión de Python y de PyTorch. Los módulos `jupyterlab` y `nbconvert` se ejecutan siempre con el intérprete que los llama. Primero se registra, una sola vez, un kernel propio dentro del venv (`--sys-prefix`, sin tocar el Python global); su nombre distinto evita que lo tape un kernel `python3` del usuario:

```powershell
.\venv\Scripts\python.exe -m ipykernel install --sys-prefix --name curso-dl --display-name "Python 3.12 (curso Deep Learning)"
.\venv\Scripts\python.exe -m jupyterlab
```

En JupyterLab, abre la práctica desde su carpeta (cada una importa el paquete del curso con la ruta relativa `../../src`) y elige el kernel «Python 3.12 (curso Deep Learning)» en *Kernel › Change Kernel*. Para comprobarlo, ejecuta en una celda nueva, sin guardarla en el cuaderno:

```python
import sys, torch; print(sys.executable); print(sys.version.split()[0], torch.__version__, torch.version.cuda)
```

Debe mostrar la ruta `...\curso-deep-learning\venv\Scripts\python.exe`, Python 3.12, una versión de torch terminada en `+cpu` y `None`. Para ejecutar una práctica entera sin abrir el navegador, como hace la integración continua, desde su carpeta y guardando la copia ejecutada fuera del repositorio:

```powershell
cd notebooks\01_fundamentos_redes
..\..\venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=curso-dl --output-dir $env:TEMP\cuadernos-ejecutados practica.ipynb
cd ..\..
```

En el portátil en que se preparó, cada práctica tarda entre uno y cuatro minutos en CPU.

**Google Colab.** Cada práctica empieza con un apartado «Ejecutar este cuaderno» con dos enlaces directos a su versión en `main`: abrirla en Colab y verla o descargarla en GitHub. Colab abre solo el cuaderno y ya trae PyTorch, NumPy, pandas, matplotlib y scikit-learn, pero no el paquete del curso: la primera celda de código descarga una copia parcial del repositorio (solo `src/`, sin las carpetas `Módulo *` ni sus objetos LFS) en `/content/curso-deep-learning` y la añade a la ruta de importación; si se vuelve a ejecutar, reutiliza esa copia. En un ordenador, la misma celda usa `../../src` y no descarga nada. El apartado explica también cómo subir el paquete a mano, sin descargar el repositorio. La ejecución completa en Colab **no se ha probado**: se ha comprobado que los enlaces abren cada cuaderno y se ha simulado la preparación fuera de Colab.

Los cambios se trabajan en la rama `test` y llegan a `main` mediante pull request. El flujo `ci-check.yml` valida cada pull request antes de fusionar, y `deploy.yml` publica el libro en [GitHub Pages](https://juliouq.github.io/curso-deep-learning/) cada vez que se integra uno en `main`.

## Aspectos técnicos destacados

- **Datos reproducibles.** El simulador genera cada modalidad con una semilla explícita y obligatoria: la misma semilla da los mismos datos, y el orden en que se piden las modalidades no las altera. Los tests lo comprueban, junto con el esquema, las unidades y que lo simulado hasta un instante no dependa de lo que se simule después.
- **Particiones según la tarea.** Las imágenes se reparten por pieza (cada pieza con todas sus variantes), los partes por plantilla, las series en tramos cronológicos con un hueco y el proyecto por máquina. Las funciones de `dl_toolkit.splits` comprueban cada regla y detienen la práctica si no se cumple.
- **Control de fugas por truncamiento.** El proyecto recalcula las variables de 60 filas de validación con las tablas cortadas en el instante de predicción y comprueba que coinciden con las calculadas sobre las tablas completas. Es un muestreo, no una prueba exhaustiva.
- **Evaluación sobre máquinas reservadas.** El lote final del proyecto (semilla 3031, 40 máquinas `MF001`–`MF040`) se fijó antes de generarse, junto con el procedimiento completo, y se evaluó una sola vez.
- **Prácticas ejecutables.** Los siete cuadernos guardan sus salidas y se ejecutan de principio a fin desde su carpeta, solo con CPU y sin conexión.
- **Flujo de comprobación.** `ci-check.yml` crea un entorno con Python 3.12, instala torch para CPU y los requisitos, comprueba que torch es la variante CPU, ejecuta pytest y todas las prácticas, renderiza el libro y verifica que el sitio no contiene material de las carpetas anteriores.
- **Se publica lo que se ha comprobado.** `deploy.yml` vuelve a renderizar el libro en el mismo entorno, le aplica el mismo control y publica exactamente ese sitio en la rama `gh-pages`, sin renderizar de nuevo.

Estas comprobaciones se ejecutan en local (Windows 11, Python 3.12.8, torch 2.15.0+cpu y Quarto 1.10.18) y en GitHub Actions (Ubuntu, Python 3.12, torch 2.15.0+cpu y Quarto 1.10.18).

## Autor

**Julio Úbeda Quesada** · Data Scientist

[![Portfolio](https://img.shields.io/badge/Portfolio-0B2545?style=flat-square&logo=astro&logoColor=white)](https://juliouq.github.io/Portfolio-Web---JulioUQ/es/) [![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square)](https://www.linkedin.com/in/juliouq/) [![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/JulioUQ)

<sub>El material de las carpetas `Módulo *` se elaboró durante el Máster Universitario en Ciencia de Datos.</sub>
