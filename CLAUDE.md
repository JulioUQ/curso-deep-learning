# CLAUDE.md: Deep Learning con Python (Parte 3)

## Qué es

Parte 3, y última, de la ruta de ciencia de datos con Python, después de
[Estadística básica](https://github.com/JulioUQ/Curso-de-Estadistica-Basica)
(Parte 1) y
[Aprendizaje automático](https://github.com/JulioUQ/curso-aprendizaje-automatico)
(Parte 2). Es un libro de Quarto (`_quarto.yml`, `type: book`) que se publica
en `_book/`. Sigue las convenciones de la Parte 2.

## Arquitectura aprobada

- Seis módulos en `notebooks/NN_slug/`, cada uno con `teoria.qmd` y
  `practica.ipynb`: `01_fundamentos_redes`, `02_entrenamiento_redes`,
  `03_redes_convolucionales`, `04_redes_recurrentes`, `05_transformadores`,
  `06_modelos_generativos`. Después, `07_proyecto_integrador`.
- Seis apéndices: qué arquitectura usar, lectura crítica, datos de la planta,
  ampliaciones, notación y glosario.
- PyTorch en la vía obligatoria, **solo CPU**. Ningún cuaderno de la vía
  obligatoria necesita GPU, credenciales, pesos preentrenados ni descargas.
- Hilo conductor: una planta sintética que genera sus datos en memoria
  (`src/dl_toolkit/synthetic_plant.py`; contrato en el apéndice
  `apendices/datos_planta.qmd`).
- `src/dl_toolkit/`: paquete compartido. Los cuadernos lo importan con
  `sys.path.append("../../src")` y las pruebas con `tests/conftest.py`.
  Módulos disponibles: `synthetic_plant.py` (generadores de datos),
  `splits.py` (particiones por grupos) y `training.py` (ciclo de
  entrenamiento con selección de la época en validación). Sigue previsto
  `reproducibility.py`, que todavía no existe.
- Solo se renderiza lo que está en `project.render` de `_quarto.yml`. Hoy:
  la portada, la teoría y la práctica de los Módulos 1 a 6, el proyecto
  integrador (`notebooks/07_proyecto_integrador/practica.ipynb`) y los seis
  apéndices de `apendices/`, en este orden: `que_arquitectura_usar.qmd`,
  `lectura_critica.qmd`, `datos_planta.qmd`, `ampliaciones.qmd`,
  `notacion.qmd` y `glosario.qmd` (veinte páginas contando la portada).
- Bibliografía en `references.bib`, declarada en `_quarto.yml` como en la
  Parte 2; se cita con `[@clave]` y solo contiene fuentes citadas.
- Tiempo de la práctica del Módulo 2 observado en local (Windows 11, portátil
  de cuatro núcleos con batería, al preparar el módulo): 284–341 s de
  principio a fin, por encima del objetivo de tres minutos. Es una referencia
  pendiente de contrastar en Linux (GitHub Actions).

## Identidad visual y navegación

- `styles.css`, `assets/navegacion.html` y `assets/curso.js` vienen de la
  Parte 2, con estos ajustes: el selector del primer módulo, la sección 0c de
  `styles.css` (aristas de la ilustración de la portada) y la clave de
  progreso.
- Progreso en `localStorage` con la clave `eb-dl-progreso` (prueba de
  escritura: `__eb_dl_prueba__`). Las tres partes comparten origen
  (juliouq.github.io): este curso no debe leer, escribir ni borrar
  `eb-curso-progreso` (Parte 1) ni `eb-aa-progreso` (Parte 2).
- Logotipo propio en `assets/logo.svg`.
- `repo-actions` es `[issue]`. El enlace «edit» vuelve (`[edit, issue]`)
  cuando las páginas existan en main; antes apuntaría a archivos inexistentes.

## Material original (legado)

Las carpetas `Módulo 1` … `Módulo 6`, `Referencias/` y `utils/`, junto con el
`README.md` raíz, son el material original de la asignatura. Se conservan
intactas: no se editan, mueven ni borran, y nunca se renderizan ni se
ejecutan en CI. El sitio se revisa con `.github/scripts/comprobar_sitio.py`,
que saca el inventario del legado de `git ls-files`.

`.gitattributes` mantiene las reglas del legado (`nbstripout` para `.ipynb`
y Git LFS para `.zip`, `.mp4` y `.tif`). Excepción acotada:
`notebooks/**/*.ipynb -filter`, porque los cuadernos del curso se versionan
con sus salidas.

## Entorno

Referencia: **Python 3.12**. El entorno virtual vive en `venv/` (ignorado
por Git). Nunca se instala nada en el Python global.

PyTorch se instala en su compilación CPU desde el índice oficial
(<https://pytorch.org/get-started/locally/>, opciones Pip / Python / CPU),
en una orden de pip separada, para que ese índice se use solo para torch:

| Archivo | Contenido | Índice |
|---|---|---|
| `requirements-cpu.txt` | `torch` | `https://download.pytorch.org/whl/cpu` |
| `requirements.txt` | numpy, pandas, matplotlib, scikit-learn, jupyter, ipykernel, nbclient, nbformat | PyPI |
| `requirements-dev.txt` | pytest | PyPI |

Orden de instalación (el mismo que usa la CI). En Windows:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
.\venv\Scripts\python.exe -m pip check
```

En Linux o macOS:

```bash
python3.12 -m venv venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install -r requirements-cpu.txt
venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
venv/bin/python -m pip check
```

Las dependencias opcionales (torchvision, transformers, GPU, pesos
preentrenados…) se describen en el apéndice de ampliaciones
(`apendices/ampliaciones.qmd`), fuera de estos archivos y sin comprobación en
CI.

Versiones comprobadas en local (Windows 11, 5 de diciembre de 2026): Python
3.12.8, torch 2.15.0+cpu (`torch.version.cuda` = `None`, `USE_CUDA=0`),
numpy 2.5.5, pandas 3.1.2, matplotlib 3.11.2, scikit-learn 1.9.1, pytest
9.2.0, nbclient 0.11.0, nbformat 5.11.1, nbconvert 7.17.2, ipykernel 7.4.0 y
Quarto 1.10.18. Python 3.13 no se ha probado.

Los mínimos de los archivos de requisitos no se han probado uno a uno: solo
están verificadas las versiones de arriba.

## Comandos locales comprobados

Desde la raíz del repositorio, con el venv creado:

```powershell
.\venv\Scripts\python.exe -m pytest
$env:QUARTO_PYTHON = (Resolve-Path .\venv\Scripts\python.exe).Path
quarto render
.\venv\Scripts\python.exe .github\scripts\comprobar_sitio.py
```

Para ver el sitio, sirve `_book/` con
`.\venv\Scripts\python.exe -m http.server 8743 --bind 127.0.0.1 --directory _book`.

## Orden de validación

1. `pip check` sin problemas y `torch.version.cuda` igual a `None`.
2. `pytest` en verde.
3. Cada `notebooks/*/practica*.ipynb` se ejecuta de principio a fin desde su
   carpeta.
4. `quarto render` sin avisos.
5. `comprobar_sitio.py` sin problemas.
6. Revisión en el navegador: 375, 768 y 1440 px, teclado y consola sin
   errores.

## CI

- `.github/workflows/ci-check.yml` (job `render-check`). Se lanza en cada PR
  a main. Pasos: checkout sin LFS, Quarto 1.10.18 (la misma versión que en
  local), Python 3.12, venv, torch CPU y requisitos, `pip check`, registro
  del kernel `python3` apuntando al venv, `pytest`, cuadernos de práctica,
  `quarto render` y `comprobar_sitio.py`.
- Si no hay cuadernos de práctica, el paso lo dice y continúa. Si uno falla,
  falla el workflow. Las copias ejecutadas se guardan en
  `$RUNNER_TEMP/notebooks-ejecutados/`, nunca en el repositorio.
- `.github/workflows/deploy.yml` (job `build-deploy`) se lanza con cada push a
  main: mismo entorno que ci-check (Quarto 1.10.18, Python 3.12, torch CPU),
  `quarto render`, `comprobar_sitio.py` y publicación en la rama `gh-pages`
  con `render: false` (publica el `_book/` comprobado, sin volver a
  renderizar). No ejecuta los cuadernos.
- GitHub Pages está activo: sirve la rama `gh-pages`, carpeta `/`
  («Deploy from a branch»), en <https://juliouq.github.io/curso-deep-learning/>.
  Primera publicación: 7 de diciembre de 2026.

## Normas de trabajo

- Una tarea cada vez, y parar al terminarla para que se revise.
- Trabajar en la rama `test` y llevar los cambios a main mediante PR.
- No hacer commits, pushes, etiquetas, PR ni cambios en GitHub sin
  autorización explícita.
- Instalar solo dentro del venv del repositorio.
- No tocar el legado ni las Partes 1 y 2.
- Informar con honestidad de lo que no se ha podido comprobar, y distinguir
  las comprobaciones locales de una ejecución real en GitHub Actions.
