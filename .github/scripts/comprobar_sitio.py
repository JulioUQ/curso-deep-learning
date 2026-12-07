"""Comprueba el sitio generado por `quarto render` (carpeta _book/).

Lo ejecuta el workflow ci-check.yml después del render, y también se puede
lanzar a mano desde la raíz del repositorio:

    python .github/scripts/comprobar_sitio.py            # revisa ./_book
    python .github/scripts/comprobar_sitio.py --raiz DIR  # otra copia

Termina con código 1 (y la lista de problemas) si:

1. Falta _book/index.html.
2. El sitio contiene material del legado: algún archivo dentro de una de sus
   carpetas, algún archivo con un nombre distintivo del legado, o alguna
   página o recurso de texto que mencione esas carpetas o esos nombres.
   El inventario del legado sale de `git ls-files` (lo versionado en
   «Módulo *», Referencias/ y utils/), así que sigue al repositorio sin
   listas a mano. Si el inventario sale vacío, falla: no se puede comprobar.
3. El sitio contiene tipos de archivo que el curso nunca publica (pesos,
   vídeo, presentaciones, comprimidos, datos tabulares...).
4. Algún archivo de texto del sitio es un puntero de Git LFS en lugar del
   contenido real.
5. La navegación (assets/navegacion.html) no es HTML válido o no aparece
   incluida en todas las páginas, o falta assets/curso.js en el sitio.
6. Alguna página enlaza un recurso local que no existe en _book/.

Los nombres genéricos del legado (README.md, nombres cortos o que el curso
también usa) no se buscan, para no bloquear archivos legítimos.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

# Carpetas de primer nivel que forman el legado.
PATRONES_LEGADO = ("Módulo *", "Referencias/", "utils/")
PREFIJOS_LEGADO = ("Módulo ", "Referencias/", "utils/")

# Extensiones que el sitio del curso no debe contener nunca.
EXTENSIONES_PROHIBIDAS = {
    ".pptx", ".ppt", ".mp4", ".mov", ".avi", ".pdf", ".zip", ".7z", ".gz",
    ".tar", ".rar", ".pt", ".pth", ".h5", ".keras", ".ckpt", ".safetensors",
    ".onnx", ".pkl", ".pickle", ".npy", ".npz", ".csv", ".xlsx", ".xls",
    ".tif", ".tiff", ".parquet",
}

# Extensiones de texto en las que se buscan menciones al legado.
EXTENSIONES_TEXTO = {".html", ".json", ".js", ".css", ".xml", ".txt", ".svg"}

# Nombres del legado que no se consideran distintivos aunque aparezcan.
GENERICOS = {
    "readme.md", "license", "license.md", "index.html", "index.md",
    "__init__.py", "utils.py", "requirements.txt", "config.json",
}
LONGITUD_MINIMA_NOMBRE = 10  # longitud mínima del nombre sin extensión

PUNTERO_LFS = b"version https://git-lfs.github.com/spec/v1"


def git_ls_files(raiz: Path, *patrones: str) -> list[str]:
    salida = subprocess.run(
        ["git", "-c", "core.quotepath=false", "ls-files", "-z", "--", *patrones],
        cwd=raiz, capture_output=True, check=True,
    ).stdout
    return [r for r in salida.decode("utf-8").split("\0") if r]


def inventario_legado(raiz: Path) -> tuple[set[str], set[str]]:
    """Devuelve (carpetas de primer nivel, nombres distintivos) del legado."""
    legado = git_ls_files(raiz, *PATRONES_LEGADO)
    if not legado:
        raise SystemExit(
            "ERROR: el inventario del legado está vacío (git ls-files no "
            "devolvió nada para " + ", ".join(PATRONES_LEGADO) + "). "
            "No se puede comprobar la exclusión."
        )
    propios = {
        Path(r).name.lower()
        for r in git_ls_files(raiz)
        if not r.startswith(PREFIJOS_LEGADO)
    }
    carpetas = {r.split("/", 1)[0] for r in legado}
    nombres = set()
    for ruta in legado:
        nombre = Path(ruta).name
        clave = nombre.lower()
        if (
            clave in GENERICOS
            or clave in propios
            or len(Path(nombre).stem) < LONGITUD_MINIMA_NOMBRE
        ):
            continue
        nombres.add(nombre)
    return carpetas, nombres


def variantes(texto: str) -> set[str]:
    """Formas en que un nombre puede aparecer en HTML, JSON o una URL."""
    return {
        texto,
        quote(texto),                       # Módulo%201 ...
        quote(texto, safe="/").replace("%20", "+"),
        texto.replace(" ", "+"),
        json.dumps(texto)[1:-1],            # forma escapada de JSON
        texto.replace("ó", "&oacute;"),
        texto.replace("ó", "&#243;"),
        texto.replace("ó", "ó"),      # forma descompuesta (NFD)
    }


class Referencias(HTMLParser):
    """Recoge los atributos src/href de una página."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.urls: list[str] = []

    def handle_starttag(self, tag, attrs):
        for nombre, valor in attrs:
            if nombre in ("src", "href") and valor:
                self.urls.append(valor)


class Estructura(HTMLParser):
    """Comprueba que un fragmento HTML abre y cierra bien sus etiquetas."""

    VACIAS = {"br", "hr", "img", "input", "link", "meta", "source", "wbr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.pila: list[str] = []
        self.etiquetas = 0
        self.errores: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.etiquetas += 1
        if tag not in self.VACIAS:
            self.pila.append(tag)

    def handle_endtag(self, tag):
        if not self.pila or self.pila[-1] != tag:
            self.errores.append(f"cierre inesperado </{tag}>")
        else:
            self.pila.pop()


def es_local(url: str) -> bool:
    partes = urlsplit(url)
    return not (partes.scheme or partes.netloc or url.startswith(("#", "data:")))


def comprobar(raiz: Path) -> list[str]:
    sitio = raiz / "_book"
    problemas: list[str] = []

    indice = sitio / "index.html"
    if not indice.is_file():
        return [f"falta {indice.relative_to(raiz).as_posix()}: ¿se ejecutó quarto render?"]

    carpetas, nombres = inventario_legado(raiz)
    nombres_min = {n.lower() for n in nombres}
    # En el texto solo se buscan las carpetas con nombre distintivo («Módulo N
    # - ...»); «utils» y «Referencias» son palabras corrientes y sus archivos
    # ya se buscan por nombre.
    agujas = set()
    for texto in {c for c in carpetas if c.startswith("Módulo ")} | nombres:
        agujas |= variantes(texto)
    patron = re.compile("|".join(sorted(map(re.escape, agujas), key=len, reverse=True)),
                        re.IGNORECASE)

    archivos = sorted(p for p in sitio.rglob("*") if p.is_file())
    for archivo in archivos:
        rel = archivo.relative_to(sitio).as_posix()
        if rel.startswith(tuple(f"{c}/" for c in carpetas)) or rel.startswith(PREFIJOS_LEGADO):
            problemas.append(f"{rel}: está dentro de una carpeta del legado")
        if archivo.name.lower() in nombres_min:
            problemas.append(f"{rel}: tiene el nombre de un archivo del legado")
        if archivo.suffix.lower() in EXTENSIONES_PROHIBIDAS:
            problemas.append(f"{rel}: tipo de archivo prohibido en el sitio ({archivo.suffix})")
        if archivo.suffix.lower() in EXTENSIONES_TEXTO:
            datos = archivo.read_bytes()
            if datos.lstrip().startswith(PUNTERO_LFS):
                problemas.append(f"{rel}: es un puntero de Git LFS, no el contenido real")
                continue
            texto = datos.decode("utf-8", errors="replace")
            for m in sorted(set(m.group(0) for m in patron.finditer(texto)))[:5]:
                problemas.append(f"{rel}: menciona el legado ({m!r})")

    # Navegación: el fuente debe ser HTML real y estar incluido en cada página.
    nav = raiz / "assets" / "navegacion.html"
    datos_nav = nav.read_bytes() if nav.is_file() else b""
    if not datos_nav:
        problemas.append("assets/navegacion.html: no existe o está vacío")
    elif datos_nav.lstrip().startswith(PUNTERO_LFS):
        problemas.append("assets/navegacion.html: es un puntero de Git LFS")
    else:
        texto_nav = datos_nav.decode("utf-8").replace("\r\n", "\n").strip()
        estructura = Estructura()
        estructura.feed(texto_nav)
        estructura.close()
        if not texto_nav.startswith("<") or estructura.etiquetas == 0:
            problemas.append("assets/navegacion.html: no empieza por una etiqueta HTML")
        if estructura.errores or estructura.pila:
            detalle = estructura.errores + [f"<{t}> sin cerrar" for t in estructura.pila]
            problemas.append("assets/navegacion.html: HTML mal formado: " + "; ".join(detalle[:3]))
        # Marca: la primera línea con contenido tras la etiqueta inicial.
        lineas = [l.strip() for l in texto_nav.splitlines()[1:] if l.strip()]
        marca = lineas[0] if lineas else texto_nav
        for pagina in (p for p in archivos if p.suffix == ".html"):
            if marca not in pagina.read_text(encoding="utf-8", errors="replace"):
                rel = pagina.relative_to(sitio).as_posix()
                problemas.append(f"{rel}: no incluye la navegación (assets/navegacion.html)")

    curso_js = sitio / "assets" / "curso.js"
    if not curso_js.is_file():
        problemas.append("assets/curso.js: falta en el sitio (resources de _quarto.yml)")

    # Recursos locales enlazados que no existen.
    for pagina in (p for p in archivos if p.suffix == ".html"):
        lector = Referencias()
        lector.feed(pagina.read_text(encoding="utf-8", errors="replace"))
        for url in sorted(set(lector.urls)):
            if not es_local(url):
                continue
            ruta = unquote(urlsplit(url).path)
            if not ruta:
                continue
            destino = (sitio / ruta.lstrip("/")) if ruta.startswith("/") else (pagina.parent / ruta)
            destino = destino.resolve()
            if destino.is_dir():
                destino = destino / "index.html"
            if not destino.exists():
                rel = pagina.relative_to(sitio).as_posix()
                problemas.append(f"{rel}: enlaza un recurso local inexistente ({url})")

    return problemas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raiz", type=Path, default=Path.cwd(),
                        help="raíz del repositorio (por defecto, la carpeta actual)")
    raiz = parser.parse_args().raiz.resolve()

    problemas = comprobar(raiz)
    if problemas:
        print(f"El sitio NO pasa la comprobación ({len(problemas)} problemas):")
        for p in problemas:
            print(f"  - {p}")
        return 1
    n = sum(1 for p in (raiz / "_book").rglob("*") if p.is_file())
    carpetas, nombres = inventario_legado(raiz)
    print(f"Sitio correcto: {n} archivos revisados en _book/; "
          f"legado excluido ({len(carpetas)} carpetas, {len(nombres)} nombres distintivos).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
