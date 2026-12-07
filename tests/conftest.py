"""Configuración compartida de las pruebas.

Los cuadernos importan dl_toolkit con ``sys.path.append("../../src")``
desde notebooks/NN_slug/. Las pruebas imitan ese mecanismo: insertan la
carpeta src/ de este repositorio al principio de sys.path para que
``import dl_toolkit`` cargue siempre el código del repositorio y nunca una
copia instalada en el entorno.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
