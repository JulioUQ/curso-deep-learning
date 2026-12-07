"""Ciclo de entrenamiento reutilizable del curso.

Es el ciclo explícito del Módulo 1 (``entrenar_red``), extraído a funciones
para que los módulos siguientes no tengan que repetirlo:

- ``entrenar_epoca``: una pasada por el entrenamiento en lotes barajados, en
  modo ``train``: hacia delante, pérdida, ``zero_grad``, ``backward`` y
  ``step``. Devuelve la pérdida media por ejemplo.
- ``perdida_media``: la pérdida de un conjunto en modo ``eval`` y sin
  gradientes; no cambia ningún parámetro ni ninguna estadística.
- ``predecir``: las salidas del modelo (logits) en modo ``eval`` y sin
  gradientes.
- ``entrenar``: repite épocas, mide la validación al final de cada una,
  guarda una copia independiente del estado de la mejor época, se detiene
  si la validación deja de mejorar durante ``paciencia`` épocas y restaura
  ese estado antes de devolver el control.

Las pérdidas por lote se promedian ponderando por el tamaño de cada lote,
de modo que un último lote más pequeño no pesa más que los demás. Por eso
la función de pérdida debe devolver la media por ejemplo
(``reduction="mean"``, la opción por defecto de PyTorch).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd
import torch
from torch import nn

__all__ = [
    "ResultadoEntrenamiento",
    "entrenar_epoca",
    "perdida_media",
    "predecir",
    "entrenar",
]


@dataclass
class ResultadoEntrenamiento:
    """Lo que devuelve ``entrenar``.

    - ``historial``: una fila por época (índice ``epoca``, desde 1) con las
      columnas ``entrenamiento`` (pérdida media de los lotes de esa época,
      en modo ``train``) y ``validacion`` (pérdida en modo ``eval`` al final
      de la época).
    - ``mejor_epoca`` y ``mejor_perdida``: la época con menor pérdida de
      validación y esa pérdida.
    - ``mejor_estado``: copia independiente del ``state_dict`` de esa época
      (parámetros y *buffers*, como las estadísticas de BatchNorm). El modelo
      ya la tiene cargada al terminar ``entrenar``.
    - ``detenido_antes``: ``True`` si la parada temprana cortó el
      entrenamiento antes de ``epocas``.
    """

    historial: pd.DataFrame
    mejor_epoca: int
    mejor_perdida: float
    mejor_estado: dict[str, torch.Tensor] = field(repr=False)
    detenido_antes: bool

    @property
    def epocas_ejecutadas(self) -> int:
        return len(self.historial)


def _ajustar_forma(salida: torch.Tensor, objetivo: torch.Tensor) -> torch.Tensor:
    """Quita la última dimensión si la salida es ``(n, 1)`` y el objetivo ``(n,)``.

    Evita la trampa de *broadcasting* del Módulo 1: restar ``(n, 1)`` y
    ``(n,)`` da una matriz ``(n, n)`` sin ningún aviso.
    """
    if salida.ndim == objetivo.ndim + 1 and salida.shape[-1] == 1 and salida.shape[:-1] == objetivo.shape:
        return salida.squeeze(-1)
    return salida


def _comprobar(X: torch.Tensor, y: torch.Tensor, tam_lote: int) -> None:
    if len(X) != len(y):
        raise ValueError(f"X tiene {len(X)} filas e y tiene {len(y)}")
    if len(X) == 0:
        raise ValueError("no hay filas")
    if tam_lote < 1:
        raise ValueError("tam_lote debe ser al menos 1")


def _comprobar_reduccion(funcion_perdida: nn.Module) -> None:
    reduccion = getattr(funcion_perdida, "reduction", "mean")
    if reduccion != "mean":
        raise ValueError(
            f"la función de pérdida debe promediar por ejemplo (reduction='mean'); tiene {reduccion!r}"
        )


def entrenar_epoca(
    modelo: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    optimizador: torch.optim.Optimizer,
    funcion_perdida: nn.Module,
    tam_lote: int = 64,
    generador: torch.Generator | None = None,
) -> float:
    """Una época de entrenamiento en lotes barajados. Devuelve la pérdida media.

    La media pondera cada lote por su número de filas: es la media por
    ejemplo de las pérdidas que ha visto el optimizador, calculadas en modo
    ``train`` (con *dropout* activo, por ejemplo) y con los pesos de cada
    momento de la época.
    """
    _comprobar(X, y, tam_lote)
    _comprobar_reduccion(funcion_perdida)
    modelo.train()                                        # dropout y BatchNorm en modo entrenamiento
    orden = torch.randperm(len(X), generator=generador)
    suma = 0.0
    for inicio in range(0, len(orden), tam_lote):
        indices = orden[inicio:inicio + tam_lote]
        salida = _ajustar_forma(modelo(X[indices]), y[indices])  # 1. hacia delante
        perdida = funcion_perdida(salida, y[indices])            # 2. pérdida
        optimizador.zero_grad()                                  #    borrar gradientes anteriores
        perdida.backward()                                       # 3. hacia atrás: gradientes
        optimizador.step()                                       # 4. actualización
        suma += perdida.item() * len(indices)
    return suma / len(orden)


def perdida_media(
    modelo: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    funcion_perdida: nn.Module,
    tam_lote: int = 1024,
) -> float:
    """Pérdida media por ejemplo en modo ``eval`` y sin gradientes.

    No cambia los parámetros ni las estadísticas de BatchNorm. Deja el
    modelo en modo ``eval``.
    """
    _comprobar(X, y, tam_lote)
    _comprobar_reduccion(funcion_perdida)
    modelo.eval()
    suma = 0.0
    with torch.no_grad():
        for inicio in range(0, len(X), tam_lote):
            Xl, yl = X[inicio:inicio + tam_lote], y[inicio:inicio + tam_lote]
            suma += funcion_perdida(_ajustar_forma(modelo(Xl), yl), yl).item() * len(Xl)
    return suma / len(X)


def predecir(modelo: nn.Module, X: torch.Tensor, tam_lote: int = 1024) -> torch.Tensor:
    """Salidas del modelo (por ejemplo, logits) en modo ``eval`` y sin gradientes.

    Una salida de forma ``(n, 1)`` se devuelve como ``(n,)``.
    """
    if tam_lote < 1:
        raise ValueError("tam_lote debe ser al menos 1")
    modelo.eval()
    with torch.no_grad():
        partes = [modelo(X[i:i + tam_lote]) for i in range(0, len(X), tam_lote)]
    salida = torch.cat(partes)
    return salida.squeeze(-1) if salida.ndim == 2 and salida.shape[1] == 1 else salida


def _copiar_estado(modelo: nn.Module) -> dict[str, torch.Tensor]:
    """Copia independiente del estado: no comparte memoria con el modelo."""
    return {nombre: valor.detach().clone() for nombre, valor in modelo.state_dict().items()}


def entrenar(
    modelo: nn.Module,
    X_ent: torch.Tensor,
    y_ent: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    optimizador: torch.optim.Optimizer,
    funcion_perdida: nn.Module | None = None,
    epocas: int = 100,
    tam_lote: int = 64,
    paciencia: int | None = None,
    semilla: int = 0,
) -> ResultadoEntrenamiento:
    """Entrena, elige la época por validación y restaura su estado.

    Criterio de selección: la época con **menor pérdida de validación** (en
    caso de empate, la primera). Con ``paciencia=None`` se ejecutan todas
    las épocas; con un entero, el entrenamiento se detiene cuando pasan
    ``paciencia`` épocas seguidas sin mejorar ese mínimo (parada temprana).
    En los dos casos el modelo termina con el estado de la mejor época y en
    modo ``eval``.

    ``semilla`` fija el orden de los lotes y el azar del *dropout*. Se usa
    dentro de ``torch.random.fork_rng``, así que no altera el generador
    global de quien llama. La inicialización del modelo es responsabilidad
    de quien lo crea.

    ``funcion_perdida`` es ``nn.BCEWithLogitsLoss()`` por defecto: el modelo
    debe devolver logits.
    """
    if epocas < 1:
        raise ValueError("epocas debe ser al menos 1")
    if paciencia is not None and paciencia < 1:
        raise ValueError("paciencia debe ser None o al menos 1")
    _comprobar(X_val, y_val, tam_lote)
    funcion_perdida = funcion_perdida if funcion_perdida is not None else nn.BCEWithLogitsLoss()

    filas = []
    mejor_epoca, mejor_perdida, mejor_estado = 0, math.inf, None
    detenido_antes = False
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(semilla)                           # azar del dropout
        generador = torch.Generator().manual_seed(semilla)   # orden de los lotes
        for epoca in range(1, epocas + 1):
            perdida_ent = entrenar_epoca(modelo, X_ent, y_ent, optimizador, funcion_perdida, tam_lote, generador)
            perdida_val = perdida_media(modelo, X_val, y_val, funcion_perdida)
            filas.append({"epoca": epoca, "entrenamiento": perdida_ent, "validacion": perdida_val})
            if perdida_val < mejor_perdida:
                mejor_epoca, mejor_perdida, mejor_estado = epoca, perdida_val, _copiar_estado(modelo)
            elif paciencia is not None and epoca - mejor_epoca >= paciencia:
                detenido_antes = epoca < epocas
                break

    if mejor_estado is None:
        # Solo ocurre si la validación nunca fue finita (por ejemplo, NaN por divergencia).
        raise RuntimeError("la pérdida de validación no fue finita en ninguna época")
    modelo.load_state_dict(mejor_estado)
    modelo.eval()
    historial = pd.DataFrame(filas).set_index("epoca")
    return ResultadoEntrenamiento(historial, mejor_epoca, mejor_perdida, mejor_estado, detenido_antes)
