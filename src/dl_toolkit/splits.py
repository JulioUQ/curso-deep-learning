"""Particiones y sus controles para los datos de la planta.

Dos tipos de partición, con su comprobación correspondiente:

- Por grupos (``particion_por_grupos`` y ``comprobar_grupos_disjuntos``):
  todas las filas de un grupo van a la misma partición. Se usa con
  ``pieza_id`` en las imágenes (una pieza y sus variantes juntas), con
  ``plantilla_id`` en los partes (ninguna plantilla en dos particiones) y,
  en el proyecto, con ``maquina_id`` para evaluar en máquinas nuevas.
- Cronológica para ventanas de series (``crear_ventanas``,
  ``particion_cronologica`` y ``comprobar_ventanas_separadas``): cada
  ventana va a la partición de su tramo de tiempo, con un hueco entre
  tramos, y se descartan las que cruzan una frontera. Ninguna observación ni
  ningún objetivo se comparte entre particiones.

Las funciones de comprobación lanzan ``ValueError`` con un mensaje que
explica el problema en lugar de devolver un booleano, para que una práctica
no pueda seguir adelante con una partición defectuosa sin darse cuenta.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = [
    "PARTICIONES",
    "particion_por_grupos",
    "comprobar_grupos_disjuntos",
    "crear_ventanas",
    "particion_cronologica",
    "comprobar_ventanas_separadas",
]

#: Nombres de las particiones, en orden temporal y de uso.
PARTICIONES = ("entrenamiento", "validacion", "prueba")
DESCARTADA = "descartada"


def particion_por_grupos(
    grupos: Sequence,
    fracciones: tuple[float, float, float] = (0.6, 0.2, 0.2),
    semilla: int = 0,
) -> np.ndarray:
    """Asigna cada fila a una partición sin separar ningún grupo.

    Las fracciones se aplican al número de grupos, no de filas: con grupos
    de tamaño parecido las proporciones de filas quedan cerca. Devuelve un
    array con ``"entrenamiento"``, ``"validacion"`` o ``"prueba"`` por fila.
    Cada partición recibe al menos un grupo.
    """
    fr = np.asarray(fracciones, dtype=float)
    if fr.shape != (3,) or np.any(fr <= 0) or not np.isclose(fr.sum(), 1.0):
        raise ValueError("fracciones debe tener tres valores positivos que sumen 1")
    grupos = np.asarray(grupos)
    unicos = np.unique(grupos)
    if len(unicos) < 3:
        raise ValueError(f"se necesitan al menos 3 grupos distintos; hay {len(unicos)}")
    orden = np.random.default_rng(semilla).permutation(unicos)
    n_ent = max(1, int(round(fr[0] * len(unicos))))
    n_val = max(1, int(round(fr[1] * len(unicos))))
    n_ent = min(n_ent, len(unicos) - 2)
    n_val = min(n_val, len(unicos) - n_ent - 1)
    destino = {}
    for i, g in enumerate(orden):
        destino[g] = PARTICIONES[0] if i < n_ent else PARTICIONES[1] if i < n_ent + n_val else PARTICIONES[2]
    return np.array([destino[g] for g in grupos], dtype=object)


def comprobar_grupos_disjuntos(grupos: Sequence, particiones: Sequence, nombre: str = "grupo") -> None:
    """Falla si algún grupo aparece en más de una partición.

    Ignora las filas marcadas como ``"descartada"``. ``nombre`` solo sirve
    para el mensaje (por ejemplo, ``"pieza_id"``).
    """
    tabla = pd.DataFrame({"g": np.asarray(grupos), "p": np.asarray(particiones, dtype=object)})
    if len(tabla) == 0:
        raise ValueError("no hay filas que comprobar")
    tabla = tabla[tabla["p"] != DESCARTADA]
    desconocidas = set(tabla["p"]) - set(PARTICIONES)
    if desconocidas:
        raise ValueError(f"particiones desconocidas: {sorted(desconocidas)}")
    cuenta = tabla.groupby("g")["p"].nunique()
    repetidos = cuenta[cuenta > 1]
    if len(repetidos):
        ejemplos = ", ".join(map(str, repetidos.index[:5]))
        raise ValueError(
            f"{len(repetidos)} valores de {nombre} aparecen en más de una partición (por ejemplo: {ejemplos})"
        )


def crear_ventanas(
    series: pd.DataFrame,
    longitud: int,
    horizonte: int = 1,
    paso: int = 1,
) -> pd.DataFrame:
    """Índice de ventanas de entrada y objetivo sobre series horarias.

    Para cada máquina (``maquina_id``), una ventana usa ``longitud`` medidas
    consecutivas como entrada y la medida ``horizonte`` pasos después de la
    última como objetivo. Devuelve una fila por ventana con ``maquina_id``,
    ``fila_inicio`` (posición en ``series`` de la primera medida),
    ``inicio``, ``fin_entrada`` e ``instante_objetivo``. No copia los
    valores: la práctica los extrae con las posiciones.

    Exige que ``series`` esté ordenada por máquina e instante, sin
    instantes repetidos.
    """
    if longitud < 1 or horizonte < 1 or paso < 1:
        raise ValueError("longitud, horizonte y paso deben ser al menos 1")
    ordenada = series.sort_values(["maquina_id", "instante"], kind="stable")
    if not ordenada.index.equals(series.index):
        raise ValueError("series debe estar ordenada por maquina_id e instante")
    if series.duplicated(["maquina_id", "instante"]).any():
        raise ValueError("series tiene instantes repetidos para una misma máquina")

    instantes = series["instante"].to_numpy()
    trozos = []
    posicion = 0
    for maquina, n in series.groupby("maquina_id", sort=False).size().items():
        ultimo_inicio = n - longitud - horizonte
        if ultimo_inicio >= 0:
            inicios = posicion + np.arange(0, ultimo_inicio + 1, paso)
            trozos.append(
                pd.DataFrame(
                    {
                        "maquina_id": maquina,
                        "fila_inicio": inicios,
                        "inicio": instantes[inicios],
                        "fin_entrada": instantes[inicios + longitud - 1],
                        "instante_objetivo": instantes[inicios + longitud - 1 + horizonte],
                    }
                )
            )
        posicion += n
    if not trozos:
        raise ValueError("ninguna máquina tiene medidas suficientes para una ventana")
    return pd.concat(trozos, ignore_index=True)


def particion_cronologica(
    ventanas: pd.DataFrame,
    corte_validacion,
    corte_prueba,
    hueco=pd.Timedelta(0),
) -> np.ndarray:
    """Reparte ventanas en tramos de tiempo separados por un hueco.

    - entrenamiento: ventanas cuyo objetivo es anterior a ``corte_validacion``;
    - validación: empiezan en ``corte_validacion + hueco`` o después y su
      objetivo es anterior a ``corte_prueba``;
    - prueba: empiezan en ``corte_prueba + hueco`` o después;
    - el resto cruza una frontera y queda ``"descartada"``.

    Así ninguna medida (de entrada u objetivo) se comparte entre
    particiones, y entre el último objetivo de una partición y la primera
    entrada de la siguiente pasa más tiempo que ``hueco``.
    """
    corte_validacion, corte_prueba = pd.Timestamp(corte_validacion), pd.Timestamp(corte_prueba)
    hueco = pd.Timedelta(hueco)
    if hueco < pd.Timedelta(0):
        raise ValueError("el hueco no puede ser negativo")
    if not corte_validacion + hueco < corte_prueba:
        raise ValueError("corte_prueba debe ser posterior a corte_validacion + hueco")
    inicio = ventanas["inicio"].to_numpy()
    objetivo = ventanas["instante_objetivo"].to_numpy()
    resultado = np.full(len(ventanas), DESCARTADA, dtype=object)
    resultado[objetivo < np.datetime64(corte_validacion)] = PARTICIONES[0]
    resultado[(inicio >= np.datetime64(corte_validacion + hueco)) & (objetivo < np.datetime64(corte_prueba))] = PARTICIONES[1]
    resultado[inicio >= np.datetime64(corte_prueba + hueco)] = PARTICIONES[2]
    return resultado


def comprobar_ventanas_separadas(
    ventanas: pd.DataFrame,
    particiones: Sequence,
    hueco=pd.Timedelta(0),
) -> None:
    """Falla si dos particiones comparten medidas o no respetan el hueco.

    Para cada par de particiones consecutivas exige que el último instante
    usado por la anterior (su último objetivo) más ``hueco`` sea anterior al
    primer instante usado por la siguiente (su primera entrada). Ignora las
    ventanas descartadas y las particiones vacías.
    """
    hueco = pd.Timedelta(hueco)
    p = np.asarray(particiones, dtype=object)
    if len(p) != len(ventanas):
        raise ValueError("particiones y ventanas tienen longitudes distintas")
    desconocidas = set(p) - set(PARTICIONES) - {DESCARTADA}
    if desconocidas:
        raise ValueError(f"particiones desconocidas: {sorted(desconocidas)}")
    tramos = []
    for nombre in PARTICIONES:
        k = p == nombre
        if k.any():
            tramos.append((nombre, ventanas["inicio"].to_numpy()[k].min(), ventanas["instante_objetivo"].to_numpy()[k].max()))
    for (a, _, fin_a), (b, ini_b, _) in zip(tramos, tramos[1:]):
        if not fin_a + np.timedelta64(hueco) < ini_b:
            raise ValueError(
                f"{a} y {b} no están separadas: {a} usa medidas hasta {pd.Timestamp(fin_a)} y "
                f"{b} empieza en {pd.Timestamp(ini_b)} (hueco exigido: {hueco})"
            )
