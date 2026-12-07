"""Pruebas de los controles de partición (dl_toolkit.splits).

Cada control tiene al menos un caso que debe pasar y otro que debe fallar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dl_toolkit import synthetic_plant as sp
from dl_toolkit.splits import (
    PARTICIONES,
    comprobar_grupos_disjuntos,
    comprobar_ventanas_separadas,
    crear_ventanas,
    particion_cronologica,
    particion_por_grupos,
)

# --- Piezas y variantes juntas ----------------------------------------------


def test_piezas_y_variantes_quedan_juntas():
    m = sp.generar_imagenes(50, 2, tam=16, semilla=1).metadatos
    part = particion_por_grupos(m["pieza_id"], semilla=0)
    comprobar_grupos_disjuntos(m["pieza_id"], part, nombre="pieza_id")
    assert set(part) == set(PARTICIONES)
    # 60/20/20 de 50 piezas: 30, 10 y 10 piezas (90, 30 y 30 imágenes).
    assert pd.Series(part).value_counts().to_dict() == {"entrenamiento": 90, "validacion": 30, "prueba": 30}


def test_falla_si_las_variantes_se_reparten_por_filas():
    m = sp.generar_imagenes(50, 2, tam=16, semilla=1).metadatos
    por_filas = np.random.default_rng(0).choice(PARTICIONES, size=len(m))
    with pytest.raises(ValueError, match="pieza_id"):
        comprobar_grupos_disjuntos(m["pieza_id"], por_filas, nombre="pieza_id")


# --- Plantillas de texto sin cruces -----------------------------------------


def test_plantillas_sin_cruces():
    p = sp.generar_partes(400, semilla=2)
    part = particion_por_grupos(p["plantilla_id"], semilla=3)
    comprobar_grupos_disjuntos(p["plantilla_id"], part, nombre="plantilla_id")
    plantillas = {k: set(p.loc[part == k, "plantilla_id"]) for k in PARTICIONES}
    assert [len(plantillas[k]) for k in PARTICIONES] == [6, 2, 2]


def test_falla_si_una_plantilla_cruza_particiones():
    p = sp.generar_partes(400, semilla=2)
    part = particion_por_grupos(p["plantilla_id"], semilla=3).copy()
    fila = np.flatnonzero(part == "entrenamiento")[0]
    part[fila] = "prueba"  # una sola fila de la plantilla pasa a prueba
    with pytest.raises(ValueError, match="plantilla_id"):
        comprobar_grupos_disjuntos(p["plantilla_id"], part, nombre="plantilla_id")


def test_maquinas_nuevas_en_el_proyecto_usan_el_mismo_control():
    # Evaluación en máquinas nuevas: ninguna máquina de desarrollo en evaluación.
    desarrollo = ["MP001", "MP002", "MP003"]
    evaluacion = ["MP004", "MP005"]
    grupos = desarrollo + evaluacion
    comprobar_grupos_disjuntos(grupos, ["entrenamiento"] * 3 + ["prueba"] * 2, nombre="maquina_id")
    with pytest.raises(ValueError, match="maquina_id"):
        comprobar_grupos_disjuntos(grupos + ["MP001"], ["entrenamiento"] * 3 + ["prueba"] * 3, nombre="maquina_id")


def test_particion_por_grupos_valida_sus_entradas():
    with pytest.raises(ValueError):
        particion_por_grupos(["a", "b"])
    with pytest.raises(ValueError):
        particion_por_grupos(list("abcde"), fracciones=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError, match="desconocidas"):
        comprobar_grupos_disjuntos(["a"], ["test"])


# --- Ventanas temporales ------------------------------------------------------


@pytest.fixture(scope="module")
def series():
    return sp.generar_series(3, 24 * 20, semilla=5)


def test_crear_ventanas(series):
    v = crear_ventanas(series, longitud=24, horizonte=6)
    assert len(v) == 3 * (24 * 20 - 24 - 6 + 1)
    assert (v["fin_entrada"] - v["inicio"] == pd.Timedelta(hours=23)).all()
    assert (v["instante_objetivo"] - v["fin_entrada"] == pd.Timedelta(hours=6)).all()
    # Las posiciones apuntan a la primera medida de cada ventana.
    assert (series["instante"].to_numpy()[v["fila_inicio"]] == v["inicio"].to_numpy()).all()
    assert (series["maquina_id"].to_numpy()[v["fila_inicio"]] == v["maquina_id"].to_numpy()).all()


def test_crear_ventanas_exige_orden(series):
    with pytest.raises(ValueError, match="ordenada"):
        crear_ventanas(series.iloc[::-1], longitud=24)


def test_particion_cronologica_con_hueco(series):
    v = crear_ventanas(series, longitud=24, horizonte=6)
    hueco = pd.Timedelta(hours=24)
    part = particion_cronologica(v, "2026-01-17", "2026-01-21", hueco=hueco)
    comprobar_ventanas_separadas(v, part, hueco=hueco)
    assert set(part) == {*PARTICIONES, "descartada"}

    # Ninguna medida (entrada u objetivo) se comparte entre particiones.
    usadas = {}
    for k in PARTICIONES:
        sel = v[part == k]
        usadas[k] = (sel["inicio"].min(), sel["instante_objetivo"].max())
    assert usadas["validacion"][0] - usadas["entrenamiento"][1] > hueco
    assert usadas["prueba"][0] - usadas["validacion"][1] > hueco


def test_falla_si_las_ventanas_se_reparten_al_azar(series):
    v = crear_ventanas(series, longitud=24, horizonte=6)
    al_azar = np.random.default_rng(0).choice(PARTICIONES, size=len(v))
    with pytest.raises(ValueError, match="no están separadas"):
        comprobar_ventanas_separadas(v, al_azar)


def test_falla_si_falta_el_hueco_exigido(series):
    v = crear_ventanas(series, longitud=24, horizonte=6)
    sin_hueco = particion_cronologica(v, "2026-01-17", "2026-01-21", hueco=pd.Timedelta(0))
    comprobar_ventanas_separadas(v, sin_hueco)  # sin hueco exigido: válida
    with pytest.raises(ValueError, match="hueco exigido"):
        comprobar_ventanas_separadas(v, sin_hueco, hueco=pd.Timedelta(hours=24))


def test_particion_cronologica_valida_los_cortes(series):
    v = crear_ventanas(series, longitud=24)
    with pytest.raises(ValueError):
        particion_cronologica(v, "2026-01-17", "2026-01-17 12:00", hueco=pd.Timedelta(hours=24))
    with pytest.raises(ValueError):
        particion_cronologica(v, "2026-01-17", "2026-01-21", hueco=pd.Timedelta(hours=-1))
