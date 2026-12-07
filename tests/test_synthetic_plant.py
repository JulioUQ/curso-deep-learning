"""Pruebas del generador de la planta sintética (dl_toolkit.synthetic_plant).

Hay dos clases de pruebas:

- Propiedades que deben valer con cualquier versión de NumPy y pandas:
  reproducibilidad con la misma semilla, independencia del orden de las
  llamadas, esquema, rangos, claves y ausencia de información futura.
- Una huella exacta (``test_huella_instantanea``) con los valores que produce
  NumPy 2.x en la versión probada (2.5.5). NumPy no garantiza que los flujos de
  ``Generator`` sean idénticos entre versiones; si una versión nueva cambia un
  algoritmo de muestreo, esa prueba fallará aunque el generador sea correcto, y
  habrá que revisar los valores de referencia.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dl_toolkit import synthetic_plant as sp

PREDICTORES = [c for c, *_ in sp.PREDICTORES_INSTANTANEA]

# Tamaños pequeños para que las pruebas sean rápidas.
PROYECTO_PEQUENO = dict(n_maquinas=8, n_dias=20, incluir_imagenes=False)


def _proyecto(semilla=sp.SEMILLA_DESARROLLO, **kw):
    return sp.generar_proyecto(semilla=semilla, **{**PROYECTO_PEQUENO, **kw})


# --- Reproducibilidad --------------------------------------------------------


@pytest.mark.parametrize(
    "generar",
    [
        lambda s: sp.generar_instantanea(300, semilla=s),
        lambda s: sp.generar_imagenes(20, 2, semilla=s).metadatos,
        lambda s: sp.generar_series(3, 100, semilla=s),
        lambda s: sp.generar_partes(200, semilla=s),
    ],
    ids=["instantanea", "imagenes", "series", "partes"],
)
def test_misma_semilla_mismos_datos_y_semilla_distinta_cambia(generar):
    a, b, c = generar(11), generar(11), generar(12)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_imagenes_reproducibles():
    a, b = sp.generar_imagenes(15, 2, semilla=5), sp.generar_imagenes(15, 2, semilla=5)
    np.testing.assert_array_equal(a.imagenes, b.imagenes)
    assert not np.array_equal(a.imagenes, sp.generar_imagenes(15, 2, semilla=6).imagenes)


def test_proyecto_reproducible():
    a, b = _proyecto(3), _proyecto(3)
    for campo in ("sensores", "partes", "inspecciones", "eventos", "predicciones"):
        pd.testing.assert_frame_equal(getattr(a, campo), getattr(b, campo))
    assert not a.sensores.equals(_proyecto(4).sensores)


def test_orden_de_llamadas_no_altera_cada_modalidad():
    primero_tabla = sp.generar_instantanea(200, semilla=9)
    imagenes_despues = sp.generar_imagenes(10, 1, semilla=9)
    partes_despues = sp.generar_partes(100, semilla=9)

    partes_antes = sp.generar_partes(100, semilla=9)
    imagenes_antes = sp.generar_imagenes(10, 1, semilla=9)
    tabla_despues = sp.generar_instantanea(200, semilla=9)

    pd.testing.assert_frame_equal(primero_tabla, tabla_despues)
    pd.testing.assert_frame_equal(partes_antes, partes_despues)
    np.testing.assert_array_equal(imagenes_antes.imagenes, imagenes_despues.imagenes)


def test_semilla_debe_ser_un_entero_explicito():
    for mala in (None, 1.5, "1", True):
        with pytest.raises(TypeError):
            sp.generar_instantanea(10, semilla=mala)
    with pytest.raises(ValueError):
        sp.generar_instantanea(10, semilla=-1)


@pytest.mark.skipif(not np.__version__.startswith("2."), reason="huella registrada con NumPy 2.x")
def test_huella_instantanea():
    """Valores exactos con la semilla de desarrollo (NumPy 2.5.5, pandas 3.1.2).

    Cubre el DataFrame redondeado que devuelve la función: la primera fila,
    las sumas por columna (con tolerancia de 1e-6 para la suma en coma
    flotante) y el número exacto de filas en riesgo.
    """
    d = sp.generar_instantanea()
    assert d.iloc[0].to_dict() == {
        "maquina_id": "MT00001",
        "temperatura_c": 72.9,
        "vibracion_mm_s": 1.69,
        "presion_bar": 5.13,
        "carga_pct": 49.9,
        "horas_desde_mantenimiento": 129,
        "antiguedad_anios": 9.6,
        "en_riesgo": 0,
    }
    sumas = {
        "temperatura_c": 139468.0,
        "vibracion_mm_s": 5536.88,
        "presion_bar": 11977.4,
        "carga_pct": 121531.2,
        "horas_desde_mantenimiento": 719955.0,
        "antiguedad_anios": 20498.9,
    }
    for columna, esperado in sumas.items():
        assert d[columna].sum() == pytest.approx(esperado, abs=1e-6)
    assert int(d["en_riesgo"].sum()) == 770


# --- Instantánea tabular (Módulo 1) ------------------------------------------


def test_esquema_de_la_instantanea():
    d = sp.generar_instantanea(500, semilla=1)
    assert list(d.columns) == ["maquina_id", *PREDICTORES, "en_riesgo"]
    assert d["maquina_id"].is_unique and d["maquina_id"].str.fullmatch(r"MT\d{5}").all()
    for columna, _unidad, tipo, (minimo, maximo) in sp.PREDICTORES_INSTANTANEA:
        assert str(d[columna].dtype) == tipo
        assert d[columna].between(minimo, maximo).all(), columna
    assert str(d["en_riesgo"].dtype) == "int64"
    assert set(d["en_riesgo"].unique()) == {0, 1}
    assert not d.isna().any().any()


@pytest.mark.parametrize("semilla", [sp.SEMILLA_DESARROLLO, 1, 2, 3])
def test_instantanea_tiene_ambas_clases_y_senal_sin_campos_que_revelen_la_etiqueta(semilla):
    d = sp.generar_instantanea(2000, semilla=semilla)
    tasa = d["en_riesgo"].mean()
    assert 0.25 < tasa < 0.55

    # Ningún predictor separa las clases por sí solo.
    for columna in PREDICTORES:
        auc = roc_auc_score(d["en_riesgo"], d[columna])
        assert max(auc, 1 - auc) < 0.8, columna

    # Una regresión logística supera claramente a la referencia (AUC 0,5)
    # sin acercarse a un acierto perfecto.
    X_ent, X_val, y_ent, y_val = train_test_split(
        d[PREDICTORES], d["en_riesgo"], test_size=0.3, random_state=0, stratify=d["en_riesgo"]
    )
    modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_ent, y_ent)
    auc = roc_auc_score(y_val, modelo.predict_proba(X_val)[:, 1])
    assert 0.65 < auc < 0.9


# --- Imágenes ----------------------------------------------------------------


def test_imagenes_piezas_y_variantes():
    lote = sp.generar_imagenes(30, 2, tam=24, semilla=2)
    m = lote.metadatos
    assert lote.imagenes.shape == (90, 1, 24, 24) and lote.imagenes.dtype == np.float32
    assert lote.imagenes.min() >= 0.0 and lote.imagenes.max() <= 1.0
    assert list(m.columns) == ["imagen_id", "pieza_id", "variante", "es_original", "defecto"]
    assert m["imagen_id"].is_unique
    por_pieza = m.groupby("pieza_id")
    assert (por_pieza.size() == 3).all()
    assert (por_pieza["es_original"].sum() == 1).all()
    assert (por_pieza["defecto"].nunique() == 1).all()
    assert (m["es_original"] == (m["variante"] == 0)).all()
    assert set(m["defecto"]) == set(sp.CLASES_DEFECTO)
    # Clases equilibradas entre piezas originales.
    assert m.loc[m["es_original"], "defecto"].value_counts().tolist() == [10, 10, 10]
    # Las variantes son la misma pieza, pero no una copia idéntica.
    assert not np.array_equal(lote.imagenes[0], lote.imagenes[1])


# --- Series de sensores ------------------------------------------------------


def test_series_ordenadas_horarias_y_con_unidades():
    s = sp.generar_series(4, 72, semilla=3)
    assert list(s.columns) == ["maquina_id", "instante", *[c for c, _ in sp.SENSORES]]
    assert len(s) == 4 * 72 and not s.isna().any().any()
    pd.testing.assert_frame_equal(s, s.sort_values(["maquina_id", "instante"]).reset_index(drop=True))
    pasos = s.groupby("maquina_id")["instante"].diff().dropna()
    assert (pasos == pd.Timedelta(hours=1)).all()
    assert s["carga_pct"].between(15, 100).all()


# --- Partes de mantenimiento -------------------------------------------------


def test_partes_esquema_y_clases():
    p = sp.generar_partes(600, semilla=4)
    assert list(p.columns) == ["parte_id", "plantilla_id", "texto", "requiere_intervencion"]
    assert p["parte_id"].is_unique
    assert sorted(p["plantilla_id"].unique()) == [f"T{i:02d}" for i in range(1, 11)]
    assert set(p.groupby("plantilla_id")["requiere_intervencion"].nunique()) == {2}
    assert 0.4 < p["requiere_intervencion"].mean() < 0.6


def test_pares_de_plantillas_dependen_de_negacion_u_orden():
    for plantilla_id, (positiva, negativa) in sp._PLANTILLAS.items():
        a = Counter(re.findall(r"[\w{}]+", positiva.lower()))
        b = Counter(re.findall(r"[\w{}]+", negativa.lower()))
        diferencia = (a - b) + (b - a)
        if plantilla_id in ("T02", "T09"):
            assert diferencia == Counter(), plantilla_id  # mismas palabras, otro orden
        else:
            assert sum(diferencia.values()) <= 4, plantilla_id  # cambio mínimo


# --- Proyecto integrador -----------------------------------------------------


def test_etiqueta_24h_en_los_bordes():
    t = pd.Timestamp("2026-01-10 06:00")
    eventos = pd.DataFrame(
        {
            "maquina_id": ["A", "B", "C", "D", "E"],
            "instante": [t, t + pd.Timedelta(hours=24), t + pd.Timedelta(hours=24, seconds=1), t + pd.Timedelta(hours=1), t + pd.Timedelta(minutes=30)],
            "tipo": ["correctivo", "correctivo", "correctivo", "preventivo", "correctivo"],
        }
    )
    pred = pd.DataFrame({"maquina_id": list("ABCDEF"), "instante_prediccion": [t] * 6})
    assert sp.etiquetar_correctivo_24h(eventos, pred).tolist() == [0, 1, 0, 0, 1, 0]


def test_proyecto_claves_coherentes_y_etiqueta_recalculable():
    pr = _proyecto()
    ids = set(pr.sensores["maquina_id"])
    assert ids == set(pr.predicciones["maquina_id"])
    for tabla in (pr.partes, pr.inspecciones, pr.eventos):
        assert set(tabla["maquina_id"]) <= ids
    assert pr.partes["parte_id"].is_unique and pr.inspecciones["inspeccion_id"].is_unique

    # Etiqueta recalculada a mano desde los eventos.
    corr = pr.eventos[pr.eventos["tipo"] == "correctivo"]
    for fila in pr.predicciones.itertuples():
        t = fila.instante_prediccion
        futuro = corr[(corr["maquina_id"] == fila.maquina_id) & (corr["instante"] > t) & (corr["instante"] <= t + pd.Timedelta(hours=24))]
        assert fila.correctivo_24h == int(len(futuro) > 0)
    assert set(pr.predicciones["correctivo_24h"]) == {0, 1}


def test_fechas_de_prediccion_con_historia_y_futuro_completos():
    pr = _proyecto()
    t = pr.predicciones["instante_prediccion"]
    assert (t.dt.hour == 6).all()
    assert (t - sp.INICIO >= pd.Timedelta(hours=48)).all()
    assert (t + pd.Timedelta(hours=24) <= pr.sensores["instante"].max()).all()
    # Los eventos ocurren a las h:30, entre dos medidas.
    assert (pr.eventos["instante"].dt.minute == 30).all()


def test_proyecto_sin_informacion_futura():
    corto = _proyecto(n_dias=20)
    largo = _proyecto(n_dias=30)
    # Lo simulado hasta un instante no depende de lo que se simule después.
    limite = corto.sensores["instante"].max()
    pd.testing.assert_frame_equal(corto.sensores, largo.sensores[largo.sensores["instante"] <= limite].reset_index(drop=True))
    ev_largo = largo.eventos[largo.eventos["instante"] <= limite].reset_index(drop=True)
    pd.testing.assert_frame_equal(corto.eventos, ev_largo)

    # Los partes posteriores a una avería se registran después de ella (1 a 6 h).
    corr = largo.eventos[largo.eventos["tipo"] == "correctivo"]
    post = largo.partes[largo.partes["plantilla_id"].str.startswith("R")]
    assert len(post) > 0
    for fila in post.itertuples():
        previos = corr[(corr["maquina_id"] == fila.maquina_id) & (corr["instante"] < fila.instante_registro)]
        assert len(previos) and fila.instante_registro - previos["instante"].max() <= pd.Timedelta(hours=6)

    # En una fecha con avería futura, ningún parte disponible la menciona.
    for fila in largo.predicciones[largo.predicciones["correctivo_24h"] == 1].itertuples():
        disponibles = largo.partes[(largo.partes["maquina_id"] == fila.maquina_id) & (largo.partes["instante_registro"] <= fila.instante_prediccion)]
        ultimo_corr = corr[(corr["maquina_id"] == fila.maquina_id) & (corr["instante"] <= fila.instante_prediccion)]["instante"].max()
        menciones = disponibles[disponibles["plantilla_id"].str.startswith("R")]
        if pd.isna(ultimo_corr):
            assert menciones.empty
        else:
            assert (menciones["instante_registro"] - ultimo_corr <= pd.Timedelta(hours=6)).all()


def test_proyecto_imagenes_alineadas_y_opcionales():
    con = _proyecto(incluir_imagenes=True, n_dias=8)
    sin = _proyecto(incluir_imagenes=False, n_dias=8)
    assert sin.imagenes is None
    assert con.imagenes.shape[0] == len(con.inspecciones)
    pd.testing.assert_frame_equal(con.inspecciones, sin.inspecciones)
    pd.testing.assert_frame_equal(con.partes, sin.partes)
    pd.testing.assert_frame_equal(con.sensores, sin.sensores)
