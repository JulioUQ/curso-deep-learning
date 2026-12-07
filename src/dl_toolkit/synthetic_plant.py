"""Planta industrial sintética: datos del curso generados en memoria.

Todas las funciones generan sus datos con NumPy a partir de una semilla
explícita, sin red, sin archivos y sin credenciales. Cada modalidad se genera
por separado, de modo que una práctica solo paga el coste de lo que usa:

- ``generar_instantanea``: tabla de máquinas en un instante, con seis
  predictores y la clase binaria ``en_riesgo`` (Módulos 1 y 2).
- ``generar_imagenes``: imágenes de inspección de piezas, con variantes de
  cada pieza original (Módulos 3 y 6).
- ``generar_series``: series horarias de sensores por máquina (Módulo 4).
- ``generar_partes``: partes de mantenimiento escritos, con pares de
  frases en las que la negación o el orden cambian el significado (Módulo 5).
- ``generar_proyecto``: las tres fuentes anteriores sobre las mismas máquinas,
  derivadas de un estado de degradación simulado y compartido, con la
  etiqueta «mantenimiento correctivo en las próximas 24 horas» (Módulo 7).

Reproducibilidad: cada modalidad usa su propio flujo aleatorio, derivado de la
semilla y de un código fijo de la modalidad con ``numpy.random.SeedSequence``.
Así, el resultado de una llamada no depende de qué otras funciones se hayan
llamado antes ni en qué orden.

El simulador es una caricatura didáctica: sus relaciones se han elegido para
que los modelos tengan algo que aprender, no para describir una planta real.
El apéndice «Datos de la planta» documenta el contrato completo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "SEMILLA_DESARROLLO",
    "PREDICTORES_INSTANTANEA",
    "CLASES_DEFECTO",
    "SENSORES",
    "HORIZONTE_HORAS",
    "LoteImagenes",
    "Proyecto",
    "generar_instantanea",
    "generar_imagenes",
    "generar_series",
    "generar_partes",
    "generar_proyecto",
    "etiquetar_correctivo_24h",
]

#: Semilla por defecto de los datos de desarrollo de todas las prácticas.
SEMILLA_DESARROLLO = 2026

#: Inicio del reloj simulado (lunes). Las fechas son ficticias.
INICIO = pd.Timestamp("2026-01-05 00:00")

#: Horizonte de la etiqueta del proyecto, en horas.
HORIZONTE_HORAS = 24

# Código fijo de cada flujo aleatorio (no cambiar: altera todos los datos).
_FLUJOS = {
    "instantanea": 1,
    "imagenes": 2,
    "series": 3,
    "partes": 4,
    "proyecto_estado": 51,
    "proyecto_partes": 52,
    "proyecto_inspecciones": 53,
}


def _rng(semilla: int, flujo: str) -> np.random.Generator:
    """Generador independiente para un flujo, determinado por la semilla."""
    if isinstance(semilla, bool) or not isinstance(semilla, (int, np.integer)):
        raise TypeError("la semilla debe ser un entero explícito")
    if semilla < 0:
        raise ValueError("la semilla debe ser un entero no negativo")
    return np.random.default_rng(np.random.SeedSequence(int(semilla), spawn_key=(_FLUJOS[flujo],)))


def _sigmoide(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# 1. Instantánea tabular (Módulo 1)
# ---------------------------------------------------------------------------

#: Predictores de la instantánea: (columna, unidad, tipo, valores posibles).
PREDICTORES_INSTANTANEA = (
    ("temperatura_c", "°C", "float64", (40.0, 110.0)),
    ("vibracion_mm_s", "mm/s (RMS)", "float64", (0.3, 20.0)),
    ("presion_bar", "bar", "float64", (2.0, 10.0)),
    ("carga_pct", "% de la capacidad nominal", "float64", (20.0, 100.0)),
    ("horas_desde_mantenimiento", "h", "int64", (0, 720)),
    ("antiguedad_anios", "años", "float64", (0.5, 20.0)),
)


def generar_instantanea(n: int = 2000, semilla: int = SEMILLA_DESARROLLO) -> pd.DataFrame:
    """Estado de ``n`` máquinas distintas en un mismo instante.

    Devuelve un DataFrame con ``maquina_id`` (clave, ``"MT00001"``...), los
    seis predictores de ``PREDICTORES_INSTANTANEA`` y ``en_riesgo`` (0/1).

    La probabilidad de riesgo depende de forma no lineal de los valores
    reales: un umbral en la temperatura, una interacción entre vibración y
    carga, un efecto en U de la presión y un efecto acelerado de las horas
    desde el último mantenimiento. La clase se sortea con esa probabilidad
    y los predictores se observan con ruido de medida, así que ningún modelo
    puede acertar todas las filas.
    """
    if n < 1:
        raise ValueError("n debe ser al menos 1")
    rng = _rng(semilla, "instantanea")

    temp = rng.normal(70.0, 8.0, n)
    vib = rng.lognormal(np.log(2.5), 0.45, n)
    pres = rng.normal(6.0, 0.9, n)
    carga = rng.uniform(20.0, 100.0, n)
    horas = rng.integers(0, 721, n)
    antig = rng.uniform(0.5, 20.0, n)

    z_t = (temp - 70.0) / 8.0
    z_v = np.log(vib / 2.5) / 0.45
    z_p = (pres - 6.0) / 0.9
    logit = (
        -4.2
        + 2.6 * np.maximum(z_t - 0.3, 0.0)
        + 1.6 * z_v * (carga / 60.0)
        + 1.8 * z_p**2
        + 3.0 * (horas / 720.0) ** 3
        + 0.04 * antig
    )
    en_riesgo = (rng.random(n) < _sigmoide(logit)).astype(np.int64)

    # Ruido de medida: lo que se observa no es exactamente el estado real.
    temp_obs = temp + rng.normal(0.0, 1.5, n)
    vib_obs = vib * np.exp(rng.normal(0.0, 0.08, n))
    pres_obs = pres + rng.normal(0.0, 0.1, n)

    datos = {
        "maquina_id": [f"MT{i:05d}" for i in range(1, n + 1)],
        "temperatura_c": np.round(np.clip(temp_obs, 40.0, 110.0), 1),
        "vibracion_mm_s": np.round(np.clip(vib_obs, 0.3, 20.0), 2),
        "presion_bar": np.round(np.clip(pres_obs, 2.0, 10.0), 2),
        "carga_pct": np.round(carga, 1),
        "horas_desde_mantenimiento": horas.astype(np.int64),
        "antiguedad_anios": np.round(antig, 1),
        "en_riesgo": en_riesgo,
    }
    return pd.DataFrame(datos)


# ---------------------------------------------------------------------------
# 2. Imágenes de inspección (Módulos 3 y 6)
# ---------------------------------------------------------------------------

#: Clases de defecto de las imágenes, en el orden de sus códigos 0, 1, 2.
CLASES_DEFECTO = ("sin_defecto", "grieta", "mancha")


@dataclass(frozen=True)
class LoteImagenes:
    """Imágenes y sus metadatos, alineados fila a fila.

    ``imagenes``: ``float32`` de forma ``(N, 1, tam, tam)`` con valores en
    [0, 1] (un canal, formato de PyTorch). ``metadatos``: una fila por imagen
    con ``imagen_id``, ``pieza_id``, ``variante`` (0 = original),
    ``es_original`` y ``defecto``.
    """

    imagenes: np.ndarray
    metadatos: pd.DataFrame


def _dibujar_pieza(rng: np.random.Generator, defecto: str, tam: int) -> np.ndarray:
    """Pieza circular con textura suave y, según la clase, un defecto."""
    yy, xx = np.mgrid[0:tam, 0:tam].astype(np.float64)
    cy, cx = (tam - 1) / 2 + rng.normal(0, 1.0, 2)
    radio = tam * rng.uniform(0.34, 0.42)
    dist = np.hypot(yy - cy, xx - cx)
    pieza = _sigmoide((radio - dist) * 1.5)
    fase, frec = rng.uniform(0, 2 * np.pi, 2), rng.uniform(0.15, 0.35, 2)
    textura = 0.05 * np.sin(frec[0] * xx + fase[0]) * np.cos(frec[1] * yy + fase[1])
    img = 0.12 + pieza * (rng.uniform(0.55, 0.7) + textura)

    if defecto == "grieta":
        ang = rng.uniform(0, np.pi)
        largo = rng.uniform(0.45, 0.85) * radio
        oy, ox = cy + rng.normal(0, radio * 0.2), cx + rng.normal(0, radio * 0.2)
        # Distancia de cada píxel al segmento que forma la grieta.
        dy, dx = np.sin(ang), np.cos(ang)
        t = np.clip((yy - oy) * dy + (xx - ox) * dx, -largo, largo)
        d = np.hypot(yy - (oy + t * dy), xx - (ox + t * dx))
        img -= pieza * rng.uniform(0.25, 0.45) * np.exp(-(d**2) / (2 * 0.6**2))
    elif defecto == "mancha":
        r = radio * rng.uniform(0.5, 0.75)
        a = rng.uniform(0, 2 * np.pi)
        my, mx = cy + r * np.sin(a) * 0.6, cx + r * np.cos(a) * 0.6
        s = rng.uniform(1.5, 3.0)
        signo = rng.choice([-1.0, 1.0])
        img += signo * pieza * rng.uniform(0.15, 0.3) * np.exp(-((yy - my) ** 2 + (xx - mx) ** 2) / (2 * s**2))
    elif defecto != "sin_defecto":
        raise ValueError(f"defecto desconocido: {defecto!r}")

    img += rng.normal(0, 0.03, (tam, tam))
    return np.clip(img, 0.0, 1.0)


def _variante(rng: np.random.Generator, original: np.ndarray) -> np.ndarray:
    """Copia de la pieza vista de otra forma: giro, simetría, desplazamiento, brillo y ruido."""
    img = np.rot90(original, k=int(rng.integers(0, 4)))
    if rng.random() < 0.5:
        img = img[:, ::-1]
    img = np.roll(img, shift=tuple(rng.integers(-2, 3, 2)), axis=(0, 1))
    img = img * rng.uniform(0.9, 1.1) + rng.normal(0, 0.02, img.shape)
    return np.clip(img, 0.0, 1.0)


def generar_imagenes(
    n_piezas: int = 600,
    variantes_por_pieza: int = 2,
    tam: int = 32,
    semilla: int = SEMILLA_DESARROLLO,
) -> LoteImagenes:
    """Imágenes de ``n_piezas`` piezas, cada una con sus variantes.

    Cada pieza tiene una imagen original (``variante`` 0) y
    ``variantes_por_pieza`` copias transformadas de esa misma imagen. Las
    variantes comparten ``pieza_id`` y defecto: si una variante cae en
    entrenamiento y otra en prueba, la prueba deja de medir piezas nuevas.
    Las clases se reparten de forma equilibrada en orden aleatorio.
    """
    if n_piezas < 1 or variantes_por_pieza < 0 or tam < 16:
        raise ValueError("se necesitan n_piezas >= 1, variantes_por_pieza >= 0 y tam >= 16")
    rng = _rng(semilla, "imagenes")
    codigos = rng.permutation(np.arange(n_piezas) % len(CLASES_DEFECTO))

    por_pieza = 1 + variantes_por_pieza
    imagenes = np.empty((n_piezas * por_pieza, 1, tam, tam), dtype=np.float32)
    filas = []
    for i, codigo in enumerate(codigos):
        pieza_id = f"PZ{i + 1:05d}"
        defecto = CLASES_DEFECTO[codigo]
        original = _dibujar_pieza(rng, defecto, tam)
        for v in range(por_pieza):
            img = original if v == 0 else _variante(rng, original)
            imagenes[i * por_pieza + v, 0] = img
            filas.append((f"{pieza_id}-v{v}", pieza_id, v, v == 0, defecto))
    metadatos = pd.DataFrame(filas, columns=["imagen_id", "pieza_id", "variante", "es_original", "defecto"])
    metadatos["variante"] = metadatos["variante"].astype(np.int64)
    return LoteImagenes(imagenes=imagenes, metadatos=metadatos)


# ---------------------------------------------------------------------------
# 3. Estado simulado compartido y series de sensores (Módulos 4 y 7)
# ---------------------------------------------------------------------------

#: Señales de los sensores: (columna, unidad).
SENSORES = (
    ("temperatura_c", "°C"),
    ("vibracion_mm_s", "mm/s (RMS)"),
    ("presion_bar", "bar"),
    ("carga_pct", "% de la capacidad nominal"),
)

# Parámetros por tipo de máquina: temperatura base, vibración base, ritmo de
# degradación por hora.
_TIPOS = {"A": (52.0, 1.8, 1 / 520), "B": (58.0, 2.4, 1 / 430), "C": (63.0, 3.0, 1 / 360)}


def _simular_estado(rng: np.random.Generator, ids: list[str], n_horas: int) -> dict:
    """Degradación horaria latente, señales observadas y mantenimientos.

    En cada hora ``t`` se mide primero y después puede ocurrir un evento:
    un mantenimiento preventivo (por calendario) o uno correctivo (avería,
    más probable cuanto mayor es la degradación). Ambos devuelven la
    degradación a un valor bajo. Las señales de la hora ``t`` dependen solo
    de la degradación hasta ``t``, nunca de eventos posteriores.
    """
    m = len(ids)
    tipos = rng.choice(list(_TIPOS), size=m)
    base_t, base_v, ritmo = (np.array([_TIPOS[t][k] for t in tipos]) for k in range(3))
    antig = rng.uniform(1.0, 15.0, m)
    ritmo = ritmo * (1 + 0.03 * antig)
    intervalo = rng.integers(240, 421, m)  # horas entre preventivos
    desfase = rng.uniform(0, 2 * np.pi, m)  # perfil diario de carga de cada máquina

    deg = rng.uniform(0.0, 0.5, m)
    desde = rng.integers(0, intervalo)  # horas desde el último mantenimiento
    shape = (n_horas, m)
    s_temp, s_vib, s_pres, s_carga, s_deg = (np.empty(shape) for _ in range(5))
    eventos = []
    for h in range(n_horas):
        carga = np.clip(65 + 20 * np.sin(2 * np.pi * (h % 24 - 8) / 24 + 0.3 * desfase) + rng.normal(0, 6, m), 15, 100)
        s_carga[h] = carga
        s_deg[h] = deg
        s_temp[h] = base_t + 0.12 * carga + 14 * deg**2 + rng.normal(0, 1.0, m)
        s_vib[h] = base_v * (1 + 1.3 * deg**2) * np.exp(rng.normal(0, 0.08, m))
        s_pres[h] = 6.0 - 0.9 * deg + 0.004 * (carga - 60) + rng.normal(0, 0.08, m)

        # Eventos de la hora h (después de medir).
        tasa = 0.0004 + 0.09 * np.maximum(deg - 0.6, 0.0) ** 2
        averia = rng.random(m) < -np.expm1(-tasa)
        preventivo = ~averia & (desde >= intervalo)
        for j in np.flatnonzero(averia):
            eventos.append((ids[j], h, "correctivo"))
        for j in np.flatnonzero(preventivo):
            eventos.append((ids[j], h, "preventivo"))
        reinicio = averia | preventivo
        deg = np.where(reinicio, rng.uniform(0.0, 0.1, m), deg + ritmo * (0.4 + carga / 100) * rng.lognormal(0, 0.5, m))
        desde = np.where(reinicio, 0, desde + 1)

    return {
        "tipos": tipos,
        "antiguedad": antig,
        "senales": {"temperatura_c": s_temp, "vibracion_mm_s": s_vib, "presion_bar": s_pres, "carga_pct": s_carga},
        "degradacion": s_deg,
        "eventos": eventos,
    }


def _tabla_sensores(ids: list[str], n_horas: int, estado: dict) -> pd.DataFrame:
    m = len(ids)
    instantes = INICIO + pd.to_timedelta(np.arange(n_horas), unit="h")
    tabla = pd.DataFrame(
        {
            "maquina_id": np.repeat(np.array(ids, dtype=object), n_horas),
            "instante": np.tile(instantes.values, m),
        }
    )
    decimales = {"temperatura_c": 2, "vibracion_mm_s": 3, "presion_bar": 3, "carga_pct": 1}
    for col, _ in SENSORES:
        tabla[col] = np.round(estado["senales"][col].T.reshape(-1), decimales[col])
    tabla["maquina_id"] = tabla["maquina_id"].astype(str)
    return tabla


def _tabla_eventos(eventos: list) -> pd.DataFrame:
    tabla = pd.DataFrame(eventos, columns=["maquina_id", "hora", "tipo"])
    # Un evento de la hora h ocurre después de la medida de esa hora: se
    # registra a las h:30, entre la medida de h y la de h + 1.
    tabla["instante"] = INICIO + pd.to_timedelta(tabla["hora"].astype(np.int64), unit="h") + pd.Timedelta(minutes=30)
    tabla = tabla.drop(columns="hora")[["maquina_id", "instante", "tipo"]]
    return tabla.sort_values(["maquina_id", "instante"], kind="stable").reset_index(drop=True)


def generar_series(
    n_maquinas: int = 12,
    n_horas: int = 24 * 60,
    semilla: int = SEMILLA_DESARROLLO,
) -> pd.DataFrame:
    """Series horarias de sensores de ``n_maquinas`` máquinas (``"MS001"``...).

    Formato largo, ordenado por ``maquina_id`` e ``instante``: una fila por
    máquina y hora con las señales de ``SENSORES``. Las caídas bruscas de
    temperatura y vibración corresponden a mantenimientos; la tabla de
    eventos solo se publica con el proyecto.
    """
    if n_maquinas < 1 or n_horas < 2:
        raise ValueError("se necesitan n_maquinas >= 1 y n_horas >= 2")
    ids = [f"MS{i:03d}" for i in range(1, n_maquinas + 1)]
    estado = _simular_estado(_rng(semilla, "series"), ids, n_horas)
    return _tabla_sensores(ids, n_horas, estado)


# ---------------------------------------------------------------------------
# 4. Partes de mantenimiento (Módulo 5)
# ---------------------------------------------------------------------------

_COMPONENTES = (
    "la bomba", "el rodamiento", "la válvula", "el motor",
    "la correa", "el filtro", "el compresor", "el eje",
)
_SINTOMAS = (
    "fuga de aceite", "vibración anómala", "ruido metálico",
    "sobrecalentamiento", "holgura", "desgaste visible",
)
# Cada plantilla tiene dos formas con casi las mismas palabras y etiquetas
# opuestas: (forma con requiere_intervencion = 1, forma con 0). En las
# marcadas con «orden», las dos formas tienen exactamente las mismas palabras.
_PLANTILLAS = {
    "T01": ("Se detecta {s} en {c}.", "No se detecta {s} en {c}."),
    "T02": ("Primero se ajustó {c} y después apareció {s}.", "Primero apareció {s} y después se ajustó {c}."),  # orden
    "T03": ("Persiste {s} en {c} tras la revisión.", "No persiste {s} en {c} tras la revisión."),
    "T04": ("{C} presenta {s}; se recomienda parar.", "{C} no presenta {s}; no se recomienda parar."),
    "T05": ("Tras limpiar {c}, {s} sigue presente.", "Tras limpiar {c}, {s} ya no está presente."),
    "T06": ("{S} en {c}: aumenta tras el arranque.", "{S} en {c}: desaparece tras el arranque."),
    "T07": ("Se indica {s} en {c} y no se ha corregido.", "Se indica {s} en {c} y se ha corregido."),
    "T08": ("Se revisa {c}: hay {s}.", "Se revisa {c}: no hay {s}."),
    "T09": ("Se corrigió {s} en {c}, pero volvió a aparecer.", "Volvió a aparecer {s} en {c}, pero se corrigió."),  # orden
    "T10": ("Con {s} en {c} durante la ronda.", "Sin {s} en {c} durante la ronda."),
}
_PREFIJOS = ("", "", "", "Turno de mañana. ", "Turno de noche. ", "Ronda rutinaria. ")
_SUFIJOS = ("", "", "", " Sin otras incidencias.", " Se anota en el registro.")

# Partes que se escriben DESPUÉS de una avería (solo en el proyecto).
_PLANTILLAS_POST = {
    "R01": "Parada por avería: se repara {c}.",
    "R02": "Intervención correctiva en {c} finalizada.",
}


def _redactar(rng: np.random.Generator, plantilla_id: str, positivo: bool) -> str:
    c = _COMPONENTES[rng.integers(len(_COMPONENTES))]
    s = _SINTOMAS[rng.integers(len(_SINTOMAS))]
    forma = _PLANTILLAS[plantilla_id][0 if positivo else 1]
    cuerpo = forma.format(c=c, s=s, C=c[0].upper() + c[1:], S=s[0].upper() + s[1:])
    return _PREFIJOS[rng.integers(len(_PREFIJOS))] + cuerpo + _SUFIJOS[rng.integers(len(_SUFIJOS))]


def generar_partes(n: int = 1600, semilla: int = SEMILLA_DESARROLLO) -> pd.DataFrame:
    """Partes de mantenimiento breves con la etiqueta ``requiere_intervencion``.

    Columnas: ``parte_id``, ``plantilla_id`` (grupo: diez plantillas, de
    ``"T01"`` a ``"T10"``), ``texto`` y ``requiere_intervencion`` (0/1, la
    mitad de cada clase aproximadamente). Las dos formas de una plantilla solo
    se distinguen por una negación o por el orden de los hechos, así que un
    modelo que solo cuente palabras no puede separarlas bien.
    """
    if n < 1:
        raise ValueError("n debe ser al menos 1")
    rng = _rng(semilla, "partes")
    ids_plantilla = list(_PLANTILLAS)
    filas = []
    for i in range(n):
        plantilla_id = ids_plantilla[rng.integers(len(ids_plantilla))]
        positivo = bool(rng.random() < 0.5)
        filas.append((f"PT{i + 1:05d}", plantilla_id, _redactar(rng, plantilla_id, positivo), int(positivo)))
    tabla = pd.DataFrame(filas, columns=["parte_id", "plantilla_id", "texto", "requiere_intervencion"])
    tabla["requiere_intervencion"] = tabla["requiere_intervencion"].astype(np.int64)
    return tabla


# ---------------------------------------------------------------------------
# 5. Proyecto integrador (Módulo 7)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Proyecto:
    """Fuentes del proyecto sobre las mismas máquinas (``"MP001"``...).

    - ``sensores``: series horarias, como en ``generar_series``.
    - ``partes``: partes escritos, con ``instante_registro``.
    - ``inspecciones`` e ``imagenes``: una imagen de una pieza por
      inspección, alineadas fila a fila (``imagenes`` es ``None`` si se pidió
      el proyecto sin imágenes).
    - ``eventos``: mantenimientos (``preventivo`` o ``correctivo``). Solo
      sirven para calcular la etiqueta; no son predictores.
    - ``predicciones``: una fila por máquina y fecha de predicción, con la
      etiqueta ``correctivo_24h``.
    """

    sensores: pd.DataFrame
    partes: pd.DataFrame
    inspecciones: pd.DataFrame
    imagenes: np.ndarray | None
    eventos: pd.DataFrame
    predicciones: pd.DataFrame


def etiquetar_correctivo_24h(eventos: pd.DataFrame, predicciones: pd.DataFrame) -> pd.Series:
    """Etiqueta «mantenimiento correctivo en las próximas 24 horas».

    Para cada fila de ``predicciones`` (``maquina_id``, ``instante_prediccion``)
    vale 1 si esa máquina tiene un evento ``correctivo`` con instante en el
    intervalo (``instante_prediccion``, ``instante_prediccion`` + 24 h], y 0
    en otro caso. Usa solo la tabla de eventos.
    """
    correctivos = eventos.loc[eventos["tipo"] == "correctivo", ["maquina_id", "instante"]]
    por_maquina = {k: np.sort(g["instante"].values) for k, g in correctivos.groupby("maquina_id")}
    horizonte = np.timedelta64(HORIZONTE_HORAS, "h")
    etiqueta = np.zeros(len(predicciones), dtype=np.int64)
    for i, (maquina, t) in enumerate(zip(predicciones["maquina_id"], predicciones["instante_prediccion"].values)):
        tiempos = por_maquina.get(maquina)
        if tiempos is not None:
            # Primer correctivo estrictamente posterior a t.
            k = np.searchsorted(tiempos, t, side="right")
            etiqueta[i] = int(k < len(tiempos) and tiempos[k] <= t + horizonte)
    return pd.Series(etiqueta, index=predicciones.index, name="correctivo_24h")


def generar_proyecto(
    n_maquinas: int = 30,
    n_dias: int = 60,
    semilla: int = SEMILLA_DESARROLLO,
    incluir_imagenes: bool = True,
    tam_imagen: int = 32,
) -> Proyecto:
    """Lote del proyecto: sensores, partes, inspecciones, eventos y etiquetas.

    Las fechas de predicción son las 06:00 de cada día desde el tercero hasta
    el penúltimo, para que siempre haya 48 h de historia y 24 h de futuro
    simulado. En una fecha de predicción ``t`` solo están disponibles:
    sensores con ``instante <= t``, partes con ``instante_registro <= t`` e
    inspecciones con ``instante <= t``. Todo se deriva del mismo estado de
    degradación; los partes posteriores a una avería (plantillas ``R01`` y
    ``R02``) se registran siempre después del evento.
    """
    if n_maquinas < 1 or n_dias < 4:
        raise ValueError("se necesitan n_maquinas >= 1 y n_dias >= 4")
    n_horas = 24 * n_dias
    ids = [f"MP{i:03d}" for i in range(1, n_maquinas + 1)]
    estado = _simular_estado(_rng(semilla, "proyecto_estado"), ids, n_horas)
    sensores = _tabla_sensores(ids, n_horas, estado)
    eventos = _tabla_eventos(estado["eventos"])
    deg = estado["degradacion"]  # (n_horas, n_maquinas), conocida hasta cada hora

    # Partes: rondas aleatorias (~2 por máquina cada 3 días). La forma del
    # parte depende de la degradación EN ESE MOMENTO, nunca del futuro.
    rng_p = _rng(semilla, "proyecto_partes")
    filas = []
    ids_plantilla = list(_PLANTILLAS)
    for h, j in zip(*np.nonzero(rng_p.random((n_horas, n_maquinas)) < 1 / 36)):
        positivo = bool(rng_p.random() < _sigmoide((deg[h, j] - 0.65) * 12))
        plantilla_id = ids_plantilla[rng_p.integers(len(ids_plantilla))]
        filas.append((ids[j], int(h), plantilla_id, _redactar(rng_p, plantilla_id, positivo), int(positivo)))
    for maquina, instante, tipo in eventos.itertuples(index=False):
        if tipo != "correctivo":
            continue
        h = int((instante - INICIO) // pd.Timedelta(hours=1)) + int(rng_p.integers(1, 7))
        if h < n_horas:
            plantilla_id = list(_PLANTILLAS_POST)[rng_p.integers(len(_PLANTILLAS_POST))]
            c = _COMPONENTES[rng_p.integers(len(_COMPONENTES))]
            filas.append((maquina, h, plantilla_id, _PLANTILLAS_POST[plantilla_id].format(c=c), 0))
    partes = pd.DataFrame(filas, columns=["maquina_id", "hora", "plantilla_id", "texto", "requiere_intervencion"])
    partes["instante_registro"] = INICIO + pd.to_timedelta(partes["hora"].astype(np.int64), unit="h")
    partes = partes.sort_values(["instante_registro", "maquina_id"], kind="stable").reset_index(drop=True)
    partes.insert(0, "parte_id", [f"PP{i + 1:05d}" for i in range(len(partes))])
    partes = partes[["parte_id", "maquina_id", "instante_registro", "plantilla_id", "texto", "requiere_intervencion"]]
    partes["requiere_intervencion"] = partes["requiere_intervencion"].astype(np.int64)

    # Inspecciones: ~1 cada 2 días por máquina; la probabilidad de defecto
    # crece con la degradación en el instante de la inspección.
    rng_i = _rng(semilla, "proyecto_inspecciones")
    filas = []
    marcas = np.nonzero(rng_i.random((n_horas, n_maquinas)) < 1 / 48)
    imagenes = np.empty((len(marcas[0]), 1, tam_imagen, tam_imagen), dtype=np.float32) if incluir_imagenes else None
    for k, (h, j) in enumerate(sorted(zip(*marcas))):
        p_defecto = 0.08 + 0.75 * np.clip((deg[h, j] - 0.5) / 0.5, 0.0, 1.0)
        defecto = CLASES_DEFECTO[1 + int(rng_i.integers(2))] if rng_i.random() < p_defecto else "sin_defecto"
        # Cada imagen usa su propio flujo para que incluir_imagenes no cambie
        # qué piezas se inspeccionan ni su defecto.
        if incluir_imagenes:
            sub = np.random.default_rng(np.random.SeedSequence(int(semilla), spawn_key=(_FLUJOS["proyecto_inspecciones"], k)))
            imagenes[k, 0] = _dibujar_pieza(sub, defecto, tam_imagen)
        filas.append((f"IN{k + 1:05d}", ids[j], INICIO + pd.Timedelta(hours=int(h)), f"PZP{k + 1:05d}", defecto))
    inspecciones = pd.DataFrame(filas, columns=["inspeccion_id", "maquina_id", "instante", "pieza_id", "defecto"])

    instantes = INICIO + pd.to_timedelta(np.arange(2, n_dias - 1) * 24 + 6, unit="h")
    predicciones = pd.DataFrame(
        {
            "maquina_id": np.repeat(np.array(ids, dtype=object), len(instantes)).astype(str),
            "instante_prediccion": np.tile(instantes.values, n_maquinas),
        }
    )
    predicciones["correctivo_24h"] = etiquetar_correctivo_24h(eventos, predicciones)
    return Proyecto(sensores, partes, inspecciones, imagenes, eventos, predicciones)
