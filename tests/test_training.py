"""Pruebas del ciclo de entrenamiento reutilizable (dl_toolkit.training)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from dl_toolkit.training import entrenar, entrenar_epoca, perdida_media, predecir


class RegistroModo(nn.Module):
    """Capa identidad que anota si cada pasada hacia delante fue en modo train."""

    def __init__(self):
        super().__init__()
        self.modos: list[bool] = []

    def forward(self, x):
        self.modos.append(self.training)
        return x


def red_con_bn_y_dropout(semilla: int = 0) -> nn.Sequential:
    torch.manual_seed(semilla)
    return nn.Sequential(nn.Linear(3, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Dropout(0.5), nn.Linear(8, 1))


def datos(n: int = 40, semilla: int = 0):
    g = torch.Generator().manual_seed(semilla)
    X = torch.randn(n, 3, generator=g)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).float()
    return X, y


def estado(modelo: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in modelo.state_dict().items()}


def iguales(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# --- La evaluación no actualiza nada -----------------------------------------

def test_perdida_media_y_predecir_no_cambian_parametros_ni_buffers():
    modelo = red_con_bn_y_dropout()
    X, y = datos()
    # Una época de entrenamiento para que BatchNorm tenga estadísticas no triviales.
    entrenar_epoca(modelo, X, y, torch.optim.SGD(modelo.parameters(), lr=0.1), nn.BCEWithLogitsLoss(), 16)
    antes = estado(modelo)

    p1 = perdida_media(modelo, X, y, nn.BCEWithLogitsLoss(), tam_lote=7)
    salida1 = predecir(modelo, X, tam_lote=7)
    p2 = perdida_media(modelo, X, y, nn.BCEWithLogitsLoss())
    salida2 = predecir(modelo, X)

    assert iguales(antes, estado(modelo))            # incluye running_mean y running_var
    assert not modelo.training                        # queda en modo eval
    # En modo eval no hay azar: con el mismo lote, las predicciones se repiten
    # exactamente.
    assert torch.equal(salida1, predecir(modelo, X, tam_lote=7))
    # Y no dependen del tamaño de lote (BatchNorm usa sus estadísticas
    # guardadas). Solo hasta el redondeo de float32: según el tamaño de lote,
    # la biblioteca de álgebra lineal puede sumar en otro orden (en Linux, la
    # CI no da resultados idénticos bit a bit entre lotes de 7 y de 40).
    torch.testing.assert_close(salida1, salida2, rtol=1e-5, atol=1e-6)
    assert p1 == pytest.approx(p2, rel=1e-6)
    assert salida1.shape == (len(X),)


def test_perdida_media_no_calcula_gradientes():
    modelo = red_con_bn_y_dropout()
    X, y = datos()
    for p in modelo.parameters():
        p.grad = None
    perdida_media(modelo, X, y, nn.BCEWithLogitsLoss())
    assert all(p.grad is None for p in modelo.parameters())


def test_entrenamiento_en_modo_train_y_validacion_en_modo_eval():
    registro = RegistroModo()
    torch.manual_seed(0)
    modelo = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), registro, nn.Linear(4, 1))
    X, y = datos(n=20)
    entrenar(modelo, X, y, X[:10], y[:10], torch.optim.SGD(modelo.parameters(), lr=0.1),
             epocas=2, tam_lote=8)
    # Por época: 3 lotes de entrenamiento (8 + 8 + 4) en modo train y 1 de validación en eval.
    assert registro.modos == [True, True, True, False] * 2
    assert not modelo.training


# --- Promedio con un último lote más pequeño ---------------------------------

def test_media_por_ejemplo_con_ultimo_lote_mas_pequeno():
    torch.manual_seed(1)
    modelo = nn.Linear(3, 1)
    X, y = datos(n=10, semilla=3)
    funcion = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        total = funcion(modelo(X).squeeze(1), y).item()

    # Con lr = 0 los pesos no cambian durante la época: la media ponderada de
    # los lotes 4, 4 y 2 debe coincidir con la pérdida de las 10 filas.
    optimizador = torch.optim.SGD(modelo.parameters(), lr=0.0)
    media = entrenar_epoca(modelo, X, y, optimizador, funcion, tam_lote=4,
                           generador=torch.Generator().manual_seed(0))
    assert media == pytest.approx(total, rel=1e-6)
    assert perdida_media(modelo, X, y, funcion, tam_lote=4) == pytest.approx(total, rel=1e-6)

    # La media simple de las pérdidas de los lotes sería distinta: la prueba
    # distingue los dos cálculos.
    orden = torch.randperm(10, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        por_lote = [funcion(modelo(X[orden[i:i + 4]]).squeeze(1), y[orden[i:i + 4]]).item() for i in (0, 4, 8)]
    assert sum(por_lote) / 3 != pytest.approx(total, rel=1e-6)


def test_rechaza_perdidas_que_no_promedian():
    modelo = nn.Linear(3, 1)
    X, y = datos()
    with pytest.raises(ValueError, match="reduction"):
        perdida_media(modelo, X, y, nn.BCEWithLogitsLoss(reduction="sum"))


# --- Mejor época, parada temprana y restauración -----------------------------

def entrenar_con_validacion_opuesta(paciencia, epocas=40):
    """Validación con las etiquetas invertidas: cuanto mejor aprende el
    entrenamiento, peor va la validación, así que la mejor época es temprana."""
    modelo = red_con_bn_y_dropout(semilla=2)
    X, y = datos(n=64, semilla=4)
    Xv, yv = datos(n=32, semilla=5)
    yv = 1.0 - yv
    optimizador = torch.optim.Adam(modelo.parameters(), lr=0.01)
    resultado = entrenar(modelo, X, y, Xv, yv, optimizador, epocas=epocas, tam_lote=16,
                         paciencia=paciencia, semilla=7)
    return modelo, resultado, Xv, yv


def test_parada_temprana_restaura_el_mejor_estado():
    modelo, resultado, Xv, yv = entrenar_con_validacion_opuesta(paciencia=5)
    historial = resultado.historial

    assert resultado.detenido_antes
    assert resultado.epocas_ejecutadas == resultado.mejor_epoca + 5
    assert resultado.mejor_epoca == int(historial["validacion"].idxmin())
    assert resultado.mejor_perdida == historial["validacion"].min()
    # La última época es peor que la elegida...
    assert historial["validacion"].iloc[-1] > resultado.mejor_perdida
    # ...y el modelo devuelto es el de la elegida: mismo estado y misma pérdida.
    assert iguales(estado(modelo), resultado.mejor_estado)
    assert perdida_media(modelo, Xv, yv, nn.BCEWithLogitsLoss()) == pytest.approx(resultado.mejor_perdida, rel=1e-6)
    assert not modelo.training


def test_sin_paciencia_ejecuta_todas_las_epocas_y_restaura():
    modelo, resultado, Xv, yv = entrenar_con_validacion_opuesta(paciencia=None, epocas=25)
    assert not resultado.detenido_antes
    assert resultado.epocas_ejecutadas == 25
    assert resultado.mejor_epoca < 25
    assert perdida_media(modelo, Xv, yv, nn.BCEWithLogitsLoss()) == pytest.approx(resultado.mejor_perdida, rel=1e-6)


def test_el_estado_guardado_es_una_copia_independiente():
    modelo, resultado, _, _ = entrenar_con_validacion_opuesta(paciencia=5)
    guardado = {k: v.clone() for k, v in resultado.mejor_estado.items()}
    with torch.no_grad():
        for p in modelo.parameters():
            p.add_(1.0)
        modelo[1].running_mean.add_(1.0)
    assert iguales(guardado, resultado.mejor_estado)
    for nombre, valor in modelo.state_dict().items():
        assert valor.data_ptr() != resultado.mejor_estado[nombre].data_ptr()


# --- Reproducibilidad y validaciones -----------------------------------------

def test_misma_semilla_mismo_historial():
    _, r1, _, _ = entrenar_con_validacion_opuesta(paciencia=None, epocas=5)
    _, r2, _, _ = entrenar_con_validacion_opuesta(paciencia=None, epocas=5)
    assert r1.historial.equals(r2.historial)


def test_entrenar_no_altera_el_generador_global():
    torch.manual_seed(123)
    modelo = nn.Linear(3, 1)
    referencia = torch.rand(3)          # lo que daría el generador global sin entrenar
    torch.manual_seed(123)
    modelo = nn.Linear(3, 1)
    X, y = datos()
    entrenar(modelo, X, y, X, y, torch.optim.SGD(modelo.parameters(), lr=0.1), epocas=2, semilla=9)
    assert torch.equal(torch.rand(3), referencia)


@pytest.mark.parametrize("argumentos, mensaje", [
    ({"epocas": 0}, "epocas"),
    ({"paciencia": 0}, "paciencia"),
    ({"tam_lote": 0}, "tam_lote"),
])
def test_argumentos_invalidos(argumentos, mensaje):
    modelo = nn.Linear(3, 1)
    X, y = datos()
    with pytest.raises(ValueError, match=mensaje):
        entrenar(modelo, X, y, X, y, torch.optim.SGD(modelo.parameters(), lr=0.1), **argumentos)


def test_salida_n1_no_produce_broadcasting():
    # Las salidas (n, 1) se ajustan a (n,) antes de calcular la pérdida.
    torch.manual_seed(0)
    modelo = nn.Linear(3, 1)
    X, y = datos(n=12)
    funcion = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        correcta = funcion(modelo(X).squeeze(1), y).item()
    assert perdida_media(modelo, X, y, funcion) == pytest.approx(correcta, rel=1e-6)
