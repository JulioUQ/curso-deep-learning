"""Pruebas base: origen de dl_toolkit y autograd de PyTorch en CPU."""

from __future__ import annotations

from pathlib import Path

import dl_toolkit
import torch

RAIZ = Path(__file__).resolve().parent.parent


def test_dl_toolkit_se_importa_desde_src_del_repositorio():
    esperado = RAIZ / "src" / "dl_toolkit" / "__init__.py"
    assert Path(dl_toolkit.__file__).resolve() == esperado.resolve()


def test_ruta_relativa_de_los_cuadernos_apunta_a_src():
    # La ruta "../../src" que usan los cuadernos desde notebooks/NN_slug/.
    desde_cuaderno = RAIZ / "notebooks" / "01_fundamentos_redes" / ".." / ".." / "src"
    assert desde_cuaderno.resolve() == Path(dl_toolkit.__file__).resolve().parent.parent


def test_autograd_en_cpu():
    # y = sum(w * x) + b  =>  dy/dw = x, dy/db = 1
    x = torch.tensor([1.0, 2.0, 3.0])
    w = torch.tensor([0.5, -1.0, 2.0], requires_grad=True)
    b = torch.tensor(0.25, requires_grad=True)
    y = (w * x).sum() + b
    y.backward()

    assert y.device.type == "cpu"
    assert torch.allclose(y.detach(), torch.tensor(4.75))
    assert torch.equal(w.grad, x)
    assert b.grad.item() == 1.0
