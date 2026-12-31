"""Execute every teaching cell and verify tensor and training behavior."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(ROOT.glob("*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    n = {"__name__": "__main__"}
    try:
        for i, cell in enumerate(nbformat.read(path, as_version=4).cells):
            if cell.cell_type != "code":
                continue
            exec(compile(cell.source, f"<{path.name}:{i}>", "exec"), n)
            if path.name.startswith("Derivatives"):
                if i in (10, 19, 22):
                    assert n["x"].grad.item() == pytest.approx(-5)
                if i in (15, 24):
                    assert n["x"].grad.item() == pytest.approx(-4)
                if i == 21:
                    assert n["x"].grad.item() == pytest.approx(-10)
                if i == 31:
                    assert n["u"].grad.item() == pytest.approx(12)
                    assert n["v"].grad.item() == pytest.approx(0)
                if i == 39:
                    torch.testing.assert_close(n["x"].grad, 2*n["x"].detach())
                if i == 48:
                    torch.testing.assert_close(n["x"].grad, (n["x"] > 0).float())
            if path.name.startswith("NN class"):
                if i == 35:
                    assert not torch.equal(n["init_weights"], n["updated_weights"])
                if i in (39, 42, 59, 60):
                    curve = np.array(n["running_loss"])
                    assert np.isfinite(curve).all()
                    assert curve[-1] < curve[0]
                    assert n["output"].shape == n["y"].shape
        if path.name.startswith("Building"):
            assert n["h2"].shape == (1, 1)
            assert 0 < n["h2"].item() < 1
        if "creation and conversion" in path.name:
            assert n["to_list"] == [1,2,3,4,5]
            assert n["tensor_from_array"][0].item() == 10
            assert np.shares_memory(n["np_array"], n["back_to_np"])
        if "indexing and slicing" in path.name:
            torch.testing.assert_close(n["c"], torch.tensor([100,11,12,13,-100],dtype=torch.float32))
            torch.testing.assert_close(n["d"], n["c"][1:4])
        if "vector (1-D)" in path.name:
            torch.testing.assert_close(n["z"], torch.tensor([11,12,13,14],dtype=torch.float32))
        if "Matrix (2-D)" in path.name:
            torch.testing.assert_close(n["W"] @ torch.linalg.inv(n["W"]), torch.eye(2))
    finally:
        plt.close("all")


def test_notebooks_present():
    assert len(NOTEBOOKS) >= 7
