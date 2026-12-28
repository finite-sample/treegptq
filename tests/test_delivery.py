"""Offline format and metric checks, using hand-built trees."""

import numpy as np
import pytest

from treegptq import api
from treegptq.ir import EnsembleIR, Tree


def stump():
    return EnsembleIR(
        [
            Tree(
                np.array([0, -1, -1]),
                np.array([1 - 2**-26, 0, 0]),
                np.array([1, -1, -1]),
                np.array([2, -1, -1]),
                np.array([True, False, False]),
                np.array([[0.0], [1.0], [3.0]]),
            )
        ],
        0.0,
        "reg",
        "le",
    )


def test_ties():
    for labels in ([1, 0], [0, 1]):
        assert api._auc(np.array(labels), np.array([0.5, 0.5])) == 0.5
    assert api._auc(np.array([0, 1, 0, 1]), np.array([0, 1, 1, 2])) == 0.875
    assert np.isnan(api._auc(np.ones(2), np.ones(2)))


def test_route(tmp_path):
    model = stump()
    path = tmp_path / "model.tgq"
    api.save(model, path)
    x = np.array([[1.0], [0.9], [np.nan]])
    np.testing.assert_array_equal(api.load(path).predict(x), model.predict(x))


@pytest.mark.parametrize("method", ["gptq_cb", "gptq"])
def test_report_snapshot(tmp_path, monkeypatch, method):
    ir = stump()
    x = np.array([[0.0], [1.1]])
    monkeypatch.setattr(api.adapters, "to_ir", lambda *_: ir)
    monkeypatch.setattr(api.adapters, "patch_back", lambda _, q: q)
    patched, report = api.quantize(None, x, method=method)
    expected = patched.predict(x)
    patched.trees[0].value.fill(0)
    path = tmp_path / "model.tgq"
    assert report.save(path) == path.stat().st_size == report.bytes_after
    np.testing.assert_allclose(api.load(path).predict(x), expected)


def test_wide_indices(tmp_path):
    ir = stump()
    ir.trees[0].feature[0] = 40000
    info = {"codebook": np.arange(301), "codes": [np.array([0, 300])]}
    path = tmp_path / "wide.tgq"
    api.save(ir, path, info=info)
    tree = api.load(path).trees[0]
    assert tree.feature[0] == 40000
    assert tree.value[2, 0] == 300


def test_benchmark_budget():
    from benchmarks.run import fp16_bytes, prune_to_bytes

    ir = stump()
    assert fp16_bytes(ir) == api._tgq_bytes(ir, {}, leaf_dtype=np.float16)
    with pytest.raises(ValueError):
        prune_to_bytes(ir, 1, False)
    assert prune_to_bytes(ir, api._tgq_bytes(ir, {}), False)[1] == 1


def test_overflow_does_not_replace_file(tmp_path):
    ir = stump()
    path = tmp_path / "saved.tgq"
    api.save(ir, path)
    snapshot = path.read_bytes()
    ir.trees[0].value[1] = 1e60
    with pytest.raises(FloatingPointError):
        api.save(ir, path)
    assert path.read_bytes() == snapshot


def test_sweep_matches_snapshot_sizes(monkeypatch):
    ir = stump()
    monkeypatch.setattr(api.adapters, "to_ir", lambda *_: ir)
    monkeypatch.setattr(api.adapters, "patch_back", lambda _, q: q)
    x = np.array([[0.0], [1.1]])
    y = np.array([1, 3])
    reports = api.sweep(None, x, None, x, y, bits=[2])
    for method, summary in zip(api.METHODS, reports, strict=True):
        _, report = api.quantize(None, x, bits=2, method=method, X_eval=x, y_eval=y)
        assert summary == report
        with pytest.raises(ValueError, match="quantize"):
            summary.save("unused.tgq")


def test_learned_missing_direction():
    from types import SimpleNamespace

    tree = stump().trees[0]
    native = SimpleNamespace(
        feature=tree.feature,
        threshold=tree.threshold,
        children_left=tree.left,
        children_right=tree.right,
        value=tree.value[:, None, :],
        missing_go_to_left=np.zeros(3, dtype=np.uint8),
    )
    converted = api.adapters._skl_tree_to_ir_tree(native)
    assert not converted.default_left[0]
