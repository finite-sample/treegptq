"""Public API: quantize / sweep / save / load, plus the ROI report."""

from __future__ import annotations

import io
import lzma
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import adapters
from .ir import EnsembleIR
from .quant import METHODS, quantize_leaves

# ---------------------------------------------------------------- metrics


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    # Count positive-negative pairs, giving equal scores half credit.
    _, groups, counts = np.unique(p, return_inverse=True, return_counts=True)
    positives = np.bincount(groups, weights=y)
    negatives = counts - positives
    pairs = positives.sum() * negatives.sum()
    if not pairs:
        return float("nan")
    return float(positives @ (np.cumsum(negatives) - negatives / 2) / pairs)


def _metrics(
    ir: EnsembleIR, X: np.ndarray, y: np.ndarray, assign: np.ndarray | None = None
) -> dict[str, float]:
    p = ir.predict(X, assign)
    if ir.objective == "binary_logistic":
        return {"logloss": _logloss(y, p), "auc": _auc(y, p)}
    return {"rmse": _rmse(y, p)}


# ---------------------------------------------------------------- sizes


def _native_bytes(model: Any) -> int:
    """Serialized size of the native model: pickle + lzma (what people ship)."""
    return len(lzma.compress(pickle.dumps(model), preset=6))


def _encode(ir: EnsembleIR, info: dict, leaf_dtype=np.float32) -> bytes:
    buf = io.BytesIO()
    with np.errstate(over="raise"):
        _write_tgq(buf, ir, info, leaf_dtype)
    return buf.getvalue()


def _tgq_bytes(ir: EnsembleIR, info: dict, leaf_dtype=np.float32) -> int:
    return len(_encode(ir, info, leaf_dtype))


# ---------------------------------------------------------------- report


@dataclass
class Report:
    method: str
    bits: float
    bytes_before: int
    bytes_after: int
    metrics_before: dict[str, float] = field(default_factory=dict)
    metrics_after: dict[str, float] = field(default_factory=dict)

    _artifact: bytes | None = field(default=None, repr=False, compare=False)

    def save(self, path: str | Path) -> int:
        """Write the snapshot measured by quantize, even after native model edits."""
        if self._artifact is None:
            raise ValueError("Run quantize for the selected sweep setting before saving")
        return Path(path).write_bytes(self._artifact)

    @property
    def compression(self) -> float:
        return self.bytes_before / max(self.bytes_after, 1)

    @property
    def metric_deltas(self) -> dict[str, float]:
        out = {}
        for k, v in self.metrics_before.items():
            out[k] = self.metrics_after.get(k, float("nan")) - v
        return out

    def summary(self) -> str:
        parts = [
            f"{self.method}@{self.bits:g}b: {self.compression:.1f}x smaller "
            f"({self.bytes_before:,} -> {self.bytes_after:,} bytes)"
        ]
        for k, v in self.metrics_before.items():
            after = self.metrics_after.get(k, float("nan"))
            rel = 100 * (after - v) / abs(v) if v else float("nan")
            parts.append(f"{k} {v:.4f} -> {after:.4f} ({rel:+.2f}%)")
        return " | ".join(parts)


# ---------------------------------------------------------------- API


def quantize(
    model: Any,
    X_cal: np.ndarray,
    y_cal: np.ndarray | None = None,
    bits: int = 3,
    method: str = "gptq",
    X_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[Any, Report]:
    """Quantize a fitted model's leaf values. Returns (patched native model, Report).

    The returned model is the same class as the input with quantized leaf
    values written back; structure, routing, and inference code are unchanged.
    """
    ir = adapters.to_ir(model, np.asarray(X_cal)[:256])
    qir, info = quantize_leaves(ir, X_cal, bits=bits, method=method, seed=seed)
    patched = adapters.patch_back(model, qir)
    artifact = _encode(qir, info)
    report = Report(
        method=method,
        bits=info["avg_bits"],
        bytes_before=_native_bytes(model),
        bytes_after=len(artifact),
        _artifact=artifact,
    )
    if X_eval is not None and y_eval is not None:
        report.metrics_before = _metrics(ir, np.asarray(X_eval), np.asarray(y_eval))
        report.metrics_after = _metrics(qir, np.asarray(X_eval), np.asarray(y_eval))
    return patched, report


def sweep(
    model: Any,
    X_cal: np.ndarray,
    y_cal: np.ndarray | None,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    bits: list[int] | None = None,
    methods: list[str] | None = None,
    seed: int = 0,
) -> list[Report]:
    """Frontier: every (method, bits) cell evaluated on held-out data."""
    ir = adapters.to_ir(model, np.asarray(X_cal)[:256])
    before_bytes = _native_bytes(model)
    # Quantization changes leaf values; the tree topology and routing stay fixed.
    X_eval = np.asarray(X_eval)
    y_eval = np.asarray(y_eval)
    eval_leaves = ir.leaf_assignment(X_eval)
    before_metrics = _metrics(ir, X_eval, y_eval, eval_leaves)
    cal_leaves = None
    out = []
    if bits is None:
        bits = [2, 3, 4]
    if methods is None:
        methods = list(METHODS)
    for b in bits:
        for m in methods:
            if cal_leaves is None:
                cal_leaves = ir.leaf_assignment(X_cal)
            qir, info = quantize_leaves(ir, X_cal, bits=b, method=m, seed=seed, assign=cal_leaves)
            out.append(
                Report(
                    method=m,
                    bits=info["avg_bits"],
                    bytes_before=before_bytes,
                    bytes_after=_tgq_bytes(qir, info),
                    metrics_before=before_metrics,
                    metrics_after=_metrics(qir, X_eval, y_eval, eval_leaves),
                )
            )
    return out


# ---------------------------------------------------------------- .tgq format

_MAGIC = b"TGQ1"


def _indices(values: np.ndarray) -> np.ndarray:
    dtype = np.int16 if values.max() <= np.iinfo(np.int16).max else np.int32
    return values.astype(dtype)


def _write_tgq(fh, ir: EnsembleIR, info: dict, leaf_dtype=np.float32) -> None:
    if ir.n_out != 1:
        raise NotImplementedError("Only scalar leaves can be saved")
    # sklearn compares float32 inputs against double precision thresholds.
    threshold_dtype = np.float64 if ir.decision == "le" else np.float32
    arrays: dict[str, np.ndarray] = {
        "base_margin": np.array([ir.base_margin]),
        "tree_weights": np.asarray(ir.tree_weights, dtype=np.float32),
        "objective": np.frombuffer(ir.objective.encode(), dtype=np.uint8),
        "decision": np.frombuffer(ir.decision.encode(), dtype=np.uint8),
    }
    for t, tree in enumerate(ir.trees):
        arrays[f"f{t}"] = _indices(tree.feature)
        arrays[f"t{t}"] = tree.threshold.astype(threshold_dtype)
        arrays[f"l{t}"] = _indices(tree.left)
        arrays[f"r{t}"] = _indices(tree.right)
        arrays[f"d{t}"] = np.packbits(tree.default_left)
        if info.get("codebook") is not None and info.get("codes") is not None:
            codes = info["codes"][t]
            arrays[f"c{t}"] = codes.astype(np.min_scalar_type(int(codes.max())))
        else:
            arrays[f"v{t}"] = tree.value[tree.leaf_ids(), 0].astype(leaf_dtype)
    if info.get("codebook") is not None:
        arrays["codebook"] = np.asarray(info["codebook"], dtype=np.float32)
    raw = io.BytesIO()
    np.savez(raw, **arrays)
    fh.write(_MAGIC)
    fh.write(lzma.compress(raw.getvalue(), preset=6))


def save(
    model_or_ir: Any, path: str, X_ref: np.ndarray | None = None, info: dict | None = None
) -> int:
    """Save a compact .tgq artifact. Returns bytes written."""
    if isinstance(model_or_ir, EnsembleIR):
        ir = model_or_ir
    else:
        if X_ref is None:
            raise ValueError("saving a native model requires X_ref for conversion")
        ir = adapters.to_ir(model_or_ir, np.asarray(X_ref)[:256])
    return Path(path).write_bytes(_encode(ir, info or {}))


def load(path: str) -> EnsembleIR:
    """Load a .tgq artifact as an EnsembleIR with .predict(X)."""
    from .ir import Tree

    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic != _MAGIC:
            raise ValueError("not a .tgq file")
        data = np.load(io.BytesIO(lzma.decompress(fh.read())))
    objective = bytes(data["objective"]).decode()
    decision = bytes(data["decision"]).decode()
    weights = data["tree_weights"].astype(np.float64)
    codebook = data["codebook"].astype(np.float64) if "codebook" in data else None
    trees = []
    t = 0
    while f"f{t}" in data:
        feature = data[f"f{t}"].astype(np.int32)
        left = data[f"l{t}"].astype(np.int32)
        right = data[f"r{t}"].astype(np.int32)
        n = len(feature)
        default_left = np.unpackbits(data[f"d{t}"])[:n].astype(bool)
        value = np.zeros((n, 1))
        tree = Tree(feature, data[f"t{t}"].astype(np.float64), left, right, default_left, value)
        lid = tree.leaf_ids()
        if codebook is not None and f"c{t}" in data:
            value[lid, 0] = codebook[data[f"c{t}"]]
        else:
            value[lid, 0] = data[f"v{t}"].astype(np.float64)
        trees.append(tree)
        t += 1
    return EnsembleIR(
        trees=trees,
        base_margin=float(data["base_margin"][0]),
        objective=objective,
        decision=decision,
        tree_weights=weights,
    )
