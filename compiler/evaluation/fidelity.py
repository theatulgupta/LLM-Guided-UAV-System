"""Numerical equivalence and task-accuracy verification against the FP32 baseline."""

from __future__ import annotations

from typing import Any

import numpy as np


def compare_outputs(
    baseline_outputs: list[np.ndarray],
    candidate_outputs: list[np.ndarray],
) -> dict[str, float]:
    """Compute MAE, Max Absolute Error, and Cosine Similarity across output tensors."""

    if len(baseline_outputs) != len(candidate_outputs):
        raise ValueError(
            f"output tensor count mismatch: baseline={len(baseline_outputs)} candidate={len(candidate_outputs)}"
        )
    if not baseline_outputs:
        raise ValueError("output tensor list must be non-empty")

    base_parts: list[np.ndarray] = []
    cand_parts: list[np.ndarray] = []
    for idx, (b_arr, c_arr) in enumerate(zip(baseline_outputs, candidate_outputs, strict=True)):
        b_np = np.asarray(b_arr, dtype=np.float64)
        c_np = np.asarray(c_arr, dtype=np.float64)
        if b_np.shape != c_np.shape:
            raise ValueError(f"output[{idx}] shape mismatch: baseline={b_np.shape} candidate={c_np.shape}")
        if b_np.size == 0:
            raise ValueError(f"output[{idx}] tensor is empty")
        if not np.all(np.isfinite(b_np)) or not np.all(np.isfinite(c_np)):
            raise ValueError(f"output[{idx}] contains non-finite values")
        base_parts.append(b_np.ravel())
        cand_parts.append(c_np.ravel())

    base_flat = np.concatenate(base_parts)
    cand_flat = np.concatenate(cand_parts)

    diff = np.abs(base_flat - cand_flat)
    mae = float(np.mean(diff))
    max_abs = float(np.max(diff))

    denom = float(np.linalg.norm(base_flat) * np.linalg.norm(cand_flat))
    if denom == 0.0:
        cosine_sim = 1.0 if np.allclose(base_flat, cand_flat) else 0.0
    else:
        cosine_sim = float(np.dot(base_flat, cand_flat) / denom)

    return {
        "mae": mae,
        "max_abs_error": max_abs,
        "cosine_similarity": cosine_sim,
    }


def compare_outputs_multi(
    reference_outputs_list: list[list[np.ndarray]],
    candidate_outputs_list: list[list[np.ndarray]],
) -> dict[str, Any]:
    """Aggregate cosine similarity, MAE, and max abs error across multiple samples."""

    if not reference_outputs_list or len(reference_outputs_list) != len(candidate_outputs_list):
        raise ValueError(
            f"sample count mismatch or empty: ref={len(reference_outputs_list)} cand={len(candidate_outputs_list)}"
        )

    cos_vals: list[float] = []
    mae_vals: list[float] = []
    max_abs_vals: list[float] = []

    for ref_outs, cand_outs in zip(reference_outputs_list, candidate_outputs_list, strict=True):
        res = compare_outputs(ref_outs, cand_outs)
        cos_vals.append(res["cosine_similarity"])
        mae_vals.append(res["mae"])
        max_abs_vals.append(res["max_abs_error"])

    mean_cos = float(sum(cos_vals) / len(cos_vals))
    mean_mae = float(sum(mae_vals) / len(mae_vals))
    return {
        "samples": len(cos_vals),
        "cosine_similarity": mean_cos,
        "mean_cosine_similarity": mean_cos,
        "min_cosine_similarity": float(min(cos_vals)),
        "mae": mean_mae,
        "mean_mae": mean_mae,
        "max_abs_error": float(max(max_abs_vals)),
    }


def evaluate_top1_agreement(
    baseline_logits: list[np.ndarray],
    candidate_logits: list[np.ndarray],
) -> float:
    """Fraction of samples whose argmax class prediction matches the FP32 baseline."""

    if not baseline_logits or len(baseline_logits) != len(candidate_logits):
        raise ValueError("baseline_logits and candidate_logits must be non-empty and equal length")
    matches = sum(
        int(np.argmax(b) == np.argmax(c)) for b, c in zip(baseline_logits, candidate_logits, strict=True)
    )
    return float(matches / len(baseline_logits))
