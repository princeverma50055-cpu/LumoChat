from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class PruningReport:
    method: str  # "wanda_unstructured", "nvidia_2_to_4_structured", "channel_structured"
    target_sparsity: float
    achieved_sparsity: float
    total_weights: int
    nonzero_weights: int
    pruned_weights: List[List[float]]
    binary_mask: List[List[int]]
    retained_importance_ratio: float
    theoretical_speedup: float


class StructuredPruningEngine:
    """
    Implements Wanda Activation-Aware Pruning and NVIDIA 2:4 Sparse Tensor Core Pruning.
    """

    def prune_matrix_wanda(
        self,
        weight_matrix: List[List[float]],
        input_activation_l2_norms: Optional[List[float]] = None,
        sparsity_ratio: float = 0.50,
    ) -> PruningReport:
        """
        Computes Wanda importance S_{i,j} = |W_{i,j}| * ||X_j||_2 per output row
        and zeroes out the lowest `sparsity_ratio` fraction of weights per row.
        """
        if not weight_matrix or not weight_matrix[0]:
            raise ValueError("weight_matrix must be non-empty 2D list.")

        rows = len(weight_matrix)
        cols = len(weight_matrix[0])
        act_norms = (
            input_activation_l2_norms
            if (input_activation_l2_norms and len(input_activation_l2_norms) == cols)
            else [1.0] * cols
        )

        pruned_mat: List[List[float]] = []
        mask_mat: List[List[int]] = []
        total_w = rows * cols
        nonzero_w = 0
        total_s = 0.0
        retained_s = 0.0

        num_to_prune_per_row = int(round(cols * max(0.0, min(0.95, sparsity_ratio))))

        for r in range(rows):
            row_w = weight_matrix[r]
            scores = [abs(row_w[c]) * act_norms[c] for c in range(cols)]
            total_s += sum(scores)

            ranked_indices = sorted(range(cols), key=lambda c: scores[c])
            pruned_set = set(ranked_indices[:num_to_prune_per_row])

            new_row: List[float] = []
            row_mask: List[int] = []
            for c in range(cols):
                if c in pruned_set:
                    new_row.append(0.0)
                    row_mask.append(0)
                else:
                    new_row.append(row_w[c])
                    row_mask.append(1)
                    nonzero_w += 1
                    retained_s += scores[c]

            pruned_mat.append(new_row)
            mask_mat.append(row_mask)

        achieved = round(1.0 - (nonzero_w / float(max(1, total_w))), 4)
        imp_ratio = round(retained_s / float(max(1e-9, total_s)), 4)

        return PruningReport(
            method="wanda_unstructured",
            target_sparsity=sparsity_ratio,
            achieved_sparsity=achieved,
            total_weights=total_w,
            nonzero_weights=nonzero_w,
            pruned_weights=pruned_mat,
            binary_mask=mask_mat,
            retained_importance_ratio=imp_ratio,
            theoretical_speedup=round(1.0 / max(0.25, 1.0 - achieved * 0.65), 2),
        )

    def apply_nvidia_2_to_4_sparsity(
        self,
        weight_matrix: List[List[float]],
        input_activation_l2_norms: Optional[List[float]] = None,
    ) -> PruningReport:
        """
        Enforces exact 2:4 structured sparsity (at most 2 non-zero values in every
        contiguous block of 4 weights) for 2x Sparse Tensor Core throughput.
        """
        rows = len(weight_matrix)
        cols = len(weight_matrix[0])
        act_norms = (
            input_activation_l2_norms
            if (input_activation_l2_norms and len(input_activation_l2_norms) == cols)
            else [1.0] * cols
        )

        pruned_mat: List[List[float]] = []
        mask_mat: List[List[int]] = []
        total_w = rows * cols
        nonzero_w = 0
        total_s = 0.0
        retained_s = 0.0

        for r in range(rows):
            row_w = weight_matrix[r]
            new_row = [0.0] * cols
            row_mask = [0] * cols

            for block_start in range(0, cols, 4):
                block_end = min(cols, block_start + 4)
                block_indices = list(range(block_start, block_end))
                scores = {c: abs(row_w[c]) * act_norms[c] for c in block_indices}
                total_s += sum(scores.values())

                # Keep top-2 weights in this 4-element block
                keep_count = min(2, len(block_indices))
                top_indices = sorted(block_indices, key=lambda c: scores[c], reverse=True)[:keep_count]

                for c in top_indices:
                    new_row[c] = row_w[c]
                    row_mask[c] = 1
                    nonzero_w += 1
                    retained_s += scores[c]

            pruned_mat.append(new_row)
            mask_mat.append(row_mask)

        achieved = round(1.0 - (nonzero_w / float(max(1, total_w))), 4)
        return PruningReport(
            method="nvidia_2_to_4_structured",
            target_sparsity=0.50,
            achieved_sparsity=achieved,
            total_weights=total_w,
            nonzero_weights=nonzero_w,
            pruned_weights=pruned_mat,
            binary_mask=mask_mat,
            retained_importance_ratio=round(retained_s / float(max(1e-9, total_s)), 4),
            theoretical_speedup=1.92,
        )
