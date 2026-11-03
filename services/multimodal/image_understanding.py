from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ImagePatchGridPlan:
    image_format: str
    width: int
    height: int
    aspect_ratio: float
    selected_grid: Tuple[int, int]  # (grid_cols, grid_rows)
    tile_resolution: int
    num_local_tiles: int
    include_global_thumbnail: bool
    tokens_per_tile: int
    total_visual_tokens: int


@dataclass
class VisualFeatureRepresentation:
    image_sha256: str
    grid_plan: ImagePatchGridPlan
    global_embedding: List[float]
    tile_embeddings: List[List[float]]
    salient_regions: List[Dict[str, float | str]] = field(default_factory=list)
    color_entropy_bits: float = 0.0


class ImageUnderstandingEngine:
    """
    Parses raw image binary headers, computes AnyRes aspect-ratio-preserving
    patch tile layouts, estimates ViT visual token budgets, and projects embeddings.
    """

    CANDIDATE_ANYRES_GRIDS: Tuple[Tuple[int, int], ...] = (
        (1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1), (2, 3), (3, 2), (1, 4), (4, 1)
    )

    def __init__(
        self,
        tile_resolution: int = 336,
        patch_size: int = 14,
        pixel_shuffle_downsample: int = 2,
        embedding_dim: int = 64,
    ) -> None:
        self.tile_resolution = tile_resolution
        self.patch_size = patch_size
        self.downsample = max(1, pixel_shuffle_downsample)
        self.embedding_dim = embedding_dim

        patches_per_side = self.tile_resolution // self.patch_size
        raw_patches = patches_per_side * patches_per_side
        self.tokens_per_tile = max(1, raw_patches // (self.downsample * self.downsample))

    def analyze_image(
        self, raw_bytes: bytes, fallback_dims: Tuple[int, int] = (1024, 768)
    ) -> VisualFeatureRepresentation:
        if not raw_bytes or len(raw_bytes) < 12:
            raise ValueError("Image payload is empty or too short (< 12 bytes).")

        img_format, width, height = self.parse_image_header(raw_bytes, fallback_dims)
        grid_plan = self.plan_anyres_patch_grid(img_format, width, height)
        sha_digest = hashlib.sha256(raw_bytes).hexdigest()

        global_emb = self._compute_deterministic_visual_embedding(
            raw_bytes, tag="global_thumb", dim=self.embedding_dim
        )
        tile_embs = [
            self._compute_deterministic_visual_embedding(
                raw_bytes, tag=f"tile_{idx}", dim=self.embedding_dim
            )
            for idx in range(grid_plan.num_local_tiles)
        ]

        entropy = self._compute_byte_histogram_entropy(raw_bytes)
        regions = self._detect_salient_quadrants(tile_embs, grid_plan.selected_grid)

        return VisualFeatureRepresentation(
            image_sha256=sha_digest,
            grid_plan=grid_plan,
            global_embedding=global_emb,
            tile_embeddings=tile_embs,
            salient_regions=regions,
            color_entropy_bits=entropy,
        )

    def plan_anyres_patch_grid(
        self, img_format: str, width: int, height: int
    ) -> ImagePatchGridPlan:
        w = max(1, width)
        h = max(1, height)
        aspect = round(w / float(h), 4)

        best_grid = (1, 1)
        best_score = -1e9

        for gx, gy in self.CANDIDATE_ANYRES_GRIDS:
            grid_w = gx * self.tile_resolution
            grid_h = gy * self.tile_resolution
            scale = min(grid_w / float(w), grid_h / float(h))

            scaled_w = min(grid_w, int(w * scale))
            scaled_h = min(grid_h, int(h * scale))

            effective_area = min(w * h, scaled_w * scaled_h)
            grid_area = max(1, grid_w * grid_h)
            wasted_pad_area = grid_area - (scaled_w * scaled_h)

            # Maximize effective resolution coverage while minimizing wasted padding
            score = (effective_area / float(w * h)) * 2.0 - (wasted_pad_area / float(grid_area))
            if score > best_score:
                best_score = score
                best_grid = (gx, gy)

        num_tiles = best_grid[0] * best_grid[1]
        include_thumb = num_tiles > 1
        total_tiles = num_tiles + (1 if include_thumb else 0)
        total_tokens = total_tiles * self.tokens_per_tile

        return ImagePatchGridPlan(
            image_format=img_format,
            width=w,
            height=h,
            aspect_ratio=aspect,
            selected_grid=best_grid,
            tile_resolution=self.tile_resolution,
            num_local_tiles=num_tiles,
            include_global_thumbnail=include_thumb,
            tokens_per_tile=self.tokens_per_tile,
            total_visual_tokens=total_tokens,
        )

    @staticmethod
    def parse_image_header(
        raw_bytes: bytes, fallback: Tuple[int, int] = (1024, 768)
    ) -> Tuple[str, int, int]:
        # 1. PNG IHDR Header (bytes 16..24 hold big-endian width, height)
        if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n") and len(raw_bytes) >= 24:
            w, h = struct.unpack(">II", raw_bytes[16:24])
            return "image/png", max(1, int(w)), max(1, int(h))

        # 2. WEBP RIFF Header
        if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
            if len(raw_bytes) >= 30 and raw_bytes[12:16] == b"VP8X":
                w_minus_1 = int.from_bytes(raw_bytes[24:27], "little")
                h_minus_1 = int.from_bytes(raw_bytes[27:30], "little")
                return "image/webp", w_minus_1 + 1, h_minus_1 + 1
            return "image/webp", fallback[0], fallback[1]

        # 3. JPEG SOF0 (0xFFC0) / SOF2 (0xFFC2) Marker Scan
        if raw_bytes.startswith(b"\xff\xd8\xff"):
            idx = 2
            n = len(raw_bytes)
            while idx < n - 9:
                if raw_bytes[idx] != 0xFF:
                    idx += 1
                    continue
                marker = raw_bytes[idx + 1]
                if marker in (0xC0, 0xC1, 0xC2):
                    h, w = struct.unpack(">HH", raw_bytes[idx + 5 : idx + 9])
                    return "image/jpeg", max(1, int(w)), max(1, int(h))
                if marker in (0xD8, 0xD9, 0x00):
                    idx += 2
                    continue
                seg_len = struct.unpack(">H", raw_bytes[idx + 2 : idx + 4])[0]
                idx += 2 + max(2, seg_len)
            return "image/jpeg", fallback[0], fallback[1]

        if len(raw_bytes) >= 32 and fallback:
            return "image/raw", fallback[0], fallback[1]
        raise ValueError("Unsupported image format (expected PNG, JPEG, or WEBP).")

    @staticmethod
    def _compute_deterministic_visual_embedding(
        raw_bytes: bytes, tag: str, dim: int = 64
    ) -> List[float]:
        vec = [0.0] * dim
        stride = max(1, len(raw_bytes) // 256)
        sampled = raw_bytes[::stride][:256]
        for idx, b_val in enumerate(sampled):
            seed = hashlib.sha256(f"{tag}:{idx}:{b_val}".encode("utf-8")).digest()
            bucket = int.from_bytes(seed[:4], "little") % dim
            sign = 1.0 if (seed[4] % 2 == 0) else -1.0
            vec[bucket] += sign * ((b_val + 1.0) / 256.0)

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]

    @staticmethod
    def _compute_byte_histogram_entropy(raw_bytes: bytes) -> float:
        counts = [0] * 256
        sample = raw_bytes[:8192]
        n = len(sample) or 1
        for b in sample:
            counts[b] += 1
        ent = -sum(
            (c / float(n)) * math.log2(c / float(n))
            for c in counts
            if c > 0
        )
        return round(ent, 4)

    @staticmethod
    def _detect_salient_quadrants(
        tile_embs: List[List[float]], grid: Tuple[int, int]
    ) -> List[Dict[str, float | str]]:
        gx, gy = grid
        regions: List[Dict[str, float | str]] = []
        for idx, emb in enumerate(tile_embs):
            row = idx // max(1, gx)
            col = idx % max(1, gx)
            energy = round(sum(abs(x) for x in emb) / float(max(1, len(emb))), 4)
            regions.append(
                {
                    "region_id": f"tile_r{row}_c{col}",
                    "norm_x": round(col / float(max(1, gx)), 3),
                    "norm_y": round(row / float(max(1, gy)), 3),
                    "salience_energy": energy,
                }
            )
        regions.sort(key=lambda r: float(r["salience_energy"]), reverse=True)
        return regions
