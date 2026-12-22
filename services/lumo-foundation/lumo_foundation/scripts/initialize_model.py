"""CLI script to initialize a fresh LUMO Pro model from scratch and save verified weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from safetensors.torch import save_file

from lumo_foundation.model import LumoProConfig, LumoProForCausalLM, get_preset_config
from lumo_foundation.tokenizer import LumoTokenizer
from lumo_foundation.training.reproducibility import seed_everything


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Initialize a from-scratch LUMO Pro model matching a trained LUMO tokenizer."
    )
    parser.add_argument(
        "--preset",
        choices=["tiny-cpu", "50m", "100m", "500m"],
        default="50m",
    )
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/lumo-pro/initialized/step-000000"),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed_everything(args.seed, deterministic=True)

    tokenizer = LumoTokenizer.load(args.tokenizer_dir, verify_checksums=True)
    if args.model_config is not None:
        model_cfg = LumoProConfig.load(args.model_config)
    else:
        model_cfg = get_preset_config(args.preset, vocab_size=tokenizer.vocab_size)

    tokenizer.validate_model_compatibility(model_cfg)
    model = LumoProForCausalLM(model_cfg)
    init_check = model.verify_initialization()
    param_report = model.get_parameter_report()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Exclude tied lm_head.weight alias so safetensors stores unique tensors cleanly
    raw_state = model.state_dict()
    if model_cfg.tie_word_embeddings and "lm_head.weight" in raw_state:
        raw_state = {k: v for k, v in raw_state.items() if k != "lm_head.weight"}

    weights_path = out_dir / "model.safetensors"
    save_file(raw_state, str(weights_path))
    weights_sha256 = _sha256_file(weights_path)
    model_cfg.save(out_dir / "model_config.json")

    manifest = {
        "status": "INITIALIZED_UNTRAINED",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "model_config_hash": model_cfg.config_hash(),
        "tokenizer_version": tokenizer.tokenizer_version,
        "tokenizer_sha256": tokenizer.master_sha256,
        "weights_file": weights_path.name,
        "weights_sha256": weights_sha256,
        "initialization_verification": init_check,
        "parameter_report": param_report.to_dict(),
    }
    (out_dir / "init_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
