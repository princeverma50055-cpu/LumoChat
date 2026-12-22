"""Interactive local CLI chat powered strictly by self-hosted LUMO Pro checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lumo_foundation.inference import (
    GenerationConfig,
    InferenceError,
    LumoInferenceConfig,
    LumoInferenceEngine,
)
from lumo_foundation.tokenizer import ChatMessage


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local CLI chat using our own self-hosted LUMO Pro checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Path to a verified LUMO Pro checkpoint or exported inference bundle.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="Path to matching LUMO tokenizer (optional if bundled inside export).",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--system", type=str, default="You are LUMO Pro, an independent AI assistant.")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--no-kv-cache", action="store_true")
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Optional single-turn non-interactive prompt.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    engine = LumoInferenceEngine(
        LumoInferenceConfig(
            checkpoint_path=str(args.checkpoint),
            tokenizer_path=str(args.tokenizer_dir) if args.tokenizer_dir is not None else None,
            device=args.device,
            default_max_new_tokens=args.max_new_tokens,
        )
    )

    try:
        engine.load_model()
    except InferenceError as exc:
        print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
        return 1

    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        use_kv_cache=not args.no_kv_cache,
    )

    # Single-turn non-interactive mode
    if args.prompt is not None:
        messages = [
            ChatMessage(role="system", content=args.system),
            ChatMessage(role="user", content=args.prompt),
        ]
        res = engine.generate(messages=messages, generation_config=gen_cfg)
        print(res.text)
        return 0

    meta = engine.get_model_metadata()
    print(
        f"LUMO Pro Local CLI ({meta.model_version} | device={meta.device} | "
        f"ctx={meta.context_window})\n"
        "Commands: /status, /reset, /exit\n"
    )

    history: list[ChatMessage] = [ChatMessage(role="system", content=args.system)]
    try:
        while True:
            try:
                user_text = input("You> ").strip()
            except EOFError:
                print()
                break

            if not user_text:
                continue
            if user_text in {"/exit", "/quit"}:
                break
            if user_text == "/reset":
                history = [ChatMessage(role="system", content=args.system)]
                print("[conversation reset]")
                continue
            if user_text == "/status":
                print(json.dumps(engine.get_model_status().to_dict(), indent=2))
                continue

            history.append(ChatMessage(role="user", content=user_text))
            print("LUMO> ", end="", flush=True)
            assembled: list[str] = []
            try:
                for chunk in engine.generate_stream(messages=history, generation_config=gen_cfg):
                    if chunk.delta:
                        print(chunk.delta, end="", flush=True)
                        assembled.append(chunk.delta)
                print()
                history.append(ChatMessage(role="assistant", content="".join(assembled)))
            except (InferenceError, ValueError) as exc:
                print(f"\n[inference error] {exc}")
                history.pop()
    except KeyboardInterrupt:
        print("\n[interrupted]")
    finally:
        engine.unload_model()

    return 0


if __name__ == "__main__":
    sys.exit(main())
