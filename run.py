from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Image to Drawing Generator entrypoint")
    parser.add_argument("--cli", action="store_true", help="Run command-line mode")
    parser.add_argument("--benchmark", action="store_true", help="Reserved for benchmark mode")
    parser.add_argument("--host", default="127.0.0.1", help="UI host")
    parser.add_argument("--port", type=int, default=7860, help="UI port")
    args, rest = parser.parse_known_args(argv)

    if args.benchmark:
        print("Benchmark mode is reserved for a later step. Use scripts/step1_freeze_and_generate_baselines.py for now.")
        return 0

    if args.cli:
        from imdraw.cli import main as cli_main

        return cli_main(rest)

    from imdraw.interface.app import launch

    try:
        launch(host=args.host, port=args.port)
    except RuntimeError as exc:
        print(str(exc))
        print("Fallback: run CLI mode with `python run.py --cli <input> <output>`.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
