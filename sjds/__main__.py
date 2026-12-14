"""One entry point for offline replay and explicitly requested live generation."""

import argparse
from importlib import import_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        choices=(
            "data",
            "smoke",
            "generate",
            "evaluate",
            "diagnostics",
            "probes",
            "controlled",
            "summary",
            "replay",
            "live",
        ),
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to retain experiment checks.")
    if args.task == "data":
        from .data import download

        download()
        return
    if args.task in {"smoke", "generate", "replay", "live"}:
        from .generate import run

        run(args.task)
    if args.task in {"evaluate", "replay"}:
        from .evaluate import main as evaluate

        evaluate()
    if args.task in {"diagnostics", "replay"}:
        for name in ("expected", "audit", "relations", "sampling_check"):
            import_module("sjds." + name).main()
    if args.task in {"probes", "controlled", "summary"}:
        import_module("sjds." + args.task).main()


if __name__ == "__main__":
    main()
