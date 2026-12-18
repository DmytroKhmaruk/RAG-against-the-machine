"""Run the Fire command-line application."""

import sys
import fire
from .cli import CLI


def main() -> None:
    """Report command failures without an unhandled traceback."""
    try:
        fire.Fire(CLI)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
