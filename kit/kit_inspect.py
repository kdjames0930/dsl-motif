"""`inspect` entry point that registers the kit's CLI providers (claudecli/, codexcli/, agycli/, skip/) first."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import providers  # noqa: E402,F401
from inspect_ai._cli.main import main  # noqa: E402

if __name__ == '__main__':
    sys.argv[0] = 'inspect'
    sys.exit(main())
