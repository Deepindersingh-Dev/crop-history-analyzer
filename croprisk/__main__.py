"""Load the SQLite snapshot or launch the dashboard."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="CropRisk local snapshot dashboard")
    parser.add_argument("command", choices=["load", "run"])
    args = parser.parse_args()
    if args.command == "load":
        from croprisk.storage import import_snapshot
        print(import_snapshot())
        return 0
    app = Path(__file__).resolve().parents[1] / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)])


if __name__ == "__main__":
    sys.exit(main())
