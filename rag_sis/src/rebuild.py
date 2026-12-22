"""Rebuild the shared course index using the current configuration."""
import subprocess
import sys


def main():
    for stage in ("ingest", "chunk", "index"):
        subprocess.run([sys.executable, "-m", f"src.{stage}"], check=True)


if __name__ == "__main__":
    main()
