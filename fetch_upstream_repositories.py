"""Fetch the exact public author repositories used as QGreenCloud's two baselines.

This script is intentionally separate from the QGreenCloud implementation: it lets a
researcher archive/re-run the original projects without silently vendoring or modifying
the authors' source code inside this repository.
"""
from __future__ import annotations
from pathlib import Path
import subprocess

REPOS = {
    "mastroianni_quantum_edge": "https://gitlab.com/eig-icar-cnr/quantum-edge.git",
    "ruparel_carbon_aware_scheduler": "https://github.com/Hardik27/Carbon-Aware-Scheduler.git",
}


def main():
    root = Path("upstream_repositories")
    root.mkdir(exist_ok=True)
    for name, url in REPOS.items():
        dest = root / name
        if dest.exists():
            print(f"[skip] {dest} already exists")
            continue
        print(f"[clone] {url} -> {dest}")
        subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)
    print("Done. Keep these repositories unmodified when reproducing the base papers.")


if __name__ == "__main__":
    main()
