"""Run every notebook in a fresh kernel and keep executed versions as artifacts."""

import argparse
import os
from pathlib import Path
import tempfile

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/notebooks")
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    notebooks = sorted(ROOT.glob("*.ipynb"))
    if not notebooks:
        raise RuntimeError("No notebooks found")
    for path in notebooks:
        with tempfile.TemporaryDirectory(prefix="pytorch-notebook-") as work:
            nb = nbformat.read(path, as_version=4)
            client = NotebookClient(nb, timeout=180, kernel_name="python3",
                                    resources={"metadata": {"path": work}})
            client.execute()
            target = output / path.name
            nbformat.write(nb, target)
            print(f"PASS {path.name} -> {target}")


if __name__ == "__main__":
    main()
