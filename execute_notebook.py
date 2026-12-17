"""Execute every analysis cell with the current Python interpreter and save outputs."""
from pathlib import Path
import json
import os
import sys
import tempfile

import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager


def main():
    root = Path(__file__).resolve().parent
    path = root / "outputs" / "project.ipynb"
    nb = nbformat.read(path, as_version=4)
    # A private, temporary kernelspec avoids changing the user's Jupyter configuration.
    temp_root = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp" / "opencode"
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="movielens-kernel-", dir=temp_root) as directory:
        spec = Path(directory) / "python3"
        spec.mkdir()
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "MovieLens project Python", "language": "python"}), encoding="utf-8")
        manager = KernelSpecManager(kernel_dirs=[directory])
        from jupyter_client import AsyncKernelManager
        client = NotebookClient(nb, timeout=600, kernel_name="python3",
                                resources={"metadata": {"path": str(root)}},
                                kernel_manager_class=AsyncKernelManager)
        client.km = AsyncKernelManager(kernel_name="python3", kernel_spec_manager=manager)
        client.execute()
    nbformat.validate(nb)
    assert all(cell.execution_count is not None for cell in nb.cells if cell.cell_type == "code")
    assert not any(output.output_type == "error" for cell in nb.cells if cell.cell_type == "code" for output in cell.outputs)
    nbformat.write(nb, path)
    print(f"Executed and saved {sum(c.cell_type == 'code' for c in nb.cells)} code cells: {path}")


if __name__ == "__main__":
    main()
