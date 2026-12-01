
"""Execute the deliverable notebook with the repo venv kernel (nbclient)."""
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient

repo = Path(__file__).resolve().parents[1]
os.environ["JUPYTER_PATH"] = str(repo / ".jupyter")
os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = str(repo / ".venv/lib")
nb = nbformat.read(repo / "epigenetic_aging_clock.ipynb", as_version=4)
client = NotebookClient(nb, timeout=2400, kernel_name="aging-clock",
                        resources={"metadata": {"path": str(repo)}})
client.execute()
nbformat.write(nb, repo / "epigenetic_aging_clock.ipynb")
print("NOTEBOOK EXECUTED OK")
