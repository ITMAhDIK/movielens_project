"""Record only the transitive runtime dependencies used by this project."""
from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement


def main():
    pending = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "nbformat",
               "markdown", "requests", "ipykernel", "nbclient"]
    chosen = {}
    while pending:
        name = pending.pop()
        key = name.lower().replace("_", "-")
        if key in chosen:
            continue
        package = distribution(name)
        chosen[key] = package.metadata["Name"] + "==" + package.version
        for raw in package.requires or []:
            requirement = Requirement(raw)
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                pending.append(requirement.name)
    header = "# Exact environment for pipeline + notebook: Python 3.13 on Windows.\n"
    (Path(__file__).resolve().parent / "requirements-lock.txt").write_text(
        header + "\n".join(chosen[key] for key in sorted(chosen)) + "\n", encoding="utf-8")
    print(f"Locked {len(chosen)} runtime packages")


if __name__ == "__main__":
    main()
