"""Every third-party import in the package is a declared dependency.

Phase 2's near-duplicate code imported numpy, which only arrived through Arelle (an optional extra),
so a plain `uv sync` removed it and `filing-extract concepts` crashed. Undeclared imports fail here.
"""

import ast
import sys
import tomllib
from pathlib import Path

SRC = Path("src/filing_extract")
IMPORT_NAMES = {"arelle-release": "arelle"}  # distribution name -> the module it installs
OPTIONAL_ONLY_IN = {"arelle": {"crosscheck.py"}}  # extras may be imported only where they're needed


def _declared() -> tuple[set[str], set[str]]:
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]

    def names(specs):
        out = set()
        for spec in specs:
            dist = spec.split(";")[0].split("[")[0]
            for sep in "<>=!~ ":
                dist = dist.split(sep)[0]
            out.add(IMPORT_NAMES.get(dist, dist.replace("-", "_")))
        return out

    optional = set().union(*map(names, project.get("optional-dependencies", {}).values()))
    return names(project["dependencies"]), optional


def _third_party_imports(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return {m for m in found if m not in sys.stdlib_module_names and m != "filing_extract"}


def test_every_third_party_import_is_declared():
    required, optional = _declared()
    for path in sorted(SRC.glob("*.py")):
        for module in _third_party_imports(path):
            if module in optional:
                assert path.name in OPTIONAL_ONLY_IN.get(module, set()), (path.name, module, "optional extra")
            else:
                assert module in required, (path.name, module, "not in [project] dependencies")
