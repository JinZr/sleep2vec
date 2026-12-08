import ast
import importlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = REPO_ROOT / "sleep2world"


def test_sleep2world_uses_local_namespace():
    forbidden = {"sleep2vec", "sleep2vec2", "sleep2expert", "data", "preprocess"}
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                modules = [node.module]
            else:
                continue
            for name in modules:
                root = name.split(".")[0]
                assert root not in forbidden and not root.startswith("wrist2vec"), f"{path}:{node.lineno}: {name}"


def test_every_sleep2world_module_imports():
    importlib.import_module("sleep2world")
    for path in sorted(PACKAGE.rglob("*.py")):
        module_path = path.parent if path.name == "__init__.py" else path.with_suffix("")
        importlib.import_module(".".join(module_path.relative_to(REPO_ROOT).parts))
