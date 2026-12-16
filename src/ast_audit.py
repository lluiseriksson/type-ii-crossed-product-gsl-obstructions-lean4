"""AST zero-float static auditor for Layer 1 exact Q/Z verification scripts."""
import ast
import sys
from pathlib import Path

FORBIDDEN_NAMES = {
    "float", "round", "math", "cmath", "numpy", "scipy", "mpmath",
    "decimal", "Decimal", "complex", "pow",
}
FORBIDDEN_IMPORTS = {
    "math", "cmath", "numpy", "scipy", "mpmath", "decimal", "statistics",
}


def audit_file(path: Path) -> tuple[int, int, int]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    float_literals = 0
    true_divisions = 0
    forbidden_refs = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            float_literals += 1
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            true_divisions += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    forbidden_refs += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    forbidden_refs += 1
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            forbidden_refs += 1
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NAMES:
            forbidden_refs += 1

    return float_literals, true_divisions, forbidden_refs


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: python ast_audit.py <file.py> [...]", file=sys.stderr)
        return 2
    ok = True
    for arg in argv[1:]:
        p = Path(arg)
        counts = audit_file(p)
        print(f"{p}: AST(float_literals, true_divisions, forbidden_refs) = {counts}")
        if counts != (0, 0, 0):
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
