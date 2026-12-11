from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def json_write(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        stage = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        except BaseException:
            stage.unlink(missing_ok=True)
            raise
    try:
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def portable(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def released() -> list[Path]:
    return sorted(p for p in ROOT.rglob("*") if p.is_file())


def typography(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)).strip()


def node_lookup(path: Path, name: str) -> ast.AST | None:
    if not path.resolve().is_relative_to(ROOT) or not path.is_file():
        return None
    node: ast.AST = ast.parse(path.read_text())
    for component in name.split("."):
        matches = [
            child
            for child in ast.iter_child_nodes(node)
            if isinstance(child, (ast.ClassDef, ast.FunctionDef)) and child.name == component
        ]
        if len(matches) != 1:
            return None
        node = matches[0]
    return node


def literal_check(page: str) -> dict[str, object]:
    printed = {float(v) for v in re.findall(r"(?<![\d.])0\.\d{3}(?!\d)", page)}
    matches = []
    for path in sorted((ROOT / "code" / "roundhistory").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Constant)
                and type(node.value) is float
                and node.value in printed
            ):
                matches.append({"file": portable(path), "line": node.lineno, "value": node.value})
    return {
        "status": "PASS" if not matches else "FAIL",
        "checked_values": len(printed),
        "literal_matches": matches,
    }


def source_evidence(paper: Path) -> dict[str, Any]:
    catalog = json.loads((ROOT / "claim_to_code.json").read_text())
    source = catalog["source"]
    exact_file = digest(paper) == source["sha256"]
    extracted = subprocess.run(
        ["pdftotext", "-layout", str(paper), "-"], check=True, capture_output=True
    )
    pages = [typography(x) for x in extracted.stdout.decode().split("\f") if x.strip()]
    rows = []
    for claim in catalog["claims"]:
        index = claim["page"] - 1
        text_match = 0 <= index < len(pages) and typography(claim["anchor"]) in pages[index]
        paths = []
        for ref in claim["symbols"]:
            node = node_lookup(ROOT / ref["file"], ref["symbol"])
            paths.append(
                {**ref, "line": getattr(node, "lineno", None), "status": "PASS" if node else "FAIL"}
            )
        verified = exact_file and text_match and all(p["status"] == "PASS" for p in paths)
        rows.append(
            {
                "id": claim["id"],
                "source_and_symbol_check": "PASS" if verified else "FAIL",
                "source_page": claim["page"],
                "anchor_present": text_match,
                "code_locations": paths,
            }
        )
    checks = (
        exact_file
        and len(pages) == source["pages"]
        and all(r["source_and_symbol_check"] == "PASS" for r in rows)
    )
    return {
        "status": "PASS" if checks else "FAIL",
        "pdf_digest_matches": exact_file,
        "pages": len(pages),
        "claims": rows,
        "table_score_literal_check": literal_check(pages[8]),
    }


def body_lines(path: Path) -> tuple[int, int, int]:
    code = path.read_text()
    tree = ast.parse(code)
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(
            node
        ):
            first = node.body[0]
            docs.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    active = set()
    statements = sum(
        isinstance(n, ast.stmt) and getattr(n, "lineno", 0) not in docs for n in ast.walk(tree)
    )
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if (
            token.type in (tokenize.NAME, tokenize.STRING, tokenize.NUMBER)
            and token.start[0] not in docs
        ):
            active.add(token.start[0])
    return len(active), statements, len(code.splitlines())


def repeated_study_blocks() -> list[list[tuple[str, int]]]:
    chunks: dict[tuple[str, ...], list[tuple[str, int]]] = defaultdict(list)
    for path in sorted((ROOT / "code" / "roundhistory").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            for field, items in ast.iter_fields(node):
                if field not in {"body", "orelse", "finalbody"} or not isinstance(items, list):
                    continue
                for start in range(len(items) - 4):
                    window = items[start : start + 5]
                    if sum(len(list(ast.walk(n))) for n in window) < 65:
                        continue
                    key = tuple(ast.dump(n, include_attributes=False) for n in window)
                    chunks[key].append((portable(path), window[0].lineno))
    return [group for group in chunks.values() if len(group) > 1]


def source_inventory() -> dict[str, Any]:
    by_role = defaultdict(Counter)
    copies = defaultdict(list)
    empty = []
    annotations = []
    for path in sorted((ROOT / "code").rglob("*.py")):
        source = path.read_text()
        role = "study" if path.parent.name == "roundhistory" else "verification"
        active, logical, physical = body_lines(path)
        by_role[role].update(
            {"substantive_lines": active, "ast_statements": logical, "physical_lines": physical}
        )
        tree = ast.parse(source)
        for item in tokenize.generate_tokens(io.StringIO(source).readline):
            if item.type == tokenize.COMMENT:
                annotations.append([portable(path), item.start[0]])
        for node in ast.walk(tree):
            if isinstance(node, ast.Pass):
                empty.append([portable(path), node.lineno])
            if not isinstance(node, ast.FunctionDef):
                continue
            code_body = [
                n
                for n in node.body
                if not (
                    isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, str)
                )
            ]
            if not code_body:
                empty.append([portable(path), node.lineno])
            if sum(isinstance(c, ast.stmt) for n in code_body for c in ast.walk(n)) >= 4:
                fingerprint = tuple(ast.dump(n, include_attributes=False) for n in code_body)
                copies[fingerprint].append([portable(path), node.name])
    repeated = repeated_study_blocks()
    duplicates = [v for v in copies.values() if len(v) > 1]
    total = sum(x["substantive_lines"] for x in by_role.values())
    return {
        "status": (
            "PASS" if not duplicates and not repeated and not empty and not annotations else "FAIL"
        ),
        "by_role": dict(by_role),
        "substantive_lines": total,
        "line_requirement": {"minimum": 4500, "status": "PASS" if total >= 4500 else "FAIL"},
        "duplicate_function_bodies": duplicates,
        "repeated_five_statement_study_blocks": repeated,
        "empty_functions_or_pass": empty,
        "code_comments": annotations,
    }


def unreachable() -> list[str]:
    folder = ROOT / "code" / "roundhistory"
    modules = {p.stem for p in folder.glob("*.py") if p.stem != "__init__"}
    edges: dict[str, set[str]] = defaultdict(set)
    for path in folder.glob("*.py"):
        for n in ast.walk(ast.parse(path.read_text())):
            if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module:
                edges[path.stem].add(n.module.split(".")[0])
    seen = set()
    queue = ["study"]
    while queue:
        node = queue.pop()
        if node not in seen:
            seen.add(node)
            queue.extend(edges[node] - seen)
    return sorted(modules - seen)


def text_integrity(paths: Iterable[Path]) -> dict[str, Any]:
    bad = []
    fragments = [
        "/" + "Users" + "/",
        "/" + "home" + "/",
        "/" + "private" + "/" + "tmp" + "/",
        "sk" + "-proj-",
        "AK" + "IA",
        "-----BEGIN " + "PRIVATE KEY-----",
    ]
    for path in paths:
        if path.name in {"integrity_manifest.json", "verification_report.json"}:
            continue
        relative = portable(path)
        if (
            path.is_symlink()
            or (path.suffix.lower() == ".md" and path != ROOT / "README.md")
            or set(path.parts) & {".github", "workflows", "__pycache__"}
        ):
            bad.append(relative)
            continue
        source = path.read_text()
        if any(fragment in source for fragment in fragments):
            bad.append(relative)
        if re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", source):
            bad.append(relative)
    not_used = unreachable()
    urls = (ROOT / "dataset_urls.txt").read_text().splitlines()
    return {
        "status": "PASS" if not bad and not not_used and not urls else "FAIL",
        "flagged_paths": sorted(set(bad)),
        "unreferenced_study_modules": not_used,
        "dataset_link_count": len(urls),
    }


def run_tool(argv: list[str], env: dict[str, str]) -> dict[str, Any]:
    result = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True)
    return {"status": "PASS" if result.returncode == 0 else "FAIL", "exit_code": result.returncode}


def inspect_release(paper: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as sandbox:
        work = Path(sandbox)
        env = {
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(ROOT / "code"),
            "BLACK_CACHE_DIR": str(work / "black"),
            "MYPY_CACHE_DIR": str(work / "mypy"),
        }
        checks = {
            "command_line": run_tool([sys.executable, "-m", "roundhistory.study", "--help"], env)
        }
        for name, options in {
            "ruff": ["ruff", "check", "--no-cache", "code"],
            "mypy": ["mypy", "--strict", "code/roundhistory"],
            "black": ["black", "--check", "code"],
            "isort": ["isort", "--check-only", "code"],
        }.items():
            checks[name] = run_tool(options, env)
        if shutil.which("docker"):
            checks["container_build"] = run_tool(
                ["docker", "build", "-f", "code/Dockerfile", "."], env
            )
        source = source_evidence(paper)
        inventory = source_inventory()
        integrity = text_integrity(released())
        static_pass = (
            source["status"] == "PASS"
            and source["table_score_literal_check"]["status"] == "PASS"
            and all(
                checks[k]["status"] == "PASS"
                for k in ("command_line", "ruff", "black", "isort", "mypy")
            )
            and inventory["status"] == "PASS"
            and integrity["status"] == "PASS"
        )
        return {
            "status": "PARTIALLY_VERIFIED" if static_pass else "UNVERIFIED",
            "paper_crosscheck": source,
            "engineering_checks": checks,
            "source_inventory": inventory,
            "text_and_graph_checks": integrity,
        }


def manifest() -> dict[str, Any]:
    entries = []
    for path in released():
        if path.name != "integrity_manifest.json":
            entries.append(
                {"file": portable(path), "bytes": path.stat().st_size, "sha256": digest(path)}
            )
    return {
        "algorithm": "SHA-256",
        "files": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paper", type=Path)
    args = parser.parse_args()
    report = inspect_release(args.paper)
    json_write(ROOT / "verification_report.json", report)
    json_write(ROOT / "integrity_manifest.json", manifest())
    if (
        report["status"] == "UNVERIFIED"
        or report["source_inventory"]["line_requirement"]["status"] == "FAIL"
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
