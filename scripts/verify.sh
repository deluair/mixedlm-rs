#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Verifying zero .github/workflows files..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]]; then
    echo "ERROR: Forbidden .github/workflows files detected (CI must be 100% local)." >&2
    exit 1
fi
if [[ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ]]; then
    "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
fi

echo "[2/6] Running zero-leakage and core purity checks..."
python3 - <<'PY'
from pathlib import Path
import re
import sys

root = Path(".")
# Dynamically decoded forbidden patterns so this script carries zero raw leakage strings.
forbidden_hex = [
    "2f55736572732f",          # home root
    "2f566f6c756d65732f",      # external vol
    "64756c616c6d34",          # host 1
    "64756c616c6d35",          # host 2
    "6d61636d696e69",          # host 3
    "6167656e74626f78",        # host 4
    "7261746e61",              # user 1
    "6d6464656c75616972",      # user 2
    "40676d61696c2e636f6d",    # personal email domain
]
forbidden = [bytes.fromhex(h).decode("ascii") for h in forbidden_hex]
skip_dirs = {".git", "target", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache"}
leaks = []
for p in root.rglob("*"):
    if not p.is_file() or any(part in skip_dirs for part in p.parts):
        continue
    try:
        txt = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for pat in forbidden:
        if pat.lower() in txt.lower():
            leaks.append(f"{p}: matched forbidden literal")
if leaks:
    print("ERROR: Leakage check failed:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)

bad_tokens = [
    ".unwrap" + "(",
    ".expect" + "(",
    "panic" + "!",
    "todo" + "!",
    "unimplemented" + "!",
]
core_src = Path("crates/mixedlm-core/src")
purity_hits = []
for rs in core_src.rglob("*.rs"):
    txt = rs.read_text(encoding="utf-8")
    for tok in bad_tokens:
        if tok in txt:
            purity_hits.append(f"{rs}: contains {tok}")
    if re.search(r"\bunsafe\s*[\{\(]", txt) or re.search(r"\bunsafe\s+fn\b", txt):
        purity_hits.append(f"{rs}: contains unsafe block/fn")
if purity_hits:
    print("ERROR: Core purity check failed:\n" + "\n".join(purity_hits), file=sys.stderr)
    sys.exit(1)
print("Zero-leakage and mixedlm-core purity verified.")
PY

echo "[3/6] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[4/6] Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[5/6] Running release test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "[6/6] Running ruff check and idempotent live parity/scale benchmarks..."
uvx ruff check benchmarks/
TMP_BENCH_JSON="$(mktemp)"
trap 'rm -f "$TMP_BENCH_JSON"' EXIT
uv run --with numpy,scipy python3 benchmarks/run_benchmarks.py --check --out "$TMP_BENCH_JSON"
python3 - "$TMP_BENCH_JSON" <<'PY'
import json
import math
from pathlib import Path
import sys

live_path = Path(sys.argv[1])
for label, path in [("live", live_path), ("committed", Path("benchmarks/results.json"))]:
    if not path.exists():
        print(f"ERROR: Missing {label} benchmark receipt at {path}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(path.read_text(encoding="utf-8"))
    rust_ms = data["engines"]["rust_m5"]["median_ms"]
    py_ms = data["engines"]["python_m5"]["median_ms"]
    max_abs = data["parity"]["max_abs_diff"]
    if not (math.isfinite(rust_ms) and rust_ms > 0 and math.isfinite(py_ms) and py_ms > 0):
        print(f"ERROR: Invalid {label} benchmark timings in {path}", file=sys.stderr)
        sys.exit(1)
    if not (math.isfinite(max_abs) and max_abs <= 1e-8):
        print(f"ERROR: {label} parity max_abs_diff={max_abs} exceeds 1e-8", file=sys.stderr)
        sys.exit(1)
    if label == "live":
        print(f"Benchmark receipt verified: rust_ms={rust_ms:.3f}, py_ms={py_ms:.3f}, max_abs_diff={max_abs:.3e}")
PY

echo "All local verification checks passed cleanly."
