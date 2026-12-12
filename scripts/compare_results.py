"""Compare two result JSON files number by number.

usage: python3 compare_results.py reference.json reproduced.json [--rtol 1e-6]

Every experiment uses fixed seeds, so a rerun on the same numpy version should
match exactly. Prints MATCH, or each differing entry with both values.
"""
import json, math, sys


def walk(a, b, path, diffs, rtol):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append((f"{path}/{k}", a.get(k, "<missing>"), b.get(k, "<missing>")))
            else:
                walk(a[k], b[k], f"{path}/{k}", diffs, rtol)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", diffs, rtol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=1e-12):
            diffs.append((path, a, b))
    elif a != b:
        diffs.append((path, a, b))


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    rtol = float(sys.argv[sys.argv.index("--rtol") + 1]) if "--rtol" in sys.argv else 1e-6
    if "--rtol" in sys.argv:
        args.remove(str(sys.argv[sys.argv.index("--rtol") + 1]))
    ref, new = (json.load(open(p)) for p in args[:2])
    diffs = []
    walk(ref, new, "", diffs, rtol)
    if not diffs:
        print("    MATCH: every value equals the reference")
        return 0
    print(f"    DIFFER in {len(diffs)} entries (first 10):")
    for p, x, y in diffs[:10]:
        print(f"      {p}: reference={x}  reproduced={y}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
