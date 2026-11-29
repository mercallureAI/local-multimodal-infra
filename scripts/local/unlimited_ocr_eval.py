"""Compares Unlimited-OCR-2 packages with upstream reference outputs.

For each page of a reference JSON (``unlimited_ocr_export reference``), runs a
package through the Python mirror of the runtime (``OnnxPackage``, one page per
document, batched) and scores its output against the reference:

* ``cer``: character edit distance / reference length, on the text with every
  ``[x1, y1, x2, y2]`` box and markup token removed;
* ``blocks``: share of the reference's layout blocks found again (same category
  and text, in order);
* ``box``: mean absolute coordinate difference (0-999 scale) over those blocks.

    python -m scripts.local.unlimited_ocr_eval --reference ref.json \\
        --package base=<dir> --package int4=<dir> [--json out.json]

Results of earlier runs are cached in ``--cache`` (by package path and the
digest of its manifest), so a package is decoded once until it is exported
again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

BOX = re.compile(r"\[(\d+), (\d+), (\d+), (\d+)\]")
BLOCK = re.compile(r"<BLOCK>([^\[<]*)(?:<LEVEL\d>)?\[(\d+), (\d+), (\d+), (\d+)\]<FORK>(.*?)(?=<BLOCK>|<PAGE>|$)", re.S)
MARKUP = re.compile(r"<\|?/?[A-Za-z_]+\d*\|?>|\[\d+, \d+, \d+, \d+\]")


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", MARKUP.sub(" ", text)).strip()


def blocks(text: str) -> list[tuple[str, tuple[int, ...], str]]:
    return [(m.group(1).strip(), tuple(int(m.group(i)) for i in range(2, 6)), plain(m.group(6)))
            for m in BLOCK.finditer(text)]


def edit_distance(a: str, b: str) -> int:
    try:
        from rapidfuzz.distance import Levenshtein

        return Levenshtein.distance(a, b)
    except ImportError:
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def score(candidate: str, reference: str) -> dict:
    c, r = plain(candidate), plain(reference)
    cer = edit_distance(c, r) / max(1, len(r))
    cb, rb = blocks(candidate), blocks(reference)
    key = lambda b: (b[0], b[2])
    matcher = SequenceMatcher(None, [key(b) for b in rb], [key(b) for b in cb], autojunk=False)
    diffs, matched = [], 0
    for block in matcher.get_matching_blocks():
        for i in range(block.size):
            matched += 1
            rbox, cbox = rb[block.a + i][1], cb[block.b + i][1]
            diffs.extend(abs(x - y) for x, y in zip(rbox, cbox))
    return {
        "cer": cer,
        "identical": c == r,
        "blocks": matched / max(1, len(rb)),
        "box": sum(diffs) / len(diffs) if diffs else 0.0,
        "box_max": max(diffs) if diffs else 0,
        "chars": len(r),
    }


def run_package(package: Path, reference: dict, max_batch: int, gundam: bool = False) -> dict[str, dict]:
    import numpy as np
    import transformers

    from .unlimited_ocr_export import OnnxPackage, preprocess, prompt_ids

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(package))
    pkg = OnnxPackage(package, "cuda")
    names = list(reference)
    docs = []
    for name in names:
        paths = [Path(p) for p in reference[name]["case"]["pages"]]
        pages = [pkg.page_features(p, gundam) for p in paths]
        ids, mask = prompt_ids(tokenizer, [count for _, count in pages])
        # The prompt matches only a reference made in the same mode.
        same_mode = bool(reference[name]["case"].get("crop_mode")) == gundam
        if same_mode and "prompt_token_ids" in reference[name] and ids != reference[name]["prompt_token_ids"]:
            raise RuntimeError(f"{name}: prompt differs from the reference's")
        docs.append((ids, mask, np.concatenate([f for f, _ in pages]), len(paths)))
    # The vision sessions are done: free their memory for the LLM sessions.
    for name in ("vision", "vision_tile"):
        pkg.sessions.pop(name, None)
    started = time.time()
    outs = pkg.generate(docs, max_batch=max_batch)
    seconds = time.time() - started
    return {"seconds": seconds,
            "docs": {name: {"ids": out, "text": tokenizer.decode(out)} for name, out in zip(names, outs)}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--package", action="append", required=True, help="name=<package dir>")
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument("--gundam", action="store_true", help="tile the pages (upstream crop_mode=True)")
    parser.add_argument("--cache", type=Path, default=None, help="JSON cache of decoded outputs")
    parser.add_argument("--json", type=Path, default=None, help="write the scores here")
    args = parser.parse_args(argv)
    reference = json.loads(args.reference.read_text())
    cache_path = args.cache or args.reference.with_name(args.reference.stem + ".eval_cache.json")
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    results = {}
    for item in args.package:
        name, _, path = item.partition("=")
        manifest = Path(path).resolve() / "manifest.json"
        if not manifest.is_file():
            raise SystemExit(f"[eval] {path} has no manifest.json (not a package, or its export failed)")
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
        key = f"{Path(path).resolve()}@{digest}" + ("#gundam" if args.gundam else "")
        if key not in cache:
            print(f"[eval] decoding {len(reference)} pages with {name} ({path})", flush=True)
            cache[key] = run_package(Path(path).resolve(), reference, args.max_batch, args.gundam)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False))
        out = cache[key]
        pages = {doc: score(out["docs"][doc]["text"], reference[doc]["text"]) for doc in reference}
        results[name] = {"pages": pages, "seconds": out["seconds"]}

    docs = list(reference)
    labels = {doc: Path(reference[doc]["case"]["pages"][0]).stem for doc in docs}
    print(f"\n{'page':28s}" + "".join(f"{name:>22s}" for name in results))
    for doc in docs:
        row = f"{labels[doc][:28]:28s}"
        for name in results:
            p = results[name]["pages"][doc]
            row += f"   cer {p['cer'] * 100:5.2f}% box {p['box']:4.1f}"
        print(row)
    print()
    for name, res in results.items():
        pages = res["pages"].values()
        chars = sum(p["chars"] for p in pages)
        cer = sum(p["cer"] * p["chars"] for p in pages) / max(1, chars)
        identical = sum(p["identical"] for p in pages)
        block = sum(p["blocks"] for p in pages) / len(pages)
        box = sum(p["box"] for p in pages) / len(pages)
        res["summary"] = {"cer": cer, "identical": identical, "pages": len(pages), "blocks": block, "box": box}
        print(f"{name:12s} CER {cer * 100:5.2f}%  identical text {identical}/{len(pages)}  "
              f"blocks found {block * 100:5.1f}%  mean box error {box:4.2f}/1000  ({res['seconds']:.0f}s)")
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
