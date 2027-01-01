"""Download of the selected external datasets (BabyCoder.md §4.1, source 1).

Usage: python -m data.sources [--output datasets/external] [--only NAME ...]

Each dataset is downloaded from the Hugging Face Hub into
<output>/<owner>__<name>/ at a pinned revision. A manifest
(<output>/sources_manifest.json) records revision, license, intended usage
and downloaded files. No scope filtering is done here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

# usage: intended role in BabyCoder; contamination: risk that base models
# have seen it (never use as a final test).
SOURCES = [
    # --- Problems with tests (SFT / RL) ---
    dict(repo="google-research-datasets/mbpp", license="cc-by-4.0",
         usage="sft/rl: function generation with asserts", contamination="high"),
    dict(repo="evalplus/mbppplus", license="apache-2.0",
         usage="sft/rl: MBPP with strengthened tests", contamination="high"),
    dict(repo="openai/openai_humaneval", license="mit",
         usage="sft/rl: function generation", contamination="high"),
    dict(repo="evalplus/humanevalplus", license="apache-2.0",
         usage="sft/rl: HumanEval with strengthened tests", contamination="high"),
    dict(repo="bigcode/self-oss-instruct-sc2-exec-filter-50k", license="odc-by",
         usage="sft/rl: instructions + functions with executed tests", contamination="medium"),
    dict(repo="nvidia/OpenCodeInstruct", license="cc-by-4.0",
         usage="sft/rl: instructions + unit tests (sample of 5 shards out of 50)",
         contamination="medium",
         allow_patterns=["README.md", "data/train-0000[0-4]-of-00050.parquet"]),
    # --- Prediction and debugging ---
    dict(repo="cruxeval-org/cruxeval", license="mit",
         usage="output/input prediction for Python functions", contamination="medium"),
    dict(repo="bigcode/humanevalpack", license="mit",
         usage="debugging (HumanEvalFix); keep Python only",
         contamination="high", allow_patterns=["README.md", "*python*", "*Python*"]),
    # --- Code / instructions without tests (CPT, SFT after validation) ---
    dict(repo="sahil2801/CodeAlpaca-20k", license="cc-by-4.0",
         usage="sft/cpt: short instructions", contamination="medium"),
    dict(repo="ise-uiuc/Magicoder-OSS-Instruct-75K", license="mit",
         usage="sft/cpt: multi-language instructions; filter Python", contamination="medium"),
    dict(repo="OpenCoder-LLM/opc-sft-stage2", license="mit",
         usage="sft/cpt: educational instructions; filter Python", contamination="medium"),
    # --- Natural language (CPT replay, level 0) ---
    dict(repo="roneneldan/TinyStories", license="cdla-sharing-1.0",
         usage="CPT natural-language replay (validation file only)",
         contamination="n/a", allow_patterns=["README.md", "TinyStories-valid.txt"]),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="datasets/external")
    parser.add_argument("--only", nargs="*", help="repository names to download")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "sources_manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {}

    api = HfApi()
    for src in SOURCES:
        repo = src["repo"]
        if args.only and repo not in args.only:
            continue
        revision = src.get("revision") or api.dataset_info(repo).sha
        target = out / repo.replace("/", "__")
        print(f"-> {repo}@{revision[:10]}")
        snapshot_download(repo_id=repo, repo_type="dataset", revision=revision,
                          local_dir=target, allow_patterns=src.get("allow_patterns"))
        files = sorted(p for p in target.rglob("*") if p.is_file() and ".cache" not in p.parts)
        manifest[repo] = {
            **{k: v for k, v in src.items() if k != "repo"},
            "revision": revision,
            "path": target.as_posix(),
            "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "files": {p.relative_to(target).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                      for p in files},
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), "utf-8")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
