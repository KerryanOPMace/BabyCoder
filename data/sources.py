"""Téléchargement des datasets externes retenus (BabyCoder.md §4.1, source 1).

Usage : python -m data.sources [--output datasets/external] [--only NAME ...]

Chaque dataset est téléchargé depuis le Hub Hugging Face dans
<output>/<owner>__<name>/ à une révision figée. Un manifeste
(<output>/sources_manifest.json) enregistre révision, licence, usage prévu
et fichiers téléchargés. Aucun filtrage de périmètre n'est fait ici.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

# usage : rôle envisagé dans BabyCoder ; contamination : risque que les modèles
# de base l'aient vu (ne jamais utiliser comme test final).
SOURCES = [
    # --- Problèmes avec tests (SFT / RL) ---
    dict(repo="google-research-datasets/mbpp", license="cc-by-4.0",
         usage="sft/rl: génération de fonctions avec asserts", contamination="élevée"),
    dict(repo="evalplus/mbppplus", license="apache-2.0",
         usage="sft/rl: MBPP avec tests renforcés", contamination="élevée"),
    dict(repo="openai/openai_humaneval", license="mit",
         usage="sft/rl: génération de fonctions", contamination="élevée"),
    dict(repo="evalplus/humanevalplus", license="apache-2.0",
         usage="sft/rl: HumanEval avec tests renforcés", contamination="élevée"),
    dict(repo="bigcode/self-oss-instruct-sc2-exec-filter-50k", license="odc-by",
         usage="sft/rl: instructions + fonctions avec tests exécutés", contamination="moyenne"),
    dict(repo="nvidia/OpenCodeInstruct", license="cc-by-4.0",
         usage="sft/rl: instructions + tests unitaires (échantillon de 5 shards sur 50)",
         contamination="moyenne",
         allow_patterns=["README.md", "data/train-0000[0-4]-of-00050.parquet"]),
    # --- Prédiction et debugging ---
    dict(repo="cruxeval-org/cruxeval", license="mit",
         usage="prédiction de sortie/entrée de fonctions Python", contamination="moyenne"),
    dict(repo="bigcode/humanevalpack", license="mit",
         usage="debugging (HumanEvalFix) ; ne garder que Python",
         contamination="élevée", allow_patterns=["README.md", "*python*", "*Python*"]),
    # --- Code / instructions sans tests (CPT, SFT après validation) ---
    dict(repo="sahil2801/CodeAlpaca-20k", license="cc-by-4.0",
         usage="sft/cpt: instructions courtes", contamination="moyenne"),
    dict(repo="ise-uiuc/Magicoder-OSS-Instruct-75K", license="mit",
         usage="sft/cpt: instructions multi-langages ; filtrer Python", contamination="moyenne"),
    dict(repo="OpenCoder-LLM/opc-sft-stage2", license="mit",
         usage="sft/cpt: instructions éducatives ; filtrer Python", contamination="moyenne"),
    # --- Langage naturel (replay CPT, niveau 0) ---
    dict(repo="roneneldan/TinyStories", license="cdla-sharing-1.0",
         usage="replay langage naturel CPT (fichier de validation seul)",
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
    parser.add_argument("--only", nargs="*", help="noms de dépôts à télécharger")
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
    print(f"Manifeste : {manifest_path}")


if __name__ == "__main__":
    main()
