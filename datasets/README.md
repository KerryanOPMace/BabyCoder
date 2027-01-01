# datasets/ — données BabyCoder

Tout ce dossier est **régénérable** et non versionné (sauf ce README). Les chiffres exacts de la
version courante sont dans `v1/manifest.json` et `v1/report.md`, produits à chaque build.

## Arborescence

```
datasets/
├── external/                 # 1. sources brutes téléchargées telles quelles (HF), jamais modifiées
│   ├── <owner>__<name>/
│   └── sources_manifest.json #    révision, licence, usage, contamination, sha256 de chaque fichier
├── interim/v1/               # 2. caches intermédiaires du pipeline (jetables)
│   ├── problems.jsonl        #    problèmes importés, dans le périmètre BabyPython, référence validée
│   ├── import_stats.json     #    compte par source + motifs de rejet
│   ├── analysis.jsonl        #    niveau, mutants, masque, programme "predict", score de mutation
│   └── *.log
└── v1/                       # 3. DATASETS FINAUX, format unique, prêts pour l'entraînement
    ├── cpt/train.jsonl        # Phase 1 — pré-entraînement continu (texte brut)
    ├── sft/train.jsonl        # Phase 2 — fine-tuning supervisé (instruction -> réponse)
    ├── rl/train.jsonl         # Phase 3 — RL à récompense exécutable (prompt + tests, SANS réponse)
    ├── benchmark/
    │   ├── validation.jsonl  # sélection de checkpoints / hyperparamètres, consultable
    │   └── test.jsonl        # score final UNIQUEMENT — ne jamais regarder ni itérer dessus
    ├── internal/rl_reference.jsonl  # solutions de référence des tâches RL (debug/analyse, pas d'entraînement)
    ├── manifest.json         # sha256, nombre de lignes, distributions, quotas non atteints
    └── report.md             # rapport d'audit lisible (tableaux + exemples)
```

**Une phase = un fichier.** Le « +1 pour la validation » est en fait scindé en deux :
`validation` (pour choisir) et `test` (pour mesurer, verrouillé). Les deux sont disjoints entre eux
et de tous les fichiers d'entraînement (par problème, par famille de fonction, par structure de code).

## Commandes

```bash
python -m data.sources                                   # (re)télécharge external/
python -m data.generate --config configs/data_v1.yaml --seed 42 --output datasets/v1 [--force]
python -m data.validate --input datasets/v1              # doit finir par "OK" (code retour 0)
python -m data.audit    --input datasets/v1              # régénère report.md
```

`--force` refait l'import et l'analyse ; sinon les caches de `interim/` sont réutilisés.
Build déterministe à seed égale.

## Étapes du pipeline (`data/generate.py`)

1. **Import** — un importeur par source (`data/importers.py`) extrait code, instruction et tests
   (asserts / `check()`), puis :
   - canonicalisation (`ast.unparse`, sans docstrings ni annotations) ;
   - filtre de périmètre BabyPython V1 (`data/scope.py`, catalogue `data/catalog/babypython_v1.yaml`) :
     pas d'import, de classe, de try, de lambda, de générateur…, builtins et méthodes en liste blanche ;
   - exécution de la référence (`data/executor.py`, sous-processus + timeout) : elle doit passer ses tests d'origine ;
   - les sorties attendues sont recalculées et réexécutées sous 3 autres graines de hachage :
     un test dont la sortie dépend de l'ordre d'un `set` est écarté.
2. **Dédup + clusters** — même structure de code (identifiants renommés) ou même instruction normalisée
   = doublon. Les problèmes proches (même nom de fonction, même énoncé) forment un cluster qui ne
   traverse jamais deux splits.
3. **Analyse** — niveau 1–8 (max des concepts ; 7 = composition ; 8 = compréhensions / récursion,
   hors cœur), mutants (opérateurs, comparaisons, constantes, `not`, `and/or`) → score de mutation,
   ligne masquée pour `complete_code`, programme + stdout pour `predict_output`.
4. **Split** — test, puis validation, puis RL (≤ 25 % des clusters restants par niveau), puis train.
   Le benchmark n'accepte que des problèmes avec ≥ 5 tests et un score de mutation de 100 %.
5. **Export** — gabarits d'instructions variés, format JSONL unique (schéma ci-dessous).

## Format des lignes (`data/schemas/babycoder_v1.schema.json`)

Champs communs à toutes les lignes :

| champ | sens |
|---|---|
| `id` | `cpt-…`, `sft-…`, `rl-…`, `val-…`, `test-…` (stable à seed égale) |
| `schema_version` | `"1.0"` |
| `split` | `train` / `validation` / `test` |
| `family` | nom de fonction normalisé (proxy de « famille de problème ») |
| `topic`, `concepts`, `difficulty` | thème, concepts détectés, niveau 1–8 (0 = texte naturel) |
| `task_type` | voir ci-dessous |
| `provenance` | `source`, `source_id`, `revision`, `license`, `contamination` |

**CPT** (`task_type` ∈ `raw_code`, `lesson`, `nl_replay`) → un seul champ en plus : `text`.
~10 % d'histoires TinyStories (replay de langue naturelle), le reste : code brut avec exemples
en commentaire (60 %) et « leçons » énoncé + solution + exemples (40 %).

**SFT / validation / test** → `instruction` (le prompt complet), `response` (la réponse attendue), et selon le type :

| `task_type` | réponse attendue | champs d'évaluation |
|---|---|---|
| `generate_function` | la fonction complète | `entry_point`, `tests` |
| `predict_output` | le stdout exact | `program` |
| `complete_code` | la ligne manquante seule | `entry_point`, `tests`, `context`, `placeholder` |
| `debug_code` | la fonction corrigée | `entry_point`, `tests`, `buggy_code` |

**RL** → comme SFT mais **sans `response`** (types `generate_function`, `complete_code`, `debug_code`) :
la récompense vient de l'exécution des `tests`. Les solutions sont à part dans `internal/`.

**Tests** : `{"args": [...], "kwargs": {...}, "expected": <valeur>}`. Les valeurs non-JSON sont
encodées `{"$tuple": [...]}`, `{"$set": [...]}`, `{"$dict": [[k, v], ...]}` — décoder avec
`data.values.decode`, comparer avec `data.values.equal` (types stricts, tolérance flottants 1e-6).
Pour `complete_code`, on remplace `placeholder` dans `context` par la ligne produite, puis on exécute les tests.

## Ce que vérifie `data.validate`

sha256 et nombres de lignes vs manifest · schéma JSON · ids uniques, champs non vides · aucune
fuite train ↔ validation/test (source, famille, structure de code) ni validation ↔ test · tout le
code est dans le périmètre BabyPython · chaque référence passe ses tests, chaque `buggy_code`
échoue, chaque stdout prédit est reproduit.

## Limites connues

- **Quotas non atteints** : les cibles de `configs/data_v1.yaml` ne sont pas toutes remplies
  (surtout niveaux 1–2 et benchmark, faute de problèmes éligibles). Rien n'est inventé pour combler :
  le détail est dans `manifest.json` → `shortfalls`. C'est là que la génération LLM prévue au plan servira.
- **Contamination** : toutes les sources sont publiques (MBPP, HumanEval… sont probablement vus par
  les modèles de base). Le test est pris dans les sources les moins « benchmark » (opc-sft-stage2,
  OpenCodeInstruct), mais il faudra un test privé généré pour une mesure propre.
- `family` est un proxy (nom de fonction), pas une vraie taxonomie de problèmes ; les compositions
  réservées au test du plan ne sont pas encore implémentées.
- Exécution non isolée (sous-processus + timeout), choix assumé.
