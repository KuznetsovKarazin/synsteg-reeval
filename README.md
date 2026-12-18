# Author-led reassessment of DeepStego

This repository contains software, data and results from our reassessment of [DeepStego](https://doi.org/10.3390/computers14050165). Oleksandr Kuznetsov and Kyrylo Chernov co-authored the original article and contributed to this study. Our earlier description of the evaluation as independent was inaccurate.

## Scope of the archive

[Version 1.0.0 on Zenodo](https://doi.org/10.5281/zenodo.23846975) preserves the historical files. The manuscript title, journal reference and table numbers inside that snapshot refer to a working draft. For later analyses, use the materials accompanying the corresponding study. The original implementation is [SynSteg, revision f7709e6](https://github.com/po3na4skld/synsteg/tree/f7709e67cfa0f5ee60cbc4be8093b0c2c2f007aa).

The 2,175 archived texts comprise 975 source records and 1,200 variants that reuse covers. Count a message as recovered only when the complete decoded bit string equals the request. In the 300 archived GPT-4o records all decoded strings were shorter than the requests. These records do not establish which trials underlie the recovery rate reported in the original article.

## Layout

| Path | Contents |
|---|---|
| `src/synsteg_audit/` | Audit library: decoding and re-encoding checks, metrics, detector formulas, framed interval coding for the seed-key pilots |
| `scripts/` | Command-line entry points of the audit and of the pilots |
| `tests/` | Unit tests (`python -m pytest -q`) |
| `paper/data/reports/` | Saved SynSteg records of the four series (DS-2023, GPT-4o, luna, Qwen3): message, cover, stego text, key, decoded message. Copied unchanged from github.com/po3na4skld/synsteg, commit f7709e6 |
| `paper/data/artifacts/` | Sentence-level steganalysis corpora (DS-2023, 4331 pairs; GPT-4o, 1231 pairs) |
| `paper/scripts/`, `paper/results/` | Scripts and outputs of the article: protocol A/B summaries, replacement-rate sweep, interpretable detectors, key cost, ablation and transfer |
| `results/reproduction-2026-10-22-verified/` | Decoding audit of all 2175 saved records |
| `results/neural-suite-2026-10-23/` | GPT-2 perplexity and detectors of machine-generated text |
| `results/framed-interval-*` | The four seed-key pilots |
| `experiments/`, `configs/`, `resources/`, `artifacts/` | Pre-registered protocols, configurations and resource manifests of the pilots |
| `data/source/` | The original SynSteg archive, stored in parts with SHA-256 checksums (see `ATTRIBUTION.md`) |

## Quick start

Python 3.12.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/import_source.py          # rebuilds and verifies the original archive
python -m pytest -q
python scripts/reproduce.py --output results/local-rerun
```

The article scripts in `paper/scripts/` read the saved records from `paper/data/reports` (or from `SYNSTEG_REPORTS`). They make no LLM calls.

```bash
pip install scikit-learn==1.9.1 wordfreq==3.1.1 matplotlib
python paper/scripts/summarize_protocols.py paper/results/steganalysis_sentences.json paper/results/steganalysis_missing.json
python paper/scripts/edits.py
python paper/scripts/sweep.py paper/results/sweep_results.json            # about 1.5 h on 4 cores
python paper/scripts/explain_and_key.py paper/results/explain_and_key_results.json
python paper/scripts/ablation_transfer.py paper/results/ablation_transfer_results.json
```

The neural detectors and the seed-key pilots need model weights (for example Qwen2.5-1.5B-Instruct in GGUF Q4_K_M and llama.cpp build b11791). The weights are not redistributed; the result folders record the exact files and their SHA-256 hashes.

## What is not included

No API keys or keys of live channels. Tests contain only offline fixtures.

## Licence

The original SynSteg code and the saved records in `paper/data/` keep their own licence (`LICENSE.upstream.txt`, non-commercial research use). The audit code, scripts and results added here are released under CC BY 4.0 unless stated otherwise in a file.

## Citation

See `CITATION.cff`. The persistent identifier for the archived release is [10.5281/zenodo.23846975](https://doi.org/10.5281/zenodo.23846975).
