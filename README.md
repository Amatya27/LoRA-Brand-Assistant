# BrandPilot AI: evidence-grounded brand research and Instagram outreach

BrandPilot takes a company name, collects public evidence about the brand, selects a few verified facts with
passage IDs, and drafts a short Instagram collaboration email with a LoRA-tuned Gemma 3 1B model. Code, not the
model, attaches citations and checks every factual sentence, the sender direction, the Instagram-only proposal,
promises and length. A draft that still fails after one targeted revision is withheld. A draft that passes goes to a
person, who makes the send decision. Everything runs locally on Apple Silicon with no paid APIs.

- **Course:** CSE 598 Agentic AI, Arizona State University
- **Team (Group 19):** Varshini Akula, Thanishka Bolisetty, Thushar Reddy Vemula, Suhas Gajula, YJ Kim
- **Stakeholder:** Amatya Katyayan, author of the original BrandPilot code this project builds on
- **Poster:** [docs/Group19_Poster.pdf](docs/Group19_Poster.pdf)

## Final branch and commit

- **Final branch:** `main`
- **Final commit:** `main` @ [`ec98203`](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/ec98203b7321b50f431bd3a4ee6236923614892f) (merge of [PR #9](https://github.com/Amatya27/LoRA-Brand-Assistant/pull/9), the final code and results; later commits only update this README)
- **Key commit per phase:**

| Phase | Key commit |
|---|---|
| Phase 1 v3 grounded dataset (export used for v5) | [75d7452](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/75d7452) |
| Phase 2 v5 adapter | [6efa346](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/6efa346) |
| Phase 3 v5 inference | [2d356e6](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/2d356e6) |
| Phase 4 v5 evaluation | [e242b5e](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/e242b5e) |
| Phase 5 fact-first outreach workflow | [c25d585](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/c25d585) |

## System overview

1. **Research tool:** web search (DDGS) saves numbered passages with their URLs and search diagnostics. No usable
   evidence means the run abstains before any model call.
2. **Evidence packet:** the passages are frozen and hashed so a case can be replayed exactly.
3. **Fact selection:** code selects 2 to 3 exact quotes with passage IDs. A teammate marks each fact verified or
   rejected.
4. **Instagram opportunity:** a fixed template proposes one collaborative Instagram post built on a fact, with no
   invented weakness.
5. **LoRA draft:** Gemma 3 1B (QAT 4-bit) with the v5 adapter writes only a subject and a 100 to 150 word email. The
   MLX server's runtime load ledger records which weights served each request.
6. **Code-attached citations and checks:** code matches each sentence to a verified fact and adds `[P#]`. A factual
   sentence that matches no fact fails. Other checks cover sender and recipient direction, Instagram only, promised
   results, length and placeholders.
7. **At most one targeted revision:** the model rewrites only the failing sentences, then the checks run again.
8. **Withhold or human review:** a draft that still fails is withheld. A draft that passes is listed for a human
   reviewer to approve, edit or reject.

Adaptive re-search (a new targeted search when a claim is unsupported) is planned, not implemented.

## Phase map

| Phase | Owner | Branch | Key commits | Results file |
|---|---|---|---|---|
| 0/1 setup and dataset | Thanishka | `thanishka/phase1-dataset`, `thanishka/phase1-dataset-v2`, `thanishka/phase1-v3` | [b1d27ab](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/b1d27ab), [bab305e](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/bab305e), [3b7ccf0](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/3b7ccf0), [75d7452](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/75d7452), [ddded9b](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/ddded9b) | [DATASET_PIPELINE.md](DATASET_PIPELINE.md), [data/v3_datasets/v3-2026-11-22-auto07/manifest.json](data/v3_datasets/v3-2026-11-22-auto07/manifest.json) |
| 2 LoRA adapters | YJ (penguin68) | `yj/phase2-lora`, `yj/phase2-v4`, `yj/phase2-v5` | [15b433c](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/15b433c) (v1), [7f064ea](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/7f064ea) and [ab791b4](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/ab791b4) (v4), [6efa346](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/6efa346) (v5) | [PHASE2_RESULTS.md](PHASE2_RESULTS.md), [outputs/phase2-v5/train.log](outputs/phase2-v5/train.log) |
| 3 inference and load ledger | Varshini | `inference-pipeline-varshini`, `varshini/phase3-v3-inference`, `varshini/phase3-v4-inference`, `varshini/phase3-v5-inference` | [b716c41](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/b716c41), [e2d0e0f](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/e2d0e0f), [5c0d901](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/5c0d901), [6706d86](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/6706d86), [2d356e6](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/2d356e6) | [docs/phase3_inference.md](docs/phase3_inference.md), [docs/phase3_v5_inference.md](docs/phase3_v5_inference.md) |
| 4 verifier | Thushar | `thushar/phase4-verification`, `codex/phase4-v5-validation` | [6d1fcc0](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/6d1fcc0), [854071d](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/854071d), [8aabd14](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/8aabd14) | [PHASE4_VALIDATION_REPORT.md](https://github.com/Amatya27/LoRA-Brand-Assistant/blob/thushar/phase4-verification/PHASE4_VALIDATION_REPORT.md) |
| 4 v5 integration and evaluation | Varshini | `varshini/phase4-v5-complete` | [479f0d8](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/479f0d8), [4e3bd55](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/4e3bd55), [02b55fd](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/02b55fd), [9324b14](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/9324b14), [e242b5e](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/e242b5e) | [phase4_v5_results/PHASE4_V5_RESULTS.md](phase4_v5_results/PHASE4_V5_RESULTS.md) |
| Nov 8 Phase 5 iteration (audit and matched replay) | Suhas | `suhas-gajula/phase5` | [f5c2f85](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/f5c2f85), [5bd5d7c](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/5bd5d7c), [afe8ca6](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/afe8ca6), [9c3554f](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/9c3554f) | [phase5/RESULTS.md](https://github.com/Amatya27/LoRA-Brand-Assistant/blob/suhas-gajula/phase5/phase5/RESULTS.md) |
| Final fact-first Phase 5 workflow | Varshini | `varshini/phase5-short-outreach` | [c25d585](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/c25d585), [PR #8](https://github.com/Amatya27/LoRA-Brand-Assistant/pull/8) | [phase5_outreach_results/PHASE5_RESULTS.md](phase5_outreach_results/PHASE5_RESULTS.md) |

## Setup

Requirements: macOS on Apple Silicon and Python 3.11.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-local.txt -r requirements-mlx.txt -r requirements-dev.txt
```

`requirements-local.txt` installs web search (DDGS), `requirements-mlx.txt` installs MLX and mlx-lm, and
`requirements-dev.txt` installs pytest. `requirements-app.txt` (FastAPI) is only needed for the web app in `app.py`.
The model `mlx-community/gemma-3-1b-it-qat-4bit` downloads from Hugging Face on first use. More detail on the
original pipeline and the Phase 1 teacher is in [SETUP.md](SETUP.md).

Where the data goes:

- **Adapters:** `adapters/brand_assistant_v5_best/` (v5, used in Phases 3 to 5) and `adapters/brand_assistant_best/`
  (original iteration-200 adapter) are in the repository. Check v5 with
  `shasum -a 256 adapters/brand_assistant_v5_best/adapters.safetensors`; it should print `84d482c9...adf2`, as listed in
  [SHA256SUMS.txt](adapters/brand_assistant_v5_best/SHA256SUMS.txt).
- **Handoff data:** the Phase 4 and Phase 5 runners read evidence packets from
  `outputs/phase3_v5/handoff_6efa346/`. Unpack them from the v5 branch:

  ```bash
  mkdir -p outputs/phase3_v5/handoff_6efa346
  git fetch origin yj/phase2-v5
  git archive origin/yj/phase2-v5 data/v3_datasets data/v3_pilot | tar -x -C outputs/phase3_v5/handoff_6efa346
  ```

## Run

Start one model server with the runtime load ledger (terminal 1):

```bash
BRAND_ASSISTANT_LOAD_LEDGER=outputs/phase5_work/server_load_ledger.jsonl HF_HUB_OFFLINE=1 \
  .venv/bin/python scripts/serve_mlx_with_load_ledger.py \
  --model mlx-community/gemma-3-1b-it-qat-4bit --host 127.0.0.1 --port 8080
```

Leave out `HF_HUB_OFFLINE=1` the first time so the model can download. Then run the Phase 5 workflow (terminal 2).
`--group` is `dev`, `heldout` or `secondary`; `--arms` defaults to `base,v5`; `--api-base` defaults to
`http://127.0.0.1:8080/v1`.

```bash
.venv/bin/python run_phase5_outreach.py select-facts --group dev
.venv/bin/python run_phase5_outreach.py run --group dev --tag mytag
.venv/bin/python run_phase5_outreach.py report --group dev --tag mytag
```

`select-facts` writes the selected facts and the teammate verification sheet. `run` generates, checks and revises at
most once per case; it resumes and never overwrites an existing `state.json`. `report` writes `summary.csv`,
`summary.json` and `drafts_for_human_review.md` under `phase5_outreach_results/<group>/<tag>/`.

The earlier Phase 3 single-company CLI (`run_brand_assistant.py`, research only, base or adapter generation) is
documented in [docs/phase3_inference.md](docs/phase3_inference.md). For example, to replay a saved packet with the
delivered adapter:

```bash
python run_brand_assistant.py --mode adapter-generation \
  --packet-input outputs/runs/<research-run-id>/evidence_packet.json \
  --model mlx-community/gemma-3-1b-it-qat-4bit \
  --adapter-path adapters/brand_assistant_best --adapter-path-is-local \
  --server-load-ledger outputs/server_load_ledger.jsonl
```

## Evaluation and reproducing results

- **Phase 4 (v5 verification):** `run_phase4_v5.py` with subcommands `freeze-config`, `calibrate`, `advance`
  (`--backend generator` or `--backend reviewer`) and `report`. The generator and the Qwen reviewer server are loaded
  one at a time. Exact steps are in [phase4_v5_results/README.md](phase4_v5_results/README.md); results are in
  [phase4_v5_results/](phase4_v5_results/).
- **Phase 5 (fact-first outreach):** the workflow was tuned on 3 development companies, then frozen with file hashes
  in [workflow_freeze.json](phase5_outreach_results/workflow_freeze.json). Held-out and secondary runs refuse to
  start if a frozen file has changed. The held-out rule (every excluded company never used for training or
  checkpoint selection, plus five hash-ordered excluded train companies) is recorded in the same file. Steps and file
  layout are in [phase5_outreach_results/README.md](phase5_outreach_results/README.md).
- **Tests:**

  ```bash
  .venv/bin/python -m pytest -q tests
  ```

  With the handoff data unpacked, 175 tests pass. Without it, one Phase 5 test is skipped.

## Results summary

| Stage | Result | Source |
|---|---|---|
| Milestone 2 structural check (16 validation companies) | untuned Gemma 10/16 complete, original iteration-200 adapter 16/16; claims not yet reviewed | [PHASE4_VALIDATION_REPORT.md](https://github.com/Amatya27/LoRA-Brand-Assistant/blob/thushar/phase4-verification/PHASE4_VALIDATION_REPORT.md) |
| Phase 4 v5, long JSON with claim review (9 companies per arm) | 0/9 schema-valid in both arms; no draft released | [PHASE4_V5_RESULTS.md](phase4_v5_results/PHASE4_V5_RESULTS.md) |
| Phase 5 frozen held-out run (10 companies per arm) | 5/20 drafts passed every check (base 3/10, v5 2/10); 0 execution failures across all 157 Phase 5 generations (development, held-out and secondary); 53 of 55 facts verified by a teammate | [PHASE5_RESULTS.md](phase5_outreach_results/PHASE5_RESULTS.md), [summary.json](phase5_outreach_results/heldout/frozen/summary.json) |

The poster in [docs/Group19_Poster.pdf](docs/Group19_Poster.pdf) reports a later held-out run (11 of 20 approved
emails; LoRA v5 8/10, base 3/10). The run records for that run are not in this repository, so the table above cites
the committed frozen run only.

## External code, models and services

| Item | Use |
|---|---|
| Gemma 3 1B IT QAT 4-bit (`mlx-community/gemma-3-1b-it-qat-4bit`) | base generator for all adapters |
| MLX and mlx-lm 0.32.x | LoRA training, local OpenAI-compatible model server |
| Qwen2.5 Instruct 4-bit teacher (`mlx-community/Qwen2.5-14B-Instruct-4bit` by default) | Phase 1 draft labels |
| Qwen2.5-1.5B-Instruct | Phase 4 claim reviewer |
| DDGS | web search in the research tool |
| FastAPI and the original BrandPilot pipeline by Amatya Katyayan | web app and the starting code base |
| pytest | tests |

No hosted or paid model APIs are used.

## Limitations and next steps

- Held-out evaluation covers 10 companies per arm; a wider dataset with more verified companies is the main next
  step, both for training and for a larger held-out evaluation.
- Checks are deterministic and lexical, so a human review remains required before any email is sent.
- Adaptive re-search for unsupported claims is planned, not implemented.

## Team contributions

| Student | GitHub username | Specific contributions | Supporting evidence |
|---|---|---|---|
| Varshini Akula | [VarshiniAkula](https://github.com/VarshiniAkula) | Phase 3 inference pipeline (research packets, run records, abstention, search diagnostics, runtime load ledger, base vs adapter replays for v1, v3, v4, v5); Phase 4 v5 verification checks, atomic Qwen reviewer, support guard and calibration, bounded repair controller, frozen config and 9-company evaluation; Phase 5 fact-first outreach workflow (fact selector, code citations, sentence checks, one targeted revision), workflow freeze, held-out and secondary evaluation; final merge to main; stakeholder organizer and Milestone 1 and 2 coordinator; poster | Commits [b716c41](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/b716c41), [e2d0e0f](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/e2d0e0f), [5c0d901](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/5c0d901), [6706d86](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/6706d86), [2d356e6](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/2d356e6), [479f0d8](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/479f0d8), [4e3bd55](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/4e3bd55), [02b55fd](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/02b55fd), [9324b14](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/9324b14), [e242b5e](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/e242b5e), [c25d585](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/c25d585); [PR #8](https://github.com/Amatya27/LoRA-Brand-Assistant/pull/8); files [brand_assistant_load_ledger.py](brand_assistant_load_ledger.py), [scripts/serve_mlx_with_load_ledger.py](scripts/serve_mlx_with_load_ledger.py), [brand_assistant_review.py](brand_assistant_review.py), [brand_assistant_recovery.py](brand_assistant_recovery.py), [brand_assistant_outreach.py](brand_assistant_outreach.py), [run_phase4_v5.py](run_phase4_v5.py), [run_phase5_outreach.py](run_phase5_outreach.py); reports [docs/phase3_inference.md](docs/phase3_inference.md), [docs/phase3_v3_smoke.md](docs/phase3_v3_smoke.md), [docs/phase3_v4_smoke.md](docs/phase3_v4_smoke.md), [docs/phase3_v5_inference.md](docs/phase3_v5_inference.md), [PHASE4_V5_RESULTS.md](phase4_v5_results/PHASE4_V5_RESULTS.md), [PHASE5_RESULTS.md](phase5_outreach_results/PHASE5_RESULTS.md) |
| Thanishka Bolisetty | [tboliset](https://github.com/tboliset) | Phase 0 setup guide and Phase 1 teacher-labelling and curation pipeline with the 148-company dataset; Phase 1 v2 real-data-only dataset with scoped gaps, grounding audit and stratified split; Phase 1 v3 pilot with auto-accept at groundedness 0.7 and the exports v3-2026-11-22-auto07 (used to train v5) and auto07b. | Commits [b1d27ab](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/b1d27ab), [bab305e](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/bab305e), [3b7ccf0](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/3b7ccf0), [75d7452](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/75d7452), [ddded9b](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/ddded9b); files [build_dataset.py](build_dataset.py), [make_labels.py](make_labels.py), [review_labels.py](review_labels.py), [companies.txt](companies.txt), [SETUP.md](SETUP.md), [DATASET_PIPELINE.md](DATASET_PIPELINE.md), [data/v3_datasets/v3-2026-11-22-auto07/](data/v3_datasets/v3-2026-11-22-auto07/) |
| YJ Kim | [penguin68](https://github.com/penguin68) | Phase 2 Gemma 3 1B LoRA training: original adapter and training results (iteration 200 kept), v4 pilot and mask-prompt adapters with SHA-256 checksums, v5 best adapter and training log. | Commits [15b433c](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/15b433c), [7f064ea](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/7f064ea), [ab791b4](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/ab791b4), [6efa346](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/6efa346); files [PHASE2_RESULTS.md](PHASE2_RESULTS.md), [adapters/brand_assistant_v5_best/](adapters/brand_assistant_v5_best/), [outputs/phase2-v5/train.log](outputs/phase2-v5/train.log) |
| Thushar Reddy Vemula | [vemula20262](https://github.com/vemula20262) | Phase 4 verification, evaluation and bounded recovery (controller, claim-level verifier, evaluation script and tests); validation report; Phase 4 v5 validation handoff and preflight results; teammate fact verification for Phase 5. | Commits [6d1fcc0](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/6d1fcc0), [854071d](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/854071d), [8aabd14](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/8aabd14); files [PHASE4_VALIDATION_REPORT.md](https://github.com/Amatya27/LoRA-Brand-Assistant/blob/thushar/phase4-verification/PHASE4_VALIDATION_REPORT.md), [brand_assistant_runs.py](brand_assistant_runs.py), [fact sheets](phase5_outreach_results/fact_verification/) |
| Suhas Gajula | [suhasgajula24](https://github.com/suhasgajula24) | Nov 8 Phase 5 iteration: continuation of the iteration-200 adapter on reviewed outreach examples, audit of all 99 training records, inspection of paired validation failures, 32 matched validation runs and a blinded review export. | Commits [f5c2f85](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/f5c2f85), [5bd5d7c](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/5bd5d7c), [afe8ca6](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/afe8ca6), [9c3554f](https://github.com/Amatya27/LoRA-Brand-Assistant/commit/9c3554f); files [phase5/RESULTS.md](https://github.com/Amatya27/LoRA-Brand-Assistant/blob/suhas-gajula/phase5/phase5/RESULTS.md), [phase5/FAILURE_REVIEW.md](https://github.com/Amatya27/LoRA-Brand-Assistant/blob/suhas-gajula/phase5/phase5/FAILURE_REVIEW.md) |

### Work outside commits

- Stakeholder meetings with Amatya Katyayan on Oct 2 and Nov 5, 2026, organized by Varshini.
- Teammate fact verification by Thushar, recorded Nov 23, 2026: 53 facts verified and 2 rejected, in
  [phase5_outreach_results/fact_verification/](phase5_outreach_results/fact_verification/).
- Milestone 1 and Milestone 2 reports.

Some branch commits are authored "Claude" (on `thanishka/phase1-v3`, and carried into the history of
`yj/phase2-v5` and `codex/phase4-v5-validation`) or "Codex" (on `suhas-gajula/phase5`). These were AI-assisted and
run by the named teammate.
