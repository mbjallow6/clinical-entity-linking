# Roadmap and status

Single source of truth for plan, progress and decisions. Update it in the same commit as the work.
Results with numbers: `experiments/bc5cdr/README.md`.

## Resume in 1 minute
    cd ~/projects/clinical-entity-linking
    mamba activate clinlink          # forgot the name? mamba env list
    git status && git log --oneline -8
    pytest -q
Then read "Next up" below.

## Next up
Phase 3: transformer span detection (start with 3.1).

## Goal
A reusable, tested pipeline for clinical entity linking (span detection + linking to a terminology),
developed on open data (BC5CDR -> MeSH) and applied to German oncology text (BRONCO -> ICD-10-GM / OPS / ATC).
Aim: a publishable contribution on the linking side, which current leaderboards do not measure.

## Plan

### Phase 0: setup ✅
- [x] Repo, src layout, pyproject, MIT licence, .gitignore protecting data
- [x] Conda env `clinlink` (Python 3.11, torch 2.6.0+cu124), GitHub deploy key

### Phase 1: data and evaluation ✅
- [x] BC5CDR loader with offset validation; MeSH 2026 loader (descriptors + supplementary records)
- [x] Data report: 22.8% of test mentions unseen in train; 83/2,350 gold IDs missing from MeSH 2026
- [x] Evaluation: strict NER P/R/F1, end-to-end linking P/R/F1, character IoU (SNOMED challenge metric)

### Phase 2: dictionary baseline ✅ (dev linking F1 0.836)
- [x] A training names 0.674 -> B + MeSH 0.721 -> C abbreviation case 0.767
- [x] D precision pruning 0.802 -> E local abbreviations 0.817 -> F exclude proteins/enzymes 0.836
- [x] G exclude peptides: no gain, not kept

### Phase 3: transformer span detection
- [ ] 3.1 Convert spans to token-level BIO labels; round-trip test (labels -> spans gives back gold)
- [ ] 3.2 Fine-tune a biomedical encoder (BiomedBERT-class) on train, select on dev, GPU 0
- [ ] 3.3 Compare NER F1 with the dictionary on dev; error analysis

### Phase 4: neural linking and final evaluation
- [ ] 4.1 SapBERT embeddings of MeSH names; nearest-neighbour linking of detected spans
- [ ] 4.2 Combine with dictionary (dictionary first, SapBERT for the rest); ablation on dev
- [ ] 4.3 One test evaluation of final systems (dictionary F, transformer + linking); record in results

### Phase 5: engineering
- [ ] GitHub Actions: run ruff + pytest on every push
- [ ] Cache parsed MeSH to speed up runs
- [ ] Seeds and config files for experiments; README with results table and how to reproduce

### Phase 6: BRONCO (German oncology)
- [ ] Data usage agreement (after the RP34 decision; responsible person: Prof. Friedrich)
- [ ] On arrival: chmod 700 data dir; data never leaves the server or goes into chat
- [ ] Adapters: BRONCO loader; ICD-10-GM, OPS, ATC loaders (BfArM)
- [ ] NER with German models (GBERT, GELECTRA, XLM-R large, medBERT.de), 5-fold CV
- [ ] Linking to ICD-10-GM / OPS / ATC; attributes (negation, speculation, laterality)
- [ ] Submit best NER model to BRONCO50 organisers

### Phase 7: write-up
- [ ] Paper draft; candidate venues: ClinicalNLP workshop, GMDS, HEALTHINF, JAMIA Open

## Decisions
- 2026-11-21 SNOMED CT benchmark blocked (CITI course paywalled without affiliation); BC5CDR as open substitute.
- 2026-11-21 One package with adapters per corpus and terminology, not one folder per task.
- 2026-11-22 All design choices on dev; test once per final system.
- 2026-11-22 Focus on linking (span -> code), not only the NER leaderboard.

## Blocked / waiting
- BRONCO data: agreement to be sent after the RP34 decision.