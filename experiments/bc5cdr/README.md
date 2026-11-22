# BC5CDR → MeSH 2026

Data: BC5CDR (1,500 PubMed abstracts; 500 train / 500 dev / 500 test).
Terminology: MeSH 2026 descriptors + supplementary concept records (355,156 concepts).
Rule: all design decisions on dev; test is evaluated once per final system.

## Data profile
- 22.8% of test mentions link to concepts unseen in train (15.0% vs train+dev).
- 83 of 2,350 gold concepts no longer exist in MeSH 2026 (all supplementary records).
- Exact-name dictionary ceiling on test: Chemical 75.2%, Disease 59.1%.

## Results (dev, end-to-end linking)

| Date | Commit | System | P | R | F1 | Char IoU |
|---|---|---|---|---|---|---|
| 2026-11-21 | | A: train dictionary | 0.731 | 0.624 | 0.674 | 0.360 |
| 2026-11-21 | | B: + MeSH | 0.666 | 0.786 | 0.721 | 0.511 |
| 2026-11-22 | | C: + abbreviation case | 0.750 | 0.784 | 0.767 | 0.518 |
| 2026-11-22 | | D: + precision pruning (≥3 matches, <0.5 precision on train) | 0.821 | 0.785 | 0.802 | 0.530 |
| 2026-11-22 | 79e4e0a | E: + local abbreviations (Schwartz-Hearst) | 0.812 | 0.821 | 0.817 | 0.539 |
| 2026-11-22 | | F: + exclude MeSH proteins/enzymes (D12.776, D08.811) | 0.842 | 0.829 | 0.836 | 0.580 |
| 2026-11-22 | | G: + exclude peptides (D12.644); no gain, F kept | 0.843 | 0.829 | 0.836 | 0.581 |