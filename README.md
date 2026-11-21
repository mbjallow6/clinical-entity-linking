# clinical-entity-linking

A reusable pipeline for biomedical and clinical entity linking: detect concept
mentions in text and link them to a terminology (MeSH, ICD-10-GM, SNOMED CT).

Experiments: BC5CDR → MeSH (English), BRONCO → ICD-10-GM / OPS / ATC (German).

## Setup
    mamba create -n clinlink python=3.11 -y && mamba activate clinlink
    python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
    python -m pip install -e ".[dev]"
    pytest

Datasets are not included and must be obtained under their own licences.