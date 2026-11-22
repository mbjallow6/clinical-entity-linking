from clinlink import Concept, Document, Span
from clinlink.datasets.bc5cdr import mesh_label
from clinlink.linking.dictionary import (
    DictionaryLinker,
    Entry,
    entries_from_annotations,
    entries_from_terminology,
    normalize,
)

CANCER = Entry("Disease", ("D001943",))
BREAST_CANCER = Entry("Disease", ("D001943b",))


def spans_of(linker: DictionaryLinker, text: str) -> list[tuple[str, tuple[str, ...]]]:
    return [(s.text, s.concept_ids) for s in linker.predict(Document("d", text)).spans]


def test_longest_match_wins_and_matching_ignores_case():
    linker = DictionaryLinker()
    linker.add_all([("cancer", CANCER), ("breast cancer", BREAST_CANCER)])
    assert spans_of(linker, "Breast Cancer and cancer.") == [
        ("Breast Cancer", ("D001943b",)),
        ("cancer", ("D001943",)),
    ]


def test_no_match_inside_a_longer_word():
    linker = DictionaryLinker()
    linker.add("pain", Entry("Disease", ("D010146",)))
    assert spans_of(linker, "Painting is not pain-free.") == [("pain", ("D010146",))]


def test_first_entry_wins_unless_overwritten():
    linker = DictionaryLinker()
    linker.add("cancer", CANCER)
    linker.add("cancer", BREAST_CANCER)
    assert spans_of(linker, "cancer") == [("cancer", ("D001943",))]
    linker.add("cancer", BREAST_CANCER, overwrite=True)
    assert spans_of(linker, "cancer") == [("cancer", ("D001943b",))]


def test_annotation_entries_use_most_frequent_meaning():
    span = Span(0, 4, "Chemical", ("D007854",), "Lead")
    other = Span(0, 4, "Disease", ("D999999",), "lead")
    docs = [Document(str(i), "Lead", (span,)) for i in range(2)] + [Document("x", "lead", (other,))]
    assert dict(entries_from_annotations(docs)) == {"lead": Entry("Chemical", ("D007854",))}


def test_terminology_entries_respect_labels_and_preferred_names():
    concepts = [
        Concept("D1", "Fever", ("Pyrexia",), ("C23.888",)),
        Concept("D2", "Pyrexia", (), ("C23.999",)),
        Concept("D3", "Arm", (), ("A01.378",)),
    ]
    linker = DictionaryLinker()
    linker.add_all(entries_from_terminology(concepts, mesh_label))
    assert spans_of(linker, "Pyrexia in the arm") == [("Pyrexia", ("D2",))]


def test_mesh_label_mapping():
    assert mesh_label(Concept("D1", "x", (), ("C04.557",))) == "Disease"
    assert mesh_label(Concept("D2", "x", (), ("F03.600",))) == "Disease"
    assert mesh_label(Concept("D3", "x", (), ("D02.455",))) == "Chemical"
    assert mesh_label(Concept("C1", "x", (), ("SCR1",))) == "Chemical"
    assert mesh_label(Concept("C2", "x", (), ("SCR3",))) == "Disease"
    assert mesh_label(Concept("C3", "x", (), ("SCR4",))) is None
    assert mesh_label(Concept("D4", "x", (), ("A01.378",))) is None


def test_normalize_keeps_case_of_abbreviations_and_symbols():
    assert [normalize(t) for t in ["NO", "ALL", "mRNA", "Mg", "H"]] == [
        "NO",
        "ALL",
        "mRNA",
        "Mg",
        "H",
    ]
    assert [normalize(t) for t in ["no", "No", "Cancer", "mg"]] == ["no", "No", "cancer", "mg"]


def test_abbreviations_only_match_with_their_case():
    nitric_oxide = Entry("Chemical", ("D009569",))
    linker = DictionaryLinker()
    linker.add("NO", nitric_oxide)
    assert spans_of(linker, "NO was given, no effect.") == [("NO", ("D009569",))]
    folded = DictionaryLinker(keep_abbreviation_case=False)
    folded.add("NO", nitric_oxide)
    assert len(spans_of(folded, "NO was given, no effect.")) == 2


def test_prune_removes_names_that_are_rarely_gold():
    drug = Entry("Chemical", ("D004364",))
    linker = DictionaryLinker()
    linker.add_all([("drug", drug), ("aspirin", Entry("Chemical", ("D001241",)))])
    text = "The drug aspirin. A drug. The drug."
    gold = Document("d", text, (Span(9, 16, "Chemical", ("D001241",), "aspirin"),))
    removed = linker.prune([gold], min_precision=0.5, min_count=3)
    assert removed == [("drug", 0, 3)]
    assert spans_of(linker, text) == [("aspirin", ("D001241",))]


def test_mesh_label_can_exclude_protein_and_enzyme_branches():
    excluded = ("D08.811", "D12.776")
    channel = Concept("D1", "Calcium Channels", (), ("D12.776.157.530",))
    insulin = Concept("D2", "Insulin", (), ("D06.472.699.587", "D12.776.631.560"))
    assert mesh_label(channel) == "Chemical"
    assert mesh_label(channel, excluded) is None
    assert mesh_label(insulin, excluded) == "Chemical"  # also a hormone (D06), so kept
