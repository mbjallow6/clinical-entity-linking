from clinlink import Document, Span
from clinlink.linking.abbreviations import find_abbreviations, propagate_abbreviations

TEXT = "Patients with atrial fibrillation (AF) were treated. AF recurred in 3 of them."
AF_START = TEXT.index("atrial")
AF_END = AF_START + len("atrial fibrillation")


def test_finds_long_form_before_parenthesis():
    (abbreviation,) = find_abbreviations(TEXT)
    assert abbreviation.short == "AF"
    assert TEXT[abbreviation.long_start : abbreviation.long_end] == "atrial fibrillation"


def test_ignores_parentheses_that_are_not_abbreviations():
    assert find_abbreviations("The dose was raised (n = 12) after 3 days (p < 0.05).") == []


def test_short_form_inherits_meaning_of_long_form():
    long_form = Span(AF_START, AF_END, "Disease", ("D001281",), "atrial fibrillation")
    result = propagate_abbreviations(Document("d", TEXT, (long_form,)))
    assert [(s.text, s.concept_ids) for s in result.spans] == [
        ("atrial fibrillation", ("D001281",)),
        ("AF", ("D001281",)),
        ("AF", ("D001281",)),
    ]


def test_dictionary_match_on_redefined_short_form_is_removed():
    text = "Heart rate (HT) was stable; HT rose later."
    wrong = tuple(
        Span(i, i + 2, "Disease", ("D006973",), "HT") for i in (text.index("HT"), text.rindex("HT"))
    )
    assert propagate_abbreviations(Document("d", text, wrong)).spans == ()
