import pytest

from clinlink.datasets.bc5cdr import load_bc5cdr, parse_pubtator_block

BLOCK = "\n".join(
    [
        "123|t|Ovarian and breast cancer.",
        "123|a|Cisplatin was given.",
        "123\t0\t25\tOvarian and breast cancer\tDisease\tD010051|D001943"
        "\tOvarian cancer|breast cancer",
        "123\t27\t36\tCisplatin\tChemical\tD002945",
        "123\t0\t7\tOvarian\tDisease\t-1",
        "123\tCID\tD002945\tD010051",
    ]
)


def test_text_is_title_space_abstract():
    doc = parse_pubtator_block(BLOCK)
    assert doc.doc_id == "123"
    assert doc.text == "Ovarian and breast cancer. Cisplatin was given."


def test_spans_relations_and_unlinked_ids():
    composite, chemical, unlinked = parse_pubtator_block(BLOCK).spans
    assert composite.concept_ids == ("D010051", "D001943")
    assert chemical.text == "Cisplatin" and chemical.label == "Chemical"
    assert unlinked.concept_ids == ()


def test_misaligned_offsets_fail_loudly():
    with pytest.raises(ValueError, match="offset mismatch"):
        parse_pubtator_block(BLOCK.replace("\t27\t36\t", "\t26\t35\t"))


def test_load_split_from_directory(tmp_path):
    (tmp_path / "CDR_TestSet.PubTator.txt").write_text(
        f"{BLOCK}\n\n{BLOCK.replace('123', '456')}\n"
    )
    assert [d.doc_id for d in load_bc5cdr(tmp_path, "test")] == ["123", "456"]
    with pytest.raises(ValueError, match="Unknown split"):
        load_bc5cdr(tmp_path, "validation")
