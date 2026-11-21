from clinlink.ontology.mesh import load_mesh

DESCRIPTORS = """<?xml version="1.0"?>
<DescriptorRecordSet LanguageCode="eng">
<DescriptorRecord DescriptorClass="1">
  <DescriptorUI>D008545</DescriptorUI>
  <DescriptorName><String>Melanoma</String></DescriptorName>
  <AllowableQualifiersList><AllowableQualifier><QualifierReferredTo>
    <QualifierUI>Q000009</QualifierUI>
    <QualifierName><String>adverse effects</String></QualifierName>
  </QualifierReferredTo></AllowableQualifier></AllowableQualifiersList>
  <TreeNumberList><TreeNumber>C04.557.465.625.650.510</TreeNumber></TreeNumberList>
  <ConceptList><Concept PreferredConceptYN="Y"><TermList>
    <Term><String>Melanoma</String></Term>
    <Term><String>Melanomas</String></Term>
    <Term><String>Malignant Melanoma</String></Term>
  </TermList></Concept></ConceptList>
</DescriptorRecord>
</DescriptorRecordSet>"""

SUPPLEMENTARY = """<?xml version="1.0"?>
<SupplementalRecordSet LanguageCode="eng">
<SupplementalRecord SCRClass="1">
  <SupplementalRecordUI>C000001</SupplementalRecordUI>
  <SupplementalRecordName><String>Example compound</String></SupplementalRecordName>
  <HeadingMappedToList><HeadingMappedTo><DescriptorReferredTo>
    <DescriptorUI>*D000001</DescriptorUI>
    <DescriptorName><String>Calcimycin</String></DescriptorName>
  </DescriptorReferredTo></HeadingMappedTo></HeadingMappedToList>
  <ConceptList><Concept><TermList>
    <Term><String>Example compound</String></Term>
    <Term><String>EX-1</String></Term>
  </TermList></Concept></ConceptList>
</SupplementalRecord>
</SupplementalRecordSet>"""


def test_descriptors_and_supplementary_records(tmp_path):
    desc, supp = tmp_path / "desc.xml", tmp_path / "supp.xml"
    desc.write_text(DESCRIPTORS)
    supp.write_text(SUPPLEMENTARY)
    concepts = load_mesh(desc, supp)

    melanoma = concepts["D008545"]
    assert melanoma.name == "Melanoma"
    assert melanoma.names == ("Melanoma", "Melanomas", "Malignant Melanoma")
    assert melanoma.categories == ("C04.557.465.625.650.510",)
    assert "adverse effects" not in melanoma.names  # qualifier is not a synonym

    compound = concepts["C000001"]
    assert compound.synonyms == ("Example compound", "EX-1")
    assert compound.categories == ("SCR1",)
    assert "Calcimycin" not in compound.names  # mapped heading is not a synonym
