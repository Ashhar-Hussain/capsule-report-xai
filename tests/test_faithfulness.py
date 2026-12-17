from capsule_xai.faithfulness import check, extract_mentions


def test_affirmed_and_negated_mentions():
    m = extract_mentions("An ulcer is seen in frame 12. There is no bleeding.")
    assert m == {"Ulcer": "affirmed", "Blood": "negated"}


def test_negation_stops_at_clause_boundary():
    m = extract_mentions("No bleeding, but an erosion is visible.")
    assert m["Blood"] == "negated" and m["Erosion"] == "affirmed"
    m = extract_mentions("No blood and an angiodysplasia near the valve.")
    assert m["Angiectasia"] == "affirmed"


def test_longer_synonym_wins_over_shorter():
    m = extract_mentions("Fresh blood fills the lumen.")
    assert m == {"Blood": "affirmed"}


def test_check_flags_hallucination_omission_contradiction():
    r = check("Angiectasia is present. No ulcer.", present={"Ulcer", "Pylorus"})
    assert r["unsupported"] == ["Angiectasia"]
    assert r["omitted"] == ["Pylorus", "Ulcer"]
    assert r["contradicted"] == ["Ulcer"]
    assert not r["faithful"]


def test_check_faithful_report():
    r = check("The pylorus was seen. An ulcer is present in frames 3 to 9.", {"Ulcer", "Pylorus"})
    assert r["faithful"]
