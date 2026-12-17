"""Small knowledge base for the 11 classes of the official Kvasir-Capsule splits.

Each class has a kind (normal, landmark, quality or finding), the term used in reports,
synonyms used to find mentions in generated text, an urgency rank (0 to 3) used to order
the impression, and a short, conservative note. This is a research prototype: the notes
describe what a finding usually means and are not clinical advice.
"""

CLASSES = [
    "Normal",
    "Ileo-cecal valve",
    "Reduced Mucosal View",
    "Pylorus",
    "Angiectasia",
    "Foreign Bodies",
    "Erosion",
    "Ulcer",
    "Lymphangiectasia",
    "Erythematous",
    "Blood",
]

KB = {
    "Normal": dict(
        kind="normal", term="normal mucosa",
        synonyms=["normal mucosa", "normal small bowel mucosa"],
        urgency=0, note=""),
    "Ileo-cecal valve": dict(
        kind="landmark", term="ileocecal valve",
        synonyms=["ileocecal valve", "ileo-cecal valve", "ileocaecal valve"],
        urgency=0, note="landmark showing that the capsule reached the colon"),
    "Pylorus": dict(
        kind="landmark", term="pylorus",
        synonyms=["pylorus", "pyloric"],
        urgency=0, note="landmark between the stomach and the small bowel"),
    "Reduced Mucosal View": dict(
        kind="quality", term="reduced mucosal view",
        synonyms=["reduced mucosal view", "poor visibility", "limited visibility"],
        urgency=0, note="the mucosa is partly hidden by bubbles, debris or bile"),
    "Angiectasia": dict(
        kind="finding", term="angiectasia",
        synonyms=["angiectasia", "angiectasias", "angioectasia", "angiodysplasia",
                  "vascular malformation", "vascular lesion"],
        urgency=2, note="a vascular lesion that can bleed; correlate with haemoglobin"),
    "Blood": dict(
        kind="finding", term="fresh blood",
        synonyms=["fresh blood", "blood", "bleeding", "haemorrhage", "hemorrhage"],
        urgency=3, note="suggests active or recent bleeding; needs prompt clinical review"),
    "Ulcer": dict(
        kind="finding", term="ulcer",
        synonyms=["ulcer", "ulcers", "ulceration", "ulcerated"],
        urgency=3, note="a mucosal break; inflammatory or drug-related causes are common"),
    "Erosion": dict(
        kind="finding", term="erosion",
        synonyms=["erosion", "erosions", "erosive"],
        urgency=2, note="a superficial mucosal break"),
    "Erythematous": dict(
        kind="finding", term="erythema",
        synonyms=["erythema", "erythematous", "redness"],
        urgency=1, note="mucosal redness, a non-specific sign"),
    "Lymphangiectasia": dict(
        kind="finding", term="lymphangiectasia",
        synonyms=["lymphangiectasia", "lymphangiectasias", "dilated lacteals"],
        urgency=1, note="dilated lymphatic vessels, often incidental"),
    "Foreign Bodies": dict(
        kind="finding", term="foreign body",
        synonyms=["foreign body", "foreign bodies", "foreign material", "retained object"],
        urgency=2, note="material in the lumen; check that nothing is retained"),
}

# Classes whose presence a report must state correctly (checked for faithfulness).
REPORTABLE = [c for c in CLASSES if KB[c]["kind"] in ("finding", "landmark")]
FINDINGS = [c for c in CLASSES if KB[c]["kind"] == "finding"]
LANDMARKS = [c for c in CLASSES if KB[c]["kind"] == "landmark"]

assert set(KB) == set(CLASSES)
