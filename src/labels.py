"""Shared label normalisation: map DDXPlus pathology names to the canonical
lowercase labels used by MedRAG's prompt and evaluation script."""

SPECIAL = {"Boerhaave": "boerhaave syndrome", "HIV (initial infection)": "hiv initial infection"}


def canonical(name):
    """Map a DDXPlus pathology name to the MedRAG metric's canonical label."""
    if name in SPECIAL:
        return SPECIAL[name]
    # same cleaning as MedRAG metrics' clean_diagnosis_name
    return (name.replace("_", " ").replace(".", "").replace(" /", "")
            .replace("é", "e").replace("-", " ").strip().lower())
