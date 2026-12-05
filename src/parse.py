"""Output parsing and normalisation (shared by analysis, E3, and every future runner).

classify(diag, report) -> failure type of one model answer
normalise(diag, report) -> one canonical label, or "" if the answer is a refusal / not mappable

Types (first matching rule wins):
  valid       the parsed "Diagnosis" field is exactly one permitted label
  parse_miss  MedRAG's regex found nothing, but the report does name a diagnosis
              (model used a different heading, e.g. "**Diagnoses (related to pain)**:" or a numbered list)
  refusal     the model declines ("No diagnosis from the permitted list ...")
  multiple    two or more labels ("a; b", "a, b, c")
  hedged      one label plus a qualifier ("X (suspected)", "Suspected X", "X (provisional)")
  synonym     one disease, but not the exact label string ("Acute bronchitis", "Laryngospasm")
  empty       nothing at all
"""
import re

from evaluate import DIAG2CAT_49 as DIAG2CAT, clean  # 49 labels incl. localized edema

LABELS = sorted(DIAG2CAT, key=len, reverse=True)  # longest first, so "unstable angina" beats "stable angina"
ALIASES = {  # surface form -> permitted label (only spellings actually seen in outputs)
    "laryngospasm": "larygospasm",
    "acute copd exacerbation": "acute copd exacerbation infection",
    "acute bronchitis": "bronchitis",
    "possible nstemi": "possible nstemi stemi",
    "nstemi stemi": "possible nstemi stemi",
    "boerhaave": "boerhaave syndrome",
    "guillain barre": "guillain barre syndrome",
    "hiv": "hiv initial infection",
}
QUALIFIER = re.compile(r"\((?:[^)]*)\)|\b(suspected|provisional|unconfirmed|not confirmed|probable|likely)\b", re.I)
REFUSAL = re.compile(r"^\s*(no|none)\b.*(permitted|listed|diagnos|established|supported)", re.I)
SPLIT = re.compile(r"\s*(?:;|,|\band\b|\bor\b)\s*")
REPORT_DIAG = [  # fallbacks for parse_miss, tried in order on the "### Diagnoses" section
    re.compile(r"\*\*Diagnos[^*]*\*\*:\s*(.+)"),
    re.compile(r"^\s*1\.\s*\*\*(.+?)\*\*\s*$", re.M),
]


def _labels_in(text):
    """Permitted labels mentioned in `text`, in order of appearance (after cleaning + aliases)."""
    t = " " + clean(text.replace("*", "")).replace("/", " ") + " "
    t = re.sub(r"\s+", " ", t)
    for a, lab in ALIASES.items():
        t = re.sub(rf"\b{a}\b(?! (stemi|syndrome|initial|infection))", lab, t)
    found = []
    for lab in LABELS:
        for m in re.finditer(rf"(?<![a-z]){re.escape(lab)}(?![a-z])", t):
            found.append((m.start(), lab))
            t = t[:m.start()] + "#" * len(lab) + t[m.end():]  # block shorter overlapping labels
    return [lab for _, lab in sorted(found)]


def _from_report(report):
    sec = report.split("### Diagnoses", 1)[-1].split("###", 1)[0] if report else ""
    for rx in REPORT_DIAG:
        m = rx.search(sec)
        if m:
            # numbered-list format lists all candidates; keep the whole section to detect "multiple"
            return m.group(1).strip() if rx is REPORT_DIAG[0] else "; ".join(rx.findall(sec))
    return ""


def classify(diag, report=""):
    d = (diag or "").strip()
    if not d:
        return "parse_miss" if _labels_in(_from_report(report)) else "empty"
    if clean(d) in DIAG2CAT:
        return "valid"
    if REFUSAL.search(d):
        return "refusal"
    labs = _labels_in(d)
    if len(set(labs)) > 1:
        return "multiple"
    if len(labs) == 1:
        stripped = SPLIT.sub(" ", QUALIFIER.sub(" ", d)).replace("Possible ", "").strip(" *")
        return "hedged" if (QUALIFIER.search(d) or re.match(r"(suspected|possible)\s", d, re.I)) and \
            clean(stripped) in DIAG2CAT or "possible" in d.lower() and labs[0] != "possible nstemi stemi" \
            else "synonym"
    return "synonym" if labs else "out_of_list"


def normalise(diag, report=""):
    """One canonical label. Multiple labels -> the first one the model wrote (its top choice)."""
    d = (diag or "").strip() or _from_report(report)
    if not d or REFUSAL.search(d):
        return ""
    labs = _labels_in(d)
    return labs[0] if labs else ""
