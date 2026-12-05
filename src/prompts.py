"""System prompts.

  system_prompt(mode, fixed=False)
      mode  : "llm" | "rag" | "medrag"   (which evidence the prompt talks about)
      fixed : False -> MedRAG's original prompt (what the milestone runs used)
              True  -> same prompt with the output-format problems fixed (FINDINGS.md, section 1)

What `fixed=True` changes, and nothing else (tasks, report sections, treatment fields stay the same):
  P1  one field name everywhere: "Diagnosis" (instruction 6 said "Diagnoses (related to pain)")
  P2  exactly one diagnosis, the most likely; alternatives go to "Explanations of diagnose"
  P3  copy the label string exactly as written in the list (the list uses metric strings such as
      "possible nstemi stemi", "urti", "larygospasm"), with examples of the awkward ones
  P4  no qualifiers ("suspected", "possible", "(provisional)") on the Diagnosis line;
      uncertainty goes to "Explanations of diagnose"; never answer "none"
  P5  "localized edema" added to the list (49 labels; MedRAG's list has 48)
The metric's separator inconsistency (", " vs "; ") cannot be fixed by a prompt; P2 makes it rare,
and normalised scoring (src/parse.normalise) always scores the first label only.
"""
import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LABELS_48 = [  # MedRAG's list, same order
    "acute copd exacerbation infection", "bronchiectasis", "bronchiolitis", "bronchitis",
    "bronchospasm acute asthma exacerbation", "pulmonary embolism", "pulmonary neoplasm",
    "spontaneous pneumothorax", "urti", "viral pharyngitis", "whooping cough", "acute laryngitis",
    "acute pulmonary edema", "croup", "larygospasm", "epiglottitis", "pneumonia", "atrial fibrillation",
    "myocarditis", "pericarditis", "psvt", "possible nstemi stemi", "stable angina", "unstable angina", "gerd",
    "boerhaave syndrome", "pancreatic neoplasm", "scombroid food poisoning", "inguinal hernia", "tuberculosis",
    "hiv initial infection", "ebola", "influenza", "chagas", "acute otitis media", "acute rhinosinusitis",
    "allergic sinusitis", "chronic rhinosinusitis", "myasthenia gravis", "guillain barre syndrome",
    "cluster headache", "acute dystonic reactions", "sle", "sarcoidosis", "anaphylaxis", "panic attack",
    "spontaneous rib fracture", "anemia",
]
LABELS_49 = LABELS_48 + ["localized edema"]

TASK1 = {
    "llm": "1. Analyse the new patient case and assist with the diagnosis.",
    "rag": "1. Analyse and refer to the retrieved similar patients' cases which may be relevant to the diagnosis "
           "and assist with new patient cases.",
    "medrag": "1. Analyse and refer to the retrieved similar patients' cases and knowledge graph which may be "
              "relevant to the diagnosis and assist with new patient cases.",
}
KG_RULES = """        3. You are given differences of diagnoses of similar symptoms or pain locations. Read that information as a reference to your diagnostic if applicable.
        4. Do mind the nuance between these factors of similar diagnosis with knowledge graph information and consider it when diagnose new patient's informtation."""

DIAGNOSIS_RULES_FIXED = """2. The "Diagnosis" field must contain EXACTLY ONE label, copied character-for-character from this list (lowercase, as written):
{labels}.
   - Write the label exactly as listed, even where it differs from the usual spelling: e.g. "possible nstemi stemi" (not "NSTEMI/STEMI"), "urti" (not "upper respiratory tract infection"), "larygospasm" (not "laryngospasm"), "guillain barre syndrome", "hiv initial infection".
   - Choose the single most likely diagnosis. Do not list several labels, and do not use ";" or ",".
   - Do not add qualifiers such as "suspected", "possible", "probable", "provisional", "(not confirmed)" or advice to the Diagnosis line. Put uncertainty, differential diagnoses and recommended tests in "Explanations of diagnose".
   - Always give one label from the list, even when uncertain. Never answer "none" or "no diagnosis"."""

COMMON_TAIL = """        5. Ensure that the recommendations are evidence-based and consider the most recent and effective practices in pain management.
        6. The output should include four specific treatment-related fields:
           - {diag_field}
           - Explanations of diagnose
           - "Pain/General Physiotherapist Treatments\nSession No.: General Overview\n- Specific interventions/treatments"
           - "Pain Psychologist Treatments"
           - "Pain Medicine Treatments"
        7. In "{diag_short}", only output the diagnosis itself. Place all other explanations and analyses (if any) into "Explanations of diagnose".
        8. You can leave Psychologist Treatments blank if not applicable for the case, leaving text "Not applicable"
        9.If you think information is needed, guide the doctor to ask further questions which following areas to distinguish between the most likely diseases: Pain restriction; Location; Symptom. Seperate answers with ",". The output should only include aspects.
        10. The output should follow this structured format:
        """

OUTPUT_FORMAT = '''
    ### Diagnoses
    1. **Diagnosis**: {diag_slot}
    2. **Explanations of diagnose**: Answer.

    ### Instructive question
    1. **Questions**: Answer.

    ### Pain/General Physiotherapist Treatments
    1. **Session No.: General Overview**
        - **Specific interventions/treatments**:
        - **Goals**:
        - **Exercises**:
        - **Manual Therapy**:
        - **Techniques**:

    2. **Exercise Recommendations from the Exercise List**:

    ### Pain Psychologist Treatments(if applicable)
    1. **Treatment 1**:

    ### Pain Medicine Treatments


    ### Recommendations for Further Evaluations
    1. **Evaluation 1**:
    '''


def original_medrag_prompt():
    """MedRAG's get_system_prompt_for_RAGKG(), read from the teammate's main_MedRAG.py (not executed as a module)."""
    path = os.path.join(ROOT, "teammate", "Final_project", "MedRAG", "main_MedRAG.py")
    src = open(path).read()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "get_system_prompt_for_RAGKG")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), ns)
    return ns["get_system_prompt_for_RAGKG"]()


# ---- milestone prompts for LLM-only / Naive RAG (MedRAG's prompt minus the KG instructions), verbatim
_M_LABELS = ("acute copd exacerbation infection, bronchiectasis, bronchiolitis, bronchitis, bronchospasm acute "
          "asthma exacerbation, pulmonary embolism, pulmonary neoplasm, spontaneous pneumothorax, urti, viral "
          "pharyngitis, whooping cough, acute laryngitis, acute pulmonary edema, croup, larygospasm, epiglottitis, "
          "pneumonia, atrial fibrillation, myocarditis, pericarditis, psvt, possible nstemi stemi, stable angina, "
          "unstable angina, gerd, boerhaave syndrome, pancreatic neoplasm, scombroid food poisoning, inguinal hernia, "
          "tuberculosis, hiv initial infection, ebola, influenza, chagas, acute otitis media, acute rhinosinusitis, "
          "allergic sinusitis, chronic rhinosinusitis, myasthenia gravis, guillain barre syndrome, cluster headache, "
          "acute dystonic reactions, sle, sarcoidosis, anaphylaxis, panic attack, spontaneous rib fracture, anemia.")

# MedRAG's output format, kept verbatim so parsing/length conditions match.
_M_OUTPUT_FORMAT = '''
    ### Diagnoses
    1. **Diagnosis**: Answer.
    2. **Explanations of diagnose**: Answer.

    ### Instructive question
    1. **Questions**: Answer.

    ### Pain/General Physiotherapist Treatments
    1. **Session No.: General Overview**
        - **Specific interventions/treatments**:
        - **Goals**:
        - **Exercises**:
        - **Manual Therapy**:
        - **Techniques**:

    2. **Exercise Recommendations from the Exercise List**:

    ### Pain Psychologist Treatments(if applicable)
    1. **Treatment 1**:

    ### Pain Medicine Treatments


    ### Recommendations for Further Evaluations
    1. **Evaluation 1**:
    '''

_M_COMMON_TAIL = '''
        5. Ensure that the recommendations are evidence-based and consider the most recent and effective practices in pain management.
        6. The output should include four specific treatment-related fields:
           - "Diagnoses (related to pain)"
           - Explanations of diagnose
           - "Pain/General Physiotherapist Treatments\\nSession No.: General Overview\\n- Specific interventions/treatments"
           - "Pain Psychologist Treatments"
           - "Pain Medicine Treatments"
        7. In "Diagnoses", only output the diagnosis itself. Place all other explanations and analyses (if any) into "Explanations of diagnose".
        8. You can leave Psychologist Treatments blank if not applicable for the case, leaving text "Not applicable"
        9.If you think information is needed, guide the doctor to ask further questions which following areas to distinguish between the most likely diseases: Pain restriction; Location; Symptom. Seperate answers with ",". The output should only include aspects.
        10. The output should follow this structured format:
        '''


def _milestone_baseline_prompt(mode):
    if mode == "rag":
        task1 = "1. Analyse and refer to the retrieved similar patients' cases which may be relevant to the diagnosis and assist with new patient cases."
    else:
        task1 = "1. Analyse the new patient case and assist with the diagnosis."
    return f'''
        You are a knowledgeable medical assistant with expertise in pain management.
        Your tasks are:
        {task1}
2. Output of "Diagnoses" must come from : {_M_LABELS}
{_M_COMMON_TAIL}
{_M_OUTPUT_FORMAT}'''




def system_prompt(mode, fixed=False):
    if not fixed:
        return original_medrag_prompt() if mode == "medrag" else _milestone_baseline_prompt(mode)
    rules = DIAGNOSIS_RULES_FIXED.format(labels=", ".join(LABELS_49))
    kg = ("\n" + KG_RULES) if mode == "medrag" else ""
    tail = COMMON_TAIL.format(diag_field='"Diagnosis"', diag_short="Diagnosis")
    fmt = OUTPUT_FORMAT.format(diag_slot="<exactly one label from the list>")
    return f"""
        You are a knowledgeable medical assistant with expertise in pain management.
        Your tasks are:
        {TASK1[mode]}
{rules}{kg}
{tail}
{fmt}"""


if __name__ == "__main__":  # print the fixed prompt for inspection
    import sys
    print(system_prompt(sys.argv[1] if len(sys.argv) > 1 else "medrag", fixed=True))
