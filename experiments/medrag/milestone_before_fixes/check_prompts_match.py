"""Check that src/run.py rebuilds the milestone prompts exactly (--prompt original --input medrag, dev split).
Compares against the frozen milestone runners in milestone/. No API calls.
Usage: python3 experiments/medrag/milestone_before_fixes/check_prompts_match.py"""
import json, os, sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.dirname(os.path.abspath(__file__))]
import data, run, run_baselines as rb
from run_medrag import her_system_prompt
from kg import KG
s = data.load("dev")
old = {t: {json.loads(l)["Participant No."]: json.loads(l) for l in open(f"{ROOT}/results/milestone/{t}.jsonl")}
       for t in ["llm_gpt-6-luna", "rag_gpt-6-luna_top1", "medrag_gpt-6-luna_top1"]}
kg = KG()
for system in ["llm", "rag", "medrag"]:
    a = types.SimpleNamespace(system=system, prompt="original", case="retrieved", kg="original", kg_evidence="oracle", samples=1, input="medrag", kg_topn=1, kg_use="hint", kg_retriever="medrag", case_k=1, case_use="plain")
    b = run.Builder(s, a)
    bad = 0
    for i in s.ids():
        ev = b.evidence(i)
        if system == "medrag":  # use the KG disease the milestone run actually got
            d = old["medrag_gpt-6-luna_top1"][i]["KG Disease"]
            ev["kg_info"] = kg.info([d]) if d else None
        new = b.messages(i, ev)
        q = json.dumps(s.tests[i]); docs = [s.retrieved_doc(ev.get("case_index", 0))]
        if system == "llm":
            ref = [rb.system_prompt("llm"), rb.user_prompt("llm", q, None)]
        elif system == "rag":
            ref = [rb.system_prompt("rag"), rb.user_prompt("rag", q, [rb.filter_doc(s.docs[ev["case_index"]], "medrag")])]
            assert old["rag_gpt-6-luna_top1"][i]["Retrieved Diagnoses"][0] == s.docs[ev["case_index"]]["Processed Diagnosis"]
        else:
            ref = [her_system_prompt(), f"{q}\nRetrieved Documents: {docs}\nInformation from knowledge graph about relevant diagnoses, if you think the patient's disease is relevant from the suggestions provided by the atlas please refer to thoses details to distinguish similar diagnoses : {ev['kg_info']} .Now complete the tasks in that format"]
        bad += [m["content"] for m in new] != ref
    print(system, "prompt mismatches:", bad, "of", len(s.ids()))
