# RCSB search: human monomeric X-ray structures. Writes id, observed sequence and C-beta contacts. Public data.
import json, random, urllib.request, gzip, sys, numpy as np
q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
 {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entity_source_organism.ncbi_scientific_name", "operator": "exact_match", "value": "Homo sapiens"}},
 {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
 {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.5}},
 {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
 {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_polymer_entity_instance_count", "operator": "equals", "value": 1}},
 {"type": "terminal", "service": "text", "parameters": {"attribute": "entity_poly.rcsb_sample_sequence_length", "operator": "range", "value": {"from": 80, "to": 260, "include_lower": True, "include_upper": True}}}]},
 "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 1500}}}
r = urllib.request.urlopen(urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", json.dumps(q).encode(), {"Content-Type": "application/json"}), timeout=60); ids = [x["identifier"] for x in json.load(r)["result_set"]]; print("hits", len(ids), flush=True)
random.Random(20261104).shuffle(ids)
A3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
out = []
for i in ids:
    if len(out) >= 60: break
    try: t = urllib.request.urlopen(f"https://files.rcsb.org/download/{i}.pdb", timeout=30).read().decode()
    except Exception: continue
    res = {}
    for l in t.splitlines():
        if l.startswith("ENDMDL"): break
        if l.startswith("ATOM") and l[17:20] in A3 and l[16] in " A":
            k = (l[21], int(l[22:26]), l[26]); a = l[12:16].strip(); e = res.setdefault(k, {"aa": A3[l[17:20]]})
            if a in ("CB", "CA"): e[a] = [float(l[30:38]), float(l[38:46]), float(l[46:54])]
    ch = sorted({k[0] for k in res})
    if len(ch) != 1: continue
    R = [res[k] for k in sorted(res, key=lambda x: (x[1], x[2])) if "CA" in res[k]]; nums = [k[1] for k in sorted(res, key=lambda x: (x[1], x[2])) if "CA" in res[k]]
    if not 80 <= len(R) <= 250 or (nums[-1] - nums[0] + 1) - len(R) > 8: continue
    X = np.array([e.get("CB", e["CA"]) for e in R]); C = np.linalg.norm(X[:, None] - X[None], axis=-1) < 8.0
    out.append({"id": i, "seq": "".join(e["aa"] for e in R), "contacts": np.argwhere(np.triu(C, 6)).tolist()})
json.dump(out, open(sys.argv[1], "w")); print("chains", len(out), [o["id"] for o in out[:8]], np.mean([len(o["seq"]) for o in out]))
