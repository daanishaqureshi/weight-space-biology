# transfer-node step: fixed subset of MATH-500 in the authors' field names
import json, random, sys
from datasets import load_dataset
d = load_dataset("HuggingFaceH4/MATH-500", split="test")
idx = list(range(len(d))); random.Random(20261104).shuffle(idx)
for n in (200,):
    with open(f"{sys.argv[1]}/math500_n{n}.jsonl", "w") as f:
        for i in idx[:n]:
            f.write(json.dumps({"id": i, "problem": d[i]["problem"], "answer": d[i]["answer"]}) + "\n")
print("ok")
