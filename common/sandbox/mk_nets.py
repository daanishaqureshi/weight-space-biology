import glob, os, sys, numpy as np
from safetensors.numpy import load_file
src = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--vandijklab--C2S-Pythia-410m-cell-type-prediction/snapshots/*/model.safetensors"))[0]; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
T = load_file(src); print(len(T), {str(v.dtype) for v in T.values()}, sum(v.size for v in T.values()))
for k, v in T.items():
    if "attention.bias" in k or "masked_bias" in k: continue
    np.save(f"{out}/{k}.npy", v)
print(sorted(T)[:8])
