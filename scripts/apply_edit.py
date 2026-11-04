"""Rebuild a frozen edit and write it into a model. Every edit rebuilds to the exact bytes that were frozen and scored."""
import hashlib, json, sys
import numpy as np


def rebuild(z, name, base):
    """z: the opened .npz. base: the unedited float32 tensor. Returns the edited tensor."""
    if name + "::U" in z.files:
        out = (base.astype(np.float64) + (z[name + "::U"] * z[name + "::s"]) @ z[name + "::V"]).astype(np.float32)
        out.ravel()[z[name + "::cidx"]] += z[name + "::cval"]
        return out
    out = base.copy()
    out.ravel()[z[name + "::idx"]] = z[name + "::val"]
    return out


def apply_edit(state, npz_path):
    """state: dict of tensor name to numpy float32 array, changed in place. Checks base and edited hashes."""
    meta = json.load(open(npz_path.replace(".npz", ".json")))["tensors"]
    z = np.load(npz_path)
    for name, m in meta.items():
        b = state[name]
        if hashlib.sha256(b.tobytes()).hexdigest() != m["base_sha256"]:
            sys.exit(f"{name}: these are not the base weights this edit was made on")
        a = rebuild(z, name, b)
        if hashlib.sha256(a.tobytes()).hexdigest() != m["edited_sha256"]:
            sys.exit(f"{name}: rebuilt tensor does not match the frozen hash")
        state[name] = a
    return meta
