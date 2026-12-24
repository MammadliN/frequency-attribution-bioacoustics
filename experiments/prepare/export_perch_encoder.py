#!/usr/bin/env python
"""Encoder weights of Perch 2.0 for the Flax reconstruction (native_input/anat_ft_perch.py, dev_band/ig_flax.py).

Reads the SavedModel google/bird-vocalization-classifier/tensorFlow2/perch_v2/2 (key `perch2_model` of configs/paths.yaml)
and writes its 494 encoder tensors, named as in the Flax parameter tree (338 params, 156 batch_stats), to one .npz file.
The classification heads are left out. The two readers check the sha256 of the file. Needs tensorflow (env pamwsl_gpu); CPU only.

  python experiments/prepare/export_perch_encoder.py [--model <perch_v2_2>] [--out <perch2_official_encoder_weights.npz>]
"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from pamwsl.paths import path_of  # noqa: E402
from pamwsl.provenance import sha256_file  # noqa: E402

KEEP = ("params.embedding_model.", "batch_stats.embedding_model.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=None, help="SavedModel folder (default: perch2_model)")
    ap.add_argument("--out", type=Path, default=None, help="default: <perch_flax_root>/perch2_official_encoder_weights.npz")
    a = ap.parse_args()
    model = a.model or path_of("perch2_model")
    out = a.out or path_of("perch_flax_root", "perch2_official_encoder_weights.npz")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf
    from tensorflow.core.protobuf import saved_model_pb2

    graph = saved_model_pb2.SavedModel()
    graph.ParseFromString((model / "saved_model.pb").read_bytes())
    nodes = graph.meta_graphs[0].object_graph_def.nodes
    leaves = next(c.node_id for c in nodes[0].children if c.local_name == "_tf_var_leaves")
    names = {int(c.local_name): nodes[c.node_id].variable.name for c in nodes[leaves].children}
    reader = tf.train.load_checkpoint(str(model / "variables" / "variables"))
    arrays = {}
    for i in sorted(names):
        if names[i].startswith(KEEP):
            x = np.ascontiguousarray(reader.get_tensor(f"_tf_var_leaves/{i}/.ATTRIBUTES/VARIABLE_VALUE"))
            if x.dtype != np.float32:
                raise SystemExit(f"{names[i]}: dtype {x.dtype}")
            arrays[names[i]] = x
    counts = Counter(n.split(".")[0] for n in arrays)
    if counts != {"params": 338, "batch_stats": 156}:
        raise SystemExit(f"unexpected tensors: {dict(counts)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out)
    print(f"{out}: {len(arrays)} tensors, {sum(x.size for x in arrays.values())} values, sha256 {sha256_file(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
