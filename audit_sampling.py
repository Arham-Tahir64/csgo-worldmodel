"""Audit motion sampling, overlap, camera-state changes and paired validation uncertainty."""
from collections import Counter
from io import BytesIO
import json
import tarfile

import numpy as np
import torch

from cs2_data import CACHE, CS2Windows, ROOT

OUT = ROOT/"audit/spatial-dreamer"


def sources(keys):
    """Read only training and validation labels from the local Tiny release."""
    matches = {key.split("__")[0][6:] for key in keys}
    for path in sorted((ROOT/"shards").rglob("*.tar")):
        if path.parent.name.removeprefix("match=") not in matches:
            continue
        with tarfile.open(path, "r:") as shard:
            for member in shard:
                if member.name.endswith((".actions.npy", ".states.npy")):
                    key, kind, _ = member.name.split(".")
                    if key in keys:
                        yield key, kind, np.load(BytesIO(shard.extractfile(member).read()), allow_pickle=False)


def coverage(data, name):
    ids = torch.load(ROOT/name, map_location="cpu", mmap=True, weights_only=True)["indices"].numpy()
    selected = np.zeros(len(data), dtype=bool)
    selected[ids] = True
    assert selected.sum() == len(ids)
    total = close = 0
    for end, (_, starts, frames) in zip(data.ends, data.clips):
        offsets = starts[selected[end-len(starts):end]]
        total += len(np.unique(offsets[:, None]+np.arange(8)))
        gaps = np.diff(offsets) < 8
        if len(offsets):
            close += (np.r_[gaps, False] | np.r_[False, gaps]).sum()
    return dict(windows=len(ids), distinct_target_frames=total, overlap_fraction=float(close/len(ids)))


def sample_audit():
    data = CS2Windows("train", context=16, horizon=8)
    val = CS2Windows("val", horizon=8)
    selected = {}
    for i in torch.linspace(0, len(val)-1, 64).long().tolist():
        w = val[i]
        selected[i] = (w["key"], w["frame"][-9:])
    info = {c["key"]: c for c in json.loads((CACHE/"index.json").read_text()) if c["split"] != "test"}
    raw, flagged = Counter(), {}
    for key, kind, arr in sources(info):
        split = info[key]["split"]
        with np.load(CACHE/split/key/"labels.npz") as lab:
            if kind == "actions" and split == "train":
                edges = lab["frame"][:-1][lab["valid"]][:, None] + np.arange(4)
                buttons = arr["buttons"][edges] & 127
                combined = np.bitwise_or.reduce(buttons, axis=1)
                assert np.array_equal(lab["buttons"][lab["valid"], :7],
                                      (combined[:, None] >> np.arange(7)) & 1)
                raw.update(dict(edges=len(edges), changed=int((buttons != buttons[:, :1]).any(1).sum()),
                                nonexistent=int((buttons != combined[:, None]).all(1).sum()),
                                opposing=int((((combined & 3)==3) | ((combined & 12)==12)).sum())))
            elif kind == "states":
                f = arr["zoom_level"][lab["frame"]]
                transitions = np.flatnonzero(lab["valid"] & (f[1:] != f[:-1]))
                if split == "train":
                    raw["zoom_transitions"] += len(transitions)
                else:
                    for i, (k, frames) in selected.items():
                        if k == key:
                            flagged[i] = bool(np.any(np.diff(arr["zoom_level"][frames]) != 0))
    assert raw["edges"] == sum(v["valid"] for v in info.values() if v["split"] == "train")
    assert len(flagged) == 64
    keys = [k for k, _ in selected.values()]
    rounds = np.array([info[k]["round"] for k in keys])
    return (dict(raw=dict(raw), zoom_windows=[i for i in sorted(flagged) if flagged[i]],
                 cache={k: coverage(data, path) for k, path in (("early", "v4/train.pt"),
                         ("balanced", "v13/rollouts.pt"), ("pairs", "v13/v15-pairs.pt"))},
                 val_clips=len(set(keys)), rounds=dict(Counter(map(str, rounds)))), rounds)


def paired(rounds):
    # Cluster both seeds and all POVs from a round together. This is within-match sensitivity.
    generator = np.random.default_rng(311)
    unique = np.unique(rounds)
    weights = generator.multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=20000)
    weights = weights[:, np.searchsorted(unique, rounds)]
    weights = weights / weights.sum(1, keepdims=True)
    report = {}
    indices = torch.linspace(0, len(CS2Windows("val", horizon=8))-1, 64).long().tolist()
    for version in range(13, 19):
        runs = [json.loads((OUT/f"video-v{version}-25000-seed{s}-strength0.75.json").read_text())
                for s in (17, 42)]
        assert all(r["baseline"] == "V10 step 25000" and r["split"] == "val" for r in runs)
        assert [[r["index"] for r in run["rows"]] for run in runs] == [indices]*2
        report[version] = {}
        for key in ("mae", "last"):
            delta = np.array([[w[f"video_{key}"]-w[f"baseline_{key}"] for w in run["rows"]]
                              for run in runs]).mean(0)
            loo = [delta[rounds != group].mean() for group in unique]
            report[version][key] = dict(mean=delta.mean(), median=np.median(delta),
                                        bootstrap95=np.quantile(weights @ delta, [.025, .975]).tolist(),
                                        leave_round_out=[min(loo), max(loo)])
    return report


if __name__ == "__main__":
    results, groups = sample_audit()
    results["paired"] = paired(groups)
    print(json.dumps(results, indent=2))
    (OUT/"plateau-sampling.json").write_text(json.dumps(results, indent=2))
