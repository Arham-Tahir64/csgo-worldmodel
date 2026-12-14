"""Round-cluster bootstrap for paired screens within the single validation match."""
import json
import argparse
import numpy as np

from cs2_data import CACHE, ROOT

OUT = ROOT/"audit/spatial-dreamer"


def compare(name, arms):
    info = {x["key"]: x["round"] for x in json.loads((CACHE/"index.json").read_text())}
    prior = json.loads((OUT/"plateau-v10.json").read_text())
    control = {r["index"]: r for r in prior["rows"]}
    rows = json.loads((OUT/(name+".json")).read_text())["rows"]
    assert len(rows) == len(control) and {r["index"] for r in rows} == set(control)
    for r in rows:
        assert control[r["index"]]["key"] == r["key"]
    reference = np.array([np.mean([control[r["index"]][f"v10_{s}"]["mae"][-1]
                                   for s in prior["seeds"]]) for r in rows])
    candidate = np.array([np.mean([r[k]["mae"][-1] for k in arms]) for r in rows])
    rounds = np.array([info[r["key"]] for r in rows])
    dist = np.array([r["distance"] for r in rows])
    report = {}
    for tag, mask in (("all", dist >= 0), ("long", dist >= 100)):
        clusters, memberships = np.unique(rounds[mask], return_inverse=True)
        k = len(clusters)
        weights = np.random.default_rng(311).multinomial(k, np.full(k, 1/k), 20000)[:, memberships]
        delta = (candidate-reference)[mask]
        sample = weights @ delta / weights.sum(1)
        result = dict(windows=len(delta), rounds=k, wins=int((delta < 0).sum()),
                      reference=reference[mask].mean(), candidate=candidate[mask].mean(),
                      worst_decile=np.sort(candidate[mask])[-int(np.ceil(len(delta)/10)):].mean(),
                      median_difference=np.median(delta), difference=delta.mean(),
                      interval=np.percentile(sample, [2.5, 97.5]).tolist())
        report[tag] = result
        print(tag, result)
    (OUT/(name+"-"+"-".join(arms).replace(" ", "_")+"-paired.json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("arms", nargs="+", help="Columns to average over sampling seeds")
    args = parser.parse_args()
    compare(args.name, args.arms)
