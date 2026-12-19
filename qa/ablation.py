"""Post-hoc diagnostics only. Keep deployed weights and the dev-selected objective fixed."""

import json

import torch

from tools.check_evidence import paired_delta, ratio

from .fit import MODEL, OUT, dataset, fit, predict
from .signals import NAMES

# These columns use Farneback flow. Brightness, temporal differences and cuts do not.
FLOW = {
    "horizontal",
    "vertical",
    "zoom",
    "rotation",
    "relative_flow",
    "relative_same_flow",
    "global_flow",
}
PRIORS = {"normal_speed", "equal_speed", "simultaneous"}
PIXEL = FLOW | {
    "brightness",
    "change_cut",
    "relative_diff",
    "relative_same_diff",
    "global_diff",
}
EXCLUDE = {
    "no_flow": FLOW,
    "no_flow_or_frame_change": PIXEL,
    "no_direct_lexical_priors": PRIORS,
    "no_second_vlm": {"second_logit", "second_vote"},
    "no_motion_block": set(NAMES[9:]),
    "full": set(),
}


def remove(data, excluded):
    rows, x, mask = data
    features = x.clone()
    for name in excluded:
        features[..., NAMES.index(name)] = 0
    return rows, features, mask


def main():
    torch.set_num_threads(2)
    model = json.loads(MODEL.read_bytes())
    assert model["features"] == NAMES
    train, dev = dataset("train"), dataset("dev")
    models = {
        key: fit(remove(train, cols), remove(dev, cols), model["selected"]["alpha"])
        for key, cols in EXCLUDE.items()
    }
    assert torch.allclose(
        torch.tensor(models["full"]["coef"]), torch.tensor(model["selected"]["coef"])
    )
    test = dataset("test")
    rows = test[0]
    outcomes = {}
    results = {}
    for name, fitted in models.items():
        _, x, mask = remove(test, EXCLUDE[name])
        pred = predict(x, mask, fitted).argmax(1).tolist()
        outcomes[name] = [p == r["gold"] for p, r in zip(pred, rows, strict=True)]
        results[name] = {
            "excluded": sorted(EXCLUDE[name]),
            "model": fitted,
            "accuracy": ratio(outcomes[name]),
        }
    groups = [r["group"] for r in rows]
    for name, variant in results.items():
        variant["full_minus_variant"] = paired_delta(
            outcomes["full"], outcomes[name], groups
        )
        print(
            name,
            models[name]["dev_correct"],
            variant["accuracy"],
            variant["full_minus_variant"],
            flush=True,
        )
    (OUT / "ablation.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
