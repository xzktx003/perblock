import numpy as np


def process_results_mc2(doc, results):
    ll, _ = zip(*results)
    ll = np.array(ll)
    probs = np.exp(ll)
    probs_norm = probs / np.sum(probs)
    labels = np.array(doc["mc2_targets"]["labels"])
    return {"acc": np.sum(probs_norm[labels == 1])}
