"""
Weight decay test: trains one model per weight_decay value, with every other setting the same,
and compares them on the INTERNAL test split (the 217 texts in split_ids.json).

Put this file next to train_linear_aelfric_vector_product_chunks_2.py and run it from the repo root:
    python weight_decay_test.py

For each value it reports, at text level (mean of chunk scores per text):
  - ROC AUC: how well the model separates Aelfric from Unknown at any threshold (higher is better)
  - accuracy at the config threshold: overall, Aelfric, Unknown, and balanced (average of Aelfric and Unknown)
  - the threshold with the best balanced accuracy, and that balanced accuracy
Results are printed as a table and saved to data/weight_decay_test.csv. Each model is also saved to models/.

The separate test set is NOT used here, so it stays an independent check: pick the value from this table,
then look at the separate test once, for the model you picked.
"""
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import train_linear_aelfric_vector_product_chunks_3 as tl   # your main file (its main() does not run on import)


# ---- What to test --------------------------------------------------------------------------------
weight_decays = weight_decays = [0.35, 0.05, 0.01, 0.001]
train_seeds = 11 
save_models = True          # save each trained model to models/

# Every other setting: the same as your current training config
base_config = {
    "learning_rate": 3e-4,
    "weight_decay": 0.35,   # replaced by each value above
    "input_dim": 1024,
    "hidden_dim": 50,
    "dropout_rate": 0.3,
    "num_epochs": 75,
    "batch_size": 32,
    "test_split": 0.3,
    "random_seed": 11,      # keep 11: it must match split_ids.json, and it fixes the training pairs and references
    "num_samples": 1000,
    "threshold": 0.45,
    "aelfric_path": "data/sorted_embeddings/Train/Large Chunk Headerless/Aelfric",
    "unknown_path": "data/sorted_embeddings/Train/Large Chunk Headerless/Unknown",
    "split_file": "split_ids.json",
    "export_split": True,
    "train_on_chunks": True,
    "chunk_aa_pairs": 12000,
    "chunk_au_pairs": 12000,
    "num_references": 100,
}
# --------------------------------------------------------------------------------------------------


def text_scores(scores, labels, parents):
    """Mean chunk score and label of each text, in a fixed order."""
    by_text, label_by_text = {}, {}
    for s, l, t in zip(scores, labels, parents):
        by_text.setdefault(t, []).append(s)
        label_by_text[t] = l
    texts = list(by_text)
    return np.array([np.mean(by_text[t]) for t in texts]), np.array([label_by_text[t] for t in texts])


def rates(scores, labels, threshold):
    """Overall, Aelfric, Unknown and balanced accuracy at one threshold."""
    pred = (scores > threshold).astype(int)
    a = np.mean(pred[labels == 1] == 1)
    u = np.mean(pred[labels == 0] == 0)
    return np.mean(pred == labels), a, u, (a + u) / 2


def best_balanced(scores, labels):
    """Threshold (0.20 to 0.80 in steps of 0.05) with the highest balanced accuracy."""
    best = max(((th, rates(scores, labels, th)[3]) for th in np.arange(0.20, 0.81, 0.05)), key=lambda r: r[1])
    return round(float(best[0]), 2), best[1]


def main():
    logger = tl.setup_logging()

    # The training pairs and test chunks do not depend on weight_decay, so build them once
    x_train, y_train, x_test, y_test, a_train, id_test, parents_test, info_test = tl.prepare_data(base_config)
    chunks = bool(base_config.get("train_on_chunks"))

    rows = []
    for wd in weight_decays:
        for seed in train_seeds:
            config = dict(base_config, weight_decay=wd)
            # Only the training seed changes; the split, pairs and references stay fixed by random_seed 11
            train_config = dict(config, random_seed=seed)
            logger.info(f"---- weight_decay {wd}, training seed {seed} ----")
            model, in_accs, out_accs = tl.train_linear_model(x_train, y_train, x_test, y_test, a_train, train_config)

            scores = tl.predict_scores(model, x_test, a_train, random_seed=config["random_seed"],
                                       num_references=config.get("num_references", 100))
            t_scores, t_labels = text_scores(scores, list(y_test), list(parents_test))
            overall, aelfric, unknown, balanced = rates(t_scores, t_labels, config["threshold"])
            best_th, best_bal = best_balanced(t_scores, t_labels)
            row = {
                "weight_decay": wd, "train_seed": seed,
                "text_auc": round(roc_auc_score(t_labels, t_scores), 4),
                "chunk_auc": round(roc_auc_score(np.array(y_test), scores), 4),
                "threshold": config["threshold"],
                "overall": round(overall * 100, 2), "aelfric": round(aelfric * 100, 2),
                "unknown": round(unknown * 100, 2), "balanced": round(balanced * 100, 2),
                "best_threshold": best_th, "best_balanced": round(best_bal * 100, 2),
                "final_in_sample_error": round(100 - in_accs["Accuracy"][-1], 2),
                "final_out_sample_error": round(100 - out_accs["Accuracy"][-1], 2),
                "model": "",
            }
            if save_models:
                stamp = datetime.now().strftime("%m_%d_%Y %H-%M-%S")
                path = f"models/linear_model_chunks wd{wd} seed{seed} ({row['overall']:.0f}_{row['aelfric']:.0f}_{row['unknown']:.0f}) ({stamp}).pth"
                tl.save_model(config, model, path)
                row["model"] = path
            rows.append(row)
            logger.info(f"weight_decay {wd}: text AUC {row['text_auc']}, balanced {row['balanced']}% at {config['threshold']}, "
                        f"best balanced {row['best_balanced']}% at {best_th}")

    # Table, best balanced accuracy first; with several seeds, also the mean per value
    print("\n===== WEIGHT DECAY TEST (internal test, text level) =====")
    header = f"{'wd':>6} {'seed':>5} {'textAUC':>8} {'chunkAUC':>9} {'overall':>8} {'Aelfric':>8} {'Unknown':>8} {'balanced':>9} {'best thr':>9} {'best bal':>9}"
    print(header)
    for r in sorted(rows, key=lambda r: -r["best_balanced"]):
        print(f"{r['weight_decay']:>6} {r['train_seed']:>5} {r['text_auc']:>8} {r['chunk_auc']:>9} {r['overall']:>8} "
              f"{r['aelfric']:>8} {r['unknown']:>8} {r['balanced']:>9} {r['best_threshold']:>9} {r['best_balanced']:>9}")
    if len(train_seeds) > 1:
        print("\nMean over seeds:")
        for wd in weight_decays:
            rs = [r for r in rows if r["weight_decay"] == wd]
            print(f"  wd {wd}: text AUC {np.mean([r['text_auc'] for r in rs]):.4f}, "
                  f"best balanced {np.mean([r['best_balanced'] for r in rs]):.2f}% (spread {np.ptp([r['best_balanced'] for r in rs]):.2f})")

    out = Path("data/weight_decay_test.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()