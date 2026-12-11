import argparse
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")                       # draw straight to image files, no window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, "") and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.run_experiments import make_models, ID_COLUMNS      # same three models as the experiments

REPORTS = ROOT / "reports"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="experiment name, e.g. E0_baseline_5_features")
    parser.add_argument("--features-csv", default=str(ROOT / "data" / "processed" / "features.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.features_csv)
    cols = [c for c in df.columns if c not in ID_COLUMNS]
    X, y, groups = df[cols], df["label"], df["group_id"]

    lines = [f"{args.name}: grouped 5-fold cross-validation, {len(df)} rows, {len(cols)} features", ""]
    for name, model in make_models().items():
        pred = cross_val_predict(model, X, y, groups=groups, cv=GroupKFold(n_splits=5))
        cm = confusion_matrix(y, pred, labels=[0, 1])
        lines += [
            name,
            f"  accuracy : {accuracy_score(y, pred):.3f}",
            f"  precision: {precision_score(y, pred, zero_division=0):.3f}",
            f"  recall   : {recall_score(y, pred, zero_division=0):.3f}",
            f"  f1 score : {f1_score(y, pred, zero_division=0):.3f}",
            f"  confusion matrix [[TN FP] [FN TP]]: {cm.tolist()}",
            "",
        ]
        ConfusionMatrixDisplay(cm, display_labels=["Genuine", "Manipulated"]).plot(cmap="Blues", values_format="d")
        plt.title(f"{args.name}\n{name} (5-fold grouped CV)")
        plt.savefig(REPORTS / f"confusion_{args.name}_{name}.png", dpi=150, bbox_inches="tight")
        plt.close()

    text = "\n".join(lines)
    (REPORTS / f"metrics_{args.name}.txt").write_text(text)
    print(text)
    print("Saved metrics and confusion matrix images in", REPORTS)


if __name__ == "__main__":
    main()