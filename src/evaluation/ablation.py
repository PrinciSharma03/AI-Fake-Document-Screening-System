from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[2]
train = pd.read_csv(ROOT / "data" / "processed" / "e3" / "features_train.csv")
for suffix in ("_bg_delta", "_ink_contrast", "_noise_delta", "_edge_delta"):
    cols = [c for c in train.columns if c.endswith(suffix)]
    model = make_pipeline(StandardScaler(), SVC())
    pred = cross_val_predict(model, train[cols], train["label"], groups=train["group_id"], cv=GroupKFold(5))
    print(f"{suffix:15} {len(cols)} features  CV accuracy {accuracy_score(train['label'], pred):.3f}")