import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src" / "feature_extraction"))
from feature_extraction import extract_features

src = cv2.imread(str(ROOT / "data/raw/genuine/marksheet/marksheet_001.png"))
tmp = ROOT / "data/processed/_sweep.png"
print("sigma   blur_score   ocr_confidence")
for sigma in [0, 0.8, 1.2, 1.5, 2, 2.5, 3, 4, 6]:
    img = src if sigma == 0 else cv2.GaussianBlur(src, (0, 0), sigma)
    cv2.imwrite(str(tmp), img)
    f = extract_features(str(tmp))
    print(f"{sigma:<7} {f['blur_score']:<12.1f} {f['ocr_confidence']:.1f}")