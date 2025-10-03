import json, os, random, shutil
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# ========= 設定 =========
ROOT  = Path(__file__).resolve().parent          # 這支 .py 的所在資料夾
SRC   = ROOT / "dataset"                         # 放 Labelme json + 影像（可含子資料夾）
EXPORT_MODE = "detect"                           # "detect" 或 "seg"
SPLIT = (0.8, 0.1, 0.1)                          # train/val/test 比例
CLASS_NAME = "hole"                              # 你的類別名稱
CLASS_ID   = 0
# 依輸出模式決定輸出資料夾
OUT = ROOT / ("screw_hole_yolo_det" if EXPORT_MODE == "detect" else "screw_hole_yolo")
# ========================

def ensure_dirs():
    for sub in ["images/train","images/val","images/test",
                "labels/train","labels/val","labels/test"]:
        (OUT/sub).mkdir(parents=True, exist_ok=True)

def load_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def _try_existing(p: Path):
    return p if p.exists() else None

def find_image(json_obj: dict, json_path: Path) -> Path:
    """
    先用 imagePath；找不到就用同名（不含副檔名）；再在整個 SRC 底下遞迴找。
    """
    img_name = json_obj.get("imagePath")
    if img_name:
        base = os.path.basename(img_name.replace("\\", "/"))
        cand = _try_existing(json_path.parent / base) or _try_existing(SRC / base)
        if cand: return cand
        hits = list(SRC.rglob(base))
        if hits: return hits[0]

    stem = json_path.stem
    exts = [".jpg",".png",".jpeg",".bmp",".tif",".tiff",".JPG",".PNG",".JPEG",".BMP",".TIF",".TIFF"]
    for ext in exts:
        cand = _try_existing(json_path.parent / f"{stem}{ext}")
        if cand: return cand
    for ext in exts:
        hits = list(SRC.rglob(f"{stem}{ext}"))
        if hits: return hits[0]

    raise FileNotFoundError(f"找不到影像對應: {json_path}")

def get_wh(img_path: Path, json_obj: dict):
    w = json_obj.get("imageWidth")
    h = json_obj.get("imageHeight")
    if w and h:
        return int(w), int(h)
    with Image.open(img_path) as im:
        return im.size  # (w,h)

def poly_to_bbox(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    w  = (x_max - x_min)
    h  = (y_max - y_min)
    return cx, cy, w, h

def convert_one(json_path: Path):
    jobj = load_json(json_path)
    img_path = find_image(jobj, json_path)
    W, H = get_wh(img_path, jobj)

    lines = []
    for shp in jobj.get("shapes", []):
        if shp.get("shape_type") != "polygon":
            continue
        if shp.get("label") != CLASS_NAME:
            continue
        poly = shp.get("points", [])
        if not poly or len(poly) < 3:
            continue

        cx, cy, bw, bh = poly_to_bbox(poly)
        cx_n, cy_n = cx / W, cy / H
        bw_n, bh_n = bw / W, bh / H

        if EXPORT_MODE == "seg":
            # YOLOv8-seg: cls cx cy w h x1 y1 x2 y2 ...
            flat = []
            for (x, y) in poly:
                flat += [x / W, y / H]
            line = [CLASS_ID, cx_n, cy_n, bw_n, bh_n] + flat
        else:
            # YOLOv8-detect: cls cx cy w h
            line = [CLASS_ID, cx_n, cy_n, bw_n, bh_n]

        lines.append(" ".join(f"{v:.6f}" for v in line))

    return img_path, lines  # lines 允許為空（空標註）

def write_label(out_txt: Path, lines):
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def main():
    ensure_dirs()

    jsons = sorted(list(SRC.rglob("*.json")))
    if not jsons:
        print(f"[ERROR] 在 {SRC} 沒找到任何 .json，請確認資料路徑。")
        return

    print(f"[INFO] 找到 {len(jsons)} 個 Labelme json，開始轉換（模式: {EXPORT_MODE}）…")
    pairs = []  # (img_path, label_temp_txt)
    temp_lbl_dir = OUT / "_temp_labels"
    temp_lbl_dir.mkdir(parents=True, exist_ok=True)

    for jp in tqdm(jsons):
        try:
            img_path, lines = convert_one(jp)
            # 即使沒有任何 hole，也建立空標註，讓模型學會「不偵測」
            out_txt = temp_lbl_dir / (img_path.stem + ".txt")
            write_label(out_txt, lines)
            pairs.append((img_path, out_txt))
        except Exception as e:
            print(f"[WARN] {jp}: {e}")

    if not pairs:
        print("[ERROR] 沒有可用的影像/標註配對，請檢查標註內容與影像檔名。")
        shutil.rmtree(temp_lbl_dir, ignore_errors=True)
        return

    random.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * SPLIT[0])
    n_val   = int(n * SPLIT[1])
    splits = {
        "train": pairs[:n_train],
        "val"  : pairs[n_train:n_train+n_val],
        "test" : pairs[n_train+n_val:],
    }

    for split, items in splits.items():
        for img_path, lbl_path in items:
            dst_img = OUT / f"images/{split}/{img_path.name}"
            dst_lbl = OUT / f"labels/{split}/{lbl_path.name}"
            shutil.copy2(img_path, dst_img)
            shutil.copy2(lbl_path, dst_lbl)

    shutil.rmtree(temp_lbl_dir, ignore_errors=True)
    print(f"完成！總數 {n} => train/val/test = {len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])}")
    print(f"[OUT] 結果已輸出到：{OUT}")

if __name__ == "__main__":
    main()