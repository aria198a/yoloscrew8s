import argparse
from pathlib import Path
from ultralytics import YOLO

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="D:/screwdataset/runs/detect/train/weights/best.pt",
                help="模型路徑 (best.pt)")
    ap.add_argument("--image", type=str, default="D:/screwdataset/2D_x+20_Color.png",
                help="要推論的影像")
    ap.add_argument("--imgsz", type=int, default=960, help="1280")
    ap.add_argument("--conf", type=float, default=0.25, help="0.6")
    ap.add_argument("--device", type=str, default="0", help='"0"')
    ap.add_argument("--save_dir", type=str, default="runs/infer_one", help="輸出資料夾")
    return ap.parse_args()

def main():
    args = parse_args()
    model = YOLO(args.model)

    # 推論
    results = model.predict(
        source=args.image,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,             # 會存帶框的影像
        project=args.save_dir, # 存到此資料夾
        name="exp",            # 子資料夾
        verbose=False
    )

    # ✅ results 是 list
    r = results[0]
    print(f"\n[OK] 影像已寫入：{r.save_dir}")

    # 類別名稱
    names = model.model.names

    if r.boxes is None or len(r.boxes) == 0:
        print("沒有偵測到任何目標。")
        return

    print("\n偵測結果（每列：class, name, conf, xyxy, cxcywh_norm）")
    w, h = r.orig_shape[1], r.orig_shape[0]
    for b in r.boxes:
        cls_id = int(b.cls[0].item())
        conf   = float(b.conf[0].item())
        xyxy   = b.xyxy[0].tolist()
        x1, y1, x2, y2 = xyxy
        cx = (x1 + x2) / 2 / w
        cy = (y1 + y2) / 2 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        print(f"{cls_id:>2}, {names.get(cls_id, str(cls_id)):<10}, "
              f"{conf:.3f}, "
              f"xyxy={[round(v,1) for v in xyxy]}, "
              f"cxcywh={[round(cx,4), round(cy,4), round(bw,4), round(bh,4)]}")


if __name__ == "__main__":
    main()