from ultralytics import YOLO

def main():
    # 載入預訓練模型 (小模型比較快，之後可改 yolov8m.pt / yolov8l.pt)
    model = YOLO("yolov8s.pt")

    # 開始訓練
    results = model.train(
        data="data.yaml",   # 你的資料集設定檔 (要放在專案根目錄)
        imgsz=960,              # 輸入影像大小 (可調 960 或 1280)
        epochs=150,             # 訓練迭代次數
        batch=16,               # 批次大小
        device=0,               # GPU id, 如果只有一張卡就設 0；CPU 就設 "cpu"
        workers=4,              # dataloader workers 數量
        hsv_h=0.015,            # 色彩增強
        hsv_s=0.7,
        hsv_v=0.5,
        translate=0.05,
        scale=0.5,
        mosaic=1,
        mixup=0.1
    )

    # 訓練完成後驗證模型
    metrics = model.val()
    print(metrics)

    # 用最佳權重進行測試推論 (隨便選一張圖片/資料夾)
    model.predict(source="screw_hole_yolo_det/images/test", save=True, conf=0.25)

if __name__ == "__main__":
    main()
