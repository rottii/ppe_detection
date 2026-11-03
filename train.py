"""Fine-tune YOLO on a PPE dataset.

Usage:
    python train.py --data datasets/ppe/data.yaml --model yolo11s.pt --epochs 100
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to dataset data.yaml")
    ap.add_argument("--model", default="yolo11s.pt", help="pretrained checkpoint to start from")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=960, help="larger helps with small items like helmets")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="e.g. 0 for first GPU, or cpu")
    ap.add_argument("--export", action="store_true", help="also export to ONNX after training")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=20,          # stop early if validation stops improving
        project="runs/ppe",
        name="train",
        # augmentations that help with changing site conditions
        hsv_v=0.4,
        degrees=5.0,
        mosaic=1.0,
    )

    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")
    print("Per-class mAP50-95:", dict(zip(model.names.values(), metrics.box.maps.round(3))))

    if args.export:
        model.export(format="onnx")


if __name__ == "__main__":
    main()
