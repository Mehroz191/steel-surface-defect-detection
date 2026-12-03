"""Run the trained defect detector on one image or a folder of images and save annotated copies.

    python predict.py path/to/image_or_folder
    python predict.py path/to/folder --conf 0.4 --out my_results
"""
import argparse
import glob
import os

import cv2
from ultralytics import YOLO

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def main():
    ap = argparse.ArgumentParser(description="Detect steel surface defects with YOLOv8.")
    ap.add_argument("source", help="an image or a folder of images")
    ap.add_argument("--model", default="models/best.pt", help="trained weights")
    ap.add_argument("--conf", type=float, default=0.25, help="minimum confidence (0-1)")
    ap.add_argument("--out", default="outputs", help="folder for the annotated images")
    args = ap.parse_args()

    model = YOLO(args.model)
    if os.path.isdir(args.source):
        paths = sorted(p for p in glob.glob(os.path.join(args.source, "*")) if p.lower().endswith(IMG_EXT))
    else:
        paths = [args.source]
    os.makedirs(args.out, exist_ok=True)

    for path in paths:
        result = model.predict(path, conf=args.conf, imgsz=640, verbose=False)[0]
        cv2.imwrite(os.path.join(args.out, os.path.basename(path)), result.plot())   # draw boxes with OpenCV
        found = [f"{result.names[int(c)]} {float(s):.2f}" for c, s in zip(result.boxes.cls, result.boxes.conf)]
        print(f"{os.path.basename(path)}: {', '.join(found) if found else 'no defects found'}")
    print("Annotated images saved to", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
