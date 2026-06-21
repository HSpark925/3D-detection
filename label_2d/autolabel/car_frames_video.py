#!/usr/bin/env python3
"""Make a video of every training frame that contains a car (class 1),
with car bboxes drawn. Lets you eyeball the car data a run was trained on.

  python autolabel/car_frames_video.py \
    --dataset autolabel_runs/buckeyelot_yr4/er_mix \
    --split train \
    --out autolabel_runs/buckeyelot_yr4/trained_car_frames.mp4
"""
import argparse, glob, os
import cv2

CAR = 1
EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="YOLO dataset root.")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1280, help="Output frame width.")
    ap.add_argument("--fps", type=float, default=10.0)
    args = ap.parse_args()

    lbl_dir = os.path.join(args.dataset, "labels", args.split)
    img_dir = os.path.join(args.dataset, "images", args.split)

    car_frames = []
    for lbl in sorted(glob.glob(os.path.join(lbl_dir, "*.txt"))):
        boxes = []
        for line in open(lbl):
            p = line.split()
            if len(p) == 5 and int(float(p[0])) == CAR:
                boxes.append(tuple(float(x) for x in p[1:]))
        if not boxes:
            continue
        stem = os.path.basename(lbl)[:-4]
        img = next((os.path.join(img_dir, stem + e) for e in EXTS
                    if os.path.exists(os.path.join(img_dir, stem + e))), None)
        if img:
            car_frames.append((img, stem, boxes))

    print(f"car frames: {len(car_frames)} / "
          f"{len(glob.glob(os.path.join(lbl_dir, '*.txt')))} total")
    if not car_frames:
        raise SystemExit("no car frames found")

    W = args.width
    H = (round(W * 3 / 4) // 2) * 2          # 4:3 canvas, even height
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                         args.fps, (W, H))
    n = 0
    for img, stem, boxes in car_frames:
        im = cv2.imread(img)
        if im is None:
            continue
        h, w = im.shape[:2]
        for cx, cy, bw, bh in boxes:
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), max(2, w // 640))
            cv2.putText(im, "car", (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.5, w / 1280), (0, 0, 255), max(1, w // 900), cv2.LINE_AA)
        # fit into the fixed canvas (letterbox)
        s = min(W / w, H / h)
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        canvas = cv2.copyMakeBorder(
            im, 0, H - im.shape[0], 0, W - im.shape[1],
            cv2.BORDER_CONSTANT, value=(0, 0, 0))
        # source tag (new=keep / full0=may_ped / smpl0=data/640)
        src = ("KEEP" if stem.startswith("new_") else
               "may_ped" if stem.startswith("full0_") else
               "data/640" if stem.startswith("smpl0_") else "?")
        cv2.putText(canvas, f"{src}  {stem}  ({len(boxes)} car)", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        vw.write(canvas)
        n += 1
    vw.release()
    print(f"wrote {n} frames -> {args.out}")


if __name__ == "__main__":
    main()
