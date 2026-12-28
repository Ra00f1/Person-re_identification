"""Follow one person in a live video.

    python live.py --checkpoint checkpoints/finetune_split0.pt
    python live.py --checkpoint ... --source http://192.168.1.20:8080/video

Press S to remember the largest person on screen, Esc to quit. People who match
get a green box, others a red one. The number is cosine similarity.
"""
import argparse

import cv2
import torch
from ultralytics import YOLO

from model import ReIDModel, eval_transform


def load_model(path, device):
    saved = torch.load(path, map_location=device)
    model = ReIDModel(saved["mode"], saved["num_people"], pretrained=False)
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


@torch.no_grad()
def embed(model, crops, device):
    batch = torch.stack([eval_transform(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops])
    return torch.nn.functional.normalize(model(batch.to(device)), dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source", default="0", help="webcam number, video file or stream address")
    parser.add_argument("--threshold", type=float, default=0.6, help="tune this for your camera")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, device)
    detector = YOLO("yolo11n.pt")
    video = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not video.isOpened():
        raise SystemExit(f"Could not open {args.source}")

    anchor = None
    while True:
        ok, frame = video.read()
        if not ok:
            break
        boxes = detector(frame, classes=[0], verbose=False)[0].boxes.xyxy.int().tolist()  # class 0 is person
        boxes = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
        embeddings = embed(model, [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes], device) if boxes else None

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == ord("s") and boxes:
            areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes]
            anchor = embeddings[areas.index(max(areas))]

        scores = (embeddings @ anchor).tolist() if boxes and anchor is not None else [None] * len(boxes)
        for (x1, y1, x2, y2), value in zip(boxes, scores):
            color = (200, 200, 200) if value is None else (0, 200, 0) if value > args.threshold else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            if value is not None:
                cv2.putText(frame, f"{value:.2f}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imshow("Person re-identification", frame)

    video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
