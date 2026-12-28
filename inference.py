import cv2
import torch
from torchvision.transforms import v2

from face_model import FaceModel, IMAGENET_MEAN, IMAGENET_STD
import sys
from pathlib import Path

transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Resize((224, 224), antialias=True),
    v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

def crop_to_square(frame):
    height, width = frame.shape[:2]
    square_size = min(height, width)
    return frame[
        (height - square_size)//2:(height + square_size)//2,
        (width - square_size)//2:(width + square_size)//2
    ]

def get_embedding(frame, model):
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = transform(frame)
    with torch.no_grad():
        embedding = model(frame.unsqueeze(0))
    return embedding

def check_saved_face(cap, model):
    path = Path("face_embedding.pth")
    if not path.exists():
        while True:
            ret, frame = cap.read()
            if not ret:
                sys.exit(1)
            frame = cv2.flip(crop_to_square(frame), 1)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                torch.save(get_embedding(frame, model), path)
                cv2.destroyWindow("Press 'space' to capture face")
                break
            cv2.imshow("Press 'space' to capture face", frame)
    return torch.load(path)

if __name__ == "__main__":
    model = FaceModel()
    model.load_state_dict(
        torch.load(
            "face_model.pth",
            map_location=torch.device('cpu'),
            weights_only=True
        ),
        strict=False
    )
    model.eval()

    cap = cv2.VideoCapture(0)
    anchor_face_embedding = check_saved_face(cap, model)
    while True:
        ret, frame = cap.read()
        if not ret:
            sys.exit(1)
        frame = cv2.flip(crop_to_square(frame), 1)

        face_embedding = get_embedding(frame, model)
        dist = torch.nn.functional.pairwise_distance(anchor_face_embedding, face_embedding, p=2)
        cv2.putText(
            frame,
            f"Diff: {dist.item():.4f}",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        cv2.imshow("Face detection live feed", frame)
    cap.release()
    cv2.destroyAllWindows()