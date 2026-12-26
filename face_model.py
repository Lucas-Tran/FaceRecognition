import random
import shutil
import subprocess
from pathlib import Path
import torch
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2
from tqdm import tqdm
from face_model import IMAGENET_MEAN, IMAGENET_STD

IMG_SIZE = 224

transform = v2.Compose([
    v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
    v2.ToImage()
])

train_transform = v2.Compose([
    v2.ToDtype(torch.float32, scale=True)
])

dev_transform = v2.Compose([
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

IMG_BYTES = 3 * IMG_SIZE * IMG_SIZE
LABEL_BYTES = 4
RECORD_BYTES = IMG_BYTES + LABEL_BYTES

DIGIFACE_URLS = [
    "https://zenodo.org",
    "https://zenodo.org",
]

class FaceDataset(Dataset):
    def __init__(self, split):
        self.bin_path = Path(f"/content/data_{split}.bin")
        if not self.bin_path.exists():
            raw_dir = Path("/content/digiface_raw")
            raw_dir.mkdir(parents=True, exist_ok=True)
            for url in DIGIFACE_URLS:
                zip_path = raw_dir / url.split("/")[-1]
                subprocess.run(["wget", "-q", "--show-progress", url, "-O", str(zip_path)], check=True)
                subprocess.run(["unzip", "-q", str(zip_path), "-d", str(raw_dir)], check=True)
                zip_path.unlink()

            full_ds = ImageFolder(str(raw_dir))
            # Split by identity (classes 0..3599 -> train, 3600..3999 -> val)
            num_classes = len(full_ds.classes)
            val_cutoff = int(num_classes * 0.9)

            with open(self.bin_path, "wb") as f:
                for img, label in tqdm(full_ds, desc=f"Building {split}.bin"):
                    is_train_label = label < val_cutoff
                    if (split == "train" and is_train_label) or (split == "dev" and not is_train_label):
                        img_bytes = transform(img.convert("RGB")).numpy().tobytes()
                        label_bytes = int(label).to_bytes(LABEL_BYTES, "little", signed=True)
                        f.write(img_bytes + label_bytes)

            if split == "dev":
                shutil.rmtree(raw_dir, ignore_errors=True)

        self.num_samples = self.bin_path.stat().st_size // RECORD_BYTES
        self.split = split
        self.stream = None

        self.labels = []
        self.labels_to_indices = {}
        with open(self.bin_path, "rb") as f:
            for idx in range(self.num_samples):
                f.seek(RECORD_BYTES * idx + IMG_BYTES)
                label = int.from_bytes(f.read(LABEL_BYTES), "little", signed=True)
                self.labels.append(label)
                self.labels_to_indices.setdefault(label, []).append(idx)

    def __len__(self):
        return self.num_samples

    def _read_image(self, index):
        self.stream.seek(RECORD_BYTES * index)
        raw_bytes = self.stream.read(IMG_BYTES)
        image_tensor = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).reshape(3, IMG_SIZE, IMG_SIZE)
        if self.split == "train":
            return train_transform(image_tensor)
        return dev_transform(image_tensor)

    def __getitem__(self, index):
        if self.stream is None:
            self.stream = open(self.bin_path, mode="rb")

        anchor_class = self.labels[index]

        pos_candidates = self.labels_to_indices[anchor_class]
        pos_index = index
        if len(pos_candidates) > 1:
            while pos_index == index:
                pos_index = random.choice(pos_candidates)

        neg_class = anchor_class
        while neg_class == anchor_class:
            neg_class = random.choice(self.labels)
        neg_index = random.choice(self.labels_to_indices[neg_class])

        anchor = self._read_image(index)
        positive = self._read_image(pos_index)
        negative = self._read_image(neg_index)

        return anchor, positive, negative
