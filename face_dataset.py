import random
from pathlib import Path
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2
from tqdm import tqdm
from datasets import load_dataset
from face_model import IMAGENET_MEAN, IMAGENET_STD

IMG_SIZE = 224
HF_DATASET_ID = "lhx05/agedb-224-by-identity"  # Swap to "lhx05/WebFace224" for larger scale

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


class FaceDataset(Dataset):
    def __init__(self, split):
        self.bin_path = Path(f"/content/data_{split}.bin")
        if not self.bin_path.exists():
            full_ds = load_dataset(HF_DATASET_ID, split="train")

            # Automatically detect image and label column names
            img_col = "image" if "image" in full_ds.column_names else full_ds.column_names[0]
            label_col = "label" if "label" in full_ds.column_names else full_ds.column_names[1]

            # Map string or non-contiguous labels to contiguous integers 0..N-1
            unique_labels = sorted(set(full_ds[label_col]))
            label_to_id = {lbl: i for i, lbl in enumerate(unique_labels)}
            val_cutoff = int(len(unique_labels) * 0.9)

            with open(self.bin_path, "wb") as f:
                for item in tqdm(full_ds, desc=f"Building {split}.bin"):
                    label = label_to_id[item[label_col]]
                    is_train_label = label < val_cutoff
                    if (split == "train" and is_train_label) or (split == "dev" and not is_train_label):
                        img_bytes = transform(item[img_col].convert("RGB")).numpy().tobytes()
                        label_bytes = int(label).to_bytes(LABEL_BYTES, "little", signed=True)
                        f.write(img_bytes + label_bytes)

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
