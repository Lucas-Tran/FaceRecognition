from face_dataset import FaceDataset
from face_model import FaceModel, IMAGENET_MEAN, IMAGENET_STD
from triplet_loss import TripletLoss
from torch.utils.data import DataLoader
import torch
import kornia.augmentation as K

EPOCHS = 20

if __name__ == "__main__":
    train_dataset = FaceDataset("train")
    dev_dataset = FaceDataset("dev")

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        persistent_workers=True,
        pin_memory=True,
        prefetch_factor=4,
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=2,
        persistent_workers=True,
        pin_memory=True,
        prefetch_factor=4,
    )

    aug = K.AugmentationSequential(
        K.RandomHorizontalFlip(p=0.5),
        K.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, p=0.5),
        K.Normalize(
            mean=torch.tensor(IMAGENET_MEAN),
            std=torch.tensor(IMAGENET_STD),
        ),
    ).to("cuda")

    model = FaceModel().to("cuda")
    cost_fn = TripletLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        T_max=EPOCHS,
        eta_min=1e-6,
        optimizer=optimizer,
    )
    min_cost = float("inf")
    try:
        for epoch in range(EPOCHS):
            model.train()
            total_train_cost = torch.tensor(0.0, device="cuda")
            for anchor, positive, negative in train_loader:
                anchor = aug(anchor.to("cuda"))
                positive = aug(positive.to("cuda"))
                negative = aug(negative.to("cuda"))

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    anchor_embedding = model(anchor)
                    positive_embedding = model(positive)
                    negative_embedding = model(negative)

                cost = cost_fn(anchor_embedding, positive_embedding, negative_embedding)

                optimizer.zero_grad()
                cost.backward()
                optimizer.step()
                total_train_cost += cost.detach()
            scheduler.step()

            model.eval()
            total_dev_cost = torch.tensor(0.0, device="cuda")
            with torch.no_grad():
                for anchor, positive, negative in dev_loader:
                    anchor = anchor.to("cuda")
                    positive = positive.to("cuda")
                    negative = negative.to("cuda")

                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        anchor_embedding = model(anchor)
                        positive_embedding = model(positive)
                        negative_embedding = model(negative)

                    cost = cost_fn(anchor_embedding, positive_embedding, negative_embedding)
                    total_dev_cost += cost.detach()

            avg_train = total_train_cost.item() / len(train_loader)
            avg_dev = total_dev_cost.item() / len(dev_loader)
            if avg_dev < min_cost:
                min_cost = avg_dev
                torch.save(model.state_dict(), "face_model.pth")
            print(f"Epoch {epoch}: Train cost {avg_train:.4f}, Dev cost {avg_dev:.4f}")
    except KeyboardInterrupt:
        print("Training interrupted")