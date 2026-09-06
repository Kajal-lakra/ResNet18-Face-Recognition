import os
import random
from collections import defaultdict
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from PIL import Image


# =============================
# CONFIG
# =============================

DATASET_PATH = "VGGface2"
CHECKPOINT_PATH = "resnet18_arcface_300k.pth"

IMAGE_SIZE = 128
BATCH_SIZE = 256
STEPS_PER_EPOCH = 1200
EPOCHS = 120

EMBEDDING_DIM =512
ARCFACE_SCALE = 64.0
ARCFACE_MARGIN = 0.35

LR = 0.05                  
WEIGHT_DECAY = 1e-4
MOMENTUM = 0.9

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# DATASET
# =============================

class FaceDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        identities = sorted(os.listdir(root))
        identities = [i for i in identities if os.path.isdir(os.path.join(root, i))]

        self.label_map = {name: idx for idx, name in enumerate(identities)}

        for name in identities:
            folder = os.path.join(root, name)
            for file in os.listdir(folder):
                if file.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.samples.append(
                        (os.path.join(folder, file), self.label_map[name])
                    )

            self.transform = T.Compose([
                T.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
                T.RandomGrayscale(p=0.1),
                T.ToTensor(),
                T.Normalize([0.5]*3, [0.5]*3)
            ])

    def __len__(self):
        return len(self.samples)
    

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        img = Image.open(path).convert("RGB")
        img = self.transform(img)

        return img, label

# =============================
# RESNET18 BACKBONE 
# =============================
# =============================
# BASIC RESIDUAL BLOCK
# =============================

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # First conv
        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride,
            padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        # Second conv
        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Downsample (for skip connection when shape changes)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = F.relu(out, inplace=True)

        return out


# =============================
#RESNET-18
# =============================

class ResNet18(nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()

        self.in_channels = 64

        # Initial conv layer
        self.conv1 = nn.Conv2d(
            3, 64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )

        # Residual layers
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        # Final pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.dropout = nn.Dropout(p=0.2)

        # Embedding head
        self.fc = nn.Linear(512, embedding_dim)

    def _make_layer(self, out_channels, blocks, stride):
        layers = []

        # First block may downsample
        layers.append(BasicBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels

        # Remaining blocks
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)
        x = self.maxpool(x)

        # Residual stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Pooling
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        # Embedding head
        x = self.fc(x)
#        print("Pre-norm std:", x.std().item())

        return x

# =============================
# ARCFACE
# =============================

class ArcFace(nn.Module):
    def __init__(self, embedding_dim, num_classes, s=30.0, m=0.35):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings, labels):
        cosine = F.linear(
            F.normalize(embeddings),
            F.normalize(self.weight)
        ).clamp(-1 + 1e-7, 1 - 1e-7)

        theta = torch.acos(cosine)
        target = torch.cos(theta + self.m)

        one_hot = F.one_hot(labels, num_classes=self.weight.size(0)).float()
        logits = cosine * (1 - one_hot) + target * one_hot

        return logits * self.s

# =============================
# TRAIN
# =============================

def train():

    dataset = FaceDataset(DATASET_PATH)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )

    model = ResNet18(EMBEDDING_DIM).to(device)
    arcface = ArcFace(
        EMBEDDING_DIM,
        len(dataset.label_map),
        ARCFACE_SCALE,
        ARCFACE_MARGIN
    ).to(device)

    optimizer = torch.optim.SGD(
        list(model.parameters()) + list(arcface.parameters()),
        lr=LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY
    )

    warmup_epochs = 5

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            return 1.0

    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS - warmup_epochs)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 0

    # =============================
    # RESUME
    # =============================

    if os.path.exists(CHECKPOINT_PATH):
        print("Resuming from checkpoint...")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(ckpt["model"])
        arcface.load_state_dict(ckpt["arcface"])
        optimizer.load_state_dict(ckpt["optimizer"])
        cosine_scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed at epoch {start_epoch}")

    # =============================
    # LOOP
    # =============================

    for epoch in range(start_epoch, EPOCHS):

        model.train()
        arcface.train()
        total_loss = 0

        loader_iter = iter(loader)


        for step in range(STEPS_PER_EPOCH):

            start_time = time.time()


            try:
                imgs, labels = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                imgs, labels = next(loader_iter)

            imgs = imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            embeddings = model(imgs)
            logits = arcface(embeddings, labels)
            loss = criterion(logits, labels)
#            with torch.no_grad():
#               print("Embedding mean:", embeddings.mean().item())
#                print("Embedding std:", embeddings.std().item())

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Manual fragmentation cleanup
            if step % 50 == 0:
                torch.cuda.empty_cache()

            step_time = time.time() - start_time

            if step % 50 == 0:
                print(f"Step {step} | {step_time:.3f} sec")

        if epoch < warmup_epochs:
            warmup_scheduler.step()
        else:
            cosine_scheduler.step()

        avg_loss = total_loss / STEPS_PER_EPOCH
        print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f}")

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "arcface": arcface.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": cosine_scheduler.state_dict()
        }, CHECKPOINT_PATH)

    print("Training complete.")


if __name__ == "__main__":
    train()
