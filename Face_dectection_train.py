import os
import cv2
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import ConcatDataset

# =========================
# CONFIG
# =========================
IMAGE_SIZE = 640
BATCH_SIZE = 8
EPOCHS = 10
LR = 1e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.backends.cudnn.benchmark = True

# =========================
# LETTERBOX
# =========================
def letterbox(image, target_size=IMAGE_SIZE):
    h, w = image.shape[:2]
    scale = min(target_size / w, target_size / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h))
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)

    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2

    canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
    return canvas, scale, pad_x, pad_y


# =========================
# MULTI-SCALE ANCHORS
# =========================
def generate_anchors():
    anchors = []

    scales = {
        80: [8, 16, 24],     # P3 (small faces)
        40: [32, 48, 64],    # P4
        20: [64, 96, 128],   # P5
    }

    for feature_size, sizes in scales.items():
        stride = IMAGE_SIZE // feature_size

        for y in range(feature_size):
            for x in range(feature_size):
                cx = (x + 0.5) * stride
                cy = (y + 0.5) * stride

                for s in sizes:
                    anchors.append([cx, cy, s, s])

    return torch.tensor(anchors, dtype=torch.float32)


# =========================
# BOX UTILS
# =========================
def cxcy_to_xyxy(boxes):
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    return torch.stack([x1, y1, x2, y2], dim=1)


def compute_iou(boxes1, boxes2):
    N = boxes1.size(0)
    M = boxes2.size(0)

    boxes1 = boxes1.unsqueeze(1).expand(N, M, 4)
    boxes2 = boxes2.unsqueeze(0).expand(N, M, 4)

    x1 = torch.max(boxes1[..., 0], boxes2[..., 0])
    y1 = torch.max(boxes1[..., 1], boxes2[..., 1])
    x2 = torch.min(boxes1[..., 2], boxes2[..., 2])
    y2 = torch.min(boxes1[..., 3], boxes2[..., 3])

    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

    area1 = (boxes1[..., 2] - boxes1[..., 0]) * \
            (boxes1[..., 3] - boxes1[..., 1])
    area2 = (boxes2[..., 2] - boxes2[..., 0]) * \
            (boxes2[..., 3] - boxes2[..., 1])

    union = area1 + area2 - inter
    return inter / union


# =========================
# ENCODE / DECODE
# =========================
def encode_box(anchor, gt):
    tx = (gt[:,0] - anchor[:,0]) / anchor[:,2]
    ty = (gt[:,1] - anchor[:,1]) / anchor[:,3]
    tw = torch.log(gt[:,2] / anchor[:,2])
    th = torch.log(gt[:,3] / anchor[:,3])
    return torch.stack([tx, ty, tw, th], dim=1)


def decode_boxes(anchors, preds):
    cx = preds[:,0] * anchors[:,2] + anchors[:,0]
    cy = preds[:,1] * anchors[:,3] + anchors[:,1]
    w = torch.exp(preds[:,2]) * anchors[:,2]
    h = torch.exp(preds[:,3]) * anchors[:,3]

    x1 = cx - w/2
    y1 = cy - h/2
    x2 = cx + w/2
    y2 = cy + h/2

    return torch.stack([x1,y1,x2,y2], dim=1)


# =========================
# TARGET BUILDER
# =========================
def build_targets(anchors, gt_boxes):
    num_anchors = anchors.size(0)
    targets = torch.zeros((num_anchors,5), device=DEVICE)

    if gt_boxes.size(0) == 0:
        return targets

    anchors_xyxy = cxcy_to_xyxy(anchors)
    gt_xyxy = cxcy_to_xyxy(gt_boxes)

    ious = compute_iou(anchors_xyxy, gt_xyxy)

    best_gt_idx = torch.argmax(ious, dim=1)
    best_ious = torch.max(ious, dim=1).values
    best_anchor_per_gt = torch.argmax(ious, dim=0)

    pos_mask = best_ious > 0.4
    pos_mask[best_anchor_per_gt] = True

    targets[pos_mask,4] = 1

    pos_idx = torch.where(pos_mask)[0]
    matched_gt = gt_boxes[best_gt_idx[pos_idx]]

    encoded = encode_box(
        anchors[pos_idx].to(DEVICE),
        matched_gt
    )

    targets[pos_idx,:4] = encoded

    return targets


# =========================
# MODEL
# =========================
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, stride, 1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)


class MultiScaleFaceDetector(nn.Module):
    def __init__(self):
        super().__init__()

        # -------- Backbone --------
        self.l1 = ConvBlock(3, 32, 2)
        self.l2 = ConvBlock(32, 64, 2)

        self.l3 = nn.Sequential(
            ConvBlock(64, 128, 2),
            ConvBlock(128, 128)
        )  # P3 base

        self.l4 = nn.Sequential(
            ConvBlock(128, 256, 2),
            ConvBlock(256, 256)
        )  # P4 base

        self.l5 = nn.Sequential(
            ConvBlock(256, 512, 2),
            ConvBlock(512, 512)
        )  # P5 base

        # -------- Lateral layers (for FPN) --------
        self.lat5 = nn.Conv2d(512, 256, 1)
        self.lat4 = nn.Conv2d(256, 256, 1)
        self.lat3 = nn.Conv2d(128, 256, 1)

        # -------- Output smoothing layers --------
        self.smooth5 = ConvBlock(256, 256)
        self.smooth4 = ConvBlock(256, 256)
        self.smooth3 = ConvBlock(256, 256)

        # -------- Detection heads --------
        self.head3 = nn.Conv2d(256, 3 * 5, 1)
        self.head4 = nn.Conv2d(256, 3 * 5, 1)
        self.head5 = nn.Conv2d(256, 3 * 5, 1)

    def forward(self, x):
        # Backbone
        x = self.l1(x)
        x = self.l2(x)

        c3 = self.l3(x)  # 80x80 (if 640 input)
        c4 = self.l4(c3) # 40x40
        c5 = self.l5(c4) # 20x20

        # -------- Top-down FPN --------
        p5 = self.lat5(c5)

        p4 = self.lat4(c4) + F.interpolate(p5, scale_factor=2, mode="nearest")
        p3 = self.lat3(c3) + F.interpolate(p4, scale_factor=2, mode="nearest")

        # Smooth
        p5 = self.smooth5(p5)
        p4 = self.smooth4(p4)
        p3 = self.smooth3(p3)

        # Detection
        out3 = self.head3(p3)
        out4 = self.head4(p4)
        out5 = self.head5(p5)

        return out3, out4, out5


# =========================
# LOSS
# =========================
def detection_loss(preds, targets):
    """
    preds:   [B, N, 5]
    targets: [B, N, 5]
    """

    box_preds = preds[:, :, :4]
    conf_preds = preds[:, :, 4]

    box_targets = targets[:, :, :4]
    conf_targets = targets[:, :, 4]

    pos_mask = conf_targets > 0
    num_pos = pos_mask.sum()

    # ----------------------------
    # BOX LOSS (only positives)
    # ----------------------------
    if num_pos > 0:
        box_loss = F.smooth_l1_loss(
            box_preds[pos_mask],
            box_targets[pos_mask],
            reduction="sum"
        )
    else:
        box_loss = torch.tensor(0.0, device=preds.device)

    # ----------------------------
    # FOCAL LOSS FOR CONFIDENCE
    # ----------------------------
    prob = torch.sigmoid(conf_preds)

    alpha = 0.6
    gamma = 1.5

    pt = prob * conf_targets + (1 - prob) * (1 - conf_targets)
    alpha_factor = alpha * conf_targets + (1 - alpha) * (1 - conf_targets)
    focal_weight = alpha_factor * (1 - pt) ** gamma

    bce = F.binary_cross_entropy_with_logits(
        conf_preds,
        conf_targets,
        reduction="none"
    )

    conf_loss_all = focal_weight * bce

    # ----------------------------
    # HARD NEGATIVE MINING
    # ----------------------------
    neg_mask = conf_targets == 0
    neg_loss = conf_loss_all[neg_mask]

    if num_pos == 0:
        num_neg = min(1000, neg_loss.size(0))
    else:
        num_neg = min(3 * num_pos, neg_loss.size(0))

    if num_neg > 0:
        neg_loss_sorted, _ = torch.sort(neg_loss, descending=True)
        neg_loss = neg_loss_sorted[:num_neg]
        conf_loss = conf_loss_all[pos_mask].sum() + neg_loss.sum()
    else:
        conf_loss = conf_loss_all[pos_mask].sum()

    # ----------------------------
    # NORMALIZATION
    # ----------------------------
    if num_pos > 0:
        total_loss = (box_loss + conf_loss) / num_pos
    else:
        total_loss = conf_loss

    return total_loss

# =========================
# DATASET (subset mode)
# =========================
class WiderDataset(Dataset):
    def __init__(self, annotation_file, image_root, anchors, max_samples=12800):
        self.image_root = image_root
        self.anchors = anchors

        with open(annotation_file, "r") as f:
            lines = [line.strip() for line in f if line.strip() != ""]

        self.samples = []
        i = 0

        while i < len(lines):

            img_path = lines[i]
            i += 1

            if i >= len(lines):
                break

            # Next line should be number of faces
            try:
                num_faces = int(lines[i])
            except ValueError:
                # If not an int, skip and continue safely
                continue

            i += 1

            boxes = []

            for _ in range(num_faces):

                if i >= len(lines):
                    break

                values = list(map(int, lines[i].split()))
                i += 1

                x, y, w, h = values[:4]

                # Skip tiny faces (stability)
                if w < 4 or h < 4:
                    continue

                boxes.append([x, y, w, h])

            self.samples.append((img_path, boxes))

        self.samples = self.samples[:max_samples]

        print("Total samples loaded:", len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, boxes = self.samples[idx]

        full_path = os.path.join(self.image_root, img_path)
        img = cv2.imread(full_path)

        if img is None:
            raise ValueError(f"Image not found: {full_path}")

        img, scale, pad_x, pad_y = letterbox(img, IMAGE_SIZE)

        gt = []

        for x, y, w, h in boxes:
            x = x * scale + pad_x
            y = y * scale + pad_y
            w = w * scale
            h = h * scale

            gt.append([x + w / 2, y + h / 2, w, h])

        if len(gt) > 0:
            gt = torch.tensor(gt, dtype=torch.float32, device=DEVICE)
        else:
            gt = torch.zeros((0, 4), dtype=torch.float32, device=DEVICE)

        targets = build_targets(self.anchors, gt)

        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        return img, targets

#====================
class NonFaceDataset(Dataset):
    def __init__(self, image_root, anchors):
        self.image_root = image_root
        self.anchors = anchors
        self.images = os.listdir(image_root)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_root, self.images[idx])
        img = cv2.imread(img_path)

        img, scale, pad_x, pad_y = letterbox(img, IMAGE_SIZE)

        gt = torch.zeros((0,4), dtype=torch.float32, device=DEVICE)

        targets = build_targets(self.anchors, gt)

        img = torch.from_numpy(img).permute(2,0,1).float() / 255.0

        return img, targets

# =========================
# TRAIN
# =========================
def train(resume=True):
    anchors = generate_anchors().to(DEVICE)

    face_dataset = WiderDataset(
        "wider_face_train_bbx_gt.txt",
        "WIDER_train/images",
        anchors,
        max_samples=12800
    )

    nonface_dataset = NonFaceDataset(
        "non_face_images",
        anchors
    )

    combined_dataset = ConcatDataset([
        face_dataset,
        nonface_dataset,
        nonface_dataset
    ])

    loader = DataLoader(
        combined_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    model = MultiScaleFaceDetector().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    start_epoch = 0

    # =========================
    # RESUME FROM CHECKPOINT
    # =========================
    if resume and os.path.exists("checkpoint.pth"):
        print("Loading checkpoint...")
        checkpoint = torch.load("checkpoint.pth", map_location=DEVICE)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        total_loss=0

        for imgs, targets in loader:
            imgs = imgs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            out3,out4,out5 = model(imgs)

            B = imgs.size(0)

            p3 = out3.permute(0,2,3,1).reshape(B,-1,5)
            p4 = out4.permute(0,2,3,1).reshape(B,-1,5)
            p5 = out5.permute(0,2,3,1).reshape(B,-1,5)

            preds = torch.cat([p3,p4,p5], dim=1)

            loss = detection_loss(preds, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1} | Loss {total_loss/len(loader):.4f}")
        scheduler.step()
        torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss,
                'scheduler_state_dict': scheduler.state_dict(),
            }, "checkpoint.pth")


if __name__ == "__main__":
    train()
