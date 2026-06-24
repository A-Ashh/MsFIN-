"""
Feature Extractor
-----------------
Extracts frame-level and object-level features from video frames
using pre-trained VGG16 and Faster R-CNN.

This mirrors the exact feature extraction used in the MsFIN paper.
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.ops import roi_align
from PIL import Image
import numpy as np
import cv2


# ─────────────────────────────────────────────
# Image pre-processing
# ─────────────────────────────────────────────
FRAME_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
])


class FeatureExtractor(nn.Module):
    """
    Extracts:
      - frame_feat  : (d,)       1D global scene feature from VGG16 fc7
      - obj_feats   : (N, d)     Per-object features (RoI crop → VGG16)
    """

    def __init__(
        self,
        n_objects:    int   = 19,     # max objects to keep per frame
        feat_dim:     int   = 4096,   # VGG16 fc6 output dim
        score_thresh: float = 0.3,    # detector confidence threshold
        device:       str   = "cpu",
    ):
        super().__init__()
        self.n_objects    = n_objects
        self.feat_dim     = feat_dim
        self.score_thresh = score_thresh
        self.device       = torch.device(device)

        # ── VGG16 for feature extraction ──────────────────────────
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        # Use features up to fc6 (relu) → 4096-d
        self.vgg_features = vgg.features.to(self.device).eval()
        self.vgg_avgpool  = vgg.avgpool.to(self.device).eval()
        # fc layers: classifier[0]=fc6, classifier[1]=relu, [2]=drop
        self.vgg_fc       = nn.Sequential(
            vgg.classifier[0],   # Linear(25088, 4096)
            vgg.classifier[1],   # ReLU
        ).to(self.device).eval()

        # ── Faster R-CNN for object detection ─────────────────────
        self.detector = fasterrcnn_resnet50_fpn(
            weights="DEFAULT"
        ).to(self.device).eval()

        # Freeze all weights — inference only
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def _vgg_embed(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """
        img_tensor : (B, 3, 224, 224)
        returns    : (B, 4096)
        """
        x = self.vgg_features(img_tensor)
        x = self.vgg_avgpool(x)
        x = x.flatten(1)
        x = self.vgg_fc(x)
        return x

    @torch.no_grad()
    def _detect_objects(self, img_tensor: torch.Tensor):
        """
        img_tensor : (3, H, W)  values in [0,1]
        returns boxes (M, 4), scores (M,)
        """
        predictions = self.detector([img_tensor])
        boxes  = predictions[0]["boxes"]
        scores = predictions[0]["scores"]
        keep   = scores >= self.score_thresh
        return boxes[keep], scores[keep]

    @torch.no_grad()
    def extract_frame(self, pil_image: Image.Image):
        """
        Given a single PIL image:
        Returns:
          frame_feat : (4096,)
          obj_feats  : (n_objects, 4096)  — zero-padded if < n_objects detected
        """
        # ── Frame-level feature ───────────────────────────────────
        img_t = FRAME_TRANSFORM(pil_image).unsqueeze(0).to(self.device)
        frame_feat = self._vgg_embed(img_t).squeeze(0)        # (4096,)

        # ── Object detection ──────────────────────────────────────
        # Detector expects [0,1] float tensor
        det_t = T.ToTensor()(pil_image).to(self.device)
        W, H  = pil_image.size

        boxes, scores = self._detect_objects(det_t)

        # Keep top-K by score
        if len(boxes) > self.n_objects:
            topk   = scores.topk(self.n_objects).indices
            boxes  = boxes[topk]
            scores = scores[topk]

        # ── Per-object feature via crop + VGG ─────────────────────
        obj_feats = torch.zeros(self.n_objects, self.feat_dim, device=self.device)

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box.int().tolist()
            # Clamp to image size
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            crop = pil_image.crop((x1, y1, x2, y2))
            crop_t = FRAME_TRANSFORM(crop).unsqueeze(0).to(self.device)
            obj_feats[i] = self._vgg_embed(crop_t).squeeze(0)

        return frame_feat.cpu(), obj_feats.cpu()

    @torch.no_grad()
    def extract_video(self, video_path: str, max_frames: int = 150):
        """
        Extract features from every frame of a video.

        Returns:
          frame_feats : (T, 4096)
          obj_feats   : (T, n_objects, 4096)
          T           : number of frames processed
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total = min(total, max_frames)

        frame_feats = []
        obj_feats   = []

        for i in range(total):
            ret, frame = cap.read()
            if not ret:
                break

            # OpenCV → PIL (RGB)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img   = Image.fromarray(frame_rgb)

            ff, of = self.extract_frame(pil_img)
            frame_feats.append(ff)
            obj_feats.append(of)

            if (i + 1) % 10 == 0:
                print(f"  Extracted {i+1}/{total} frames...")

        cap.release()

        frame_feats = torch.stack(frame_feats)               # (T, 4096)
        obj_feats   = torch.stack(obj_feats)                 # (T, N, 4096)

        return frame_feats, obj_feats


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from PIL import Image
    import numpy as np

    # Create a dummy random image
    dummy = Image.fromarray(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8))
    extractor = FeatureExtractor(device="cpu")
    ff, of = extractor.extract_frame(dummy)
    print(f"Frame feat : {ff.shape}")    # (4096,)
    print(f"Obj feats  : {of.shape}")   # (19, 4096)
