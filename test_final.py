import os, random
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

DATA_DIR   = "preprocessed_mri"
SEED       = 1
N_SLICES   = 10
LABEL_MAP  = {"CN": 0, "AD": 1}
DEVICE     = torch.device("cuda")

class BinaryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = efficientnet_b0(weights=None)
        in_f = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(in_f, 128),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 2)
        )
    def forward(self, x): return self.backbone(x)

# same split as training
random.seed(SEED)
all_files  = sorted([f for f in os.listdir(DATA_DIR) if f.endswith("_CN.npz") or f.endswith("_AD.npz")])
random.shuffle(all_files)
n          = len(all_files)
test_files = all_files[int(0.85*n):]  # same 15 subjects model never saw
print(f"Test subjects: {len(test_files)}")
cn = sum(1 for f in test_files if f.endswith("_CN.npz"))
ad = sum(1 for f in test_files if f.endswith("_AD.npz"))
print(f"CN: {cn}  AD: {ad}")

model = BinaryModel().to(DEVICE)
ck    = torch.load("checkpoints_final_binary/best.pt", map_location=DEVICE, weights_only=False)
model.load_state_dict(ck["model_state_dict"])
model.eval()
print(f"Loaded epoch {ck['epoch']}, val_bal_acc={ck['bal_acc']*100:.1f}%\n")

preds_all, labels_all = [], []
with torch.no_grad():
    for f in test_files:
        data      = np.load(os.path.join(DATA_DIR, f))
        label_str = data["label"].item()
        if label_str not in LABEL_MAP: continue
        vol = data["mri"]
        d   = vol.shape[2]

        hipp_ax  = int(d * 0.40)
        hipp_cor = int(d * 0.45)
        hipp_sag = int(d * 0.50)
        ax_idxs  = np.clip(np.linspace(hipp_ax-5,  hipp_ax+5,  N_SLICES, dtype=int), 0, d-1)
        cor_idxs = np.clip(np.linspace(hipp_cor-5, hipp_cor+5, N_SLICES, dtype=int), 0, d-1)
        sag_idxs = np.clip(np.linspace(hipp_sag-5, hipp_sag+5, N_SLICES, dtype=int), 0, d-1)

        probs = []
        for plane, idxs in [('ax', ax_idxs), ('cor', cor_idxs), ('sag', sag_idxs)]:
            for i in idxs:
                if plane == 'ax':  s = vol[:, :, int(i)].astype(np.float32)
                elif plane == 'cor': s = vol[:, int(i), :].astype(np.float32)
                else:              s = vol[int(i), :, :].astype(np.float32)
                t = torch.tensor(s.copy()).unsqueeze(0).repeat(3,1,1)
                t = nn.functional.interpolate(t.unsqueeze(0),(224,224),mode='bilinear',align_corners=False).squeeze(0)
                t = (t - t.mean()) / (t.std() + 1e-8)
                out = torch.softmax(model(t.unsqueeze(0).to(DEVICE)), dim=1).cpu().numpy()
                probs.append(out)
                # TTA flip
                s_f = s[:, ::-1].copy()
                t_f = torch.tensor(s_f).unsqueeze(0).repeat(3,1,1)
                t_f = nn.functional.interpolate(t_f.unsqueeze(0),(224,224),mode='bilinear',align_corners=False).squeeze(0)
                t_f = (t_f - t_f.mean()) / (t_f.std() + 1e-8)
                out_f = torch.softmax(model(t_f.unsqueeze(0).to(DEVICE)), dim=1).cpu().numpy()
                probs.append(out_f)

        avg = np.mean(probs, axis=0)[0]
        preds_all.append(avg)
        labels_all.append(LABEL_MAP[label_str])

hard    = np.argmax(preds_all, axis=1)
bal_acc = balanced_accuracy_score(labels_all, hard)
cm      = confusion_matrix(labels_all, hard)
cn_rec  = cm[0,0] / (cm[0,0] + cm[0,1] + 1e-8) * 100
ad_rec  = cm[1,1] / (cm[1,0] + cm[1,1] + 1e-8) * 100

print(f"Test Balanced Accuracy: {bal_acc*100:.2f}%")
print(f"CN Recall: {cn_rec:.1f}%  AD Recall: {ad_rec:.1f}%")
print(f"Confusion Matrix:\n{cm}")