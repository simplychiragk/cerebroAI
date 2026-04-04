import os, random
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

DATA_DIR   = "preprocessed_mri"
BIN_CKPT   = "checkpoints_final_binary/best.pt"
MULTI_CKPT = "checkpoints_final_multiclass/best.pt"
SEED       = 200
N_SLICES   = 10
THRESHOLD  = 0.55
LABEL_MAP  = {"CN": 0, "MCI": 1, "AD": 2}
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

class MultiModelFlat(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = efficientnet_b0(weights=None)
        in_f = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(in_f, 3)
        )
    def forward(self, x): return self.backbone(x)

bin_model = BinaryModel().to(DEVICE)
ck = torch.load(BIN_CKPT, map_location=DEVICE, weights_only=False)
bin_model.load_state_dict(ck["model_state_dict"])
bin_model.eval()

mul_model = MultiModelFlat().to(DEVICE)
ck2 = torch.load(MULTI_CKPT, map_location=DEVICE, weights_only=False)
mul_model.load_state_dict(ck2.get("model_state_dict", ck2))
mul_model.eval()

print(f"Binary   — Epoch {ck['epoch']}  Val BalAcc: {ck['bal_acc']*100:.1f}%")
print(f"Multiclass — Epoch {ck2.get('epoch','?')}  Val BalAcc: {float(ck2.get('bal_acc', ck2.get('val_bal_acc',0)))*100:.1f}%")

random.seed(SEED)
all_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith(".npz")])
random.shuffle(all_files)
test_files = all_files[int(0.85*len(all_files)):]
cn  = sum(1 for f in test_files if f.endswith("_CN.npz"))
mci = sum(1 for f in test_files if f.endswith("_MCI.npz"))
ad  = sum(1 for f in test_files if f.endswith("_AD.npz"))
print(f"\nTest subjects: {len(test_files)} (CN:{cn} MCI:{mci} AD:{ad})\n")

def infer(model, vol):
    d = vol.shape[2]
    hipp_ax  = int(d * 0.40)
    hipp_cor = int(d * 0.45)
    hipp_sag = int(d * 0.50)
    ax_idxs  = np.clip(np.linspace(hipp_ax-5,  hipp_ax+5,  N_SLICES, dtype=int), 0, d-1)
    cor_idxs = np.clip(np.linspace(hipp_cor-5, hipp_cor+5, N_SLICES, dtype=int), 0, d-1)
    sag_idxs = np.clip(np.linspace(hipp_sag-5, hipp_sag+5, N_SLICES, dtype=int), 0, d-1)
    probs = []
    with torch.no_grad():
        for plane, idxs in [('ax', ax_idxs), ('cor', cor_idxs), ('sag', sag_idxs)]:
            for i in idxs:
                if plane == 'ax':    s = vol[:, :, int(i)].astype(np.float32)
                elif plane == 'cor': s = vol[:, int(i), :].astype(np.float32)
                else:                s = vol[int(i), :, :].astype(np.float32)
                for flip in [False, True]:
                    sx = s[:, ::-1].copy() if flip else s.copy()
                    t = torch.tensor(sx).unsqueeze(0).repeat(3,1,1)
                    t = nn.functional.interpolate(t.unsqueeze(0),(224,224),mode='bilinear',align_corners=False).squeeze(0)
                    t = (t - t.mean()) / (t.std() + 1e-8)
                    out = torch.softmax(model(t.unsqueeze(0).to(DEVICE)), dim=1).cpu().numpy()
                    probs.append(out)
    return np.mean(probs, axis=0)[0]

preds_all, labels_all = [], []
for f in test_files:
    data = np.load(os.path.join(DATA_DIR, f))
    label_str = data["label"].item()
    if label_str not in LABEL_MAP: continue
    vol = data["mri"]
    bin_p = infer(bin_model, vol)
    mul_p = infer(mul_model, vol)
    if bin_p[1] >= THRESHOLD:
        pred = 2
    elif bin_p[0] >= THRESHOLD:
        pred = 0
    else:
        pred = int(np.argmax(mul_p))
    preds_all.append(pred)
    labels_all.append(LABEL_MAP[label_str])

bal_acc = balanced_accuracy_score(labels_all, preds_all)
cm = confusion_matrix(labels_all, preds_all)
cn_rec  = cm[0,0] / (cm[0].sum() + 1e-8) * 100
mci_rec = cm[1,1] / (cm[1].sum() + 1e-8) * 100
ad_rec  = cm[2,2] / (cm[2].sum() + 1e-8) * 100

print(f"Ensemble Test Balanced Accuracy: {bal_acc*100:.2f}%")
print(f"CN Recall:  {cn_rec:.1f}%")
print(f"MCI Recall: {mci_rec:.1f}%")
print(f"AD Recall:  {ad_rec:.1f}%")
print(f"Confusion Matrix (CN/MCI/AD):\n{cm}")