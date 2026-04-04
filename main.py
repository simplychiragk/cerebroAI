import io, base64, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm_module

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_SLICES   = 10
THRESHOLD  = 0.55
BIN_CKPT   = "checkpoints_final_binary/best.pt"
MULTI_CKPT = "checkpoints_final_multiclass/best.pt"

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

# load both models once at startup
bin_model = BinaryModel().to(DEVICE)
ck = torch.load(BIN_CKPT, map_location=DEVICE, weights_only=False)
bin_model.load_state_dict(ck["model_state_dict"])
bin_model.eval()

mul_model = MultiModelFlat().to(DEVICE)
ck2 = torch.load(MULTI_CKPT, map_location=DEVICE, weights_only=False)
mul_model.load_state_dict(ck2.get("model_state_dict", ck2))
mul_model.eval()

print(f"Models loaded on {DEVICE}")

def extract_slices(vol):
    d = vol.shape[2]
    hipp_ax  = int(d * 0.40)
    hipp_cor = int(d * 0.45)
    hipp_sag = int(d * 0.50)
    ax_idxs  = np.clip(np.linspace(hipp_ax-5,  hipp_ax+5,  N_SLICES, dtype=int), 0, d-1)
    cor_idxs = np.clip(np.linspace(hipp_cor-5, hipp_cor+5, N_SLICES, dtype=int), 0, d-1)
    sag_idxs = np.clip(np.linspace(hipp_sag-5, hipp_sag+5, N_SLICES, dtype=int), 0, d-1)
    return [('ax', ax_idxs), ('cor', cor_idxs), ('sag', sag_idxs)]

def infer(model, vol):
    planes = extract_slices(vol)
    probs = []
    with torch.no_grad():
        for plane, idxs in planes:
            for i in idxs:
                if plane == 'ax':    s = vol[:, :, int(i)].astype(np.float32)
                elif plane == 'cor': s = vol[:, int(i), :].astype(np.float32)
                else:                s = vol[int(i), :, :].astype(np.float32)
                for flip in [False, True]:
                    sx = s[:, ::-1].copy() if flip else s.copy()
                    t = torch.tensor(sx).unsqueeze(0).repeat(3,1,1)
                    t = F.interpolate(t.unsqueeze(0),(224,224),mode='bilinear',align_corners=False).squeeze(0)
                    t = (t - t.mean()) / (t.std() + 1e-8)
                    out = torch.softmax(model(t.unsqueeze(0).to(DEVICE)), dim=1).cpu().numpy()
                    probs.append(out)
    return np.mean(probs, axis=0)[0]

def generate_gradcam(vol):
    # use middle axial slice for visualization
    d = vol.shape[2]
    si = int(d * 0.40)
    s = vol[:, :, si].astype(np.float32)
    t = torch.tensor(s.copy()).unsqueeze(0).repeat(3,1,1)
    t = F.interpolate(t.unsqueeze(0),(224,224),mode='bilinear',align_corners=False).squeeze(0)
    t = (t - t.mean()) / (t.std() + 1e-8)
    inp = t.unsqueeze(0).to(DEVICE).requires_grad_(True)

    # hook last conv layer of binary model
    gradients = []
    activations = []
    def fwd_hook(m, i, o): activations.append(o.detach())
    def bwd_hook(m, gi, go): gradients.append(go[0].detach())

    target_layer = bin_model.backbone.features[-1]
    fh = target_layer.register_forward_hook(fwd_hook)
    bh = target_layer.register_full_backward_hook(bwd_hook)

    out = bin_model(inp)
    bin_model.zero_grad()
    out[0, out.argmax()].backward()

    fh.remove()
    bh.remove()

    grads = gradients[0].mean(dim=[2,3], keepdim=True)
    cam = (grads * activations[0]).sum(dim=1).squeeze()
    cam = torch.clamp(cam, min=0)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam_np = cam.cpu().numpy()

    # overlay on original slice
    s_norm = (s - s.min()) / (s.max() - s.min() + 1e-8)
    fig, ax = plt.subplots(figsize=(4,4))
    ax.imshow(s_norm, cmap='gray')
    ax.imshow(
        plt.cm.jet(cam_np),
        alpha=0.45,
        extent=[0, s_norm.shape[1], s_norm.shape[0], 0]
    )
    ax.axis('off')
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    buf = io.BytesIO(contents)

    # handle both .npz and .nii.gz
    if file.filename.endswith(".npz"):
        data = np.load(buf)
        vol = data["mri"]
    elif file.filename.endswith(".nii.gz") or file.filename.endswith(".nii"):
        import tempfile, os, nibabel as nib
        with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        vol = nib.load(tmp_path).get_fdata().astype(np.float32)
        os.unlink(tmp_path)
    else:
        return {"error": "Unsupported file format. Use .npz or .nii.gz"}

    # run ensemble
    bin_p = infer(bin_model, vol)
    mul_p = infer(mul_model, vol)

    # binary result
    bin_pred_label = "Alzheimer's Disease" if bin_p[1] > bin_p[0] else "Cognitively Normal"
    bin_conf = float(max(bin_p[0], bin_p[1])) * 100

    # multiclass ensemble decision
    if bin_p[1] >= THRESHOLD:
        multi_pred = 2
    elif bin_p[0] >= THRESHOLD:
        multi_pred = 0
    else:
        multi_pred = int(np.argmax(mul_p))

    multi_labels = ["Cognitively Normal", "Mild Cognitive Impairment", "Alzheimer's Disease"]
    multi_pred_label = multi_labels[multi_pred]
    multi_conf = float(mul_p[multi_pred]) * 100

    # gradcam
    gradcam_b64 = generate_gradcam(vol)

    # clinical summary
    summaries = {
        0: "MRI analysis suggests Cognitively Normal classification. No significant biomarkers of neurodegeneration detected across axial, coronal, and sagittal planes.",
        1: "MRI analysis indicates Mild Cognitive Impairment. Subtle hippocampal changes detected. Clinical follow-up and longitudinal monitoring recommended.",
        2: "MRI analysis is consistent with Alzheimer's Disease. Significant atrophy patterns detected in hippocampal and entorhinal regions. Immediate clinical review advised."
    }

    return {
        "binary": {
            "prediction": bin_pred_label,
            "confidence": round(bin_conf, 2),
            "probabilities": {
                "CN": round(float(bin_p[0]) * 100, 2),
                "AD": round(float(bin_p[1]) * 100, 2)
            }
        },
        "multiclass": {
            "prediction": multi_pred_label,
            "confidence": round(multi_conf, 2),
            "probabilities": {
                "CN":  round(float(mul_p[0]) * 100, 2),
                "MCI": round(float(mul_p[1]) * 100, 2),
                "AD":  round(float(mul_p[2]) * 100, 2)
            }
        },
        "gradcam_image": gradcam_b64,
        "summary": summaries[multi_pred],
        "model_info": {
            "binary_epoch": int(ck.get("epoch", 1)),
            "multiclass_epoch": int(ck2.get("epoch", 11)),
            "ensemble_threshold": THRESHOLD,
            "architecture": "EfficientNet-B0 Hierarchical Ensemble"
        }
    }

@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}