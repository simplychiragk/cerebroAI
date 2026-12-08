import os, io, json, csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import nibabel as nib
import scipy.ndimage as ndi
import base64, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# --- Paths (relative to script location) ---
BASE_DIR              = Path(__file__).resolve().parent
BINARY_MODEL_PATH     = str(BASE_DIR / "checkpoints_final_binary" / "best.pt")
MULTICLASS_MODEL_PATH = str(BASE_DIR / "checkpoints_final_multiclass" / "best.pt")
METADATA_CSV_PATH     = str(BASE_DIR / "MRI_metadata.csv")
N_SLICES              = 30
DEVICE                = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load metadata CSV once at startup ---
METADATA = []
try:
    with open(METADATA_CSV_PATH, "r", encoding="utf-8") as f:
        METADATA = list(csv.DictReader(f))
    print(f"Loaded {len(METADATA)} metadata records from MRI_metadata.csv")
except Exception as e:
    print(f"Warning: Could not load metadata CSV: {e}")

# --- Try to import groq for AI summaries ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
groq_client = None
if GROQ_API_KEY:
    try:
        from groq import Groq
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception:
        print("Groq could not be initialized — using fallback summaries")

# --- Model definitions (must match checkpoint architecture) ---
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

class MulticlassModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = efficientnet_b0(weights=None)
        in_f = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(in_f, 256),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 3)
        )
    def forward(self, x): return self.backbone(x)

# --- Load models ---
print(f"Device: {DEVICE}")
print("Loading models...")
binary_model = BinaryModel().to(DEVICE)
ck = torch.load(BINARY_MODEL_PATH, map_location=DEVICE, weights_only=False)
binary_model.load_state_dict(ck["model_state_dict"])
binary_model.eval()
print(f"  Binary loaded — epoch {ck.get('epoch','?')}, val_bal_acc={ck.get('bal_acc',0)*100:.1f}%")

multi_model = MulticlassModel().to(DEVICE)
ck2 = torch.load(MULTICLASS_MODEL_PATH, map_location=DEVICE, weights_only=False)
multi_model.load_state_dict(ck2.get("model_state_dict", ck2))
multi_model.eval()
print(f"  Multiclass loaded — epoch {ck2.get('epoch','?')}, val_bal_acc={ck2.get('bal_acc',0)*100:.1f}%")

# --- FastAPI app ---
app = FastAPI(title="CerebroAI", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Core ML functions ---
def load_volume(file_bytes, filename):
    if filename.endswith(".npz"):
        data = np.load(io.BytesIO(file_bytes))
        return data["mri"].astype(np.float32)
    elif filename.endswith(".nii.gz") or filename.endswith(".nii"):
        fh  = nib.FileHolder(fileobj=io.BytesIO(file_bytes))
        img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
        vol = img.get_fdata().astype(np.float32)
        zoom = [96/s for s in vol.shape[:3]]
        vol  = ndi.zoom(vol, zoom, order=1)
        vol  = (vol - vol.mean()) / (vol.std() + 1e-8)
        return vol
    else:
        raise ValueError(f"Unsupported format: {filename}")

def preprocess_slice(s):
    t = torch.tensor(s.copy()).unsqueeze(0).repeat(3, 1, 1)
    t = F.interpolate(t.unsqueeze(0), (224, 224), mode="bilinear", align_corners=False).squeeze(0)
    t = (t - t.mean()) / (t.std() + 1e-8)
    return t

def run_inference(vol, model, focus=0.40):
    model.eval()
    depth = vol.shape[2]
    hipp  = int(depth * focus)
    idxs  = np.linspace(hipp - 12, hipp + 12, N_SLICES, dtype=int)
    idxs  = np.clip(idxs, 0, depth - 1)
    probs_acc = []
    with torch.no_grad():
        for i in idxs:
            s     = vol[:, :, int(i)].astype(np.float32)
            t     = preprocess_slice(s).unsqueeze(0).to(DEVICE)
            out   = torch.softmax(model(t), dim=1).cpu().numpy()
            probs_acc.append(out)
            s_f   = s[:, ::-1].copy()
            t_f   = preprocess_slice(s_f).unsqueeze(0).to(DEVICE)
            out_f = torch.softmax(model(t_f), dim=1).cpu().numpy()
            probs_acc.append(out_f)
    avg  = np.mean(probs_acc, axis=0)[0]
    pred = int(np.argmax(avg))
    conf = float(avg[pred])
    return pred, conf, avg.tolist()

class GradCAM:
    def __init__(self, model, target_layer):
        self.model       = model
        self.activations = None
        self.gradients   = None
        target_layer.register_forward_hook(self._fwd)
        target_layer.register_full_backward_hook(self._bwd)
    def _fwd(self, m, i, o): self.activations = o.detach()
    def _bwd(self, m, gi, go): self.gradients = go[0].detach()
    def generate(self, x, class_idx):
        self.model.zero_grad()
        out = self.model(x)
        out[0, class_idx].backward()
        w   = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((w * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, (224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

def make_visualization(vol, binary_pred):
    target_layer = binary_model.backbone.features[-1]
    gradcam      = GradCAM(binary_model, target_layer)
    depth = vol.shape[2]
    mid   = int(depth * 0.40)
    s     = vol[:, :, mid].astype(np.float32)
    t     = preprocess_slice(s).unsqueeze(0).to(DEVICE)
    t.requires_grad_(True)
    cam   = gradcam.generate(t, binary_pred)
    planes = [
        ("Axial",    vol[:, :, int(vol.shape[2]*0.40)]),
        ("Coronal",  vol[:, int(vol.shape[1]*0.45), :]),
        ("Sagittal", vol[int(vol.shape[0]*0.50), :, :]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.patch.set_facecolor("#0d0d0d")
    for ax, (title, sl) in zip(axes, planes):
        sl_norm = (sl - sl.min()) / (sl.max() - sl.min() + 1e-8)
        ax.imshow(sl_norm.T, cmap="gray", origin="lower")
        if title == "Axial":
            ax.imshow(cam.T, cmap="jet", alpha=0.38, origin="lower", vmin=0, vmax=1)
        ax.set_title(title, color="white", fontsize=12, pad=6)
        ax.axis("off")
    plt.tight_layout(pad=0.5)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", facecolor="#0d0d0d", dpi=130)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

def generate_summary(bin_pred, bin_conf, multi_pred, multi_conf, multi_probs):
    blabels = ["Cognitively Normal (CN)", "Alzheimer's Disease (AD)"]
    mlabels = ["Cognitively Normal (CN)", "Mild Cognitive Impairment (MCI)", "Alzheimer's Disease (AD)"]
    if groq_client:
        try:
            prompt = (
                "You are a clinical AI assistant specializing in neurology and Alzheimer's disease. "
                "Analyze the following MRI classification results and write a concise professional clinical summary.\n\n"
                "RESULTS:\n"
                f"- Binary Classification (CN vs AD): {blabels[bin_pred]} - confidence {bin_conf*100:.1f}%\n"
                f"- Multiclass Classification (CN/MCI/AD): {mlabels[multi_pred]} - confidence {multi_conf*100:.1f}%\n"
                f"- Full probability: CN={multi_probs[0]*100:.1f}%, MCI={multi_probs[1]*100:.1f}%, AD={multi_probs[2]*100:.1f}%\n\n"
                "Write exactly 4 sentences: "
                "1. State the primary finding. "
                "2. Mention likely affected brain structures. "
                "3. Comment on confidence and clinical certainty. "
                "4. Brief recommendation for next steps. "
                "End with: Note: This analysis is generated by an AI research tool and should not replace clinical diagnosis."
            )
            resp = groq_client.chat.completions.create(
                model="llama3-70b-8192",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=320,
                temperature=0.25
            )
            return resp.choices[0].message.content
        except Exception:
            pass
    # Fallback summary
    return (
        f"The MRI scan has been classified as {blabels[bin_pred]} with {bin_conf*100:.1f}% confidence. "
        f"The multiclass analysis indicates {mlabels[multi_pred]} with {multi_conf*100:.1f}% confidence. "
        f"CN probability: {multi_probs[0]*100:.1f}%, MCI: {multi_probs[1]*100:.1f}%, AD: {multi_probs[2]*100:.1f}%. "
        "Note: This analysis is generated by an AI research tool and should not replace clinical diagnosis."
    )

# --- API Routes ---
@app.get("/", response_class=HTMLResponse)
async def root():
    index_path = BASE_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>CerebroAI — index.html not found</h1>")

@app.get("/styles.css")
async def serve_css():
    css_path = BASE_DIR / "styles.css"
    if css_path.exists():
        from fastapi.responses import Response
        return Response(content=css_path.read_text(encoding="utf-8"), media_type="text/css")
    return Response("", media_type="text/css")

@app.get("/app.js")
async def serve_js():
    js_path = BASE_DIR / "app.js"
    if js_path.exists():
        from fastapi.responses import Response
        return Response(content=js_path.read_text(encoding="utf-8"), media_type="application/javascript")
    return Response("", media_type="application/javascript")

@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}

@app.get("/metadata")
def get_metadata(q: str = ""):
    """Search metadata by ImageID, Subject, or filename pattern."""
    q = q.strip().upper()
    if not q:
        return {"results": [], "total": len(METADATA)}
    matches = []
    for row in METADATA:
        if (q in row.get("ImageID", "").upper() or
            q in row.get("Subject", "").upper() or
            q in row.get("Description", "").upper()):
            matches.append(row)
    return {"results": matches[:10], "total": len(METADATA)}

@app.get("/metadata/all")
def get_all_metadata():
    """Return all metadata entries for dropdown population."""
    subjects = {}
    for row in METADATA:
        sid = row.get("Subject", "")
        if sid and sid not in subjects:
            subjects[sid] = {
                "subject": sid,
                "group": row.get("Group", ""),
                "sex": row.get("Sex", ""),
                "age": row.get("Age", ""),
                "imageId": row.get("ImageID", ""),
            }
    return {"subjects": list(subjects.values()), "total": len(METADATA)}

@app.post("/predict")
async def predict(file: UploadFile = File(...), mode: str = Form("both")):
    try:
        contents = await file.read()
        filename  = file.filename.lower()
        vol = load_volume(contents, filename)

        result = {}

        # Always run binary
        bin_pred, bin_conf, bin_probs = run_inference(vol, binary_model, focus=0.40)
        result["binary"] = {
            "prediction": ["Cognitively Normal", "Alzheimer's Disease"][bin_pred],
            "confidence": round(bin_conf * 100, 1),
            "probabilities": {
                "CN": round(bin_probs[0] * 100, 1),
                "AD": round(bin_probs[1] * 100, 1),
            }
        }

        # Run multiclass if requested
        if mode in ("multiclass", "both"):
            multi_pred, multi_conf, multi_probs = run_inference(vol, multi_model, focus=0.50)
            result["multiclass"] = {
                "prediction": ["Cognitively Normal", "Mild Cognitive Impairment", "Alzheimer's Disease"][multi_pred],
                "confidence": round(multi_conf * 100, 1),
                "probabilities": {
                    "CN":  round(multi_probs[0] * 100, 1),
                    "MCI": round(multi_probs[1] * 100, 1),
                    "AD":  round(multi_probs[2] * 100, 1),
                }
            }
        else:
            multi_pred = bin_pred  # map binary to multi for summary
            multi_conf = bin_conf
            multi_probs = [bin_probs[0], 0.0, bin_probs[1]]  # CN, MCI=0, AD
            result["multiclass"] = {
                "prediction": result["binary"]["prediction"],
                "confidence": result["binary"]["confidence"],
                "probabilities": {
                    "CN": result["binary"]["probabilities"]["CN"],
                    "MCI": 0.0,
                    "AD": result["binary"]["probabilities"]["AD"],
                }
            }

        # GradCAM visualization
        gradcam_b64 = make_visualization(vol, bin_pred)
        result["gradcam_image"] = gradcam_b64

        # Clinical summary
        summary = generate_summary(bin_pred, bin_conf, multi_pred, multi_conf, multi_probs)
        result["summary"] = summary

        result["model_info"] = {
            "binary_epoch": ck.get("epoch"),
            "multiclass_epoch": ck2.get("epoch"),
            "architecture": "EfficientNet-B0",
        }

        return JSONResponse(result)
    except Exception as e:
        import traceback
        return JSONResponse({"error": str(e), "trace": traceback.format_exc()}, status_code=500)

if __name__ == "__main__":
    import uvicorn
    print(f"\n{'='*60}")
    print(f"  CerebroAI — http://localhost:8000")
    print(f"{'='*60}\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
