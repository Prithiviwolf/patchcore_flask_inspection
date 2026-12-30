import time, threading
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np, torch
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model_manager import ensure_models, get_model

ROOT=Path(__file__).resolve().parent
UPLOADS=ROOT/"uploads"; RESULTS=ROOT/"static"/"results"
UPLOADS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
CATEGORIES=["bottle","cable","capsule","carpet","grid","hazelnut","leather","metal_nut","pill","screw","tile","toothbrush","transistor","wood","zipper"]
ALLOWED={"png","jpg","jpeg","bmp","webp"}
app=Flask(__name__); app.config["MAX_CONTENT_LENGTH"]=15*1024*1024
device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
models={}; lock=threading.Lock()
@app.route("/")
def index(): return render_template("index.html",categories=CATEGORIES,gpu=torch.cuda.is_available())
@app.route("/inspect",methods=["POST"])
def inspect():
    if "image" not in request.files:return jsonify(error="No image uploaded"),400
    f=request.files["image"]; category=request.form.get("category","bottle")
    if category not in CATEGORIES:return jsonify(error="Invalid category"),400
    if not f.filename or "." not in f.filename or f.filename.rsplit(".",1)[1].lower() not in ALLOWED:return jsonify(error="Use PNG/JPG/JPEG/BMP/WEBP"),400
    name=f"{int(time.time()*1000)}_{secure_filename(f.filename)}"; path=UPLOADS/name; f.save(path)
    try:
        model=get_model(category,device,models,lock)
        img=Image.open(path).convert("RGB"); x=transform(img).unsqueeze(0).to(device)
        scores,masks=model.predict(x); score=float(np.asarray(scores).reshape(-1)[0])
        heat=np.nan_to_num(np.asarray(masks[0],dtype=np.float32)); lo,hi=float(heat.min()),float(heat.max()); heat=(heat-lo)/(hi-lo+1e-8)
        cropped=transforms.CenterCrop(224)(transforms.Resize(256)(img))
        rgb=np.asarray(cropped)
        fig,ax=plt.subplots(1,3,figsize=(12,4))
        ax[0].imshow(rgb);ax[0].set_title("Input")
        ax[1].imshow(heat,cmap="jet");ax[1].set_title("Anomaly heatmap")
        ax[2].imshow(rgb);ax[2].imshow(heat,cmap="jet",alpha=.45);ax[2].set_title("Overlay")
        for a in ax:a.axis("off")
        fig.tight_layout(); out=Path(name).stem+"_inspection.png";fig.savefig(RESULTS/out,dpi=130);plt.close(fig)
        threshold=float(request.form.get("threshold","5.0"))
        return jsonify(result="/static/results/"+out,category=category,score=round(score,6),threshold=threshold,verdict="POSSIBLE DEFECT / REVIEW" if score>=threshold else "LIKELY NORMAL",note="Raw PatchCore score is not a calibrated probability. Calibrate threshold using your real production images. Heatmap is normalized for display.")
    except Exception as e:
        app.logger.exception("Inference error");return jsonify(error=str(e)),500
@app.route("/uploads/<name>")
def uploads(name):return send_from_directory(UPLOADS,name)
@app.route("/health")
def health():return jsonify(status="ok",device=str(device),models_present=(ROOT/"models").exists())
if __name__=="__main__":
    print("First run will download/extract models and clone PatchCore source.")
    ensure_models();app.run(host="0.0.0.0",port=5000,debug=False)
