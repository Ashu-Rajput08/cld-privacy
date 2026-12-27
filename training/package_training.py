"""Build a self-contained Colab notebook against the verified preflight ZIP."""
from pathlib import Path
import hashlib
import json
import sys
from zipfile import ZipFile

phase71 = "--phase71" in sys.argv
phase7 = "--phase7" in sys.argv or phase71
stage = "71" if phase71 else "7"
archive = Path("data/processed")/(f"cld_phase{stage}.zip" if phase7 else "cld_preflight.zip")
audit = f"phase{stage}_audit.json" if phase7 else "phase5_audit.json"
with ZipFile(archive) as z:
    report = json.loads(z.read(audit))
    splits = ["train","validation"] + (["challenge"] if phase71 else [])
    assert set(z.namelist()) == {audit,*(k+".jsonl" for k in splits)}
    for split in splits:
        assert hashlib.sha256(z.read(split+".jsonl")).hexdigest()==report[split]["sha256"]
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
nb = json.loads(Path("notebooks/preflight.ipynb").read_text(encoding="utf8"))
setup = "".join(nb["cells"][1]["source"])
nb["cells"] = []
nb["metadata"]["accelerator"] = "GPU"


def cell(source, code=False):
    if phase7:
        source = (source.replace("Phase 6","Phase 7").replace("Phase6","Phase7")
                  .replace("phase6-","phase7-").replace("cld_preflight.zip",archive.name)
                  .replace("phase5_audit.json",audit)
                  .replace("40,000 training",f"{report['train']['rows']:,} training")
                  .replace("SAVE_TO_DRIVE = True","SAVE_TO_DRIVE = False"))
        if "Approve the Drive mount" in source:
            source = source.replace("Approve the Drive mount to save models, then select the same cld_phase7.zip as before.",
                "Choose the new cld_phase7.zip. This run starts from Microsoft MiniLM. Download the best ZIP and metrics.json before disconnecting.")
        if "By default, allow Drive" in source:
            source = source.split("By default,")[0]+"Drive is off by default. Download the best model ZIP and metrics.json from the Files panel before disconnecting."
        if phase71:
            source = (source.replace("Phase 7 ·","Phase 7.1 ·").replace("CLD_Phase7","CLD_Phase7_1")
                      .replace("phase7-","phase71-")
                      .replace('"validation.jsonl","phase71_audit.json"', '"validation.jsonl","challenge.jsonl","phase71_audit.json"'))
            if "Approve the Drive mount" in source:
                source = source.split("Approve the Drive mount")[0]+"""Select cld_phase71.zip. Training starts from the original Microsoft checkpoint. Save the best ZIP and metrics.json before disconnecting.

Train on 46,243 examples for three epochs and select by validation macro F1 across all 40 categories on the same 5,000 validation rows. Only then score the selected model on 320 separate synthetic challenge examples. The 5,000 test rows stay offline."""
            if source.startswith("import json\nsummary"):
                baseline = json.loads(Path("data/audits/phase71_baseline.json").read_text())
                assert baseline["challenge_sha256"] == report["challenge"]["sha256"]
                source += """
print("Change from Phase 7 validation macro F1 (points)",round(100*(best["macro_f1"]-.939936691465),2))
probe = summary["challenge"]
print("Separate challenge micro F1",probe["micro"]["f1"],"Phase 7 reference",BASE_F1)
print("Challenge negatives flagged out of 160",probe["false_positive_rows"],"Phase 7 reference",BASE_FP)
for label in ("STUDENT_ID","ABHA","OTP","PRAN"):
    print(label,"validation",best["per_label"][label],"challenge",probe["per_label"][label])
print("Download the best ZIP and updated metrics.json now.")""".replace("BASE_F1",str(baseline["micro"]["f1"])).replace("BASE_FP",str(baseline["false_positive_rows"]))
        elif source.startswith("import json\nsummary"):
            source += """
print("Change from Phase 6 validation macro F1 in percentage points",round((best["macro_f1"]-0.8720)*100,2))
for label in ("NATIONAL_ID","AADHAAR","DRIVING_LICENSE","ACCESS_TOKEN","API_KEY","ADDRESS","PERSON","CVV"):
    print(label, best["per_label"][label])
if not SAVE_TO_DRIVE:
    print("Download both files above from the Files panel before disconnecting.")"""
    i = len(nb["cells"])
    item = dict(cell_type="code" if code else "markdown",metadata={},id=f"phase6-{i}",
                source=source.strip().splitlines(True))
    if code:
        compile(source,"cell","exec")
        item.update(execution_count=None,outputs=[])
    nb["cells"].append(item)


cell("""# CLD · Phase 6 · Fine-tune multilingual MiniLM
**Run all starts real training.** Use a fresh T4 runtime. Approve the Drive mount to save models, then select the same cld_preflight.zip as before. Keep the archive and outputs private.

| Split | Use |
|---|---|
| 40,000 training rows | Update the encoder and the new 81-tag BIO head |
| 5,000 validation rows | Select the highest mean entity F1 across all 40 categories |
| 5,000 test rows | Kept offline for the final evaluation |

Three epochs, 32 rows per batch, 128 tokens, FP16, AdamW and 10% warmup. Each category has equal total entity weight. The encoder starts at a peak learning rate of 0.00003 and the new head at 0.0003. Validation counts exact token spans and types. An orphan I tag starts a new entity.""")
cell("## 1 · Check GPU and isolate dependencies")
cell('''import torch
assert torch.cuda.is_available(), "Select Runtime > Change runtime type > T4 GPU"
print(torch.cuda.get_device_name())
''' + setup,True)
cell("""## 2 · Choose where to save
By default, allow Drive access and keep 2 GB free. Each run creates a new folder. With SAVE_TO_DRIVE set to False, manually download the results from the Colab Files panel before the runtime ends.""")
cell('''from pathlib import Path
import uuid
SAVE_TO_DRIVE = True
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
base = Path("/content/drive/MyDrive" if SAVE_TO_DRIVE else "/content") / "CLD_Phase6"
base.mkdir(parents=True,exist_ok=True)
print("Output location",base)''',True)
cell("## 3 · Click Choose files below and select cld_preflight.zip")
cell('''from google.colab import files
import hashlib, io, zipfile
work = tempfile.TemporaryDirectory(prefix="cld-phase6-")
root = Path(work.name)
print("Waiting for you to select cld_preflight.zip",flush=True)
received = files.upload()
assert len(received)==1, "Select one file"
archive = next(iter(received.values()))
assert hashlib.sha256(archive).hexdigest()=="DIGEST", "Select the original matching ZIP"
with zipfile.ZipFile(io.BytesIO(archive)) as z:
    for name in ("train.jsonl","validation.jsonl","phase5_audit.json"):
        (root/name).write_bytes(z.read(name))
print("Verified dataset archive")'''.replace("DIGEST",digest),True)
cell("## 4 · Prepare the training code\nThese cells write the bundled helpers to the temporary runtime.")
for name in ("balance.py","train.py"):
    source = (Path("training")/name).read_text(encoding="utf8")
    cell(f"(root / '{name}').write_text(r'''{source}''', encoding='utf8')",True)
cell("""## 5 · Fine-tune and save
The warning about newly initialized classifier weights is expected. Every improved epoch saves a standalone model ZIP with the tokenizer and validation results. The notebook writes metrics.json after each epoch. Checkpoints contain model weights only. Running this cell again starts a new training run.""")
cell('''dest = base / ("run_" + uuid.uuid4().hex[:10])
env["USE_TF"] = "0"
env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
run_visible([sys.executable,"-u",str(root/"train.py"),str(root),str(dest)],env)''',True)
cell("## 6 · Results\nKeep the best ZIP and metrics.json. Share the summary below for review.")
cell('''import json
summary = json.loads((dest/"metrics.json").read_text())
best = summary["epochs"][summary["best_epoch"]-1]
assert (dest/summary["best_model"]).is_file()
print("Best model",dest/summary["best_model"])
print("Metrics",dest/"metrics.json")
for e in summary["epochs"]:
    print(f"Epoch {e['epoch']}  macro F1 {e['macro_f1']:.4f}  micro F1 {e['micro']['f1']:.4f}")
print("Best validation micro scores",best["micro"])
print("Negative examples flagged",best["false_positive_rows"],"of",best["negatives"])
print("Lowest validation F1 scores")
for label, result in sorted(best["per_label"].items(),key=lambda pair:pair[1]["f1"])[:5]:
    print(label,round(result["f1"],4))''',True)
version = "7_1" if phase71 else ("7" if phase7 else "6")
output = Path("notebooks")/{"6":"archive/baseline.ipynb","7":"archive/contrasts.ipynb","7_1":"training.ipynb"}[version]
output.write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding="utf8")
print(output,digest)
