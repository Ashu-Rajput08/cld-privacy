"""Analyse validation errors without exporting raw text or running archive code."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from transformers import BertForTokenClassification, XLMRobertaTokenizerFast
from train import encode, spans


def diagnose(archive, root):
    torch.set_num_threads(4)
    report = json.loads(Path("data/audits/phase5_audit.json").read_text())
    with ZipFile(archive) as z:
        for f in ("config.json","model.safetensors","tokenizer_config.json","tokenizer.json",
                  "special_tokens_map.json","sentencepiece.bpe.model"):
            (root/f).write_bytes(z.read(f))
        metrics = json.loads(z.read("validation.json"))
    model = BertForTokenClassification.from_pretrained(root,local_files_only=True).eval()
    tok = XLMRobertaTokenizerFast.from_pretrained(root,local_files_only=True)
    names = [model.config.id2label[i] for i in range(81)]
    folder = Path("data/processed/phase5")
    data = encode(folder,"validation",report,tok,model.config.label2id)
    rows = [json.loads(x) for x in (folder/"validation.jsonl").read_bytes().splitlines()]
    counts = {key:Counter() for key in ("miss","extra","matched","extra_shape")}
    def compare(diff, other, group, key):
        for label,a,b in diff:
            reason = next((k for k,i,j in other if (a,b)==(i,j)),None)
            if not reason:
                reason = "partial" if any(i<b and j>a for _,i,j in other) else "unmatched"
            counts[key][f"{label}/{group}/{reason}"] += 1
            if key=="extra" and reason=="unmatched":
                raw = tok.decode(x[row_idx,a:b]).strip()
                shape = "digits" if raw.isdigit() else "words" if raw.replace(" ","").isalpha() else "other"
                counts["extra_shape"][f"{label}/{group}/{shape}"] += 1

    order = data.tensors[1].sum(1).argsort()
    with torch.inference_mode():
        for idx in order.split(32):
            x,mask,y,_ = data[idx]
            length = mask.sum(1).max().item()
            y = y[:,:length]
            logits = model(input_ids=x[:,:length],attention_mask=mask[:,:length]).logits
            guess = logits.argmax(-1).masked_fill(y==-100,-100)
            for row_idx,index in enumerate(idx.tolist()):
                group = rows[index]["source"]
                g,p = spans(y[row_idx].tolist(),names), spans(guess[row_idx].tolist(),names)
                compare(g-p,p,group,"miss")
                compare(p-g,g,group,"extra")
                counts["matched"].update(f"{k}/{group}" for k,_,_ in g&p)
    counts["validation_sha256"] = report["validation"]["sha256"]
    counts["model_sha256"] = hashlib.sha256((root/"model.safetensors").read_bytes()).hexdigest()
    counts["epoch"] = metrics["epoch"]
    for key in ("miss","extra","extra_shape"):
        print(key,counts[key].most_common(15))
    Path("data/audits/phase7_errors.json").write_text(json.dumps(counts,indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    with TemporaryDirectory(dir=".cache") as tmp:
        diagnose(Path(sys.argv[1]),Path(tmp))
