"""Fine-tune CLD on verified splits. Use notebooks/training.ipynb for the current recipe."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from zipfile import ZipFile

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import (BertForTokenClassification, XLMRobertaTokenizerFast,
                          get_linear_schedule_with_warmup, set_seed)
from balance import bio_targets, weighted_loss

MODEL = "microsoft/Multilingual-MiniLM-L12-H384"
REV = "6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf"
BATCH, LENGTH, EPOCHS, SEED = 32, 128, 3, 42


def encode(root, split, report, tokenizer, ids):
    assert split in ("train", "validation", "challenge")
    raw = (root / f"{split}.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == report[split]["sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == report[split]["rows"]
    scale = report["train"]["balance"]["entity_scale"]
    items = []
    counts = Counter()
    for start in range(0,len(rows),512):
        block = rows[start:start+512]
        enc = tokenizer([r["text"] for r in block], return_offsets_mapping=True)
        for row, tokens, offsets in zip(block, enc.input_ids, enc.offset_mapping):
            assert row["split"] == split and tokenizer.unk_token_id not in tokens
            pad = LENGTH - len(tokens)
            assert pad >= 0
            tags, weights = bio_targets(row, offsets, scale)
            counts.update(t[2:] for t in tags if t and t.startswith("B-"))
            items.append((tokens+[tokenizer.pad_token_id]*pad,
                          [1]*len(tokens)+[0]*pad,
                          [ids[t] if t else -100 for t in tags]+[-100]*pad,
                          weights+[0.0]*pad))
    assert counts == report[split]["labels"] and len(counts) == (4 if split=="challenge" else 40)
    print(f"Verified {split} • {len(rows):,} rows • {sum(counts.values()):,} spans")
    return TensorDataset(*(torch.tensor(col) for col in zip(*items)))


def spans(sequence, names):
    # Repair an orphan I tag by starting an entity of that type.
    found = set()
    active = None
    for i, idx in enumerate(sequence + [0]):
        tag = names[idx] if idx >= 0 else "O"
        if active and tag != "I-" + active:
            found.add((active, start, i))
            active = None
        if not active and tag != "O":
            active, start = tag[2:], i
    return found


def scores(tp, predicted, gold):
    return dict(precision=tp/max(predicted,1), recall=tp/max(gold,1),
                f1=2*tp/max(predicted+gold,1), support=gold, predicted=predicted)


@torch.inference_mode()
def evaluate(model, loader, names, device):
    model.eval()
    tp, pred, gold = Counter(), Counter(), Counter()
    negatives = flagged = 0
    for x, mask, labels, _ in loader:
        logits = model(input_ids=x.to(device), attention_mask=mask.to(device)).logits
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite validation logits")
        guesses = logits.argmax(-1).cpu().masked_fill(labels == -100, -100)
        for guess, actual in zip(guesses.tolist(), labels.tolist()):
            p, g = spans(guess, names), spans(actual, names)
            pred.update(k for k, _, _ in p)
            gold.update(k for k, _, _ in g)
            tp.update(k for k, _, _ in p & g)
            negatives += int(not g)
            flagged += int(not g and bool(p))
    by_label = {t[2:]:scores(tp[t[2:]],pred[t[2:]],gold[t[2:]])
                for t in names if t.startswith("B-")}
    return dict(macro_f1=sum(v["f1"] for v in by_label.values())/len(by_label),
                micro=scores(sum(tp.values()),sum(pred.values()),sum(gold.values())),
                negatives=negatives, false_positive_rows=flagged, per_label=by_label)


def publish(path, dest):
    tmp = dest / (path.name + ".part")
    shutil.copyfile(path, tmp)
    if tmp.stat().st_size != path.stat().st_size:
        raise IOError("Incomplete output copy")
    tmp.replace(dest / path.name)


def fit(model, tokenizer, train, valid, names, root, dest, device, metadata):
    model.to(device)
    loader = DataLoader(train, batch_size=BATCH, shuffle=True)
    validation = DataLoader(valid, batch_size=BATCH)
    groups = []
    for layer, lr in [(model.bert, 3e-5), (model.classifier, 3e-4)]:
        for decay in (True,False):
            groups.append(dict(params=[p for p in layer.parameters() if (p.ndim>1)==decay],
                               lr=lr, weight_decay=0.01 if decay else 0.0))
    optimizer = torch.optim.AdamW(groups, fused=device=="cuda")
    total = len(loader)*EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer,int(total*.1),total)
    scaler = torch.amp.GradScaler("cuda",enabled=device=="cuda")
    history = []
    best = -1
    updates = 0
    started = time.monotonic()
    for epoch in range(1,EPOCHS+1):
        model.train()
        running = 0
        previous_updates = updates
        for step,(x,mask,y,w) in enumerate(loader,1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=device=="cuda"):
                logits = model(input_ids=x.to(device),attention_mask=mask.to(device)).logits
                loss = weighted_loss(logits,y.to(device),w.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch} step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=device=="cpu")
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= before:
                scheduler.step()
                updates += 1
            running += loss.item()
            if step == 1 or step % 100 == 0 or step == len(loader):
                print(f"Epoch {epoch}/{EPOCHS}  batch {step}/{len(loader)}  "
                      f"mean loss {running/step:.4f}  elapsed {(time.monotonic()-started)/60:.1f} min")
        if updates-previous_updates < .95*len(loader):
            raise RuntimeError("Too many skipped gradient updates. Check mixed precision.")
        result = evaluate(model, validation, names, device)
        result.update(epoch=epoch, train_loss=running/len(loader), updates=updates)
        history.append(result)
        print(f"Validation macro F1 {result['macro_f1']:.4f}  micro F1 {result['micro']['f1']:.4f}")
        if result["macro_f1"] > best:
            best, best_epoch = result["macro_f1"], epoch
            folder = root / "best"
            model.save_pretrained(folder,safe_serialization=True)
            tokenizer.save_pretrained(folder)
            (folder/"validation.json").write_text(json.dumps(result,indent=2))
            archive = root / f"cld_epoch_{epoch}.zip"
            with ZipFile(archive,"w") as z:
                for f in folder.iterdir():
                    z.write(f,f.name)
            with ZipFile(archive) as z:
                assert z.testzip() is None
            publish(archive,dest)
            print("Saved improved model", dest/archive.name)
        summary = dict(metadata, best_epoch=best_epoch, best_model=f"cld_epoch_{best_epoch}.zip",
                       best_macro_f1=best, epochs=history)
        path = root/"metrics.json"
        path.write_text(json.dumps(summary,indent=2))
        publish(path,dest)
    # Confirm the selected weights and tokenizer can be loaded offline.
    saved = BertForTokenClassification.from_pretrained(root/"best",local_files_only=True).eval()
    tok = XLMRobertaTokenizerFast.from_pretrained(root/"best",local_files_only=True)
    assert saved.config.label2id == dict(zip(names,range(len(names))))
    with torch.no_grad():
        out = saved(**tok("Mera naam Mira hai.",return_tensors="pt")).logits
        assert out.shape[-1] == len(names) and torch.isfinite(out).all()
    print("DONE • reload passed • best model",dest/summary["best_model"])
    print("Validation macro F1",round(best,4),"• report",dest/"metrics.json")


def challenge_scores(root, report, saved, tok, device):
    ids = saved.config.label2id
    names = sorted(ids,key=ids.get)
    data = encode(root,"challenge",report,tok,ids)
    result = evaluate(saved.to(device),DataLoader(data,batch_size=BATCH),names,device)
    # Only four classes have gold examples. All predictions count toward micro F1.
    result.pop("macro_f1")
    result["challenge_sha256"] = report["challenge"]["sha256"]
    return result


def main(root,dest):
    assert torch.cuda.is_available(), "Select a GPU runtime"
    set_seed(SEED)
    audit = next(root.glob("phase*_audit.json"))
    report = json.loads(audit.read_text())
    names = ["O"]+[p+k for k in sorted(report["train"]["labels"]) for p in ("B-","I-")]
    ids = dict(zip(names,range(len(names))))
    assert len(ids)==81
    print(torch.cuda.get_device_name(), MODEL, REV)
    tokenizer = XLMRobertaTokenizerFast.from_pretrained(MODEL,revision=REV)
    train,valid = [encode(root,k,report,tokenizer,ids) for k in ("train","validation")]
    model, info = BertForTokenClassification.from_pretrained(
        MODEL,revision=REV,num_labels=len(names),label2id=ids,id2label=dict(enumerate(names)),
        output_loading_info=True)
    assert set(info["missing_keys"]) == {"classifier.weight","classifier.bias"}, info
    assert not info["mismatched_keys"] and not info.get("error_msgs"), info
    assert all(d.tensors[0].max().item()<model.config.vocab_size for d in (train,valid))
    dest.mkdir(parents=True,exist_ok=False)
    print("Training all layers. Output folder",dest)
    fit(model,tokenizer,train,valid,names,root,dest,"cuda",
        dict(model=MODEL,revision=REV,seed=SEED,batch_size=BATCH,
             hashes={k:report[k]["sha256"] for k in ("train","validation")}))
    if "challenge" in report:
        saved = BertForTokenClassification.from_pretrained(root/"best",local_files_only=True)
        result = challenge_scores(root,report,saved,tokenizer,"cuda")
        path = root/"metrics.json"
        summary = json.loads(path.read_text())
        summary["challenge"] = result
        path.write_text(json.dumps(summary,indent=2))
        publish(path,dest)
        print("Challenge complete. Download the updated metrics.json.")


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
