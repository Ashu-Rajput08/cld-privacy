"""Check data and gradients without taking an optimizer step."""
import hashlib
import json
from pathlib import Path
import sys
import time
import torch
from transformers import BertConfig, BertForTokenClassification, XLMRobertaTokenizerFast
from balance import bio_targets, weighted_loss

MODEL = "microsoft/Multilingual-MiniLM-L12-H384"
REV = "6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf"


def main(local):
    root = Path("data") if local else Path(".")
    report = json.loads((root/("audits/phase5_audit.json" if local else "phase5_audit.json")).read_text())
    folder = root/"processed/phase5" if local else root
    names = ["O"] + [p+k for k in sorted(report["train"]["labels"]) for p in ("B-", "I-")]
    assert len(names) == 81
    ids = {k:i for i,k in enumerate(names)}
    config = dict(label2id=ids, id2label=dict(enumerate(names)), num_labels=81)
    if local:
        torch.set_num_threads(4)
        tokenizer = XLMRobertaTokenizerFast.from_pretrained(".cache/minilm")
        model = BertForTokenClassification(BertConfig.from_pretrained(".cache/minilm", **config))
        device = "cpu"
        print("CPU architecture check only, random weights")
    else:
        assert torch.cuda.is_available(), "Select a GPU runtime"
        device = "cuda"
        tokenizer = XLMRobertaTokenizerFast.from_pretrained(MODEL, revision=REV)
        model, info = BertForTokenClassification.from_pretrained(
            MODEL, revision=REV, output_loading_info=True, **config)
        assert not info["mismatched_keys"] and not info.get("error_msgs"), info
        assert set(info["missing_keys"]) == {"classifier.weight","classifier.bias"}, info
        print(torch.cuda.get_device_name(), REV)
    # Keep the pretrained embedding padding index. Use tokenizer padding and attention mask.
    model.to(device).train()
    samples = []
    scale = report["train"]["balance"]["entity_scale"]
    for split in (("train","validation","test") if local else ("train","validation")):
        data = (folder/f"{split}.jsonl").read_bytes()
        assert hashlib.sha256(data).hexdigest() == report[split]["sha256"]
        rows = [json.loads(line) for line in data.splitlines()]
        found = set()
        for start in range(0,len(rows),256):
            block = rows[start:start+256]
            enc = tokenizer([r["text"] for r in block], return_offsets_mapping=True)
            for r, tokens, offsets in zip(block, enc.input_ids, enc.offset_mapping):
                assert len(tokens)<=128 and max(tokens)<model.config.vocab_size
                assert tokenizer.unk_token_id not in tokens
                tags, weights = bio_targets(r, offsets, scale)
                spans = []
                for tag,(a,b),w in zip(tags,offsets,weights):
                    if tag is None:
                        assert w == 0
                        continue
                    assert w > 0 and (split == "train" or w == 1)
                    if tag.startswith("B-"):
                        spans.append([tag[2:],a,b])
                        found.add(tag[2:])
                    elif tag.startswith("I-"):
                        assert spans[-1][0] == tag[2:]
                        spans[-1][2] = b
                assert len(spans) == len(r["entities"])
                for (k,a,b),s in zip(spans,r["entities"]):
                    raw = r["text"][a:b]
                    assert k == s["label"] and a+len(raw)-len(raw.lstrip()) == s["start"]
                    assert a+len(raw.rstrip()) == s["end"]
                if split == "train" and len(samples)<512:
                    samples.append((tokens,[ids.get(t,-100) for t in tags],weights))
        assert found == set(report["train"]["labels"])
        print(split, len(rows), "BIO round-trip passed")
    size = 4 if local else 32
    for step in range(1 if local else 16):
        if step == 2:
            torch.cuda.synchronize()
            begin = time.perf_counter()
        items = samples[step*size:(step+1)*size]
        def tensor(index, pad):
            return torch.tensor([x[index]+[pad]*(128-len(x[index])) for x in items],device=device)
        x, y, w = tensor(0,tokenizer.pad_token_id), tensor(1,-100), tensor(2,0.)
        model.zero_grad(set_to_none=True)
        with torch.autocast(device, enabled=not local, dtype=torch.float16):
            out = model(input_ids=x,attention_mask=x.ne(tokenizer.pad_token_id)).logits
            loss = weighted_loss(out,y,w)
        assert out.shape == (size,128,81) and torch.isfinite(loss)
        loss.backward()
        if step == 0:
            for p in (model.classifier.weight, model.bert.encoder.layer[0].attention.self.query.weight):
                assert torch.isfinite(p.grad).all() and p.grad.abs().max()>0
    if not local:
        torch.cuda.synchronize()
        mins = (time.perf_counter()-begin)/14*1250*3/60
        print("3 epochs forward/backward estimate in minutes", round(mins,1))
        print("Excludes optimizer, validation, loading and checkpoints")
        print("Peak allocated GiB",round(torch.cuda.max_memory_allocated()/2**30,2))
    print("PASS. No optimizer step or model save performed.")


if __name__ == "__main__":
    main("--local" in sys.argv)
