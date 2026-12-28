"""Offline inference with trusted CLD safetensors checkpoint archives."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .privacy import Finding


def decode(text, predictions):
    findings = []
    active = None
    for start, end, tag in [*predictions, (0, 0, "O")]:
        if active and tag != "I-" + active:
            a, b = first, last

            # A standalone metaspace token can share the following token's
            # first character. Assign it only to the new entity.
            if tag != "O" and start < b:
                b = start

            while a < b and text[a].isspace():
                a += 1
            while b > a and text[b-1].isspace():
                b -= 1
            if a < b:
                findings.append(Finding(a, b, active))
            active = None
        if tag != "O":
            if not active:
                active, first = tag[2:], start
            last = end
    return tuple(findings)


class MiniLM:
    def __init__(self, checkpoint, device="cpu"):
        from transformers import BertForTokenClassification, XLMRobertaTokenizer
        self.device = device
        with TemporaryDirectory() as tmp:
            directory = Path(checkpoint)
            if not directory.is_dir():
                with ZipFile(directory) as z:
                    directory = Path(tmp)
                    for name in ("config.json","model.safetensors","tokenizer.json",
                                 "special_tokens_map.json","tokenizer_config.json","sentencepiece.bpe.model"):
                        (directory/name).write_bytes(z.read(name))
            self.tokenizer = XLMRobertaTokenizer.from_pretrained(directory,local_files_only=True)
            self.model, info = BertForTokenClassification.from_pretrained(
                directory, local_files_only=True, use_safetensors=True, output_loading_info=True)
        self.names = self.model.config.id2label
        if (any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
                or self.names.get(0)!="O" or len(self.names)!=81):
            raise ValueError("Expected a complete CLD checkpoint with 81 BIO tags")
        self.model.to(device).eval()

    def predict(self, texts, batch_size=32):
        import torch
        texts = list(texts)
        if not texts:
            return []
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        enc = self.tokenizer(texts, truncation=True, max_length=128, stride=32,
                             return_overflowing_tokens=True, return_offsets_mapping=True)
        owners = enc.overflow_to_sample_mapping
        windows = sorted(range(len(owners)),key=lambda i:len(enc.input_ids[i]))
        predictions = [[] for _ in texts]
        with torch.inference_mode():
            for start in range(0,len(windows),batch_size):
                batch = windows[start:start+batch_size]
                width = len(enc.input_ids[batch[-1]])
                lengths = [len(enc.input_ids[i]) for i in batch]
                ids = torch.tensor([enc.input_ids[i]+[self.tokenizer.pad_token_id]*(width-n)
                                    for i,n in zip(batch,lengths)],device=self.device)
                mask = torch.arange(width,device=self.device)[None,:] < torch.tensor(lengths,device=self.device)[:,None]
                logits = self.model(input_ids=ids,attention_mask=mask.long()).logits
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Non-finite MiniLM prediction")
                for i,tags in zip(batch,logits.argmax(-1).tolist()):
                    # Keep the central half of each overlap, then decode across windows.
                    index = owners[i]
                    left = 17 if i and owners[i-1]==index else 1
                    right = len(enc.input_ids[i])-1
                    if i+1<len(owners) and owners[i+1]==index:
                        right -= 16
                    predictions[index].append((i,[(a,b,self.names[t]) for (a,b),t in
                        zip(enc.offset_mapping[i][left:right],tags[left:right]) if a<b]))
        return [decode(text,[item for _,window in sorted(parts) for item in window])
                for text,parts in zip(texts,predictions)]
