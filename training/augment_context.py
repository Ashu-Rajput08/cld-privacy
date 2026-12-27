"""Build Phase 7.1 on top of the verified Phase 7 training copy."""
import hashlib
import json
import random
from transformers import XLMRobertaTokenizerFast
from augment_contrasts import OUT, TOKENIZER, DATA, LANGS, exclusion_keys, finish, normalized
from sources import align, masked, normalized_values
from context_examples import make


def build():
    previous = json.loads((DATA/"audits/phase7_audit.json").read_text())
    blocked, patterns, seen = exclusion_keys(json.loads((DATA/"audits/phase5_audit.json").read_text()))
    raw = (OUT/"train.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==previous["train"]["sha256"]
    train = [json.loads(line) for line in raw.splitlines()]
    seen.update(map(normalized,train))
    tokenizer = XLMRobertaTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True)

    def generate(probe, limits, forbidden_values, forbidden_patterns):
        rng = random.Random(718 if probe else 717)
        result = []
        for lang in LANGS:
            for case, limit in enumerate(limits):
                for idx in range(limit):
                    for _ in range(250):
                        row = make(rng,lang,case,idx,probe)
                        if normalized(row) in seen or masked(row) in forbidden_patterns:
                            continue
                        if normalized_values(row)&forbidden_values:
                            continue
                        enc = tokenizer(row["text"],return_offsets_mapping=True)
                        if align(row,enc.input_ids,enc.offset_mapping,tokenizer.unk_token_id):
                            continue
                        seen.add(normalized(row))
                        result.append(row)
                        break
                    else:
                        raise ValueError((lang,case,idx))
        return result

    extra = generate(False,[60,60,60,60,160],blocked,patterns)
    train.extend(extra)
    random.Random(711).shuffle(train)
    challenge = generate(True,[10,10,10,10,40],
                         blocked.union(*(normalized_values(r) for r in train)),
                         patterns.union(map(masked,train)))
    blocked.update(*(normalized_values(r) for r in challenge))
    patterns.update(map(masked,challenge))
    finish(train,extra,{},tokenizer,previous,blocked,patterns,challenge)


if __name__=="__main__":
    build()
