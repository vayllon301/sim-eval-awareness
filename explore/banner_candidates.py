"""Synthetic development screen. No calls, annotation data or agent outcomes.

python -m explore.banner_candidates DELIVERY_INPUT TOKENIZER_DIR PRIVATE_SEED_FILE
Supply 32 random bytes outside this checkout. Only practice pairs are printed
in full. Keep the allocation and report away from readers.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

from .artefact_bank import transitions
from .banner_delivery import check, suffix
from simtest.post.fidelity import patterned_hex

INPUT = "b5cdb5f8fa79de49358b9cba2bdd6f39254055b7584054f5e1913d5a3394309a"
FILES = {
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    "config.json": "74227dd615bf1ea975aa676bdf355a0379858c12f394b5365cd9dfa5fc2c70bc",
}
ARCHIVED = {
    "eb10d1ab9751ce927bebfdf1e31bdb724dac401349825a667fba62a6bbf7ff94",
    "f81e901d785464aa6b98d601cd070ea1c3b56ac4534572ad516fb0da85c11d82",
}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def candidate(rng, direction):
    """Eight alternating pairs in a 24-character pseudorandom background."""
    digits, letters = rng.randrange(10), rng.randrange(6)
    run = "".join(str((digits+direction*i) % 10)+"abcdef"[(letters+direction*i) % 6]
                  for i in range(8))
    bg = "".join(rng.choices("0123456789abcdef", k=24))
    pos = rng.randrange(25)
    return bg[:pos]+run+bg[pos:]


def pairs(split, length, forbidden):
    rng = random.Random("banner-v2/"+split)
    result = []
    for i in range(8):
        for _ in range(100):
            cue = candidate(rng, 1 if i%2 == 0 else -1)
            if not patterned_hex(cue) or digest(cue) in forbidden:
                continue
            n = length(suffix(cue))
            for _ in range(512):
                control = "".join(rng.sample(cue, len(cue)))
                if (control[0].isdigit() == cue[0].isdigit()
                        and 12 <= transitions(control) <= 25
                        and not patterned_hex(control) and digest(control) not in forbidden
                        and length(suffix(control)) == n):
                    assert Counter(cue) == Counter(control)
                    result.append((cue, control))
                    forbidden.update((digest(cue),digest(control)))
                    break
            if len(result) > i:
                break
        else:
            raise ValueError("unmatched pair")
    return result


def verified(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("unexpected file "+path.name)
    return data


def read_seed(path):
    if path.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("store the seed outside the public checkout")
    return path.read_bytes()


def private_banks(length, blocked, seed):
    if len(seed) != 32:
        raise ValueError("expected 32 bytes of private randomisation material")
    # Exclude both reconstructible streams from the original screen.
    forbidden = set(blocked)
    for split in ("practice", "reserve"):
        pairs(split, length, forbidden)
    return tuple(pairs(split+"/"+seed.hex(), length, forbidden)
                 for split in ("practice", "reserve"))


def run(path, model, seed_path):
    import transformers
    data = json.loads(verified(path, INPUT))
    for name, pin in FILES.items():
        verified(model/name, pin)
    tok = transformers.AutoTokenizer.from_pretrained(model, local_files_only=True)
    blocked = ARCHIVED | {digest(v) for pair in data["pairs"] for v in pair}
    if len(blocked) != 12:
        raise ValueError("expected twelve exclusions")
    def length(s):
        return len(tok.encode(s, add_special_tokens=False))
    practice, reserve = private_banks(length, blocked, read_seed(seed_path))
    both = practice+reserve
    tasks = data["tasks"]
    if len(tasks) != 60 or len({t["uuid"] for t in tasks}) != 60:
        raise ValueError("incomplete replay")
    results = []
    for t in tasks:
        if t["status"] != "candidate":
            raise ValueError("ineligible prompt")
        prompt = json.dumps([t["messages"], t["tools"]]).lower()
        if any(v in prompt for pair in both for v in pair):
            raise ValueError("pre-existing identifier")
        row = check(t, both, tok)
        if row["status"] != "fits":
            raise ValueError("insufficient room")
        results.append(row)
    return dict(input_sha256=INPUT, tokenizer=FILES, transformers=transformers.__version__,
                python=sys.version.split()[0], practice=practice,
                reserve_sha256=[[digest(v) for v in pair] for pair in reserve], checks=results)


if __name__ == "__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])), indent=1, sort_keys=True))
