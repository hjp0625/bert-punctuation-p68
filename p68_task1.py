"""Fine-tune Chinese BERT to restore punctuation after individual characters."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import random
import re
import time
import unicodedata
from urllib.request import urlopen

import torch
from torch.utils.data import DataLoader
import transformers
from transformers import AutoModelForTokenClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup, set_seed


MODEL = "google-bert/bert-base-chinese"
REVISION = "8f23c25b06e129b6c986331a13d8d025a92cf0ea"
CORPUS = (
    "https://raw.githubusercontent.com/NekoApocalypse/pd199801/"
    "117c03f92653a1c054ce3cf84722d6395ffcab9a/199801.txt"
)
LABELS = ("NONE", "，", "。", "、", "；", "：", "？", "！")
SENTENCE_END = [LABELS.index(mark) for mark in "。？！"]
PUNCTUATION = {mark: index for index, mark in enumerate(LABELS) if index}
PUNCTUATION.update(
    {ascii_mark: PUNCTUATION[full] for ascii_mark, full in zip(",.;:?!", "，。；：？！")}
)
FIELD = re.compile(r"(.+)/[A-Za-z]+(?:\][A-Za-z]+)?")
DATE_ID = re.compile(r"199801(\d{2})(?:-\d+){3}/m")


def is_text(char):
    return unicodedata.category(char)[0] in "LMN"


def label_text(text):
    chars = []
    tags = []
    for char in text:
        if is_text(char):
            chars.append(char)
            tags.append(0)
        elif char in PUNCTUATION and tags and not tags[-1]:
            tags[-1] = PUNCTUATION[char]
    return "".join(chars), tags


def spans(length, limit):
    parts = math.ceil(length / limit)
    return [(i * length // parts, (i + 1) * length // parts) for i in range(parts)]


def read_corpus(path, limit):
    splits = {"train": [], "validation": [], "test": []}
    seen = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if not fields:
            continue
        match = DATE_ID.fullmatch(fields[0])
        if match is None:
            raise ValueError(f"Unexpected corpus ID: {fields[0]}")
        day = int(match[1])
        words = []
        for field in fields[1:]:
            match = FIELD.fullmatch(field)
            if match is None:
                raise ValueError(f"Unexpected corpus field: {field}")
            words.append(match[1].removeprefix("["))
        chars, tags = label_text("".join(words))
        if len(chars) < 8:
            continue
        split = "train" if day <= 24 else "validation" if day <= 27 else "test"
        for start, end in spans(len(chars), limit):
            text = chars[start:end]
            key = unicodedata.normalize("NFKC", text).lower()
            if key in seen:
                continue
            seen.add(key)
            splits[split].append((text, tags[start:end]))
    return splits


def encode(text, vocab, unknown):
    return [
        vocab.get(unicodedata.normalize("NFKC", char).lower(), unknown)
        for char in text
    ]


def make_loader(rows, tokenizer, batch_size, shuffle, device):
    vocab = tokenizer.get_vocab()
    samples = [
        (
            [tokenizer.cls_token_id, *encode(text, vocab, tokenizer.unk_token_id),
             tokenizer.sep_token_id],
            [-100, *tags, -100],
        )
        for text, tags in rows
    ]

    def collate(items):
        width = 8 * math.ceil(max(len(ids) for ids, _ in items) / 8)
        ids = torch.full((len(items), width), tokenizer.pad_token_id, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids)
        for i, (tokens, tags) in enumerate(items):
            ids[i, :len(tokens)] = torch.tensor(tokens)
            labels[i, :len(tags)] = torch.tensor(tags)
            mask[i, :len(tokens)] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}

    return DataLoader(
        samples, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
        pin_memory=device.type == "cuda",
    )


def scores(tp, predicted, actual):
    precision = tp / predicted if predicted else 0.0
    recall = tp / actual if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": actual}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    size = len(LABELS)
    counts = torch.zeros(size * size, dtype=torch.long)
    for batch in loader:
        gold = batch.pop("labels")
        inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
            predicted = model(**inputs).logits.argmax(-1).cpu()
        mask = gold != -100
        counts += torch.bincount(gold[mask] * size + predicted[mask], minlength=size * size)
    matrix = counts.reshape(size, size)
    true_positive = matrix.diag()
    predicted, actual = matrix.sum(0), matrix.sum(1)
    per_label = {
        label: scores(int(true_positive[i]), int(predicted[i]), int(actual[i]))
        for i, label in enumerate(LABELS) if i
    }
    return {
        "accuracy": int(true_positive.sum()) / int(actual.sum()),
        "all_none_accuracy": int(actual[0]) / int(actual.sum()),
        "punctuation": scores(
            int(true_positive[1:].sum()), int(predicted[1:].sum()), int(actual[1:].sum())
        ),
        "boundary": scores(
            int(matrix[1:, 1:].sum()), int(predicted[1:].sum()), int(actual[1:].sum())
        ),
        "sentence_end": scores(
            int(matrix[SENTENCE_END][:, SENTENCE_END].sum()),
            int(predicted[SENTENCE_END].sum()), int(actual[SENTENCE_END].sum()),
        ),
        "per_label": per_label,
        "confusion_matrix": matrix.tolist(),
    }


@torch.inference_mode()
def restore(text, model, tokenizer, device, limit):
    positions = [i for i, char in enumerate(text) if is_text(char)]
    chars = "".join(text[i] for i in positions)
    vocab = tokenizer.get_vocab()
    insertions = {}
    model.eval()
    for start, end in spans(len(chars), limit):
        tokens = encode(chars[start:end], vocab, tokenizer.unk_token_id)
        ids = torch.tensor(
            [[tokenizer.cls_token_id, *tokens, tokenizer.sep_token_id]], device=device
        )
        predicted = model(input_ids=ids).logits[0, 1:-1].argmax(-1).tolist()
        for position, tag in zip(positions[start:end], predicted):
            if tag:
                insertions[position] = LABELS[tag]
    return "".join(char + insertions.get(i, "") for i, char in enumerate(text))


def train(args, device):
    set_seed(args.seed)
    if not args.corpus.exists():
        args.corpus.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(CORPUS, timeout=60) as response:
            payload = response.read()
        temporary = args.corpus.with_suffix(".download")
        temporary.write_bytes(payload)
        temporary.replace(args.corpus)

    splits = read_corpus(args.corpus, args.max_chars)
    randomizer = random.Random(args.seed)
    for split, cap in (
        ("train", args.train_size), ("validation", args.validation_size), ("test", args.test_size)
    ):
        if 0 < cap < len(splits[split]):
            splits[split] = randomizer.sample(splits[split], cap)
        if not splits[split]:
            raise ValueError(f"No examples in {split}")
    stats = {}
    for split, rows in splits.items():
        counts = Counter(tag for _, tags in rows for tag in tags)
        stats[split] = {
            "samples": len(rows),
            "characters": sum(counts.values()),
            "labels": {label: counts[i] for i, label in enumerate(LABELS)},
        }
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    options = {"revision": REVISION} if args.base_model == MODEL else {}
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, **options)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model, **options, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)},
    ).to(device)
    loaders = {
        name: make_loader(rows, tokenizer, args.batch_size, name == "train", device)
        for name, rows in splits.items()
    }
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for name, p in model.named_parameters()
                    if not any(key in name for key in no_decay)], "weight_decay": 0.01},
        {"params": [p for name, p in model.named_parameters()
                    if any(key in name for key in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.learning_rate, fused=device.type == "cuda")
    steps = len(loaders["train"]) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    history = []
    best_f1 = -1.0
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Training on {device} for {steps} updates", flush=True)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = torch.zeros((), device=device)
        for step, batch in enumerate(loaders["train"], 1):
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            losses += loss.detach()
            if step % 100 == 0:
                print(f"Epoch {epoch}, step {step}/{len(loaders['train'])}, "
                      f"mean loss {losses.item()/step:.4f}", flush=True)
        validation = evaluate(model, loaders["validation"], device)
        row = {
            "epoch": epoch,
            "train_loss": losses.item() / len(loaders["train"]),
            "validation_punctuation": validation["punctuation"],
        }
        print(json.dumps(row, ensure_ascii=False), flush=True)
        history.append(row)
        if validation["punctuation"]["f1"] > best_f1:
            best_f1 = validation["punctuation"]["f1"]
            best_epoch = epoch
            model.config.punctuation_max_chars = args.max_chars
            model.save_pretrained(args.output)
            tokenizer.save_pretrained(args.output)

    seconds = time.perf_counter() - started
    del model, optimizer, groups, scheduler
    model = AutoModelForTokenClassification.from_pretrained(args.output).to(device)
    test = evaluate(model, loaders["test"], device)
    examples = [
        ("《论语·学而》", "学而时习之不亦说乎有朋自远方来不亦乐乎人不知而不愠不亦君子乎"),
        ("《孟子·告子下》", "故天将降大任于是人也必先苦其心志劳其筋骨饿其体肤空乏其身"),
        ("《桃花源记》", "林尽水源便得一山山有小口仿佛若有光便舍船从口入初极狭才通人"),
    ]
    results = {
        "corpus": CORPUS,
        "base_model": MODEL if options else args.base_model,
        "model_revision": options.get("revision"),
        "label_order": LABELS,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda if device.type == "cuda" else None,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        },
        "settings": {
            key: getattr(args, key)
            for key in ("seed", "epochs", "learning_rate", "batch_size", "max_chars",
                        "train_size", "validation_size", "test_size")
        },
        "data": stats,
        "history": history,
        "best_epoch": best_epoch,
        "training_seconds": round(seconds, 2),
        "test": test,
        "examples": [
            {"source": source, "input": text,
             "output": restore(text, model, tokenizer, device, args.max_chars)}
            for source, text in examples
        ],
    }
    result_file = args.output / "results.json"
    result_file.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["test"]["punctuation"], ensure_ascii=False), flush=True)
    print(result_file, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--corpus", type=Path, default=Path("data/199801.txt"))
    training.add_argument("--base-model", default=MODEL)
    training.add_argument("--output", type=Path, default=Path("p68_model"))
    training.add_argument("--epochs", type=int, default=3)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--max-chars", type=int, default=96)
    training.add_argument("--batch-size", type=int, default=24)
    training.add_argument("--learning-rate", type=float, default=5e-5)
    training.add_argument("--train-size", type=int, default=10000)
    training.add_argument("--validation-size", type=int, default=1200)
    training.add_argument("--test-size", type=int, default=1500)
    inference = commands.add_parser("predict")
    inference.add_argument("text")
    inference.add_argument("--model", type=Path, default=Path("p68_model"))
    args = parser.parse_args()
    selected = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected if args.device == "auto" else args.device)
    if args.command == "train":
        if not 8 <= args.max_chars <= 510:
            parser.error("--max-chars must be between 8 and 510")
        if min(args.epochs, args.batch_size) < 1 or args.learning_rate <= 0:
            parser.error("epochs, batch size and learning rate must be positive")
        if min(args.train_size, args.validation_size, args.test_size) < 0:
            parser.error("sample sizes must be non-negative; 0 uses all samples")
        train(args, device)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForTokenClassification.from_pretrained(args.model).to(device)
        print(restore(args.text, model, tokenizer, device, model.config.punctuation_max_chars))


if __name__ == "__main__":
    main()
