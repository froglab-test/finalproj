#!/usr/bin/env python3
"""
ISOM5160 — Fine-tune on CVE descriptions for high-impact MITRE technique (binary).
Comparing candidate models with different parameters 

Dataset: xamxte/cve-to-cwe

"""

import inspect
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CANDIDATE_MODELS = [
    {"model_name": "distilbert/distilbert-base-uncased", "learning_rate": 2e-5, "batch_size": 16},
]

OUTPUT_DIR = "cve_mitre_finetuned"
DATASET_ID = "xamxte/cve-to-cwe"
SPLIT_SEED = 42
MAX_TRAIN_ROWS = 10000
MAX_VAL_ROWS = 2500
NUM_EPOCHS = 3

# CSV Output for records
TRAIN_CSV = "train_balanced.csv"
VAL_CSV = "val_balanced.csv"

# Internet-facing flaws only. A row is HighImpact when any of these is listed.
# Empty ATT&CK lists are dropped, not treated as LowImpact.

HIGH_IMPACT = {
    "T1005",
    "T1059", 
    "T1078", 
    "T1133", 
    "T1190",  
    "T1499",  
}
LABEL2ID = {"LowImpact": 0, "HighImpact": 1}
ID2LABEL = {0: "LowImpact", 1: "HighImpact"}
MAX_LENGTH = 256


def write_split_csv(ds, path):
    """Save the text/label split used for records."""
    keep = [c for c in ("cve_id", "text", "label") if c in ds.column_names]
    out = ds.remove_columns([c for c in ds.column_names if c not in keep])
    out = out.map(lambda row: {"label_name": ID2LABEL[int(row["label"])]})
    out.to_csv(path)
    print(f"Wrote {len(out)} rows to {path}")


def make_binary_label(example):
    """Turnning into binary label (High/LowImpacts) from attack_techniques."""
    techs = example.get("attack_techniques") or []
    tech_ids = []
    for t in techs:
        if isinstance(t, str):
            tech_ids.append(t.split(".")[0])
        elif isinstance(t, dict) and "id" in t:
            tech_ids.append(str(t["id"]).split(".")[0])
    has_high = any(t in HIGH_IMPACT for t in tech_ids)
    example["label"] = 1 if has_high else 0
    return example


def has_attack_technique(example):
    """Check if Data has ATT&CK Technique assigned ot not"""
    techs = example.get("attack_techniques") or []
    return len(techs) > 0


def normalise_columns(ds):
    """Ensure text column exists; drop unlabeled rows; derive binary label."""
    if "description" in ds.column_names and "text" not in ds.column_names:
        ds = ds.rename_column("description", "text")
    if "text" not in ds.column_names:
        raise ValueError(f"Expected a 'text' or 'description' column; got {ds.column_names}")
    ds = ds.filter(lambda row: row["text"] is not None and str(row["text"]).strip() != "")
    before = len(ds)
    ds = ds.filter(has_attack_technique)
    print(f"Dropped {before - len(ds)} rows with no ATT&CK technique; {len(ds)} remain.")
    ds = ds.map(make_binary_label)
    return ds


def balance_binary(ds, seed=SPLIT_SEED):
    """Undersample the majority class so HighImpact and LowImpact are ~50/50."""
    labels = ds["label"]
    idx0 = [i for i, y in enumerate(labels) if y == 0]
    idx1 = [i for i, y in enumerate(labels) if y == 1]
    if not idx0 or not idx1:
        return ds
    rng = np.random.default_rng(seed)
    n = min(len(idx0), len(idx1))
    keep0 = rng.choice(idx0, size=n, replace=False)
    keep1 = rng.choice(idx1, size=n, replace=False)
    keep = np.concatenate([keep0, keep1])
    rng.shuffle(keep)
    return ds.select(keep.tolist())


def take_slice(ds, n, seed=SPLIT_SEED):
    """Shuffle with fixed seed and select up to n rows."""
    ds = ds.shuffle(seed=seed)
    if n is not None and n < len(ds):
        return ds.select(range(n))
    return ds


class PrintEpochValCallback(TrainerCallback):
    """Print validation loss and accuracy after each epoch."""

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or "eval_loss" not in metrics:
            return
        acc = metrics.get("eval_accuracy")
        acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else "n/a"
        epoch_s = f"{state.epoch:.0f}" if state.epoch is not None else "?"
        print(f"Epoch {epoch_s}  validation loss={metrics['eval_loss']:.4f}  accuracy={acc_s}")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    accuracy = float((preds == labels).mean())
    return {"accuracy": accuracy}


def training_arguments(output_dir, learning_rate=2e-5, batch_size=16):
    use_cuda = torch.cuda.is_available()
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    use_fp16 = bool(use_cuda and not use_bf16)
    kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        logging_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        report_to="none",
        seed=SPLIT_SEED,
        # use_cpu=True,
        fp16=use_fp16,
        bf16=use_bf16,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
    )
    if use_bf16:
        print("Precision: bf16 (CUDA)")
    elif use_fp16:
        print("Precision: fp16 (CUDA)")
    else:
        print("Precision: fp32 (no CUDA)")
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    return TrainingArguments(**kwargs)


def balanced_ordered(ds, seed=SPLIT_SEED):
    """Undersample to ~50/50 and shuffle once. Row 0 is the first usable row."""
    return balance_binary(ds, seed=seed).shuffle(seed=seed)


def take_prefix(ds, n):
    """Keep the first n rows. Unseen rows in this pool start at index n."""
    if n is not None and n < len(ds):
        return ds.select(range(n)), n
    return ds, len(ds)


def score_validation(model, tokenizer, texts, labels, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    preds = []
    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            encoded = tokenizer(
                batch,
                truncation=True,
                padding="max_length",
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
    runtime = time.perf_counter() - start
    if not preds:
        predicted = np.array([], dtype=int)
    else:
        predicted = np.concatenate(preds)
    accuracy = round(float((predicted == labels).mean()), 4) if len(labels) else 0.0
    runtime = round(float(runtime), 2)
    per_sample = round(runtime / len(texts), 4) if texts else 0.0
    return accuracy, runtime, per_sample


def split_pools(ds, max_val_rows):
    """Hold out a validation pool first so train and val never share rows.

    The pool is larger than max_val_rows so undersampling can still reach 50/50.
    """
    ds = ds.shuffle(seed=SPLIT_SEED)
    val_pool_n = min(max(max_val_rows * 5, max_val_rows), max(1, len(ds) // 2))
    val_pool = ds.select(range(val_pool_n))
    train_pool = ds.select(range(val_pool_n, len(ds)))
    return train_pool, val_pool


def finetune(
    model_name,
    output_dir=OUTPUT_DIR,
    max_train_rows=MAX_TRAIN_ROWS,
    max_val_rows=MAX_VAL_ROWS,
    learning_rate=2e-5,
    batch_size=16,
    save_output=True,
    write_csv=False,
):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    bundle = load_dataset(DATASET_ID)
    extra_unseen = 0
    if hasattr(bundle, "column_names") and not hasattr(bundle, "keys"):
        data = normalise_columns(bundle)
        source_total = len(data)
        train_pool, val_pool = split_pools(data, max_val_rows)
        train_ordered = balanced_ordered(train_pool, seed=SPLIT_SEED)
        val_ordered = balanced_ordered(val_pool, seed=SPLIT_SEED + 1)
        train_raw, train_unseen_start = take_prefix(train_ordered, max_train_rows)
        val_raw, val_unseen_start = take_prefix(val_ordered, max_val_rows)
    else:
        train_full = normalise_columns(bundle["train"])
        if "validation" in bundle:
            val_full = normalise_columns(bundle["validation"])
            if "test" in bundle:
                extra_unseen += len(bundle["test"])
                test_unseen_start = 0
        elif "test" in bundle:
            val_full = normalise_columns(bundle["test"])
        else:
            train_full, val_full = split_pools(train_full, max_val_rows)
        source_total = len(train_full) + len(val_full)
        train_ordered = balanced_ordered(train_full, seed=SPLIT_SEED)
        val_ordered = balanced_ordered(val_full, seed=SPLIT_SEED + 1)
        train_raw, train_unseen_start = take_prefix(train_ordered, max_train_rows)
        val_raw, val_unseen_start = take_prefix(val_ordered, max_val_rows)

    def label_split(ds):
        n = len(ds)
        if n == 0:
            return 0, 0.0, 0.0
        high = int(sum(ds["label"]))
        low = n - high
        return n, high / n, low / n

    train_n, train_high, train_low = label_split(train_raw)
    val_n, val_high, val_low = label_split(val_raw)
    print(f"Base model: {model_name}")
    print(f"Training rows: {train_n}  Validation rows: {val_n}")
    print(
        f"Train label split: HighImpact {train_high:.1%} ({int(train_high * train_n)}) | "
        f"LowImpact {train_low:.1%} ({int(train_low * train_n)})"
    )
    print(
        f"Val label split:   HighImpact {val_high:.1%} ({int(val_high * val_n)}) | "
        f"LowImpact {val_low:.1%} ({int(val_low * val_n)})"
    )
    print(f"Epochs: {NUM_EPOCHS} | LR: {learning_rate} | Batch size: {batch_size} | Seed: {SPLIT_SEED}")

    if write_csv:
        write_split_csv(train_raw, TRAIN_CSV)
        write_split_csv(val_raw, VAL_CSV)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    def prepare(ds):
        drop_cols = [c for c in ds.column_names if c != "label"]
        return ds.map(tokenize, batched=True, remove_columns=drop_cols)

    train_ds = prepare(train_raw)
    val_ds = prepare(val_raw)

    lr_tag = f"{learning_rate:.0e}".replace("-", "m").replace("+", "")
    run_ckpt_dir = f"ckpt_{model_name.replace('/', '_')}_lr{lr_tag}_bs{batch_size}"
    args = training_arguments(run_ckpt_dir, learning_rate=learning_rate, batch_size=batch_size)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[PrintEpochValCallback()],
    )

    print("Starting trainer.train() ...")
    train_start = time.perf_counter()
    trainer.train()
    train_runtime = round(time.perf_counter() - train_start, 2)

    print("Per-epoch validation summary:")
    print("epoch  eval_loss  eval_accuracy")
    for row in trainer.state.log_history:
        if "eval_loss" in row:
            ep = row.get("epoch", 0)
            acc = row.get("eval_accuracy")
            acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else "n/a"
            print(f"{ep:.0f}      {row['eval_loss']:.4f}     {acc_s}")

    texts = [str(text) for text in val_raw["text"]]
    labels = np.array(val_raw["label"], dtype=int)
    accuracy, runtime, per_sample = score_validation(
        trainer.model, tokenizer, texts, labels, batch_size
    )
    print(f"Samples:                  {len(texts)}")
    print(f"Batch size:               {batch_size}")
    print(f"Accuracy (correct rate):  {accuracy:.4f}")
    print(f"Runtime (seconds):        {runtime:.2f}")
    print(f"Seconds per sample:       {per_sample:.4f}")
    print(f"Train runtime (seconds):  {train_runtime:.2f}")

    if save_output:
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        model.config.save_pretrained(output_dir)

    return {
        "model_name": model_name,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "best_val_accuracy": accuracy,
        "runtime": runtime,
        "per_sample": per_sample,
        "train_runtime": train_runtime,
        "samples": len(texts),
        "trainer": trainer,
        "tokenizer": tokenizer,
        "model": trainer.model,
    }


def main():
    print(f"Dataset: {DATASET_ID}")
    print(f"HF model folder: /{OUTPUT_DIR}/")

    results = []
    for i, cfg in enumerate(CANDIDATE_MODELS):
        print("=" * 68)
        try:
            res = finetune(
                model_name=cfg["model_name"],
                output_dir=OUTPUT_DIR,
                learning_rate=cfg["learning_rate"],
                batch_size=cfg["batch_size"],
                save_output=False,
                write_csv=(i == 0),
            )
        except Exception as exc:
            print(f"Skipped {cfg['model_name']} (lr={cfg['learning_rate']}): {exc}")
            continue
        results.append(res)

    if not results:
        raise SystemExit("No candidate finished training.")

    best = max(results, key=lambda r: r["best_val_accuracy"])
    best["trainer"].save_model(OUTPUT_DIR)
    best["tokenizer"].save_pretrained(OUTPUT_DIR)
    best["model"].config.save_pretrained(OUTPUT_DIR)

    print("Model | LR | Accuracy (correct rate) | Runtime (seconds)")
    for row in results:
        print(
            f"{row['model_name']} | {row['learning_rate']} | "
            f"{row['best_val_accuracy']:.4f} | {row['runtime']:.2f}"
        )
    print(
        f"\nBest Model: {best['model_name']} "
        f"(lr={best['learning_rate']}, val_accuracy={best['best_val_accuracy']:.2%}, "
        f"runtime={best['runtime']:.2f}s)"
    )
    print(f"Done. Hugging Face-format files saved under: /{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()