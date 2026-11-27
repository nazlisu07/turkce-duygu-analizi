"""BERTurk'ü e-ticaret yorumlarıyla olumlu/olumsuz sınıflandırma için ince ayarlar.

Örnek:
    python -m src.train --epochs 2 --batch-size 32
    python -m src.train --sample 20000 --push-to-hub nazlisu07/berturk-duygu-analizi
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from datasets import ClassLabel, load_dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from .config import BASE_MODEL, DATASET_NAME, ID2LABEL, LABEL2ID, LABEL_COLUMN, MAX_LENGTH, SEED, TEXT_COLUMN
from .preprocess import clean_text


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="models/berturk-duygu")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--sample", type=int, default=None, help="Hızlı deneme için kullanılacak örnek sayısı")
    p.add_argument("--push-to-hub", default=None, help="Modeli yüklenecek HF Hub reposu (ör. kullanici/model)")
    return p.parse_args()


def load_splits(sample: int | None):
    ds = load_dataset(DATASET_NAME, split="train")
    ds = ds.filter(lambda x: x[TEXT_COLUMN] is not None and len(x[TEXT_COLUMN].strip()) > 2)
    ds = ds.map(lambda x: {"text": clean_text(x[TEXT_COLUMN]), "label": int(x[LABEL_COLUMN])})
    ds = ds.select_columns(["text", "label"]).cast_column("label", ClassLabel(names=list(LABEL2ID)))
    if sample:
        ds = ds.shuffle(seed=SEED).select(range(min(sample, len(ds))))
    # %80 eğitim / %10 doğrulama / %10 test — sınıf oranları korunarak
    split = ds.train_test_split(test_size=0.2, seed=SEED, stratify_by_column="label")
    val_test = split["test"].train_test_split(test_size=0.5, seed=SEED, stratify_by_column="label")
    return split["train"], val_test["train"], val_test["test"]


class WeightedTrainer(Trainer):
    """Dengesiz sınıflar için ağırlıklı çapraz entropi (olumsuz yorumlar azınlıkta)."""

    def __init__(self, *args, class_weights: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.class_weights.to(outputs.logits.device)
        )
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro")
    return {"accuracy": accuracy_score(labels, preds), "precision": p, "recall": r, "f1_macro": f1}


def main() -> None:
    args = parse_args()
    train_ds, val_ds, test_ds = load_splits(args.sample)
    print(f"Eğitim: {len(train_ds)}  Doğrulama: {len(val_ds)}  Test: {len(test_ds)}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok = lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LENGTH)
    train_ds, val_ds, test_ds = (d.map(tok, batched=True) for d in (train_ds, val_ds, test_ds))

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(ID2LABEL), id2label=ID2LABEL, label2id=LABEL2ID
    )

    # Isınma: toplam adımların %6'sı (warmup_ratio transformers v5'te kaldırıldı)
    total_steps = math.ceil(len(train_ds) / args.batch_size) * args.epochs
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=int(0.06 * total_steps),
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=100,
        fp16=torch.cuda.is_available(),
        seed=SEED,
        report_to="none",
        push_to_hub=bool(args.push_to_hub),
        hub_model_id=args.push_to_hub,
    )

    counts = np.bincount(np.array(train_ds["label"]), minlength=len(ID2LABEL))
    class_weights = torch.tensor(len(train_ds) / (len(counts) * np.maximum(counts, 1)), dtype=torch.float)
    print("Sınıf ağırlıkları:", dict(zip(ID2LABEL.values(), class_weights.round(decimals=3).tolist())))

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer.train()

    preds = trainer.predict(test_ds)
    y_pred = np.argmax(preds.predictions, axis=-1)
    report = classification_report(preds.label_ids, y_pred, target_names=list(LABEL2ID), digits=4)
    print("\nTest sonuçları:\n" + report)

    out = Path(args.output_dir)
    trainer.save_model(out)
    tokenizer.save_pretrained(out)
    (out / "test_metrics.json").write_text(
        json.dumps(
            {"accuracy": accuracy_score(preds.label_ids, y_pred), "f1_macro": f1_score(preds.label_ids, y_pred, average="macro")},
            indent=2,
        )
    )
    if args.push_to_hub:
        trainer.push_to_hub(commit_message="BERTurk duygu analizi ince ayar")


if __name__ == "__main__":
    main()
