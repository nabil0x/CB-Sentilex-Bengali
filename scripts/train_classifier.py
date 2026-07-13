"""
Train stance classifier on DCS-labeled data.
Uses DistilBERT-base (small, fast, works on CPU).
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight


LABELED_DIR = Path(__file__).parent.parent / "data" / "labeled"
MODELS_DIR = Path(__file__).parent.parent / "models"

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 256
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 3e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL2ID = {"HAWKISH": 0, "DOVISH": 1, "NEUTRAL": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class StanceDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def load_data():
    df = pd.read_csv(LABELED_DIR / "sentences_labeled_dcs.csv")
    df["label_id"] = df["stance_label"].map(LABEL2ID)
    print(f"Loaded {len(df)} sentences")
    print(f"Label distribution:\n{df['stance_label'].value_counts()}\n")
    return df


def prepare_data(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"].values, df["label_id"].values,
        test_size=0.2, random_state=42, stratify=df["label_id"].values,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train,
    )
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}\n")
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        outputs = model(ids, attention_mask=mask, labels=labels)
        loss = outputs.loss
        logits = outputs.logits

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(ids, attention_mask=mask, labels=labels)
            total_loss += outputs.loss.item()
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return avg_loss, accuracy, macro_f1, all_preds, all_labels


def main():
    print(f"Device: {DEVICE}\n")

    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data(df)

    print(f"Loading model: {MODEL_NAME}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    ).to(DEVICE)

    # Class weights for imbalanced data
    weights = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y_train)
    class_weights = torch.tensor(weights, dtype=torch.float).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    train_loader = DataLoader(StanceDataset(X_train, y_train, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(StanceDataset(X_val, y_val, tokenizer, MAX_LEN), batch_size=BATCH_SIZE)
    test_loader = DataLoader(StanceDataset(X_test, y_test, tokenizer, MAX_LEN), batch_size=BATCH_SIZE)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    print(f"\n=== Training ({EPOCHS} epochs, {len(train_loader)} batches/epoch) ===\n")
    best_val_f1 = 0
    history = []

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, DEVICE)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, DEVICE)

        print(f"Epoch {epoch+1}/{EPOCHS}  |  Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}  |  Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}")

        history.append({"epoch": epoch+1, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            save_path = MODELS_DIR / "best_model"
            save_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            print(f"  → Saved (val_f1={val_f1:.4f})")

    # Test
    print(f"\n=== Test Results ===")
    model = DistilBertForSequenceClassification.from_pretrained(MODELS_DIR / "best_model").to(DEVICE)
    test_loss, test_acc, test_f1, test_preds, test_labels = evaluate(model, test_loader, DEVICE)

    target_names = ["HAWKISH", "DOVISH", "NEUTRAL"]
    report = classification_report(test_labels, test_preds, target_names=target_names)
    cm = confusion_matrix(test_labels, test_preds)

    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Macro-F1: {test_f1:.4f}\n")
    print(report)
    print("Confusion Matrix:")
    print(cm)

    results = {
        "model": MODEL_NAME,
        "device": str(DEVICE),
        "test_accuracy": float(test_acc),
        "test_macro_f1": float(test_f1),
        "classification_report": classification_report(test_labels, test_preds, target_names=target_names, output_dict=True),
        "confusion_matrix": cm.tolist(),
        "training_history": history,
        "params": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LEARNING_RATE, "max_len": MAX_LEN},
    }

    with open(MODELS_DIR / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {MODELS_DIR / 'training_results.json'}")
    print(f"\n{'='*50}\nDone!")


if __name__ == "__main__":
    main()
