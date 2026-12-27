"""
BW-LEXGLUE-EU-PRISM Colab T4 GPU Multi-Backbone Trainer (Account #2 GPU).
Trains 3 diverse FP16 open-weight Transformer backbones:
  - Legal-BERT (nlpaueb/legal-bert-base-uncased)
  - RoBERTa-base (roberta-base)
  - BGE-base (BAAI/bge-base-en-v1.5)
Across:
  - --mode ecthr: ECtHR Task A (10+1) & ECtHR Task B (10+1) using Hierarchical
    3x256 Head + Salient-Interior + Tail Attention+Max Multi-Window Legal Pooling.
  - --mode eurlex: EUR-LEX (100 EuroVoc concepts) using Length-Bucketed Head+Tail
    256-token splice pooling.

Zero leakage: validation and locked test splits are kept 100% verbatim; exact
normalized train-vs-val/test duplicates are dropped ONLY from training; best
checkpoint selected strictly on official validation F1. Saves compact float32
.npz logit caches immediately after each (suite, model) completes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from scipy.special import expit
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

os.environ["TOKENIZERS_PARALLELISM"] = "false"

MODELS: List[Tuple[str, str]] = [
    ("legal_bert", "nlpaueb/legal-bert-base-uncased"),
    ("roberta_base", "roberta-base"),
    ("bge_base", "BAAI/bge-base-en-v1.5"),
]

_SALIENT_PATS = [
    re.compile(r"\b(killed|death|dead|lethal|murder|torture|inhuman|degrading|ill-treatment|detention|prison|cell)\b", re.I),
    re.compile(r"\b(arrest|remand|custody|bail|pre-trial|liberty|fair trial|hearing|tribunal|reasonable time|appeal|supreme court|judgment)\b", re.I),
    re.compile(r"\b(private life|family life|home|deportation|expulsion|religion|freedom of expression|defamation|journalist|assembly|demonstration)\b", re.I),
    re.compile(r"\b(effective remedy|domestic remedy|property|expropriation|compensation|confiscation|restitution|violated|breach|unlawful)\b", re.I),
]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def norm_text_key(text_field: Any) -> str:
    if isinstance(text_field, list):
        s = " ".join(str(p) for p in text_field)
    else:
        s = str(text_field)
    return " ".join(s.lower().split())


def extract_3_windows(text_field: Any, max_chars: int = 1800) -> Tuple[str, str, str]:
    """Strictly row-inductive Head + Salient-Interior + Tail extraction for ECtHR."""
    if isinstance(text_field, list):
        paras = [str(p).strip() for p in text_field if str(p).strip()]
    else:
        raw = str(text_field).strip()
        paras = [p.strip() for p in raw.split("\n\n") if p.strip()]
    if not paras:
        return "", "", ""

    full = "\n".join(paras)
    if len(full) <= max_chars:
        return full, full, full

    # Head
    head_parts, h_len, head_idx = [], 0, 0
    for i, p in enumerate(paras):
        if h_len + len(p) + 1 <= max_chars or not head_parts:
            head_parts.append(p)
            h_len += len(p) + 1
            head_idx = i + 1
        else:
            break
    head_txt = " ".join(head_parts)[:max_chars]

    # Tail
    tail_parts, t_len, tail_start = [], 0, len(paras)
    for i in range(len(paras) - 1, -1, -1):
        p = paras[i]
        if t_len + len(p) + 1 <= max_chars or not tail_parts:
            tail_parts.append(p)
            t_len += len(p) + 1
            tail_start = i
        else:
            break
    tail_parts.reverse()
    tail_txt = " ".join(tail_parts)[-max_chars:]

    # Salient Interior
    if head_idx < tail_start:
        interior = paras[head_idx:tail_start]
        n_int = max(len(interior), 1)
        scored = []
        for idx, p in enumerate(interior):
            hits = sum(1 for pat in _SALIENT_PATS if pat.search(p))
            scored.append((hits + 0.25 * (idx / n_int), idx, p))
        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen, m_len = [], 0
        for _, idx, p in scored:
            if m_len + len(p) + 1 <= max_chars or not chosen:
                chosen.append((idx, p))
                m_len += len(p) + 1
            if m_len >= max_chars:
                break
        chosen.sort(key=lambda x: x[0])
        mid_txt = " ".join(p for _, p in chosen)[:max_chars]
    else:
        mid_start = max(0, (len(full) - max_chars) // 2)
        mid_txt = full[mid_start:mid_start + max_chars]

    return head_txt, mid_txt, tail_txt


def eval_official_f1(Y_true: np.ndarray, logits: np.ndarray, append_none: bool) -> Tuple[float, float]:
    preds = (expit(logits) > 0.5).astype(np.int32)
    yt = Y_true.astype(np.int32)
    if append_none:
        n, c = yt.shape
        yt_e = np.zeros((n, c + 1), dtype=np.int32)
        yt_e[:, :-1] = yt
        yt_e[:, -1] = (yt.sum(axis=1) == 0).astype(np.int32)
        yp_e = np.zeros((n, c + 1), dtype=np.int32)
        yp_e[:, :-1] = preds
        yp_e[:, -1] = (preds.sum(axis=1) == 0).astype(np.int32)
        yt, preds = yt_e, yp_e
    mic = float(f1_score(yt, preds, average="micro", zero_division=0))
    mac = float(f1_score(yt, preds, average="macro", zero_division=0))
    return mic, mac


def load_suite_clean(suite: str) -> Tuple[List[Any], np.ndarray, List[Any], np.ndarray, List[Any], np.ndarray, int]:
    ds = load_dataset("coastalcph/lex_glue", suite)
    num_labels = 100 if suite == "eurlex" else 10

    def to_mat(labels_col: List[List[int]]) -> np.ndarray:
        Y = np.zeros((len(labels_col), num_labels), dtype=np.float32)
        for i, labs in enumerate(labels_col):
            for l in labs:
                if 0 <= int(l) < num_labels:
                    Y[i, int(l)] = 1.0
        return Y

    val_texts = list(ds["validation"]["text"])
    test_texts = list(ds["test"]["text"])
    Y_val = to_mat(list(ds["validation"]["labels"]))
    Y_test = to_mat(list(ds["test"]["labels"]))

    # Strict zero-overlap train-only dedup against verbatim validation & test
    holdout_keys = set(norm_text_key(t) for t in val_texts) | set(norm_text_key(t) for t in test_texts)
    tr_texts_raw = list(ds["train"]["text"])
    tr_labels_raw = list(ds["train"]["labels"])
    tr_texts, tr_labels = [], []
    dropped = 0
    for t, l in zip(tr_texts_raw, tr_labels_raw):
        if norm_text_key(t) in holdout_keys:
            dropped += 1
            continue
        tr_texts.append(t)
        tr_labels.append(l)
    Y_tr = to_mat(tr_labels)
    print(f"[{suite}] Loaded train={len(tr_texts)} (dropped {dropped} overlaps), val={len(val_texts)}, test={len(test_texts)}, C={num_labels}", flush=True)
    return tr_texts, Y_tr, val_texts, Y_val, test_texts, Y_test, num_labels


# ---------------------------------------------------------------------------
# Hierarchical 3-Window Attention+Max Legal Pooling Classifier (ECtHR A & B)
# ---------------------------------------------------------------------------
class MultiWindowDataset(Dataset):
    def __init__(self, windows: List[Tuple[str, str, str]], labels: np.ndarray, tokenizer, max_len: int = 256):
        self.labels = labels
        # Pre-tokenize all 3 windows cleanly (9,000 docs takes ~5s in Rust fast tokenizer!)
        flat = [w for tup in windows for w in tup]
        enc = tokenizer(flat, truncation=True, max_length=max_len, padding="max_length", return_tensors="np")
        n = len(windows)
        self.input_ids = enc["input_ids"].reshape(n, 3, max_len)
        self.attention_mask = enc["attention_mask"].reshape(n, 3, max_len)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
        }


class HierarchicalMultiWindowLegalClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.15):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        h = self.config.hidden_size
        self.attn_proj = nn.Sequential(
            nn.Linear(h, h // 2),
            nn.Tanh(),
            nn.Linear(h // 2, 1),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * h, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # input_ids: (B, W=3, L)
        b, w, l = input_ids.shape
        out = self.encoder(
            input_ids=input_ids.view(b * w, l),
            attention_mask=attention_mask.view(b * w, l),
        )
        # Masked mean pooling per window
        tok = out.last_hidden_state  # (B*W, L, H)
        mask = attention_mask.view(b * w, l, 1).float()
        win_emb = (tok * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        win_emb = win_emb.view(b, w, -1)  # (B, 3, H)

        scores = self.attn_proj(win_emb)  # (B, 3, 1)
        weights = torch.softmax(scores, dim=1)
        attn_pool = (win_emb * weights).sum(dim=1)
        max_pool = win_emb.max(dim=1).values
        fused = torch.cat([attn_pool, max_pool], dim=-1)
        return self.classifier(self.dropout(fused))


def train_ecthr_suite(suite: str, out_dir: Path, seed: int = 42, only_model: str | None = None) -> None:
    tr_texts, Y_tr, val_texts, Y_val, test_texts, Y_test, num_labels = load_suite_clean(suite)
    print(f"[{suite}] Extracting 3-window Head+Salient+Tail views...", flush=True)
    tr_win = [extract_3_windows(t) for t in tr_texts]
    va_win = [extract_3_windows(t) for t in val_texts]
    te_win = [extract_3_windows(t) for t in test_texts]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for short_name, hf_name in MODELS:
        if only_model and short_name != only_model:
            continue
        out_npz = out_dir / f"{suite}_{short_name}_logits.npz"
        if out_npz.exists():
            print(f"[{suite} | {short_name}] Already exists at {out_npz}, skipping.", flush=True)
            continue

        t0 = time.time()
        seed_everything(seed)
        print(f"\n=== Training {suite} | {short_name} ({hf_name}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(hf_name, use_fast=True)

        ds_tr = MultiWindowDataset(tr_win, Y_tr, tok, max_len=192)
        ds_va = MultiWindowDataset(va_win, Y_val, tok, max_len=192)
        ds_te = MultiWindowDataset(te_win, Y_test, tok, max_len=192)

        dl_tr = DataLoader(ds_tr, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)
        dl_va = DataLoader(ds_va, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
        dl_te = DataLoader(ds_te, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

        model = HierarchicalMultiWindowLegalClassifier(hf_name, num_labels=num_labels).to(device)
        epochs = 4
        accum = 1
        total_steps = math.ceil(len(dl_tr) / accum) * epochs
        lr = 3e-5 if short_name == "legal_bert" else 2.5e-5
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.10 * total_steps), num_training_steps=total_steps)
        loss_fn = nn.BCEWithLogitsLoss()
        scaler = torch.amp.GradScaler("cuda")

        best_score = -1.0
        best_val_logits = None
        best_state = None
        best_ep = 0

        for ep in range(1, epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            running_loss = 0.0
            for step, batch in enumerate(dl_tr, start=1):
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                y = batch["labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(ids, mask)
                    loss = loss_fn(logits, y) / accum
                scaler.scale(loss).backward()
                running_loss += float(loss.item()) * accum
                if step % accum == 0 or step == len(dl_tr):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()

            # Eval validation
            model.eval()
            val_preds = []
            with torch.no_grad():
                for batch in dl_va:
                    ids = batch["input_ids"].to(device, non_blocking=True)
                    mask = batch["attention_mask"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        lg = model(ids, mask)
                    val_preds.append(lg.float().cpu().numpy())
            val_logits = np.concatenate(val_preds, axis=0)
            mic, mac = eval_official_f1(Y_val, val_logits, append_none=True)
            comb = 0.5 * mic + 0.5 * mac
            print(f"  [{suite}|{short_name}] Ep {ep}/{epochs} loss={running_loss/len(dl_tr):.4f} val_mic={mic:.4f} val_mac={mac:.4f} ({time.time()-t0:.1f}s)", flush=True)
            if comb > best_score:
                best_score = comb
                best_val_logits = val_logits.copy()
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Load best validation checkpoint and score locked test
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        test_preds = []
        with torch.no_grad():
            for batch in dl_te:
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = model(ids, mask)
                test_preds.append(lg.float().cpu().numpy())
        test_logits = np.concatenate(test_preds, axis=0)
        te_mic, te_mac = eval_official_f1(Y_test, test_logits, append_none=True)
        va_mic, va_mac = eval_official_f1(Y_val, best_val_logits, append_none=True)
        elapsed = time.time() - t0
        print(f"  [SAVED {suite}|{short_name}] best_ep={best_ep} val={va_mic:.4f}/{va_mac:.4f} test={te_mic:.4f}/{te_mac:.4f} elapsed={elapsed:.1f}s", flush=True)
        np.savez_compressed(
            out_npz,
            val_logits=best_val_logits.astype(np.float32),
            test_logits=test_logits.astype(np.float32),
            best_epoch=np.array([best_ep], dtype=np.int32),
            train_secs=np.array([elapsed], dtype=np.float32),
            val_micro=np.array([va_mic], dtype=np.float32),
            val_macro=np.array([va_mac], dtype=np.float32),
            test_micro=np.array([te_mic], dtype=np.float32),
            test_macro=np.array([te_mac], dtype=np.float32),
        )
        del model, opt, sched, best_state
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Fast Length-Bucketed Head+Tail Splice Classifier (EUR-LEX, 55,000 docs)
# ---------------------------------------------------------------------------
class HeadTailEurlexDataset(Dataset):
    """Low-RAM (< 80 MB) Head+Tail splice dataset for 55k EUR-LEX documents."""
    def __init__(self, texts: List[str], labels: np.ndarray, tokenizer, max_len: int = 256, head_len: int = 192):
        self.labels = labels
        n = len(texts)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        cls_id = tokenizer.cls_token_id
        sep_id = tokenizer.sep_token_id
        tail_len = max_len - head_len - 2

        self.input_ids = np.full((n, max_len), pad_id, dtype=np.int32)
        self.lengths = np.zeros(n, dtype=np.int32)

        batch_size = 2048
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            chunk = [
                (s[:2200] + " " + s[-800:]) if len(s) > 3000 else s
                for s in texts[start:end]
            ]
            enc = tokenizer(chunk, add_special_tokens=False, truncation=True, max_length=512)
            for k, seq in enumerate(enc["input_ids"]):
                if len(seq) <= max_len - 2:
                    toks = [cls_id] + seq + [sep_id]
                else:
                    toks = [cls_id] + seq[:head_len] + seq[-tail_len:] + [sep_id]
                l = len(toks)
                self.input_ids[start + k, :l] = toks
                self.lengths[start + k] = l

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int, np.ndarray]:
        return self.input_ids[idx], int(self.lengths[idx]), self.labels[idx]


class LengthBucketBatchSampler(Sampler[List[int]]):
    def __init__(self, lengths: np.ndarray, batch_size: int, shuffle: bool = True, seed: int = 42):
        self.lengths = np.asarray(lengths, dtype=np.float64)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        n = len(self.lengths)
        if not self.shuffle:
            order = np.argsort(self.lengths)
            batches = [order[i:i + self.batch_size].tolist() for i in range(0, n, self.batch_size)]
            for b in batches:
                yield b
            return
        noisy = self.lengths + rng.uniform(-16.0, 16.0, size=n)
        order = np.argsort(noisy)
        batches = [order[i:i + self.batch_size].tolist() for i in range(0, n, self.batch_size)]
        rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def make_pad_collate(pad_id: int):
    def collate(batch: List[Tuple[np.ndarray, int, np.ndarray]]) -> Dict[str, torch.Tensor]:
        max_l = max(x[1] for x in batch)
        max_l = ((max_l + 7) // 8) * 8
        b = len(batch)
        ids = np.full((b, max_l), pad_id, dtype=np.int64)
        mask = np.zeros((b, max_l), dtype=np.int64)
        ys = np.empty((b, len(batch[0][2])), dtype=np.float32)
        for i, (arr, l, y) in enumerate(batch):
            ids[i, :l] = arr[:l]
            mask[i, :l] = 1
            ys[i] = y
        return {
            "input_ids": torch.from_numpy(ids),
            "attention_mask": torch.from_numpy(mask),
            "labels": torch.from_numpy(ys),
        }
    return collate


class MeanMaxLegalClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.15):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        h = self.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * h, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        tok = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        mean_pool = (tok * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        cls_pool = tok[:, 0, :]
        fused = torch.cat([cls_pool, mean_pool], dim=-1)
        return self.classifier(self.dropout(fused))


def train_eurlex_suite(out_dir: Path, seed: int = 42, only_model: str | None = None) -> None:
    suite = "eurlex"
    tr_texts, Y_tr, val_texts, Y_val, test_texts, Y_test, num_labels = load_suite_clean(suite)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for short_name, hf_name in MODELS:
        if only_model and short_name != only_model:
            continue
        out_npz = out_dir / f"{suite}_{short_name}_logits.npz"
        if out_npz.exists():
            print(f"[{suite} | {short_name}] Already exists at {out_npz}, skipping.", flush=True)
            continue

        t0 = time.time()
        seed_everything(seed)
        print(f"\n=== Training {suite} | {short_name} ({hf_name}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(hf_name, use_fast=True)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        collate = make_pad_collate(pad_id)

        ds_tr = HeadTailEurlexDataset(tr_texts, Y_tr, tok, max_len=192, head_len=144)
        ds_va = HeadTailEurlexDataset(val_texts, Y_val, tok, max_len=192, head_len=144)
        ds_te = HeadTailEurlexDataset(test_texts, Y_test, tok, max_len=192, head_len=144)

        tr_sampler = LengthBucketBatchSampler(ds_tr.lengths, batch_size=48, shuffle=True, seed=seed)
        dl_va = DataLoader(ds_va, batch_size=128, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)
        dl_te = DataLoader(ds_te, batch_size=128, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)

        model = MeanMaxLegalClassifier(hf_name, num_labels=num_labels).to(device)
        epochs = 4
        total_steps = len(tr_sampler) * epochs
        lr = 5e-5 if short_name == "legal_bert" else 4e-5
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
        loss_fn = nn.BCEWithLogitsLoss()
        scaler = torch.amp.GradScaler("cuda")

        best_score = -1.0
        best_val_logits = None
        best_state = None
        best_ep = 0

        for ep in range(1, epochs + 1):
            tr_sampler.set_epoch(ep)
            dl_tr = DataLoader(ds_tr, batch_sampler=tr_sampler, collate_fn=collate, num_workers=0, pin_memory=True)
            model.train()
            running_loss = 0.0
            for batch in dl_tr:
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                y = batch["labels"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(ids, mask)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                running_loss += float(loss.item())

            model.eval()
            val_preds = []
            with torch.no_grad():
                for batch in dl_va:
                    ids = batch["input_ids"].to(device, non_blocking=True)
                    mask = batch["attention_mask"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        lg = model(ids, mask)
                    val_preds.append(lg.float().cpu().numpy())
            val_logits = np.concatenate(val_preds, axis=0)
            mic, mac = eval_official_f1(Y_val, val_logits, append_none=False)
            comb = 0.5 * mic + 0.5 * mac
            print(f"  [{suite}|{short_name}] Ep {ep}/{epochs} loss={running_loss/len(dl_tr):.4f} val_mic={mic:.4f} val_mac={mac:.4f} ({time.time()-t0:.1f}s)", flush=True)
            if comb > best_score:
                best_score = comb
                best_val_logits = val_logits.copy()
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        test_preds = []
        with torch.no_grad():
            for batch in dl_te:
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = model(ids, mask)
                test_preds.append(lg.float().cpu().numpy())
        test_logits = np.concatenate(test_preds, axis=0)
        te_mic, te_mac = eval_official_f1(Y_test, test_logits, append_none=False)
        va_mic, va_mac = eval_official_f1(Y_val, best_val_logits, append_none=False)
        elapsed = time.time() - t0
        print(f"  [SAVED {suite}|{short_name}] best_ep={best_ep} val={va_mic:.4f}/{va_mac:.4f} test={te_mic:.4f}/{te_mac:.4f} elapsed={elapsed:.1f}s", flush=True)
        np.savez_compressed(
            out_npz,
            val_logits=best_val_logits.astype(np.float32),
            test_logits=test_logits.astype(np.float32),
            best_epoch=np.array([best_ep], dtype=np.int32),
            train_secs=np.array([elapsed], dtype=np.float32),
            val_micro=np.array([va_mic], dtype=np.float32),
            val_macro=np.array([va_mac], dtype=np.float32),
            test_micro=np.array([te_mic], dtype=np.float32),
            test_macro=np.array([te_mac], dtype=np.float32),
        )
        del model, opt, sched, best_state
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["ecthr_a", "ecthr_b", "eurlex"], required=True)
    ap.add_argument("--model", choices=["legal_bert", "roberta_base", "bge_base", "all"], default="all")
    ap.add_argument("--out-dir", type=str, default="/content/lexglue_eu_cache")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    only_m = None if args.model == "all" else args.model
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | suite={args.suite} | model={args.model}", flush=True)

    if args.suite in ("ecthr_a", "ecthr_b"):
        train_ecthr_suite(args.suite, out_dir, seed=args.seed, only_model=only_m)
    else:
        train_eurlex_suite(out_dir, seed=args.seed, only_model=only_m)

    print("ALL_DONE_OK", flush=True)


if __name__ == "__main__":
    main()
