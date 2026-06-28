"""
HingLegalBERT – Training on Real Dataset (FULLY CORRECTED & SPEED-OPTIMISED)
============================================================================
Fixes applied:
  1. NaN guard in compute_loss for NER & clause when all targets are -100
  2. Skip documents with invalid judgment_label (not in {0,1,2})
  3. Safeguard against empty loss leading to NaN
  4. Speed optimisations: MAX_SENTS=30, BATCH_SIZE=4, EPOCHS=3, tqdm, num_workers

Usage:
  1. Prepare your JSONL data (with valid judgment_label in 0,1,2)
  2. Install: pip install transformers torch scikit-learn tqdm
  3. Run: python train_hinglegal_final.py
"""

import json, os, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from typing import List, Tuple, Dict
import numpy as np
from sklearn.metrics import f1_score
from tqdm import tqdm

# ─────────────── Configuration ───────────────
MODEL_NAME = "bert-base-uncased"        # use "prajjwal1/bert-tiny" for lightning‑fast test
MAX_SENT_LEN = 128
MAX_SENTS = 30
BATCH_SIZE = 4
EPOCHS = 3
LR = 1e-5
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 2

# Label mappings
NER_LABELS = ["O", "B-PARTY", "I-PARTY", "B-COURT", "I-COURT",
              "B-IPC", "I-IPC", "B-DATE", "I-DATE", "B-CITATION", "I-CITATION"]
NER2ID = {l: i for i, l in enumerate(NER_LABELS)}
N_NER_LABELS = len(NER_LABELS)
N_CLAUSE_LABELS = 10
N_JUDGMENT_LABELS = 3
N_CONTRA_LABELS = 3
N_SECTIONS = 5
N_TOKEN_TYPES = 3

# ─────────────── Dataset ───────────────

class HingLegalDataset(Dataset):
    """Dataset that reads the actual HingLegal JSONL format.
    Skips documents with missing or invalid judgment_label.
    """
    VALID_JUDGMENT_LABELS = {0, 1, 2}

    def __init__(self, path: str, tokenizer: BertTokenizer,
                 max_sent_len: int = MAX_SENT_LEN,
                 max_sents: int = MAX_SENTS):
        self.tokenizer = tokenizer
        self.max_sent_len = max_sent_len
        self.max_sents = max_sents
        self.data = []
        skipped = 0
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                doc = json.loads(line)
                lbl = doc.get("judgment_label")
                if lbl is None or lbl not in self.VALID_JUDGMENT_LABELS:
                    skipped += 1
                    continue
                self.data.append(self._process_doc(doc))
        if skipped:
            print(f"  Skipped {skipped} docs due to missing/invalid judgment_label")

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]
        
    SECTION2ID = {
        "preamble": 0,
        "facts": 1,
        "arguments": 2,
        "analysis": 3,
        "order": 4
    }

    def _process_doc(self, doc: dict) -> dict:
        sent_tokens = []
        sent_attention_mask = []
        sent_script_ids = []
        sent_ner_labels = []
        section_type_ids = []
        clause_labels = []

        sections = doc.get("sections", {})

        for sec_name in ["preamble", "facts", "arguments", "analysis", "order"]:
            sec_id = self.SECTION2ID[sec_name]
            sentences = sections.get(sec_name, [])

            for sent in sentences:
                tokens = sent["tokens"]
                script_type_word = sent["token_type_ids"]
                clause_label = sent.get("clause_label", -100)

                encoding = self.tokenizer(
                    tokens,
                    is_split_into_words=True,
                    truncation=True,
                    max_length=self.max_sent_len,
                    padding='max_length',
                    return_tensors='pt'
                )
                input_ids = encoding['input_ids'].squeeze(0)
                attn_mask = encoding['attention_mask'].squeeze(0)
                word_ids = encoding.word_ids()

                aligned_script = []
                for word_idx in word_ids:
                    if word_idx is None:
                        aligned_script.append(2)
                    else:
                        if word_idx < len(script_type_word):
                            aligned_script.append(script_type_word[word_idx])
                        else:
                            aligned_script.append(2)

                aligned_script = aligned_script[:self.max_sent_len]
                aligned_script += [2] * (self.max_sent_len - len(aligned_script))
                aligned_ner = [-100] * self.max_sent_len

                sent_tokens.append(input_ids)
                sent_attention_mask.append(attn_mask)
                sent_script_ids.append(torch.tensor(aligned_script, dtype=torch.long))
                sent_ner_labels.append(torch.tensor(aligned_ner, dtype=torch.long))
                section_type_ids.append(sec_id)
                clause_labels.append(clause_label)

        # Truncate / pad to max_sents
        if len(sent_tokens) > self.max_sents:
            sent_tokens = sent_tokens[:self.max_sents]
            sent_attention_mask = sent_attention_mask[:self.max_sents]
            sent_script_ids = sent_script_ids[:self.max_sents]
            sent_ner_labels = sent_ner_labels[:self.max_sents]
            section_type_ids = section_type_ids[:self.max_sents]
            clause_labels = clause_labels[:self.max_sents]
            pad_sents = 0
        else:
            pad_sents = self.max_sents - len(sent_tokens)

        if pad_sents > 0:
            pad_token_id = torch.full((pad_sents, self.max_sent_len),
                                      self.tokenizer.pad_token_id, dtype=torch.long)
            pad_mask = torch.zeros(pad_sents, self.max_sent_len, dtype=torch.long)
            pad_script = torch.full((pad_sents, self.max_sent_len), 2, dtype=torch.long)
            pad_ner = torch.full((pad_sents, self.max_sent_len), -100, dtype=torch.long)
            pad_section = [0] * pad_sents
            pad_clause = [-100] * pad_sents

            sent_tokens.extend(pad_token_id)
            sent_attention_mask.extend(pad_mask)
            sent_script_ids.extend(pad_script)
            sent_ner_labels.extend(pad_ner)
            section_type_ids.extend(pad_section)
            clause_labels.extend(pad_clause)

        return {
            "input_ids": torch.stack(sent_tokens),
            "token_attention_mask": torch.stack(sent_attention_mask),
            "script_type_ids": torch.stack(sent_script_ids),
            "section_type_ids": torch.tensor(section_type_ids, dtype=torch.long),
            "doc_attention_mask": torch.tensor(
                [1]* (self.max_sents - pad_sents) + [0]*pad_sents, dtype=torch.long
            ),
            "ner_labels": torch.stack(sent_ner_labels),
            "clause_labels": torch.tensor(clause_labels, dtype=torch.long),
            "judgment_label": torch.tensor(doc["judgment_label"], dtype=torch.long),
            "contra_pairs": []
        }


def collate_fn(batch: List[dict]) -> dict:
    keys = ["input_ids", "token_attention_mask", "script_type_ids",
            "section_type_ids", "doc_attention_mask", "ner_labels", "clause_labels"]
    collated = {}
    for k in keys:
        collated[k] = torch.stack([d[k] for d in batch], dim=0)
    collated["judgment_labels"] = torch.stack([d["judgment_label"] for d in batch])
    all_pairs = []
    all_contra_labels = []
    for i, d in enumerate(batch):
        for pair in d["contra_pairs"]:
            if len(pair) == 3:
                sent_a, sent_b, label = pair
                all_pairs.append((i, sent_a, sent_b, label))
                all_contra_labels.append(label)
    collated["contra_pairs"] = all_pairs
    collated["contra_labels"] = torch.tensor(all_contra_labels, dtype=torch.long) \
                                if all_contra_labels else torch.empty(0, dtype=torch.long)
    return collated


# ─────────────── Model ───────────────

class ScriptTypeEmbedding(nn.Module):
    def __init__(self, hidden_size, n_types):
        super().__init__()
        self.embed = nn.Embedding(n_types, hidden_size)
        nn.init.normal_(self.embed.weight, mean=0, std=0.01)
    def forward(self, script_ids):
        return self.embed(script_ids)

class SentenceEncoder(nn.Module):
    def __init__(self, model_name=MODEL_NAME):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.hidden_size = self.bert.config.hidden_size
        self.script_embed = ScriptTypeEmbedding(self.hidden_size, N_TOKEN_TYPES)

    def forward(self, input_ids, token_mask, script_ids):
        B, S, T = input_ids.shape
        flat_ids = input_ids.view(B*S, T)
        flat_mask = token_mask.view(B*S, T)
        flat_script = script_ids.view(B*S, T)

        word_emb = self.bert.embeddings.word_embeddings(flat_ids)
        pos_ids = torch.arange(T, device=flat_ids.device).expand(B*S, T)
        pos_emb = self.bert.embeddings.position_embeddings(pos_ids)
        tok_type = torch.zeros(B*S, T, dtype=torch.long, device=flat_ids.device)
        seg_emb = self.bert.embeddings.token_type_embeddings(tok_type)
        script_emb = self.script_embed(flat_script)

        combined = word_emb + pos_emb + seg_emb + script_emb
        combined = self.bert.embeddings.LayerNorm(combined)
        combined = self.bert.embeddings.dropout(combined)

        ext_mask = flat_mask[:, None, None, :].to(dtype=combined.dtype)
        ext_mask = (1.0 - ext_mask) * -10000.0
        enc_out = self.bert.encoder(combined, attention_mask=ext_mask)
        seq_out = enc_out.last_hidden_state
        cls_vectors = seq_out[:, 0, :].view(B, S, -1)
        token_hidden = seq_out.view(B, S, T, -1)
        return cls_vectors, token_hidden

class SectionTypeEncoding(nn.Module):
    def __init__(self, hidden_size, n_sections):
        super().__init__()
        self.embed = nn.Embedding(n_sections, hidden_size)
        nn.init.normal_(self.embed.weight, mean=0, std=0.02)
    def forward(self, cls_vectors, section_ids):
        return cls_vectors + self.embed(section_ids)

class DocumentEncoder(nn.Module):
    def __init__(self, hidden_size, n_layers=4):
        super().__init__()
        self.section_encoding = SectionTypeEncoding(hidden_size, N_SECTIONS)
        self.doc_cls_token = nn.Parameter(torch.randn(1, 1, hidden_size))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=8, dim_feedforward=hidden_size*4,
            dropout=0.1, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, cls_vectors, section_ids, doc_mask):
        B, S, H = cls_vectors.shape
        x = self.section_encoding(cls_vectors, section_ids)
        doc_cls = self.doc_cls_token.expand(B, 1, H)
        x = torch.cat([doc_cls, x], dim=1)
        cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=doc_mask.device)
        full_mask = torch.cat([cls_mask, ~doc_mask.bool()], dim=1)
        out = self.transformer(x, src_key_padding_mask=full_mask)
        return out[:, 1:, :], out[:, 0, :]

# Task heads (unchanged)
class NERHead(nn.Module):
    def __init__(self, hidden_size, n_labels):
        super().__init__()
        self.dropout = nn.Dropout(0.1)
        self.linear = nn.Linear(hidden_size, n_labels)
    def forward(self, token_hidden):
        return self.linear(self.dropout(token_hidden))

class ClauseHead(nn.Module):
    def __init__(self, hidden_size, n_labels):
        super().__init__()
        self.dropout = nn.Dropout(0.1)
        self.linear = nn.Linear(hidden_size, n_labels)
    def forward(self, sent_vectors):
        return self.linear(self.dropout(sent_vectors))

class JudgmentHead(nn.Module):
    def __init__(self, hidden_size, n_labels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size//2, n_labels)
        )
    def forward(self, doc_cls):
        return self.mlp(doc_cls)

class ContradictionHead(nn.Module):
    def __init__(self, hidden_size, n_labels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size*4, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, n_labels)
        )
    def forward(self, sent_vectors, pairs):
        logits = []
        for doc_idx, a_idx, b_idx, _ in pairs:
            a = sent_vectors[doc_idx, a_idx]
            b = sent_vectors[doc_idx, b_idx]
            feat = torch.cat([a, b, a - b, a * b])
            logits.append(self.mlp(feat))
        if logits:
            return torch.stack(logits)
        return torch.empty(0, self.mlp[-1].out_features, device=sent_vectors.device)

class UncertaintyWeightedLoss(nn.Module):
    def __init__(self, n_tasks=4):
        super().__init__()
        self.log_sigma = nn.Parameter(torch.zeros(n_tasks))
    def forward(self, losses):
        total = torch.tensor(0.0, device=losses[0].device)
        for i, loss_i in enumerate(losses):
            precision = torch.exp(-2 * self.log_sigma[i])
            total = total + 0.5 * precision * loss_i + self.log_sigma[i]
        return total, torch.exp(self.log_sigma).detach()

class HingLegalBERT(nn.Module):
    def __init__(self):
        super().__init__()
        self.sentence_encoder = SentenceEncoder()
        h = self.sentence_encoder.hidden_size
        self.document_encoder = DocumentEncoder(h, n_layers=4)
        self.ner_head = NERHead(h, N_NER_LABELS)
        self.clause_head = ClauseHead(h, N_CLAUSE_LABELS)
        self.judgment_head = JudgmentHead(h, N_JUDGMENT_LABELS)
        self.contra_head = ContradictionHead(h, N_CONTRA_LABELS)
        self.uncertainty_loss = UncertaintyWeightedLoss(n_tasks=4)
        self.register_buffer('clause_weights', torch.ones(N_CLAUSE_LABELS))

    def forward(self, batch):
        cls_vec, tok_hid = self.sentence_encoder(
            batch["input_ids"], batch["token_attention_mask"], batch["script_type_ids"]
        )
        sent_vec, doc_cls = self.document_encoder(
            cls_vec, batch["section_type_ids"], batch["doc_attention_mask"]
        )
        ner_logits = self.ner_head(tok_hid)
        clause_logits = self.clause_head(sent_vec)
        judgment_logits = self.judgment_head(doc_cls)
        contra_logits = self.contra_head(sent_vec, batch["contra_pairs"])
        return {
            "ner_logits": ner_logits,
            "clause_logits": clause_logits,
            "judgment_logits": judgment_logits,
            "contra_logits": contra_logits,
        }

    def compute_loss(self, outputs, batch):
        # NER loss – guard against fully -100 targets
        ner_labels_flat = batch["ner_labels"].view(-1)
        if (ner_labels_flat != -100).sum() == 0:
            ner_loss = torch.tensor(0.0, device=ner_labels_flat.device)
        else:
            ner_loss = F.cross_entropy(
                outputs["ner_logits"].view(-1, N_NER_LABELS),
                ner_labels_flat, ignore_index=-100
            )

        # Clause loss – guard against fully -100 targets (shouldn't happen but safe)
        clause_labels_flat = batch["clause_labels"].view(-1)
        if (clause_labels_flat != -100).sum() == 0:
            clause_loss = torch.tensor(0.0, device=clause_labels_flat.device)
        else:
            clause_loss = F.cross_entropy(
                outputs["clause_logits"].view(-1, N_CLAUSE_LABELS),
                clause_labels_flat,
                weight=self.clause_weights, ignore_index=-100
            )

        # Judgment loss – always has valid labels
        judgment_loss = F.cross_entropy(
            outputs["judgment_logits"], batch["judgment_labels"]
        )

        # Contradiction loss – guard already present
        if batch["contra_labels"].numel() > 0:
            contra_loss = F.cross_entropy(
                outputs["contra_logits"], batch["contra_labels"]
            )
        else:
            contra_loss = torch.tensor(0.0, device=ner_loss.device)

        total, sigmas = self.uncertainty_loss(
            [ner_loss, clause_loss, judgment_loss, contra_loss]
        )
        return {
            "total": total,
            "ner": ner_loss.item(),
            "clause": clause_loss.item(),
            "judgment": judgment_loss.item(),
            "contra": contra_loss.item(),
            "sigmas": sigmas.cpu().numpy().tolist()
        }


# ─────────────── Training & Evaluation ───────────────

def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc="Training", leave=False)
    for batch in pbar:
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
        optimizer.zero_grad()
        outputs = model(batch)
        loss_info = model.compute_loss(outputs, batch)
        loss = loss_info["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    ner_preds, ner_labels_all = [], []
    clause_preds, clause_labels_all = [], []
    judg_preds, judg_labels_all = [], []
    contra_preds, contra_labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)
            outputs = model(batch)
            # NER
            ner_logits = outputs["ner_logits"]
            ner_label = batch["ner_labels"]
            mask = ner_label != -100
            ner_preds.extend(ner_logits.argmax(-1)[mask].cpu().numpy())
            ner_labels_all.extend(ner_label[mask].cpu().numpy())
            # Clause
            clause_logits = outputs["clause_logits"]
            clause_label = batch["clause_labels"]
            mask_c = clause_label != -100
            clause_preds.extend(clause_logits.argmax(-1)[mask_c].cpu().numpy())
            clause_labels_all.extend(clause_label[mask_c].cpu().numpy())
            # Judgment
            judgment_logits = outputs["judgment_logits"]
            judg_preds.extend(judgment_logits.argmax(-1).cpu().numpy())
            judg_labels_all.extend(batch["judgment_labels"].cpu().numpy())
            # Contradiction
            if outputs["contra_logits"].numel() > 0:
                contra_preds.extend(outputs["contra_logits"].argmax(-1).cpu().numpy())
                contra_labels_all.extend(batch["contra_labels"].cpu().numpy())
    ner_f1 = f1_score(ner_labels_all, ner_preds, average='macro') if ner_labels_all else 0
    clause_f1 = f1_score(clause_labels_all, clause_preds, average='macro') if clause_labels_all else 0
    judg_f1 = f1_score(judg_labels_all, judg_preds, average='macro') if judg_labels_all else 0
    contra_f1 = f1_score(contra_labels_all, contra_preds, average='macro') if contra_labels_all else 0
    return {"ner_f1": ner_f1, "clause_f1": clause_f1,
            "judgment_f1": judg_f1, "contra_f1": contra_f1}


def main():
    print(f"Using device: {DEVICE}")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    # Update with your actual paths
    train_path = "train.jsonl"  # path to your training data
    val_path = None   # set to val.jsonl if available, otherwise random split

    if not os.path.exists(train_path):
        print(f"ERROR: {train_path} not found.")
        return

    train_dataset = HingLegalDataset(train_path, tokenizer)
    if val_path and os.path.exists(val_path):
        val_dataset = HingLegalDataset(val_path, tokenizer)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                collate_fn=collate_fn, num_workers=NUM_WORKERS)
    else:
        n_train = int(0.8 * len(train_dataset))
        n_val = len(train_dataset) - n_train
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(42)
        )
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                collate_fn=collate_fn, num_workers=NUM_WORKERS)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=NUM_WORKERS)

    model = HingLegalBERT().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    print(f"Train docs: {len(train_dataset)} | Val docs: {len(val_dataset)}")

    for epoch in range(1, EPOCHS+1):
        train_loss = train_epoch(model, train_loader, optimizer, DEVICE)
        print(f"Epoch {epoch:2d}/{EPOCHS} | Train Loss: {train_loss:.4f}", end="")
        if val_loader:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    for k, v in batch.items():
                        if isinstance(v, torch.Tensor):
                            batch[k] = v.to(DEVICE)
                    outputs = model(batch)
                    loss_info = model.compute_loss(outputs, batch)
                    val_loss += loss_info["total"].item()
            val_loss /= len(val_loader)
            print(f" | Val Loss: {val_loss:.4f}")
            if epoch % 2 == 0 or epoch == EPOCHS:
                metrics = evaluate(model, val_loader, DEVICE)
                print(f"         Metrics: NER F1={metrics['ner_f1']:.3f} "
                      f"Clause F1={metrics['clause_f1']:.3f} "
                      f"Judgment F1={metrics['judgment_f1']:.3f} "
                      f"Contra F1={metrics['contra_f1']:.3f}")
        else:
            print()

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/hinglegal_prototype.pt")
    print("Training complete. Model saved to checkpoints/hinglegal_prototype.pt")

if __name__ == "__main__":
    main()