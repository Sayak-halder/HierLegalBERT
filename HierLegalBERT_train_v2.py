"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                  HiLegalBERT  —  Training Script  v2.0  (FINAL)             ║
║         Hierarchical Legal BERT for Indian Supreme Court Judgments           ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Architecture:                                                               ║
║    Level 1  SentenceEncoder   BERT-base + ScriptTypeEmbedding               ║
║    Level 2  DocumentEncoder   4-layer transformer + SectionTypeEncoding      ║
║    Heads    NER / Clause / Judgment / Contradiction                          ║
║    Loss     UncertaintyWeightedLoss  (Kendall et al.)                        ║
║                                                                              ║
║  Fixes over v1.0:                                                            ║
║    • GPU tensor → .item() before history append  (fixes plot crash)         ║
║    • validate() returns Python float  (not CUDA tensor)                     ║
║    • save_plots() casts all values to float before matplotlib               ║
║    • Judgment head: binary option for small "partly" class                  ║
║    • Scheduler.step() called correctly inside accumulation block            ║
║    • Confusion matrix printed alongside classification report               ║
║    • train.jsonl / val.jsonl paths from pipeline v3.0                       ║
║                                                                              ║
║  P100 / T4 (16 GB) optimised:                                               ║
║    Gradient checkpointing · Mixed precision · Gradient accumulation         ║
║                                                                              ║
║  Kaggle usage:                                                               ║
║    1. Run hilegalbert_pipeline_v3.py first → train.jsonl + val.jsonl        ║
║    2. Set TRAIN_PATH / VAL_PATH below                                        ║
║    3. Runtime → GPU P100                                                     ║
║    4. Run All                                                                ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────

import json, os, warnings, logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from transformers import BertTokenizer, BertModel
from collections import Counter
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore", message="enable_nested_tensor")
logging.getLogger("transformers").setLevel(logging.ERROR)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Paths — pipeline v3.0 outputs train.jsonl and val.jsonl directly
TRAIN_PATH     = "C:\\Users\\halde\\Desktop\\MY WORK\\BERT\\output\\train.jsonl"
VAL_PATH       = "C:\\Users\\halde\\Desktop\\MY WORK\\BERT\\output\\val.jsonl"
CHECKPOINT_DIR = "C:\\Users\\halde\\Desktop\\MY WORK\\BERT\\output\\checkpoints"
PLOTS_DIR      = "C:\\Users\\halde\\Desktop\\MY WORK\\BERT\\output\\plots"

# Model
BERT_MODEL     = "bert-base-uncased"
MAX_TOKENS     = 128
MAX_SENTS      = 30
N_DOC_LAYERS   = 4
N_SECTIONS     = 5
N_TOKEN_TYPES  = 3

# Task labels
N_NER_LABELS      = 11
N_CLAUSE_LABELS   = 10
N_CONTRA_LABELS   = 3

# Judgment head mode:
#   "binary"  → dismissed=0 / allowed=1  (merges "partly" into "allowed")
#               recommended when "partly" support < 50 in val set
#   "three"   → dismissed=0 / allowed=1 / partly=2
JUDGMENT_MODE     = "binary"
N_JUDGMENT_LABELS = 2 if JUDGMENT_MODE == "binary" else 3

# Training
BATCH_SIZE     = 4
ACCUM_STEPS    = 2          # effective batch = BATCH_SIZE * ACCUM_STEPS = 8
EPOCHS         = 10
LR             = 1e-5       # novel layers
BERT_LR        = 2e-5       # BERT fine-tune
WEIGHT_DECAY   = 0.01
GRAD_CLIP      = 1.0
PATIENCE       = 3
NUM_WORKERS    = 2
USE_AMP        = True
SEED           = 42

# Label maps
SECTION2ID = {
    "preamble": 0, "facts": 1, "arguments": 2,
    "analysis": 3, "order": 4,
}
CLAUSE_NAMES = {
    0:"bail", 1:"penalty", 2:"jurisdiction", 3:"liability",
    4:"prosecution_withdrawal", 5:"tax_assets", 6:"constitutional",
    7:"evidence", 8:"precedent", 9:"other",
}
NER_LABELS = [
    "O","B-PARTY","I-PARTY","B-COURT","I-COURT",
    "B-IPC","I-IPC","B-DATE","I-DATE","B-CITATION","I-CITATION",
]

# ─────────────────────────────────────────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────────────────────────────────────────

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


def log(msg):
    print(f"  {msg}")


def remap_judgment_label(label: int) -> int:
    """
    Binary mode: merge partly(2) → allowed(1).
    Three mode: pass through unchanged.
    """
    if JUDGMENT_MODE == "binary":
        return min(label, 1)
    return label


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────

class HiLegalDataset(Dataset):
    """
    Reads train.jsonl / val.jsonl produced by pipeline v3.0.
    All documents already have a valid judgment_label (0, 1, or 2).
    Tokenization happens at construction time (cached in RAM).
    """

    def __init__(
        self,
        path: str,
        tokenizer: BertTokenizer,
        max_tokens: int = MAX_TOKENS,
        max_sents:  int = MAX_SENTS,
    ):
        self.tokenizer  = tokenizer
        self.max_tokens = max_tokens
        self.max_sents  = max_sents
        self.data       = []
        skipped         = 0

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                lbl = doc.get("judgment_label")
                if lbl is None or lbl not in {0, 1, 2}:
                    skipped += 1
                    continue
                try:
                    self.data.append(self._process(doc))
                except Exception:
                    skipped += 1

        log(f"Loaded {len(self.data)} docs  |  skipped {skipped}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    def _process(self, doc: dict) -> dict:
        tok = self.tokenizer
        T   = self.max_tokens
        S   = self.max_sents

        input_ids_list     = []
        attn_mask_list     = []
        script_ids_list    = []
        ner_labels_list    = []
        section_ids_list   = []
        clause_labels_list = []

        for sec_name in ["preamble","facts","arguments","analysis","order"]:
            sec_id    = SECTION2ID[sec_name]
            sentences = doc.get("sections", {}).get(sec_name, [])

            for sent in sentences:
                tokens       = sent.get("tokens", [])
                script_word  = sent.get("token_type_ids", [])
                clause_label = int(sent.get("clause_label", 9))

                if not tokens:
                    continue

                enc = tok(
                    tokens,
                    is_split_into_words = True,
                    truncation          = True,
                    max_length          = T,
                    padding             = "max_length",
                    return_tensors      = "pt",
                )
                ids      = enc["input_ids"].squeeze(0)
                mask     = enc["attention_mask"].squeeze(0)
                word_ids = enc.word_ids()

                aligned_script = []
                for wid in word_ids:
                    if wid is None:
                        aligned_script.append(2)
                    elif wid < len(script_word):
                        aligned_script.append(int(script_word[wid]))
                    else:
                        aligned_script.append(2)
                aligned_script = (
                    aligned_script[:T] + [2] * (T - len(aligned_script))
                )

                # NER: all -100 until real annotation is available
                ner = [-100] * T

                input_ids_list.append(ids)
                attn_mask_list.append(mask)
                script_ids_list.append(
                    torch.tensor(aligned_script, dtype=torch.long)
                )
                ner_labels_list.append(torch.tensor(ner, dtype=torch.long))
                section_ids_list.append(sec_id)
                clause_labels_list.append(clause_label)

        # Handle empty document edge case
        if not input_ids_list:
            input_ids_list     = [torch.full((T,), tok.pad_token_id,
                                              dtype=torch.long)]
            attn_mask_list     = [torch.zeros(T, dtype=torch.long)]
            script_ids_list    = [torch.full((T,), 2, dtype=torch.long)]
            ner_labels_list    = [torch.full((T,), -100, dtype=torch.long)]
            section_ids_list   = [0]
            clause_labels_list = [-100]

        # Truncate / pad to MAX_SENTS
        n_real = min(len(input_ids_list), S)
        pad_n  = S - n_real

        input_ids_list     = input_ids_list[:n_real]
        attn_mask_list     = attn_mask_list[:n_real]
        script_ids_list    = script_ids_list[:n_real]
        ner_labels_list    = ner_labels_list[:n_real]
        section_ids_list   = section_ids_list[:n_real]
        clause_labels_list = clause_labels_list[:n_real]

        if pad_n > 0:
            pad_id  = torch.full((T,), tok.pad_token_id, dtype=torch.long)
            pad_msk = torch.zeros(T, dtype=torch.long)
            pad_scr = torch.full((T,), 2, dtype=torch.long)
            pad_ner = torch.full((T,), -100, dtype=torch.long)
            input_ids_list     += [pad_id]  * pad_n
            attn_mask_list     += [pad_msk] * pad_n
            script_ids_list    += [pad_scr] * pad_n
            ner_labels_list    += [pad_ner] * pad_n
            section_ids_list   += [0]       * pad_n
            clause_labels_list += [-100]    * pad_n

        # Remap judgment label for binary / three-class mode
        raw_label     = int(doc["judgment_label"])
        mapped_label  = remap_judgment_label(raw_label)

        return {
            "input_ids":            torch.stack(input_ids_list),
            "token_attention_mask": torch.stack(attn_mask_list),
            "script_type_ids":      torch.stack(script_ids_list),
            "section_type_ids":     torch.tensor(section_ids_list,
                                                  dtype=torch.long),
            "doc_attention_mask":   torch.tensor(
                                        [1] * n_real + [0] * pad_n,
                                        dtype=torch.long),
            "ner_labels":           torch.stack(ner_labels_list),
            "clause_labels":        torch.tensor(clause_labels_list,
                                                  dtype=torch.long),
            "judgment_label":       torch.tensor(mapped_label,
                                                  dtype=torch.long),
            "contra_pairs":         [],
        }


def collate_fn(batch: list) -> dict:
    keys = [
        "input_ids", "token_attention_mask", "script_type_ids",
        "section_type_ids", "doc_attention_mask",
        "ner_labels", "clause_labels",
    ]
    collated = {k: torch.stack([d[k] for d in batch]) for k in keys}
    collated["judgment_labels"] = torch.stack(
        [d["judgment_label"] for d in batch]
    )

    all_pairs, all_labels = [], []
    for i, d in enumerate(batch):
        for pair in d["contra_pairs"]:
            if len(pair) == 3:
                sent_a, sent_b, label = pair
                all_pairs.append((i, int(sent_a), int(sent_b), int(label)))
                all_labels.append(int(label))

    collated["contra_pairs"]  = all_pairs
    collated["contra_labels"] = (
        torch.tensor(all_labels, dtype=torch.long)
        if all_labels else
        torch.empty(0, dtype=torch.long)
    )
    return collated


# ─────────────────────────────────────────────────────────────────────────────
# MODEL ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────

class ScriptTypeEmbedding(nn.Module):
    """
    Novel Component 1.
    Learns distinct 768-dim vectors for legal / numeric / general tokens.
    Initialised near-zero to avoid disrupting pretrained BERT weights.
    """
    def __init__(self, hidden: int, n_types: int = N_TOKEN_TYPES):
        super().__init__()
        self.embed = nn.Embedding(n_types, hidden)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.01)

    def forward(self, script_ids: torch.Tensor) -> torch.Tensor:
        return self.embed(script_ids)


class SentenceEncoder(nn.Module):
    """
    Level 1: BERT-base + ScriptTypeEmbedding.
    Processes each sentence independently.
    Script embeddings injected at the embedding stage (before transformer).
    Gradient checkpointing reduces peak VRAM on P100/T4.
    """
    def __init__(self, model_name: str = BERT_MODEL):
        super().__init__()
        self.bert        = BertModel.from_pretrained(model_name)
        self.hidden_size = self.bert.config.hidden_size
        self.script_emb  = ScriptTypeEmbedding(self.hidden_size)

    def enable_gradient_checkpointing(self):
        self.bert.gradient_checkpointing_enable()
        log("Gradient checkpointing enabled on BERT encoder")

    def forward(
        self,
        input_ids:  torch.Tensor,   # [B, S, T]
        token_mask: torch.Tensor,   # [B, S, T]
        script_ids: torch.Tensor,   # [B, S, T]
    ) -> tuple:
        B, S, T = input_ids.shape
        H = self.hidden_size

        flat_ids    = input_ids.view(B * S, T)
        flat_mask   = token_mask.view(B * S, T)
        flat_script = script_ids.view(B * S, T)

        # Build combined embedding: word + position + segment + script
        emb      = self.bert.embeddings
        word_emb = emb.word_embeddings(flat_ids)
        pos_ids  = torch.arange(T, device=flat_ids.device).expand(B * S, T)
        pos_emb  = emb.position_embeddings(pos_ids)
        seg_ids  = torch.zeros(B * S, T, dtype=torch.long,
                               device=flat_ids.device)
        seg_emb  = emb.token_type_embeddings(seg_ids)
        scr_emb  = self.script_emb(flat_script)

        # Sum all 4 embedding types
        combined = word_emb + pos_emb + seg_emb + scr_emb
        combined = emb.LayerNorm(combined)
        combined = emb.dropout(combined)

        # Extended attention mask for BERT encoder
        ext_mask = flat_mask[:, None, None, :].to(dtype=combined.dtype)
        ext_mask = (1.0 - ext_mask) * -10000.0

        enc_out      = self.bert.encoder(combined, attention_mask=ext_mask)
        seq_out      = enc_out.last_hidden_state          # [B*S, T, H]
        cls_vectors  = seq_out[:, 0, :].view(B, S, H)    # [B, S, H]
        token_hidden = seq_out.view(B, S, T, H)           # [B, S, T, H]

        return cls_vectors, token_hidden


class SectionTypeEncoding(nn.Module):
    """
    Novel Component 2.
    Learned section-type embeddings (preamble/facts/arguments/analysis/order)
    added to sentence [CLS] vectors before the document encoder.
    Encodes structural role, not just sequential position.
    """
    def __init__(self, hidden: int, n_sections: int = N_SECTIONS):
        super().__init__()
        self.embed = nn.Embedding(n_sections, hidden)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

    def forward(
        self,
        cls_vectors:      torch.Tensor,   # [B, S, H]
        section_type_ids: torch.Tensor,   # [B, S]
    ) -> torch.Tensor:
        return cls_vectors + self.embed(section_type_ids)


class DocumentEncoder(nn.Module):
    """
    Level 2: 4-layer transformer over sentence [CLS] vectors.
    Prepends a learnable document [CLS] token.
    Handles document-level padding via src_key_padding_mask.
    """
    def __init__(self, hidden: int, n_layers: int = N_DOC_LAYERS):
        super().__init__()
        self.section_encoding = SectionTypeEncoding(hidden)
        self.doc_cls_token    = nn.Parameter(
            torch.randn(1, 1, hidden) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = hidden,
            nhead           = 8,
            dim_feedforward = hidden * 4,
            dropout         = 0.1,
            batch_first     = True,
            norm_first      = True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers
        )

    def forward(
        self,
        cls_vectors:        torch.Tensor,   # [B, S, H]
        section_type_ids:   torch.Tensor,   # [B, S]
        doc_attention_mask: torch.Tensor,   # [B, S]  1=real 0=pad
    ) -> tuple:
        B, S, H = cls_vectors.shape

        x = self.section_encoding(cls_vectors, section_type_ids)

        doc_cls = self.doc_cls_token.expand(B, 1, H)
        x = torch.cat([doc_cls, x], dim=1)             # [B, S+1, H]

        # PyTorch mask convention: True = IGNORE
        cls_mask     = torch.zeros(B, 1, dtype=torch.bool, device=x.device)
        sent_mask    = ~doc_attention_mask.bool()
        padding_mask = torch.cat([cls_mask, sent_mask], dim=1)  # [B, S+1]

        out = self.transformer(x, src_key_padding_mask=padding_mask)

        doc_cls_out  = out[:, 0, :]    # [B, H]
        sent_vectors = out[:, 1:, :]   # [B, S, H]

        return sent_vectors, doc_cls_out


class NERHead(nn.Module):
    """Token-level NER using Level 1 token hidden states."""
    def __init__(self, hidden: int, n_labels: int = N_NER_LABELS):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, n_labels))

    def forward(self, token_hidden: torch.Tensor) -> torch.Tensor:
        return self.net(token_hidden)   # [B, S, T, n_labels]


class ClauseHead(nn.Module):
    """Sentence-level clause classification using Level 2 sentence vectors."""
    def __init__(self, hidden: int, n_labels: int = N_CLAUSE_LABELS):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, n_labels))

    def forward(self, sent_vectors: torch.Tensor) -> torch.Tensor:
        return self.net(sent_vectors)   # [B, S, n_labels]


class JudgmentHead(nn.Module):
    """Document-level judgment prediction using Level 2 doc [CLS] vector."""
    def __init__(self, hidden: int, n_labels: int = N_JUDGMENT_LABELS):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden // 2, n_labels),
        )

    def forward(self, doc_cls: torch.Tensor) -> torch.Tensor:
        return self.mlp(doc_cls)        # [B, n_labels]


class ContradictionHead(nn.Module):
    """Sentence-pair NLI head: concat(a, b, a-b, a*b) → MLP."""
    def __init__(self, hidden: int, n_labels: int = N_CONTRA_LABELS):
        super().__init__()
        self.out_features = n_labels
        self.mlp = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, n_labels),
        )

    def forward(
        self,
        sent_vectors: torch.Tensor,   # [B, S, H]
        pairs: list,
    ) -> torch.Tensor:
        if not pairs:
            return torch.empty(
                0, self.out_features, device=sent_vectors.device
            )
        logits = []
        for doc_idx, a_idx, b_idx, _ in pairs:
            a = sent_vectors[doc_idx, a_idx]
            b = sent_vectors[doc_idx, b_idx]
            logits.append(self.mlp(
                torch.cat([a, b, a - b, a * b], dim=-1)
            ))
        return torch.stack(logits)


class UncertaintyWeightedLoss(nn.Module):
    """
    Kendall et al. homoscedastic uncertainty weighting.
    Total = Σ [ 0.5 * exp(-2σᵢ) * Lᵢ + σᵢ ]
    Each task learns its own σᵢ (log_sigma initialised to 0).
    """
    def __init__(self, n_tasks: int = 4):
        super().__init__()
        self.log_sigma = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, losses: list) -> tuple:
        dev   = next(
            (l.device for l in losses if isinstance(l, torch.Tensor)), "cpu"
        )
        total = torch.tensor(0.0, device=dev)
        for i, loss_i in enumerate(losses):
            if not isinstance(loss_i, torch.Tensor):
                loss_i = torch.tensor(float(loss_i), device=dev)
            precision = torch.exp(-2.0 * self.log_sigma[i])
            total     = total + 0.5 * precision * loss_i + self.log_sigma[i]
        sigmas = torch.exp(self.log_sigma).detach()
        return total, sigmas


class HiLegalBERT(nn.Module):
    """
    HiLegalBERT: Hierarchical Legal BERT.

    Novel components:
      1. ScriptTypeEmbedding   — legal / numeric / general token types
      2. SectionTypeEncoding   — structural position in judgment hierarchy
      3. DocumentEncoder       — 4-layer cross-sentence transformer
      4. UncertaintyWeightedLoss — Kendall MTL balancing

    Four task heads:
      NER · Clause Classification · Judgment Prediction · Contradiction
    """
    def __init__(
        self,
        clause_weights:   torch.Tensor = None,
        judgment_weights: torch.Tensor = None,
    ):
        super().__init__()
        self.sentence_encoder  = SentenceEncoder(BERT_MODEL)
        H = self.sentence_encoder.hidden_size
        self.document_encoder  = DocumentEncoder(H, N_DOC_LAYERS)
        self.ner_head          = NERHead(H)
        self.clause_head       = ClauseHead(H)
        self.judgment_head     = JudgmentHead(H)
        self.contra_head       = ContradictionHead(H)
        self.uncertainty_loss  = UncertaintyWeightedLoss(n_tasks=4)

        self.register_buffer(
            "clause_weights",
            clause_weights if clause_weights is not None
            else torch.ones(N_CLAUSE_LABELS),
        )
        self.register_buffer(
            "judgment_weights",
            judgment_weights if judgment_weights is not None
            else torch.ones(N_JUDGMENT_LABELS),
        )

    def forward(self, batch: dict) -> dict:
        cls_vectors, token_hidden = self.sentence_encoder(
            batch["input_ids"],
            batch["token_attention_mask"],
            batch["script_type_ids"],
        )
        sent_vectors, doc_cls = self.document_encoder(
            cls_vectors,
            batch["section_type_ids"],
            batch["doc_attention_mask"],
        )
        return {
            "ner_logits":      self.ner_head(token_hidden),
            "clause_logits":   self.clause_head(sent_vectors),
            "judgment_logits": self.judgment_head(doc_cls),
            "contra_logits":   self.contra_head(
                                   sent_vectors, batch["contra_pairs"]
                               ),
        }

    def compute_loss(self, outputs: dict, batch: dict) -> dict:
        dev = batch["judgment_labels"].device

        # ── NER (guard: all -100 until real labels available) ─────────────────
        ner_flat = batch["ner_labels"].view(-1)
        if (ner_flat != -100).sum() > 0:
            ner_loss = F.cross_entropy(
                outputs["ner_logits"].view(-1, N_NER_LABELS),
                ner_flat, ignore_index=-100,
            )
        else:
            ner_loss = torch.tensor(0.0, device=dev)

        # ── Clause (guard: empty batch) ───────────────────────────────────────
        clause_flat  = batch["clause_labels"].view(-1)
        valid_clause = (clause_flat != -100).sum()
        if valid_clause > 0:
            clause_loss = F.cross_entropy(
                outputs["clause_logits"].view(-1, N_CLAUSE_LABELS),
                clause_flat,
                weight       = self.clause_weights,
                ignore_index = -100,
            )
        else:
            clause_loss = torch.tensor(0.0, device=dev)

        # ── Judgment ──────────────────────────────────────────────────────────
        judgment_loss = F.cross_entropy(
            outputs["judgment_logits"],
            batch["judgment_labels"],
            weight = self.judgment_weights,
        )

        # ── Contradiction (guard: no pairs) ───────────────────────────────────
        if batch["contra_labels"].numel() > 0:
            contra_loss = F.cross_entropy(
                outputs["contra_logits"],
                batch["contra_labels"],
            )
        else:
            contra_loss = torch.tensor(0.0, device=dev)

        # ── NaN guard ─────────────────────────────────────────────────────────
        task_losses = [ner_loss, clause_loss, judgment_loss, contra_loss]
        task_names  = ["ner", "clause", "judgment", "contra"]
        for i, (name, loss) in enumerate(zip(task_names, task_losses)):
            if torch.isnan(loss) or torch.isinf(loss):
                log(f"[WARN] {name}_loss={loss.item():.4f} → replaced with 0")
                task_losses[i] = torch.tensor(0.0, device=dev)

        # ── Uncertainty-weighted total ─────────────────────────────────────────
        total, sigmas = self.uncertainty_loss(task_losses)

        return {
            "total":    total,
            "ner":      task_losses[0].item(),
            "clause":   task_losses[1].item(),
            "judgment": task_losses[2].item(),
            "contra":   task_losses[3].item(),
            "sigmas":   sigmas.cpu().tolist(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# CLASS WEIGHT COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_class_weights(
    dataset,
    n_classes: int,
    label_key: str,
) -> torch.Tensor:
    """
    Inverse frequency weighting clipped to [0.1, 10.0].
    Prevents extreme weights from destabilising training.
    """
    counter = Counter()
    if label_key == "clause_labels":
        for d in dataset:
            counter.update(
                l for l in d[label_key].tolist() if l != -100
            )
    else:
        for d in dataset:
            counter[d[label_key].item()] += 1

    total   = max(sum(counter.values()), 1)
    weights = torch.ones(n_classes)
    for c in range(n_classes):
        if counter[c] > 0:
            w = total / (n_classes * counter[c])
            weights[c] = float(np.clip(w, 0.1, 10.0))

    return weights


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def to_device(batch: dict, device: torch.device) -> dict:
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def train_epoch(
    model:       HiLegalBERT,
    loader:      DataLoader,
    optimizer:   torch.optim.Optimizer,
    scaler:      GradScaler,
    scheduler,
    device:      torch.device,
    accum_steps: int = ACCUM_STEPS,
) -> dict:
    """One training epoch with gradient accumulation and mixed precision."""
    model.train()
    totals = {
        "total": 0., "ner": 0., "clause": 0.,
        "judgment": 0., "contra": 0.,
    }
    optimizer.zero_grad()

    pbar = tqdm(enumerate(loader), total=len(loader),
                desc="  Train", leave=False)

    for step, batch in pbar:
        batch = to_device(batch, device)

        with autocast(enabled=USE_AMP and device.type == "cuda"):
            outputs   = model(batch)
            loss_info = model.compute_loss(outputs, batch)
            loss      = loss_info["total"] / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        # ← FIXED: always .item() to get Python float, never keep CUDA tensor
        totals["total"]    += loss_info["total"].item()
        totals["ner"]      += loss_info["ner"]
        totals["clause"]   += loss_info["clause"]
        totals["judgment"] += loss_info["judgment"]
        totals["contra"]   += loss_info["contra"]

        pbar.set_postfix(
            loss=f"{loss_info['total'].item():.4f}",
            j=f"{loss_info['judgment']:.3f}",
            c=f"{loss_info['clause']:.3f}",
        )

    n = len(loader)
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def validate(
    model:  HiLegalBERT,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Returns validation loss as Python float."""
    model.eval()
    total = 0.0
    for batch in loader:
        batch = to_device(batch, device)
        with autocast(enabled=USE_AMP and device.type == "cuda"):
            outputs   = model(batch)
            loss_info = model.compute_loss(outputs, batch)
        # ← FIXED: .item() inside loop — total stays a Python float
        total += loss_info["total"].item()
    return total / len(loader)


@torch.no_grad()
def evaluate(
    model:  HiLegalBERT,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    """Compute macro F1 for all active task heads."""
    model.eval()
    preds  = {t: [] for t in ["clause", "judgment", "contra", "ner"]}
    labels = {t: [] for t in ["clause", "judgment", "contra", "ner"]}

    for batch in loader:
        batch   = to_device(batch, device)
        outputs = model(batch)

        # Clause
        mask_c = batch["clause_labels"] != -100
        preds["clause"].extend(
            outputs["clause_logits"].argmax(-1)[mask_c].cpu().numpy()
        )
        labels["clause"].extend(
            batch["clause_labels"][mask_c].cpu().numpy()
        )

        # Judgment
        preds["judgment"].extend(
            outputs["judgment_logits"].argmax(-1).cpu().numpy()
        )
        labels["judgment"].extend(
            batch["judgment_labels"].cpu().numpy()
        )

        # NER
        mask_n = batch["ner_labels"] != -100
        if mask_n.any():
            preds["ner"].extend(
                outputs["ner_logits"].argmax(-1)[mask_n].cpu().numpy()
            )
            labels["ner"].extend(
                batch["ner_labels"][mask_n].cpu().numpy()
            )

        # Contradiction
        if outputs["contra_logits"].numel() > 0:
            preds["contra"].extend(
                outputs["contra_logits"].argmax(-1).cpu().numpy()
            )
            labels["contra"].extend(
                batch["contra_labels"].cpu().numpy()
            )

    def f1(p, l):
        if not l:
            return 0.0
        return float(f1_score(l, p, average="macro", zero_division=0))

    return {
        "clause_f1":   f1(preds["clause"],   labels["clause"]),
        "judgment_f1": f1(preds["judgment"], labels["judgment"]),
        "ner_f1":      f1(preds["ner"],      labels["ner"]),
        "contra_f1":   f1(preds["contra"],   labels["contra"]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────────────────────────────────────

def save_plots(history: dict, save_dir: str = PLOTS_DIR):
    """
    Saves loss and F1 curves as PNG.
    FIXED: casts all values to Python float before passing to matplotlib.
    Handles mismatched epoch counts between loss and F1.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Force Python floats — guards against any stray CUDA tensors
    train_loss = [float(v) for v in history["train_loss"]]
    val_loss   = [float(v) for v in history["val_loss"]]
    n_epochs   = len(train_loss)
    loss_x     = list(range(1, n_epochs + 1))
    f1_x       = history.get("f1_epochs", loss_x)

    # ── Loss plot ─────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(loss_x, train_loss, "b-o", label="Train Loss")
    ax.plot(loss_x, val_loss,   "r-o", label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("HiLegalBERT — Training and Validation Loss")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    path = os.path.join(save_dir, "loss_curves.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    log(f"Saved {path}")

    # ── F1 plot ───────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    plotted = False
    for key, label, color, marker in [
        ("clause_f1",   "Clause F1",   "g", "s"),
        ("judgment_f1", "Judgment F1", "m", "^"),
        ("ner_f1",      "NER F1",      "c", "d"),
        ("contra_f1",   "Contra F1",   "y", "*"),
    ]:
        raw  = history.get(key, [])
        vals = [float(v) for v in raw if v is not None]
        if vals and max(vals) > 0:
            ax.plot(f1_x[:len(vals)], vals,
                    f"{color}-{marker}", label=label)
            plotted = True

    if not plotted:
        ax.text(
            0.5, 0.5, "No F1 > 0 recorded yet",
            ha="center", va="center", transform=ax.transAxes,
            fontsize=14, color="gray",
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1")
    ax.set_title("HiLegalBERT — Task F1 Scores")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    path = os.path.join(save_dir, "f1_curves.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    log(f"Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# FINAL EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def print_final_report(
    model:      HiLegalBERT,
    val_loader: DataLoader,
    device:     torch.device,
):
    """
    Detailed per-class report for judgment head.
    Warns if any class has insufficient support.
    """
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in val_loader:
            batch = to_device(batch, device)
            out   = model(batch)
            all_preds.extend(
                out["judgment_logits"].argmax(-1).cpu().numpy()
            )
            all_labels.extend(
                batch["judgment_labels"].cpu().numpy()
            )

    support = Counter(all_labels)

    if JUDGMENT_MODE == "binary":
        target_names = ["dismissed", "allowed"]
    else:
        target_names = ["dismissed", "allowed", "partly"]

    print("\n  Judgment label support in val set:")
    for i, name in enumerate(target_names):
        n = support[i]
        warn = "  ← LOW" if n < 20 else ""
        print(f"    {name:12s}: {n} samples{warn}")

    if JUDGMENT_MODE == "three" and support[2] < 20:
        print(
            "\n  [TIP] 'partly' support is too low for reliable macro F1."
            "\n  Set JUDGMENT_MODE = 'binary' to merge partly→allowed"
            "\n  until pipeline v3.0 gives you more data."
        )

    print("\n  Classification report:")
    print(classification_report(
        all_labels, all_preds,
        target_names=target_names,
        zero_division=0,
    ))

    cm = confusion_matrix(all_labels, all_preds,
                          labels=list(range(len(target_names))))
    print("  Confusion matrix (rows=actual, cols=predicted):")
    header = "".join(f"{n:>12s}" for n in target_names)
    print(f"  {'':12s}{header}")
    for i, name in enumerate(target_names):
        row = "".join(f"{v:>12d}" for v in cm[i])
        print(f"  {name:12s}{row}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 65)
    print("  HiLegalBERT  —  Training  v2.0")
    print("=" * 65)
    print(f"  Device         : {DEVICE}")
    if DEVICE.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU            : {props.name}")
        print(f"  VRAM           : {props.total_memory / 1e9:.1f} GB")
    print(f"  AMP (fp16)     : {USE_AMP and DEVICE.type == 'cuda'}")
    print(f"  Judgment mode  : {JUDGMENT_MODE}  "
          f"({N_JUDGMENT_LABELS} classes)")
    print(f"  Effective batch: {BATCH_SIZE} × {ACCUM_STEPS} = "
          f"{BATCH_SIZE * ACCUM_STEPS}")
    print(f"  MAX_SENTS      : {MAX_SENTS}   MAX_TOKENS: {MAX_TOKENS}")
    print()

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)

    # ── Data ──────────────────────────────────────────────────────────────────
    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_PATH}\n"
            f"Run hilegalbert_pipeline_v3.py first."
        )

    print("Loading datasets...")
    train_set = HiLegalDataset(TRAIN_PATH, tokenizer)
    val_set   = HiLegalDataset(VAL_PATH,   tokenizer)

    # ── Class weights ─────────────────────────────────────────────────────────
    clause_w  = compute_class_weights(
        train_set, N_CLAUSE_LABELS, "clause_labels"
    )
    judgment_w = compute_class_weights(
        train_set, N_JUDGMENT_LABELS, "judgment_label"
    )
    log(f"Clause weights   : {[round(w, 3) for w in clause_w.tolist()]}")
    log(f"Judgment weights : {[round(w, 3) for w in judgment_w.tolist()]}")

    # ── DataLoaders ───────────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )
    log(f"Train batches : {len(train_loader)}"
        f"  Val batches : {len(val_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = HiLegalBERT(
        clause_weights   = clause_w,
        judgment_weights = judgment_w,
    ).to(DEVICE)
    model.sentence_encoder.enable_gradient_checkpointing()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_novel  = sum(
        p.numel() for name, p in model.named_parameters()
        if any(k in name for k in [
            "script_emb", "section_encoding",
            "document_encoder", "uncertainty_loss",
        ]) and p.requires_grad
    )
    log(f"Total params  : {n_params:,}")
    log(f"Novel params  : {n_novel:,}  "
        f"({100 * n_novel // n_params}% of total)")

    # ── Two-group optimizer: BERT vs novel layers ──────────────────────────────
    bert_params  = list(model.sentence_encoder.bert.parameters())
    novel_params = [
        p for name, p in model.named_parameters()
        if "sentence_encoder.bert" not in name
    ]
    optimizer = torch.optim.AdamW([
        {"params": bert_params,  "lr": BERT_LR, "weight_decay": WEIGHT_DECAY},
        {"params": novel_params, "lr": LR,       "weight_decay": WEIGHT_DECAY},
    ])

    # ── OneCycleLR scheduler ──────────────────────────────────────────────────
    total_steps  = len(train_loader) * EPOCHS // ACCUM_STEPS
    warmup_steps = max(total_steps // 10, 1)
    scheduler    = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr          = [BERT_LR, LR],
        total_steps     = total_steps,
        pct_start       = warmup_steps / total_steps,
        anneal_strategy = "cos",
    )

    scaler = GradScaler(enabled=USE_AMP and DEVICE.type == "cuda")

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_loss   = float("inf")
    patience_count  = 0
    best_model_path = os.path.join(CHECKPOINT_DIR, "hilegalbert_best.pt")

    history = {
        "train_loss":  [],
        "val_loss":    [],
        "clause_f1":   [],
        "judgment_f1": [],
        "ner_f1":      [],
        "contra_f1":   [],
        "f1_epochs":   [],
    }

    print()
    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")

        # Train
        train_losses = train_epoch(
            model, train_loader, optimizer, scaler, scheduler, DEVICE
        )

        # Validate
        val_loss = validate(model, val_loader, DEVICE)

        # ← FIXED: store Python floats, never CUDA tensors
        history["train_loss"].append(float(train_losses["total"]))
        history["val_loss"].append(float(val_loss))

        print(
            f"  Train Loss : {train_losses['total']:.4f}"
            f"  (j={train_losses['judgment']:.3f}"
            f" c={train_losses['clause']:.3f}"
            f" n={train_losses['ner']:.3f})"
            f"  |  Val Loss : {val_loss:.4f}"
        )

        # F1 every epoch
        metrics = evaluate(model, val_loader, DEVICE)
        history["clause_f1"].append(metrics["clause_f1"])
        history["judgment_f1"].append(metrics["judgment_f1"])
        history["ner_f1"].append(metrics["ner_f1"])
        history["contra_f1"].append(metrics["contra_f1"])
        history["f1_epochs"].append(epoch)

        print(
            f"  Clause F1  : {metrics['clause_f1']:.3f}"
            f"  Judgment F1: {metrics['judgment_f1']:.3f}"
            f"  NER F1     : {metrics['ner_f1']:.3f}"
            f"  Contra F1  : {metrics['contra_f1']:.3f}"
        )

        # Log sigma values (shows uncertainty weighting learning)
        with torch.no_grad():
            sigmas = torch.exp(
                model.uncertainty_loss.log_sigma
            ).cpu().tolist()
        print(
            f"  σ(ner={sigmas[0]:.3f}"
            f" clause={sigmas[1]:.3f}"
            f" judgment={sigmas[2]:.3f}"
            f" contra={sigmas[3]:.3f})"
        )

        # ── Early stopping + checkpoint ────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "optimizer":    optimizer.state_dict(),
                "val_loss":     val_loss,
                "metrics":      metrics,
                "judgment_mode": JUDGMENT_MODE,
            }, best_model_path)
            print(f"  ✓ Best model saved  (val_loss={val_loss:.4f})")
        else:
            patience_count += 1
            print(f"  No improvement ({patience_count}/{PATIENCE})")
            if patience_count >= PATIENCE:
                print("  Early stopping triggered.")
                break

        print()

    # ── Final evaluation ──────────────────────────────────────────────────────
    print("=" * 65)
    print("Final evaluation on best checkpoint:")
    checkpoint = torch.load(best_model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])

    final = evaluate(model, val_loader, DEVICE)
    print(f"  Clause F1    : {final['clause_f1']:.4f}")
    print(f"  Judgment F1  : {final['judgment_f1']:.4f}")
    print(f"  NER F1       : {final['ner_f1']:.4f}")
    print(f"  Contra F1    : {final['contra_f1']:.4f}")

    print_final_report(model, val_loader, DEVICE)

    # ── Plots ─────────────────────────────────────────────────────────────────
    save_plots(history, PLOTS_DIR)

    print("=" * 65)
    print(f"Training complete.")
    print(f"  Best checkpoint : {best_model_path}")
    print(f"  Plots           : {PLOTS_DIR}/")
    print("=" * 65)


if __name__ == "__main__":
    main()