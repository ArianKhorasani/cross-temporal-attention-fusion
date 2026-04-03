from __future__ import annotations
import argparse
import json
import math
import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


EEG_CANON_ORDER = [
    "delta", "theta", "lowalpha", "highalpha", "lowbeta",
    "highbeta", "lowgamma", "middlegamma", "attention", "meditation",
]

def _safe_float(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")

class SequenceWindowDataset(Dataset):

    def __init__(
        self,
        sequences_dir: Path,
        include_pids: Optional[List[str]] = None,
        window_len_s: float = 5.0,
        phys_hz: float = 16.0,
        tol_phys: float = 0.5,
        tol_eeg: float = 0.8,
        require_both: bool = True,
        min_phys_tokens: int = 60,
        min_eeg_tokens: int = 6,
    ):
        self.root = Path(sequences_dir)
        assert self.root.exists(), f"Missing sequences dir: {self.root}"

        self.window_len_s = float(window_len_s)
        self.phys_hz = float(phys_hz)
        self.tol_phys = float(tol_phys)
        self.tol_eeg = float(tol_eeg)
        self.require_both = bool(require_both)
        self.min_phys_tokens = int(min_phys_tokens)
        self.min_eeg_tokens = int(min_eeg_tokens)

        files: List[Path] = []
        for pdir in sorted(self.root.glob("P*/")):
            pid = pdir.name.strip().lstrip("P")
            if include_pids is not None and pid not in include_pids:
                continue
            files.extend(sorted(pdir.glob("win_*.npz")))

        kept: List[Path] = []
        for f in files:
            try:
                with np.load(f) as z:
                    zfiles = set(z.files)
                    has_eeg = any(k.startswith("eeg_") and k.endswith("_t") and z[k].size > 0 for k in zfiles)
                    has_phys = any(k in zfiles and z[k].size > 0 for k in ["bvp_t","eda_t","temp_t","hr_t"])
                    if self.require_both and not (has_eeg and has_phys):
                        continue
                    kept.append(f)
            except Exception:
                continue
        if not kept:
            raise RuntimeError("No valid NPZ windows found after filtering.")
        self.files = kept

    def __len__(self) -> int:
        return len(self.files)

    @staticmethod
    def _nearest_fill(
        grid_t: np.ndarray,
        t: np.ndarray,
        x: np.ndarray,
        m: np.ndarray,
        tol: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if t.size == 0:
            return np.full_like(grid_t, np.nan, dtype=float), np.zeros_like(grid_t, dtype=np.uint8)
        order = np.argsort(t)
        t = t[order]
        x = x[order]
        m = m[order]
        out = np.full_like(grid_t, np.nan, dtype=float)
        valid = np.zeros_like(grid_t, dtype=np.uint8)
        for i, gt in enumerate(grid_t):
            j = int(np.argmin(np.abs(t - gt)))
            if m[j] == 1 and abs(float(t[j] - gt)) <= tol:
                out[i] = float(x[j])
                valid[i] = 1
        return out, valid

    def _load_sample(self, path: Path) -> Dict[str, np.ndarray]:
        z = np.load(path)
        zfiles = set(z.files)

        grid = np.arange(0.0, self.window_len_s, 1.0 / self.phys_hz, dtype=float)

        def get(name: str):
            return z[name].astype(float) if name in zfiles else np.array([], dtype=float)

        bvp_t, bvp_x, bvp_m = get("bvp_t"), get("bvp_x"), get("bvp_m")
        eda_t, eda_x, eda_m = get("eda_t"), get("eda_x"), get("eda_m")
        tmp_t, tmp_x, tmp_m = get("temp_t"), get("temp_x"), get("temp_m")
        hr_t,  hr_x,  hr_m  = get("hr_t"),  get("hr_x"),  get("hr_m")

        bvp_f, _ = self._nearest_fill(grid, bvp_t, bvp_x, bvp_m, tol=self.tol_phys)
        eda_f, _ = self._nearest_fill(grid, eda_t, eda_x, eda_m, tol=self.tol_phys)
        tmp_f, _ = self._nearest_fill(grid, tmp_t, tmp_x, tmp_m, tol=self.tol_phys)
        hr_f,  _ = self._nearest_fill(grid, hr_t,  hr_x,  hr_m,  tol=self.tol_phys)

        phys_x = np.stack([bvp_f, eda_f, tmp_f, hr_f], axis=-1)  # (S_phys, 4)
        phys_m = (np.isfinite(phys_x).any(axis=-1)).astype(np.uint8)

        eeg_t_key = None
        for base in EEG_CANON_ORDER:
            k = f"eeg_{base}_t"
            if k in zfiles and z[k].size > 0:
                eeg_t_key = k
                break
        if eeg_t_key is None:
            for k in zfiles:
                if k.startswith("eeg_") and k.endswith("_t") and z[k].size > 0:
                    eeg_t_key = k
                    break

        if eeg_t_key is None:
            eeg_t = np.array([], dtype=float)
            eeg_x = np.zeros((0, len(EEG_CANON_ORDER)), dtype=float)
            eeg_m = np.zeros((0,), dtype=np.uint8)
        else:
            eeg_t = z[eeg_t_key].astype(float)  # native EEG token clock for this window
            feats = []
            for ch in EEG_CANON_ORDER:
                t_key = f"eeg_{ch}_t"
                x_key = f"eeg_{ch}_x"
                m_key = f"eeg_{ch}_m"
                if t_key in zfiles and x_key in zfiles and m_key in zfiles:
                    x_filled, _ = self._nearest_fill(
                        eeg_t, z[t_key].astype(float), z[x_key].astype(float), z[m_key].astype(np.uint8), tol=self.tol_eeg
                    )
                else:
                    x_filled = np.full_like(eeg_t, np.nan, dtype=float)
                feats.append(x_filled)
            eeg_x = np.stack(feats, axis=-1)  # (S_eeg, C)
            eeg_m = (np.isfinite(eeg_x).any(axis=-1)).astype(np.uint8)

        if self.require_both:
            if eeg_t.size < self.min_eeg_tokens or phys_m.sum() < self.min_phys_tokens:
                return {"skip": True}

        ar = _safe_float(z["arousal"]) if "arousal" in zfiles else float("nan")
        va = _safe_float(z["valence"]) if "valence" in zfiles else float("nan")
        pid = str(z["participant"]) if "participant" in zfiles else ""

        return {
            "skip": False,
            "eeg_t": eeg_t,
            "eeg_x": eeg_x,
            "eeg_m": eeg_m,
            "phys_t": grid,
            "phys_x": phys_x,
            "phys_m": phys_m,
            "arousal": ar,
            "valence": va,
            "pid": pid,
        }

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        return self._load_sample(self.files[idx])


def pad_and_stack(batch: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    batch = [b for b in batch if not b.get("skip", False)]

    batch = [b for b in batch if (np.sum(b.get("eeg_m", np.array([], dtype=np.uint8))) > 0)
             and (np.sum(b.get("phys_m", np.array([], dtype=np.uint8))) > 0)]
    if not batch:
        return {"empty": True}

    Se = max(x["eeg_t"].shape[0] for x in batch)
    Sp = max(x["phys_t"].shape[0] for x in batch)

    def pad(arr: np.ndarray, length: int, value: float = 0.0) -> np.ndarray:
        if arr.ndim == 1:
            out = np.full((length,), value, dtype=arr.dtype)
            out[: arr.shape[0]] = arr
            return out
        elif arr.ndim == 2:
            out = np.full((length, arr.shape[1]), value, dtype=arr.dtype)
            out[: arr.shape[0], : arr.shape[1]] = arr
            return out
        else:
            raise ValueError("Unsupported ndim in pad")

    eeg_t = np.stack([pad(x["eeg_t"], Se, 0.0) for x in batch], axis=0)
    eeg_x = np.stack([pad(x["eeg_x"], Se, np.nan) for x in batch], axis=0)
    eeg_m = np.stack([pad(x["eeg_m"], Se, 0).astype(np.uint8) for x in batch], axis=0)

    phys_t = np.stack([pad(x["phys_t"], Sp, 0.0) for x in batch], axis=0)
    phys_x = np.stack([pad(x["phys_x"], Sp, np.nan) for x in batch], axis=0)
    phys_m = np.stack([pad(x["phys_m"], Sp, 0).astype(np.uint8) for x in batch], axis=0)

    eeg_x = np.nan_to_num(eeg_x, nan=0.0)
    phys_x = np.nan_to_num(phys_x, nan=0.0)

    arousal = np.array([x["arousal"] for x in batch], dtype=float)
    valence = np.array([x["valence"] for x in batch], dtype=float)

    return {
        "empty": False,
        "eeg_t": torch.from_numpy(eeg_t).float(),
        "eeg_x": torch.from_numpy(eeg_x).float(),
        "eeg_m": torch.from_numpy(eeg_m).bool(),
        "phys_t": torch.from_numpy(phys_t).float(),
        "phys_x": torch.from_numpy(phys_x).float(),
        "phys_m": torch.from_numpy(phys_m).bool(),
        "arousal": torch.from_numpy(arousal).float(),
        "valence": torch.from_numpy(valence).float(),
    }

def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor], dim: int = 1, eps: float = 1e-6) -> torch.Tensor:
    if mask is None:
        return x.mean(dim=dim)
    m = mask.float()
    while m.ndim < x.ndim:
        m = m.unsqueeze(-1)
    num = (x * m).sum(dim=dim)
    den = m.sum(dim=dim).clamp_min(eps)
    out = num / den
    return torch.nan_to_num(out)

class TimeEncoding(nn.Module):
    def __init__(self, d_model: int, n_freqs: int = 16, max_period: float = 10.0):
        super().__init__()
        # log-space freqs in cycles/sec on [1/max_period, 10/max_period]
        freqs = torch.logspace(math.log10(1.0 / max_period), math.log10(10.0 / max_period), n_freqs)
        self.register_buffer("freqs", freqs)
        self.proj = nn.Linear(2 * n_freqs, d_model)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,S)
        w = self.freqs[None, None, :] * t[..., None]
        feats = torch.cat([torch.sin(2 * math.pi * w), torch.cos(2 * math.pi * w)], dim=-1)  # (B,S,2F)
        return self.proj(feats)

class ModalityEncoder(nn.Module):
    def __init__(self, step_dim: int, embed_dim: int = 64, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(step_dim, embed_dim)
        enc_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dropout=dropout, batch_first=True)
        try:
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        except TypeError:  # older PyTorch
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.time_enc = TimeEncoding(embed_dim)
        self.ln = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.ln(self.input_proj(x) + self.time_enc(t))
        kpm = (~mask.bool()) if mask is not None else None
        h = self.encoder(h, src_key_padding_mask=kpm)
        return torch.nan_to_num(h)

class BiCrossAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.eeg_to_phys = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)
        self.phys_to_eeg = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)

    @staticmethod
    def _fix_kpm(kpm: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if kpm is None:
            return None
        all_pad = kpm.all(dim=1)
        if all_pad.any():
            kpm = kpm.clone()
            kpm[all_pad, 0] = False
        return kpm

    def forward(
        self,
        eeg_seq: torch.Tensor,
        phys_seq: torch.Tensor,
        eeg_mask: Optional[torch.Tensor] = None,
        phys_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        kpm_phys = self._fix_kpm((~phys_mask.bool()) if phys_mask is not None else None)
        kpm_eeg = self._fix_kpm((~eeg_mask.bool()) if eeg_mask is not None else None)
        eeg_att, _ = self.eeg_to_phys(eeg_seq, phys_seq, phys_seq, key_padding_mask=kpm_phys)
        phys_att, _ = self.phys_to_eeg(phys_seq, eeg_seq, eeg_seq, key_padding_mask=kpm_eeg)
        return torch.nan_to_num(eeg_att), torch.nan_to_num(phys_att)

class ProjectionHead(nn.Module):

    def __init__(self, dim: int, hidden: int = 128, out_dim: Optional[int] = None):
        super().__init__()
        out = out_dim or dim
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, out)
        self.ln2 = nn.LayerNorm(out)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.9)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            B, S, D = x.shape
            x = x.reshape(B * S, D)
            x = self.fc1(x); x = self.act(x); x = self.ln1(x)
            x = self.fc2(x); x = self.ln2(x)
            x = x.reshape(B, S, -1)
            return torch.nan_to_num(x)
        else:
            x = self.fc1(x); x = self.act(x); x = self.ln1(x)
            x = self.fc2(x); x = self.ln2(x)
            return torch.nan_to_num(x)

class FusionGate(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid(),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.9)
                nn.init.zeros_(m.bias)

    def forward(self, z_eeg: torch.Tensor, z_phys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.net(torch.cat([z_eeg, z_phys], dim=1))
        fused = g * z_eeg + (1.0 - g) * z_phys
        return fused, g

@dataclass
class CTAFLossWeights:
    temperature: float = 0.35
    alpha_fusion: float = 0.0
    beta_temporal: float = 1.0
    gamma_cycle: float = 0.0
    tau_seconds: float = 4.0
    vic_inv: float = 0.2
    vic_var: float = 10.0
    vic_cov: float = 0.1

class CTAFModel(nn.Module):
    def __init__(
        self,
        eeg_step_dim: int,
        phys_step_dim: int,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        proj_dim: Optional[int] = None,
        loss_weights: Optional[CTAFLossWeights] = None,
        use_cross: bool = True,
        use_gate: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.weights = loss_weights or CTAFLossWeights()
        self.eps = 1e-8
        self.use_cross = use_cross
        self.use_gate = use_gate

        self.eeg_encoder = ModalityEncoder(eeg_step_dim, embed_dim, num_heads, num_layers, dropout)
        self.phys_encoder = ModalityEncoder(phys_step_dim, embed_dim, num_heads, num_layers, dropout)
        self.cross = BiCrossAttention(embed_dim, num_heads) if self.use_cross else None

        out_dim = proj_dim or embed_dim
        self.proj_eeg = ProjectionHead(embed_dim, hidden=2 * embed_dim, out_dim=out_dim)
        self.proj_phys = ProjectionHead(embed_dim, hidden=2 * embed_dim, out_dim=out_dim)
        self.proj_fused = ProjectionHead(embed_dim, hidden=2 * embed_dim, out_dim=out_dim)
        self.fuse_gate = FusionGate(embed_dim) if self.use_gate else None

    # ---- forward paths ----
    def encode_sequences(self, eeg_x, phys_x, eeg_t, phys_t, eeg_m, phys_m):
        eeg_seq = self.eeg_encoder(eeg_x, eeg_t, eeg_m)
        phys_seq = self.phys_encoder(phys_x, phys_t, phys_m)
        return eeg_seq, phys_seq

    def fuse(self, eeg_seq, phys_seq, eeg_m, phys_m):
        if self.cross is not None:
            eeg_att, phys_att = self.cross(eeg_seq, phys_seq, eeg_m, phys_m)
            zf_eeg = masked_mean(eeg_att, eeg_m, dim=1)
            zf_phys = masked_mean(phys_att, phys_m, dim=1)
        else:
            zf_eeg = masked_mean(eeg_seq, eeg_m, dim=1)
            zf_phys = masked_mean(phys_seq, phys_m, dim=1)

        z1_raw = masked_mean(eeg_seq, eeg_m, dim=1)
        z2_raw = masked_mean(phys_seq, phys_m, dim=1)
        fused_raw = self.fuse_gate(zf_eeg, zf_phys)[0] if self.fuse_gate is not None else 0.5 * (zf_eeg + zf_phys)

        p1 = self.proj_eeg(z1_raw)
        p2 = self.proj_phys(z2_raw)
        pf = self.proj_fused(fused_raw)

        z1 = F.normalize(p1, dim=1, eps=self.eps)
        z2 = F.normalize(p2, dim=1, eps=self.eps)
        zf = F.normalize(pf, dim=1, eps=self.eps)
        return z1, z2, zf, p1, p2, pf, eeg_seq, phys_seq

    # ---- losses ----
    def contrastive_loss(self, z1, z2):
        B = z1.size(0)
        if B < 2:
            return z1.new_tensor(0.0)
        T = self.weights.temperature
        z1f = F.normalize(z1.float(), dim=1, eps=self.eps)
        z2f = F.normalize(z2.float(), dim=1, eps=self.eps)
        logits_12 = torch.clamp(z1f @ z2f.t() / T, -30.0, 30.0)
        logits_21 = torch.clamp(z2f @ z1f.t() / T, -30.0, 30.0)
        targets = torch.arange(B, device=z1.device)
        loss = 0.5 * (F.cross_entropy(logits_12, targets) + F.cross_entropy(logits_21, targets))
        return torch.nan_to_num(loss)

    def temporal_alignment_loss(self, eeg_seq, phys_seq, t_eeg, t_phys, eeg_m, phys_m):
        B, Se, D = eeg_seq.shape
        Sp = phys_seq.size(1)
        Ttemp = self.weights.temperature
        tau = float(self.weights.tau_seconds)
        total = eeg_seq.new_tensor(0.0)
        count = 0

        e_tok = F.normalize(self.proj_eeg(eeg_seq.reshape(B * Se, D)), dim=1, eps=self.eps).reshape(B, Se, -1)
        p_tok = F.normalize(self.proj_phys(phys_seq.reshape(B * Sp, D)), dim=1, eps=self.eps).reshape(B, Sp, -1)
        e_tok = torch.nan_to_num(e_tok)
        p_tok = torch.nan_to_num(p_tok)

        for b in range(B):
            ve = eeg_m[b].bool() if eeg_m is not None else torch.ones(Se, dtype=torch.bool, device=eeg_seq.device)
            vp = phys_m[b].bool() if phys_m is not None else torch.ones(Sp, dtype=torch.bool, device=phys_seq.device)
            if not ve.any() or not vp.any():
                continue

            e = e_tok[b, ve, :]
            p = p_tok[b, vp, :]
            logits = torch.clamp((e.float() @ p.float().t()) / Ttemp, -30.0, 30.0)
            te = t_eeg[b, ve]
            tp = t_phys[b, vp]
            dt = (te[:, None] - tp[None, :]).abs()
            pos_mask = dt <= tau
            if (pos_mask.sum(dim=1) == 0).all():
                continue

            neg_val = torch.tensor(-1e4, dtype=logits.dtype, device=logits.device)
            pos_logits = logits.masked_fill(~pos_mask, neg_val)
            loss_e2p = (torch.logsumexp(logits, dim=1) - torch.logsumexp(pos_logits, dim=1)).mean()

            pos_logits_sym = logits.t().masked_fill(~pos_mask.t(), neg_val)
            loss_p2e = (torch.logsumexp(logits.t(), dim=1) - torch.logsumexp(pos_logits_sym, dim=1)).mean()

            total = total + 0.5 * (loss_e2p + loss_p2e)
            count += 1

        if count == 0:
            return eeg_seq.new_tensor(0.0)
        return total / count

    def cycle_consistency_loss(self, eeg_seq, phys_seq, eeg_m, phys_m):
        if self.weights.gamma_cycle == 0.0:
            return eeg_seq.new_tensor(0.0)
        B, Se, D = eeg_seq.shape
        Sp = phys_seq.size(1)
        Ttemp = self.weights.temperature
        e_tok = F.normalize(self.proj_eeg(eeg_seq.reshape(B * Se, D)), dim=1, eps=self.eps).reshape(B, Se, -1)
        p_tok = F.normalize(self.proj_phys(phys_seq.reshape(B * Sp, D)), dim=1, eps=self.eps).reshape(B, Sp, -1)
        loss = eeg_seq.new_tensor(0.0)
        n = 0

        for b in range(B):
            ve = eeg_m[b].bool() if eeg_m is not None else torch.ones(Se, dtype=torch.bool, device=eeg_seq.device)
            vp = phys_m[b].bool() if phys_m is not None else torch.ones(Sp, dtype=torch.bool, device=phys_seq.device)
            if not ve.any() or not vp.any():
                continue
            e = e_tok[b, :, :]
            p = p_tok[b, :, :]
            sim_e2p = e.float() @ p.float().t() / Ttemp
            sim_p2e = p.float() @ e.float().t() / Ttemp
            neg_val = torch.tensor(-1e4, dtype=sim_e2p.dtype, device=sim_e2p.device)
            if not vp.all():
                sim_e2p = sim_e2p.masked_fill((~vp)[None, :], neg_val)
            if not ve.all():
                sim_p2e = sim_p2e.masked_fill((~ve)[None, :], neg_val)
            A = F.softmax(sim_e2p, dim=1)
            Bm = F.softmax(sim_p2e, dim=1)
            A = A / A.sum(dim=1, keepdim=True).clamp_min(1e-6)
            Bm = Bm / Bm.sum(dim=1, keepdim=True).clamp_min(1e-6)
            Cyc_e = A @ Bm
            Cyc_p = Bm @ A
            diag_e = torch.diagonal(Cyc_e, offset=0, dim1=0, dim2=1)[ve]
            diag_p = torch.diagonal(Cyc_p, offset=0, dim1=0, dim2=1)[vp]
            if diag_e.numel() > 0:
                loss = loss + (-torch.log(diag_e.clamp_min(1e-6))).mean()
                n += 1
            if diag_p.numel() > 0:
                loss = loss + (-torch.log(diag_p.clamp_min(1e-6))).mean()
                n += 1

        if n == 0:
            return eeg_seq.new_tensor(0.0)
        return loss / n

    def compute_losses(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        eeg_x, eeg_t, eeg_m = batch["eeg_x"], batch["eeg_t"], batch["eeg_m"]
        phys_x, phys_t, phys_m = batch["phys_x"], batch["phys_t"], batch["phys_m"]

        eeg_seq, phys_seq = self.encode_sequences(eeg_x, phys_x, eeg_t, phys_t, eeg_m, phys_m)
        z1, z2, zf, p1, p2, pf, _, _ = self.fuse(eeg_seq, phys_seq, eeg_m, phys_m)

        loss_contrast = self.contrastive_loss(z1, z2)
        loss_temp = self.temporal_alignment_loss(eeg_seq, phys_seq, eeg_t, phys_t, eeg_m, phys_m)
        loss_fuse = F.mse_loss(zf, 0.5 * (z1 + z2)) if self.weights.alpha_fusion != 0.0 else z1.new_tensor(0.0)
        loss_cycle = self.cycle_consistency_loss(eeg_seq, phys_seq, eeg_m, phys_m) if self.weights.gamma_cycle != 0.0 else z1.new_tensor(0.0)

        inv = F.mse_loss(p1, p2)

        def _var(p):
            std = p.float().std(dim=0) + 1e-4
            return torch.mean(F.relu(1.0 - std))

        def _cov(p):
            p = p.float() - p.float().mean(dim=0, keepdim=True)
            N = p.size(0)
            if N < 2:
                return p.new_tensor(0.0)
            c = (p.t() @ p) / (N - 1)
            off = c - torch.diag(torch.diagonal(c))
            return (off.pow(2).sum() / p.size(1))

        var = 0.5 * (_var(p1) + _var(p2))
        cov = 0.5 * (_cov(p1) + _cov(p2))
        loss_vic = self.weights.vic_inv * inv + self.weights.vic_var * var + self.weights.vic_cov * cov

        total = loss_contrast + self.weights.beta_temporal * loss_temp + self.weights.alpha_fusion * loss_fuse + self.weights.gamma_cycle * loss_cycle + loss_vic

        return {
            "total": torch.nan_to_num(total),
            "contrast": torch.nan_to_num(loss_contrast),
            "temporal": torch.nan_to_num(loss_temp),
            "fusion": torch.nan_to_num(loss_fuse),
            "cycle": torch.nan_to_num(loss_cycle),
            "vic_inv": torch.nan_to_num(self.weights.vic_inv * inv),
            "vic_var": torch.nan_to_num(self.weights.vic_var * var),
            "vic_cov": torch.nan_to_num(self.weights.vic_cov * cov),
        }


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_splits(sequences_dir: Path, val_pid: Optional[str]) -> Tuple[List[str], List[str]]:
    pids = sorted({p.name.lstrip("P") for p in sequences_dir.glob("P*/")})
    if val_pid is None:
        n = len(pids)
        k = max(1, int(0.1 * n))
        val = pids[:k]
        train = pids[k:]
    else:
        val = [str(val_pid)]
        train = [p for p in pids if p != str(val_pid)]
    return train, val

def train_one_epoch(model: CTAFModel, loader: DataLoader, opt: torch.optim.Optimizer, device: torch.device, scaler=None, amp: bool = False) -> Dict[str, float]:
    model.train()
    keys = ["total", "contrast", "temporal", "fusion", "cycle", "vic_inv", "vic_var", "vic_cov"]
    running = {k: 0.0 for k in keys}
    n = 0
    use_amp = bool(amp and device.type == "cuda")
    for batch in loader:
        if batch.get("empty", False):
            continue
        # For contrast/covariance stability, avoid size-1 effective batch
        if batch["eeg_x"].size(0) < 2:
            continue
        for k in ["eeg_x", "eeg_t", "eeg_m", "phys_x", "phys_t", "phys_m"]:
            batch[k] = batch[k].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
        if scaler is not None and use_amp:
            with ctx:
                losses = model.compute_losses(batch)
            scaler.scale(losses["total"]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            with ctx:
                losses = model.compute_losses(batch)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        for k in keys:
            running[k] += float(losses.get(k, torch.tensor(0.0)).detach().item())
        n += 1
    return {k: (running[k] / max(n, 1)) for k in keys}

@torch.no_grad()
def evaluate_ssl(model: CTAFModel, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    keys = ["total", "contrast", "temporal", "fusion", "cycle", "vic_inv", "vic_var", "vic_cov"]
    running = {k: 0.0 for k in keys}
    n = 0
    for batch in loader:
        if batch.get("empty", False):
            continue
        if batch["eeg_x"].size(0) < 1:
            continue
        for k in ["eeg_x", "eeg_t", "eeg_m", "phys_x", "phys_t", "phys_m"]:
            batch[k] = batch[k].to(device, non_blocking=True)
        losses = model.compute_losses(batch)
        for k in keys:
            running[k] += float(losses.get(k, torch.tensor(0.0)).detach().item())
        n += 1
    return {k: (running[k] / max(n, 1)) for k in keys}

@torch.no_grad()
def extract_embeddings(model: CTAFModel, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    feats: List[np.ndarray] = []
    ar_list: List[np.ndarray] = []
    va_list: List[np.ndarray] = []
    for batch in loader:
        if batch.get("empty", False):
            continue
        if batch["eeg_x"].size(0) == 0:
            continue
        for k in ["eeg_x", "eeg_t", "eeg_m", "phys_x", "phys_t", "phys_m", "arousal", "valence"]:
            batch[k] = batch[k].to(device, non_blocking=True)
        eeg_seq, phys_seq = model.encode_sequences(batch["eeg_x"], batch["phys_x"], batch["eeg_t"], batch["phys_t"], batch["eeg_m"], batch["phys_m"])
        z1, z2, zf, _, _, _, _, _ = model.fuse(eeg_seq, phys_seq, batch["eeg_m"], batch["phys_m"])
        feats.append(zf.detach().cpu().numpy())
        ar_list.append(batch["arousal"].detach().cpu().numpy())
        va_list.append(batch["valence"].detach().cpu().numpy())
    if not feats:
        return np.zeros((0, model.embed_dim), dtype=float), np.zeros((0,), dtype=float), np.zeros((0,), dtype=float)
    X = np.concatenate(feats, axis=0)
    ar = np.concatenate(ar_list, axis=0)
    va = np.concatenate(va_list, axis=0)
    return X, ar, va


def parse_args():
    ap = argparse.ArgumentParser(
        description="Train CTAF (time-aware, VICReg-regularized) on K-EmoCon sequences + linear probe eval"
    )
    ap.add_argument("--data_dir", type=str, required=True, help="Processed dir containing manifest.json & sequences/")
    ap.add_argument("--output_dir", type=str, default="./runs/ctaf", help="Where to save checkpoints & logs")
    ap.add_argument("--val_pid", type=str, default=None, help="Hold-out participant id (e.g., '1') for validation")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=4)

    # Loss hyper-params
    ap.add_argument("--tau", type=float, default=4.0)
    ap.add_argument("--temperature", type=float, default=0.35)
    ap.add_argument("--alpha_fusion", type=float, default=0.0)
    ap.add_argument("--beta_temporal", type=float, default=1.0)
    ap.add_argument("--gamma_cycle", type=float, default=0.0)
    ap.add_argument("--vic_inv", type=float, default=0.2)
    ap.add_argument("--vic_var", type=float, default=10.0)
    ap.add_argument("--vic_cov", type=float, default=0.1)

    # Architecture
    ap.add_argument("--embed_dim", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)

    # Data/tokenization tolerances (None → use manifest values if present)
    ap.add_argument("--phys_hz", type=float, default=None)
    ap.add_argument("--tol_phys", type=float, default=None)
    ap.add_argument("--tol_eeg", type=float, default=None)
    ap.add_argument("--min_phys_tokens", type=int, default=None)
    ap.add_argument("--min_eeg_tokens", type=int, default=None)

    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    return ap.parse_args()

def main():
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Expected manifest.json in {data_dir}")
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    sequences_dir = Path(manifest.get("sequences_dir", str(data_dir / "sequences")))
    window_len_s = float(manifest.get("window_length_s", 5.0))
    m_phys_hz = float(manifest.get("phys_hz", 16.0))
    m_tol_phys = float(manifest.get("tol_phys", 0.5))
    m_tol_eeg = float(manifest.get("tol_eeg", 0.8))
    m_min_phys = int(manifest.get("min_phys_tokens_save", 60))
    m_min_eeg = int(manifest.get("min_eeg_tokens_save", 6))

    phys_hz = args.phys_hz if args.phys_hz is not None else m_phys_hz
    tol_phys = args.tol_phys if args.tol_phys is not None else m_tol_phys
    tol_eeg = args.tol_eeg if args.tol_eeg is not None else m_tol_eeg
    min_phys_tokens = args.min_phys_tokens if args.min_phys_tokens is not None else m_min_phys
    min_eeg_tokens = args.min_eeg_tokens if args.min_eeg_tokens is not None else m_min_eeg

    print(f"[Config] Using window_len={window_len_s:.1f}s, phys_hz={phys_hz}, tol_phys={tol_phys}, tol_eeg={tol_eeg}, "
          f"min_phys_tokens={min_phys_tokens}, min_eeg_tokens={min_eeg_tokens}")

    train_pids, val_pids = build_splits(sequences_dir, args.val_pid)
    train_ds = SequenceWindowDataset(
        sequences_dir,
        include_pids=train_pids,
        window_len_s=window_len_s,
        phys_hz=phys_hz,
        tol_phys=tol_phys,
        tol_eeg=tol_eeg,
        require_both=True,
        min_phys_tokens=min_phys_tokens,
        min_eeg_tokens=min_eeg_tokens,
    )
    val_ds = SequenceWindowDataset(
        sequences_dir,
        include_pids=val_pids,
        window_len_s=window_len_s,
        phys_hz=phys_hz,
        tol_phys=tol_phys,
        tol_eeg=tol_eeg,
        require_both=True,
        min_phys_tokens=min_phys_tokens,
        min_eeg_tokens=min_eeg_tokens,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=pad_and_stack,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=pad_and_stack,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loss_weights = CTAFLossWeights(
        temperature=args.temperature,
        alpha_fusion=args.alpha_fusion,
        beta_temporal=args.beta_temporal,
        gamma_cycle=args.gamma_cycle,
        tau_seconds=args.tau,
        vic_inv=args.vic_inv,
        vic_var=args.vic_var,
        vic_cov=args.vic_cov,
    )

    model = CTAFModel(
        eeg_step_dim=len(EEG_CANON_ORDER),
        phys_step_dim=4,
        embed_dim=args.embed_dim,
        num_heads=args.heads,
        num_layers=args.layers,
        dropout=args.dropout,
        proj_dim=args.embed_dim,
        loss_weights=loss_weights,
        use_cross=True,
        use_gate=True,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    def lr_lambda(e):
        if e < args.warmup_epochs:
            return max(1e-3, (e + 1) / max(1, args.warmup_epochs))
        t = (e - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    os.makedirs(args.output_dir, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        tr = train_one_epoch(model, train_loader, opt, device, scaler, amp=(args.amp and device.type == "cuda"))
        va = evaluate_ssl(model, val_loader, device)
        print(
            f"[Epoch {epoch:02d}] lr={opt.param_groups[0]['lr']:.2e} | "
            f"train: total={tr['total']:.4f} | contr={tr['contrast']:.4f} | temp={tr['temporal']:.4f} "
            f"| fuse={tr.get('fusion',0.0):.4f} | cyc={tr.get('cycle',0.0):.4f} "
            f"| vic_inv={tr.get('vic_inv',0.0):.4f} | vic_var={tr.get('vic_var',0.0):.4f} | vic_cov={tr.get('vic_cov',0.0):.4f}"
        )
        print(
            f"           valid: total={va['total']:.4f} | contr={va['contrast']:.4f} | temp={va['temporal']:.4f} "
            f"| fuse={va.get('fusion',0.0):.4f} | cyc={va.get('cycle',0.0):.4f} "
            f"| vic_inv={va.get('vic_inv',0.0):.4f} | vic_var={va.get('vic_var',0.0):.4f} | vic_cov={va.get('vic_cov',0.0):.4f}"
        )

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "args": vars(args),
            "val_loss": va["total"],
        }
        torch.save(ckpt, Path(args.output_dir) / f"ctaf_epoch{epoch:02d}.pt")
        if va["total"] < best_val:
            best_val = va["total"]
            torch.save(ckpt, Path(args.output_dir) / "ctaf_best.pt")
        scheduler.step()

    print("Self-supervised training complete. Best val total loss:", best_val)

    Xtr, ar_tr, va_tr = extract_embeddings(model, train_loader, device)
    Xva, ar_va, va_va = extract_embeddings(model, val_loader, device)

    def _finite(x: np.ndarray) -> np.ndarray:
        return np.isfinite(x)

    mtr = _finite(ar_tr) & _finite(va_tr)
    mva = _finite(ar_va) & _finite(va_va)
    Xtr, ar_tr, va_tr = Xtr[mtr], ar_tr[mtr], va_tr[mtr]
    Xva, ar_va, va_va = Xva[mva], ar_va[mva], va_va[mva]

    if Xtr.shape[0] == 0 or Xva.shape[0] == 0:
        print("[Probe] Not enough labeled windows for evaluation; skipping.")
        return

    D = Xtr.shape[1]
    head = nn.Linear(D, 2).to(device)
    opt_h = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    Xtr_t = torch.from_numpy(Xtr).float().to(device)
    Ytr_t = torch.from_numpy(np.stack([ar_tr, va_tr], axis=1)).float().to(device)
    Xva_t = torch.from_numpy(Xva).float().to(device)
    Yva_t = torch.from_numpy(np.stack([ar_va, va_va], axis=1)).float().to(device)

    def mae(a, b):
        return float(torch.mean(torch.abs(a - b)).item())

    def pearson(a, b):
        a = a - a.mean(dim=0, keepdim=True)
        b = b - b.mean(dim=0, keepdim=True)
        num = (a * b).sum(dim=0)
        den = (a.square().sum(dim=0).clamp_min(1e-6) * b.square().sum(dim=0).clamp_min(1e-6)).sqrt()
        r = (num / den).clamp(-1, 1)
        return [float(r[0].item()), float(r[1].item())]

    head.train()
    for _ in range(300):
        opt_h.zero_grad(set_to_none=True)
        pred = head(Xtr_t)
        loss = F.mse_loss(pred, Ytr_t)
        loss.backward()
        opt_h.step()

    head.eval()
    with torch.no_grad():
        pred_tr = head(Xtr_t)
        pred_va = head(Xva_t)
        mae_tr = mae(pred_tr, Ytr_t)
        mae_va = mae(pred_va, Yva_t)
        r_tr = pearson(pred_tr, Ytr_t)
        r_va = pearson(pred_va, Yva_t)

    print(f"[Probe] Train MAE={mae_tr:.3f} (ar,val) r={r_tr}")
    print(f"[Probe] Valid MAE={mae_va:.3f} (ar,val) r={r_va}")

if __name__ == "__main__":
    main()
