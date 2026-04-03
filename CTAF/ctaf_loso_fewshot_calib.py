from __future__ import annotations
import argparse, json, math, os, time
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from train_ctaf_sequences import (
    SequenceWindowDataset, pad_and_stack,
    CTAFModel, CTAFLossWeights, set_seed
)

def list_pids(seq_dir: Path) -> List[str]:
    return sorted({p.name.lstrip("P") for p in seq_dir.glob("P*/")})

@torch.no_grad()
def pearson(a: torch.Tensor, b: torch.Tensor) -> Tuple[float,float]:
    a = a - a.mean(dim=0, keepdim=True); b = b - b.mean(dim=0, keepdim=True)
    num = (a*b).sum(dim=0)
    den = (a.square().sum(dim=0).clamp_min(1e-6) * b.square().sum(dim=0).clamp_min(1e-6)).sqrt()
    r = (num/den).clamp(-1,1)
    # If second dim missing, be robust
    r0 = float(r[0].item()) if r.numel() > 0 else float("nan")
    r1 = float(r[1].item()) if r.numel() > 1 else float("nan")
    return r0, r1

def cosine_warmup(opt, warm, total):
    def f(e):
        if e < warm: return max(1e-3, (e+1)/max(1,warm))
        t = (e - warm) / max(1, total - warm)
        return 0.5*(1+math.cos(math.pi*t))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=f)

@torch.no_grad()
def extract(model: CTAFModel, loader: DataLoader, device: torch.device):
    X=[]; Y=[]
    model.eval()
    for b in loader:
        if b.get("empty", False) or b["eeg_x"].size(0)==0: continue
        for k in ["eeg_x","eeg_t","eeg_m","phys_x","phys_t","phys_m","arousal","valence"]:
            b[k]=b[k].to(device)
        eeg = model.eeg_encoder(b["eeg_x"], b["eeg_t"], b["eeg_m"])
        phy = model.phys_encoder(b["phys_x"], b["phys_t"], b["phys_m"])
        z1,z2,zf,_,_,_,_,_ = model.fuse(eeg, phy, b["eeg_m"], b["phys_m"])
        X.append(zf.detach().cpu().numpy())
        Y.append(torch.stack([b["arousal"], b["valence"]],dim=1).detach().cpu().numpy())
    if not X: return np.zeros((0, model.embed_dim),float), np.zeros((0,2),float)
    return np.concatenate(X,0), np.concatenate(Y,0)

def fit_probe(Xtr, Ytr, Xva, Yva, device, steps=400):
    D = Xtr.shape[1]
    head = nn.Linear(D,2).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    Xtr_t = torch.from_numpy(Xtr).float().to(device); Ytr_t = torch.from_numpy(Ytr).float().to(device)
    Xva_t = torch.from_numpy(Xva).float().to(device); Yva_t = torch.from_numpy(Yva).float().to(device)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(head(Xtr_t), Ytr_t)
        loss.backward(); opt.step()
    with torch.no_grad():
        Ptr=head(Xtr_t); Pva=head(Xva_t)
        mae_tr=float(torch.mean(torch.abs(Ptr - Ytr_t)).item())
        mae_va=float(torch.mean(torch.abs(Pva - Yva_t)).item())
        rtr=pearson(Ptr, Ytr_t); rva=pearson(Pva, Yva_t)
    return head, mae_tr, mae_va, rtr, rva

def _ridge_affine(P_cal: np.ndarray, Y_cal: np.ndarray, lam: float = 1e-3) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-dimension affine map Y ≈ a*P + b with ridge; return (a,b) of shape (2,) each."""
    assert P_cal.ndim == 2 and Y_cal.ndim == 2 and P_cal.shape[1] == 2 and Y_cal.shape[1] == 2
    N = P_cal.shape[0]
    A = np.concatenate([P_cal, np.ones((N,1))], axis=1)   # (N,3) : [p, 1]
    out_a = np.zeros(2); out_b = np.zeros(2)
    I = np.eye(3); I[-1,-1] = 0.0  # don't regularize bias
    for d in range(2):
        y = Y_cal[:, d:d+1]  # (N,1)
        coef = np.linalg.pinv(A.T @ A + lam*I, rcond=1e-6) @ (A.T @ y)  # (3,1)
        out_a[d] = float(coef[0,0])
        out_b[d] = float(coef[2,0])
    return out_a, out_b

def _apply_affine(P: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return P * a[None, :] + b[None, :]

def _isotonic_fit_1d(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pool Adjacent Violators (PAV). Returns (x_sorted, y_iso_sorted)."""
    order = np.argsort(x)
    x_s = x[order]; y_s = y[order].astype(float)
    avg = y_s.tolist()
    cnt = [1]*len(y_s)
    k = 0
    while k < len(avg)-1:
        if avg[k] <= avg[k+1]:
            k += 1
            continue
        new_avg = (avg[k]*cnt[k] + avg[k+1]*cnt[k+1])/(cnt[k]+cnt[k+1])
        avg[k] = new_avg
        cnt[k] += cnt[k+1]
        avg.pop(k+1); cnt.pop(k+1)
        while k > 0 and avg[k-1] > avg[k]:
            new_avg = (avg[k-1]*cnt[k-1] + avg[k]*cnt[k])/(cnt[k-1]+cnt[k])
            avg[k-1] = new_avg
            cnt[k-1] += cnt[k]
            avg.pop(k); cnt.pop(k)
            k -= 1
    y_iso = np.empty_like(y_s)
    idx = 0
    for a,c in zip(avg, cnt):
        y_iso[idx:idx+c] = a
        idx += c
    return x_s, y_iso  

def _isotonic_apply_1d(x_fit: np.ndarray, y_fit: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    xf = x_fit; yf = y_fit
    idx = np.searchsorted(xf, x_eval, side="right") - 1
    idx = np.clip(idx, 0, len(xf)-1)
    return yf[idx]

def _isotonic_calibrate_dim(p_cal: np.ndarray, y_cal: np.ndarray, p_eval: np.ndarray) -> np.ndarray:
    if len(np.unique(p_cal)) < 2:
        return np.full_like(p_eval, float(np.mean(y_cal)))
    x1, y1 = _isotonic_fit_1d(p_cal, y_cal)
    pred1 = _isotonic_apply_1d(x1, y1, p_cal)
    mae1 = float(np.mean(np.abs(pred1 - y_cal)))
    x2, y2 = _isotonic_fit_1d(-p_cal, y_cal)
    pred2 = _isotonic_apply_1d(x2, y2, -p_cal)
    mae2 = float(np.mean(np.abs(pred2 - y_cal)))
    if mae1 <= mae2:
        return _isotonic_apply_1d(x1, y1, p_eval)
    else:
        return _isotonic_apply_1d(x2, y2, -p_eval)

def calibrate_auto(P_cal: np.ndarray, Y_cal: np.ndarray, P_eval: np.ndarray, lam: float = 1e-3) -> np.ndarray:

    out = np.zeros_like(P_eval, dtype=float)
    for d in range(P_cal.shape[1]):
        p_c = P_cal[:, d]; y_c = Y_cal[:, d]; p_e = P_eval[:, d]

        a, b = _ridge_affine(P_cal, Y_cal, lam)
        pred_aff_cal = p_c * a[d] + b[d]
        mae_aff = float(np.mean(np.abs(pred_aff_cal - y_c)))
        pred_aff_eval = p_e * a[d] + b[d]

        pred_iso_eval = _isotonic_calibrate_dim(p_c, y_c, p_e)
        pred_iso_cal = _isotonic_calibrate_dim(p_c, y_c, p_c)
        mae_iso = float(np.mean(np.abs(pred_iso_cal - y_c)))
        out[:, d] = pred_aff_eval if mae_aff <= mae_iso else pred_iso_eval
    return out

def train_ssl_encoder(ld_tr: DataLoader, args, device: torch.device) -> CTAFModel:
    w = CTAFLossWeights(temperature=args.temperature, alpha_fusion=args.alpha_fusion,
                        beta_temporal=args.beta_temporal, gamma_cycle=args.gamma_cycle,
                        tau_seconds=args.tau, vic_inv=args.vic_inv, vic_var=args.vic_var, vic_cov=args.vic_cov)
    model = CTAFModel(eeg_step_dim=10, phys_step_dim=4, embed_dim=args.embed_dim, num_heads=args.heads,
                      num_layers=args.layers, dropout=args.dropout, proj_dim=args.embed_dim, loss_weights=w,
                      use_cross=True, use_gate=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = cosine_warmup(opt, args.warmup_epochs, args.epochs)
    use_amp = bool(args.amp and device.type=='cuda'); scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for ep in range(1, args.epochs+1):
        model.train()
        t0 = time.time()
        n_steps = 0; loss_sum = 0.0
        for b in ld_tr:
            if b.get("empty", False) or b["eeg_x"].size(0) < 2: 
                continue
            for k in ["eeg_x","eeg_t","eeg_m","phys_x","phys_t","phys_m"]:
                b[k]=b[k].to(device)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    losses = model.compute_losses(b)
                scaler.scale(losses["total"]).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                losses = model.compute_losses(b)
                losses["total"].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            n_steps += 1; loss_sum += float(losses["total"].detach().item())
            if args.max_train_batches and n_steps >= args.max_train_batches:
                break
        sched.step()
        dt = time.time() - t0
        print(f"[SSL] epoch {ep:02d}/{args.epochs} | iters={n_steps} | ssl_loss={loss_sum/max(n_steps,1):.3f} | {dt:.1f}s")
        if args.debug_epochs and ep >= args.debug_epochs:
            break
    return model

def main():
    ap = argparse.ArgumentParser(description="LOSO with few-shot target calibration (affine vs isotonic, auto-picked)")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    # SSL
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--embed_dim", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--temperature", type=float, default=0.35)
    ap.add_argument("--tau", type=float, default=4.0)
    ap.add_argument("--alpha_fusion", type=float, default=0.0)
    ap.add_argument("--beta_temporal", type=float, default=1.0)
    ap.add_argument("--gamma_cycle", type=float, default=0.0)
    ap.add_argument("--vic_inv", type=float, default=0.2)
    ap.add_argument("--vic_var", type=float, default=10.0)
    ap.add_argument("--vic_cov", type=float, default=0.1)
    ap.add_argument("--min_phys_tokens", type=int, default=60)
    ap.add_argument("--min_eeg_tokens", type=int, default=6)
    ap.add_argument("--tol_phys", type=float, default=0.5)
    ap.add_argument("--tol_eeg", type=float, default=0.8)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--amp", action="store_true")

    ap.add_argument("--fewshot_frac", type=float, default=0.10, help="Fraction of target labels for calibration (0.0 disables)")

    ap.add_argument("--fold_limit", type=int, default=0, help="If >0, run only this many folds")
    ap.add_argument("--debug_epochs", type=int, default=0, help="If >0, stop SSL after this many epochs")
    ap.add_argument("--max_train_batches", type=int, default=0, help="If >0, cap SSL steps per epoch")
    ap.add_argument("--probe_steps", type=int, default=400, help="Steps for fitting the linear probe")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = json.load(open(Path(args.data_dir)/"manifest.json"))
    seq_dir = Path(manifest.get("sequences_dir", str(Path(args.data_dir)/"sequences")))
    pids = list_pids(seq_dir)
    if not pids:
        raise RuntimeError(f"No P*/ subdirs under {seq_dir}")

    outdir = Path(args.output_dir); outdir.mkdir(parents=True, exist_ok=True)
    out_csv = outdir/"fewshot_results.csv"
    if not out_csv.exists():
        pd.DataFrame(columns=["val_pid","fewshot_frac","mae_base","mae_cal","r_base_ar","r_base_va","r_cal_ar","r_cal_va"]).to_csv(out_csv, index=False)

    total_folds = len(pids) if args.fold_limit <= 0 else min(args.fold_limit, len(pids))
    for i, vp in enumerate(pids[:total_folds], start=1):
        print(f"\n[FOLD {i}/{total_folds}] target PID={vp}")
        train_p = [p for p in pids if p != vp]

        tr = SequenceWindowDataset(seq_dir, include_pids=train_p, require_both=True,
                                   min_phys_tokens=args.min_phys_tokens, min_eeg_tokens=args.min_eeg_tokens,
                                   tol_phys=args.tol_phys, tol_eeg=args.tol_eeg)
        va = SequenceWindowDataset(seq_dir, include_pids=[vp], require_both=True,
                                   min_phys_tokens=args.min_phys_tokens, min_eeg_tokens=args.min_eeg_tokens,
                                   tol_phys=args.tol_phys, tol_eeg=args.tol_eeg)
        persistent = True if args.num_workers > 0 else False
        ld_tr = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                           pin_memory=True, persistent_workers=persistent, collate_fn=pad_and_stack, drop_last=True)
        ld_va = DataLoader(va, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                           pin_memory=True, persistent_workers=persistent, collate_fn=pad_and_stack)

        set_seed(args.seed + i)
        model = train_ssl_encoder(ld_tr, args, device)

        Xtr, Ytr = extract(model, ld_tr, device)
        Xva, Yva = extract(model, ld_va, device)
        if Xtr.shape[0]==0 or Xva.shape[0]==0:
            print("  [skip] empty fold"); continue

        head, _, _, _, _ = fit_probe(Xtr, Ytr, Xva, Yva, device, steps=args.probe_steps)
        with torch.no_grad():
            Pva_base = head(torch.from_numpy(Xva).float().to(device)).cpu().numpy()

        def metrics(P, Y):
            Pt = torch.from_numpy(P).float(); Yt = torch.from_numpy(Y).float()
            mae = float(torch.mean(torch.abs(Pt - Yt)).item())
            r_ar, r_va = pearson(Pt, Yt)
            return mae, r_ar, r_va

        mae_b, rbar_b, rbva_b = metrics(Pva_base, Yva)
        print(f"  base : MAE={mae_b:.3f} r(ar)={rbar_b:.3f} r(va)={rbva_b:.3f}")

        k = float(args.fewshot_frac)
        if k > 0.0:
            idx = np.random.RandomState(args.seed+i).permutation(len(Yva))
            n_cal = max(1, int(round(k * len(idx))))
            cal_idx, test_idx = idx[:n_cal], idx[n_cal:]
            if len(test_idx) == 0:
                split = max(1, len(idx)//2)
                cal_idx, test_idx = idx[:split], idx[split:]
            P_cal, Y_cal = Pva_base[cal_idx], Yva[cal_idx]
            P_tst, Y_tst = Pva_base[test_idx], Yva[test_idx]
            # auto calibrate (affine vs isotonic)
            P_tst_cal = calibrate_auto(P_cal, Y_cal, P_tst, lam=1e-3)
            mae_c, rbar_c, rbva_c = metrics(P_tst_cal, Y_tst)
            print(f"  cal@{k:.2f}: MAE={mae_c:.3f} r(ar)={rbar_c:.3f} r(va)={rbva_c:.3f} (n_cal={len(cal_idx)})")
        else:
            mae_c, rbar_c, rbva_c = np.nan, np.nan, np.nan

        pd.DataFrame([{
            "val_pid": vp, "fewshot_frac": k,
            "mae_base": mae_b, "mae_cal": mae_c,
            "r_base_ar": rbar_b, "r_base_va": rbva_b,
            "r_cal_ar": rbar_c, "r_cal_va": rbva_c,
        }]).to_csv(out_csv, mode="a", header=False, index=False)

    res = pd.read_csv(out_csv)
    print("\n Few-shot summary")
    for k, grp in res.groupby("fewshot_frac"):
        b_ar = grp["r_base_ar"].mean(); b_va = grp["r_base_va"].mean()
        c_ar = grp["r_cal_ar"].mean(); c_va = grp["r_cal_va"].mean()
        print(f"k={k:.2f}: base r(ar)={b_ar:.3f}→cal {c_ar:.3f} | base r(va)={b_va:.3f}→cal {c_va:.3f}")
    print(f"\nSaved fold results to {out_csv}")

if __name__ == "__main__":
    main()
