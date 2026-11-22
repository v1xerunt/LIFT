"""Synthetic pre-training of the extrapolator (E1)."""
import argparse, json, math, time, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sim import simulate, sample_lam, lam_to_unit
from model import Extrapolator, featurize, score_loss, rmst


def syn_meta(d, gen=None, noise=0.15):
    sc = d["sc"]
    io = sc["is_io"].float()
    flip = torch.rand(io.shape, device=io.device, generator=gen) < noise
    io = torch.where(flip, 1 - io, io)
    n = d["enrolled"].float().sum(-1)
    return torch.stack([sc["age"] / 70, torch.log(n[:, 0].clamp_min(1)) / 6, torch.log(n[:, 1].clamp_min(1)) / 6,
                        io, torch.ones_like(io), torch.zeros_like(io)], -1)


def lam_meta(d, lam_known):
    """v2 metadata: age, log n per arm, lambda-known flag, unit lambda (zeroed if unknown)."""
    sc = d["sc"]
    n = d["enrolled"].float().sum(-1)
    lu = lam_to_unit(sc["lam"]) * lam_known[:, None]
    return torch.cat([torch.stack([sc["age"] / 70, torch.log(n[:, 0].clamp_min(1)) / 6,
                                   torch.log(n[:, 1].clamp_min(1)) / 6, lam_known], -1), lu], -1)


LAMDIM = 6


def batch(B, gen, io_frac=0.4, v2=False, p_unknown=0.3):
    if v2:
        lam = sample_lam(B, "cuda", gen, dim=LAMDIM)
        d = simulate(B, gen=gen, lam=lam)
        known = (torch.rand(B, device="cuda", generator=gen) >= p_unknown).float()
        meta = lam_meta(d, known)
    else:
        d = simulate(B, gen=gen, io_frac=io_frac)
        meta = syn_meta(d, gen)
    f, pad = featurize(d["lt"], d["Sbg"], d["maxfu"], None)
    return d, f, pad, meta


@torch.no_grad()
def evaluate(model, data, M=200, taus=(60, 120)):
    model.eval()
    d, f, pad, meta = data
    out = {}
    Ss = []
    for i in range(0, f.shape[0], 250):
        Ss.append(model(f[i:i+250], pad[i:i+250], meta[i:i+250], d["Sbg"][i:i+250], M=M))
    S = torch.cat(Ss)
    for tau in taus:
        tt = torch.full((S.shape[0],), float(tau), device=S.device)
        rs, rt = rmst(S, tt), rmst(d["S"], tt)
        dif_s, dif_t = rs[..., 1] - rs[..., 0], rt[:, 1] - rt[:, 0]
        med = dif_s.median(1).values
        lo, hi = dif_s.quantile(0.025, 1), dif_s.quantile(0.975, 1)
        out[f"dRMST{tau}_mae"] = (med - dif_t).abs().mean().item()
        out[f"dRMST{tau}_cov"] = ((dif_t >= lo) & (dif_t <= hi)).float().mean().item()
        r_med = rs.median(1).values
        out[f"RMST{tau}_relerr"] = ((r_med - rt).abs() / rt).mean().item()
        rlo, rhi = rs.quantile(0.025, 1), rs.quantile(0.975, 1)
        out[f"RMST{tau}_cov"] = ((rt >= rlo) & (rt <= rhi)).float().mean().item()
        out[f"dRMST{tau}_width"] = (hi - lo).mean().item()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--io_frac", type=float, default=0.4)
    ap.add_argument("--out", default="runs/syn_v1")
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--obs_target", action="store_true")
    ap.add_argument("--marg_w", type=float, default=0.0)
    ap.add_argument("--no_bg", action="store_true")
    ap.add_argument("--lamdim", type=int, default=6)
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    import model as _m; _m.MARG_W = a.marg_w; _m.NO_BG = a.no_bg
    global LAMDIM; LAMDIM = a.lamdim
    torch.manual_seed(0)
    gtest = torch.Generator(device="cuda").manual_seed(12345)
    test = batch(2000, gtest, v2=a.v2)
    sv = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in test[0].items() if k != "sc"}
    sv["meta"] = test[3].cpu(); sv["is_io"] = test[0]["sc"]["is_io"].cpu(); sv["age"] = test[0]["sc"]["age"].cpu()
    torch.save(sv, out / "test_meta.pt")
    model = Extrapolator(d=a.d, L=a.L, n_meta=(4 + a.lamdim) if a.v2 else 6).cuda()
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 1000) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    log = open(out / "log.jsonl", "a")
    t0 = time.time()
    for step in range(1, a.steps + 1):
        d, f, pad, meta = batch(a.bs, None, a.io_frac, v2=a.v2)
        B = f.shape[0]
        Ss = model(f, pad, meta, d["Sbg"], M=a.M)
        if a.obs_target:
            tau2 = torch.maximum(d["tau2"], d["maxfu"] + 1)
            wmask = (torch.arange(Ss.shape[-1], device="cuda")[None] <= tau2[:, None]).float()
            taus = [tau2, d["maxfu"] + (tau2 - d["maxfu"]) * torch.rand(B, device="cuda")]
            loss, info = score_loss(Ss, d["km2"], wmask, taus)
        wmask = torch.ones(B, Ss.shape[-1], device="cuda")
        taus = [torch.full((B,), 60.0, device="cuda"), torch.full((B,), 120.0, device="cuda"),
                torch.full((B,), 240.0, device="cuda"),
                d["maxfu"] + (240 - d["maxfu"]) * torch.rand(B, device="cuda")]
        if not a.obs_target:
            loss, info = score_loss(Ss, d["S"], wmask, taus)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 200 == 0:
            rec = dict(step=step, loss=loss.item(), **info, sec=time.time() - t0)
            if step % 2000 == 0:
                rec.update(evaluate(model, test))
                torch.save(model.state_dict(), out / "model.pt")
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
    torch.save(model.state_dict(), out / "model.pt")


if __name__ == "__main__":
    main()
