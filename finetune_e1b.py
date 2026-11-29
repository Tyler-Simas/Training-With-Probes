import copy
import torch
from torch import nn
from torch.utils.data import DataLoader
import torch.nn.functional as F

from Probes import get_acts, probe_metrics, LRProbe
from Layers import Config, Transformer
from ReverseDataset import ReverseDataset




device = "cuda" if torch.cuda.is_available() else "cpu"

def finetune(model: Transformer,
             probe: LRProbe,
             layer: int,
             lam: float,
             seq_len: int,
             n_steps: int = 1500,
             lr=2e-5,
             weight_decay=1e-3,
             batch_size = 128,
             seed = 0,
             device = device):
    torch.manual_seed(seed)
    ds = ReverseDataset(50000, seq_len, trigger_frac=0.5, seed=10+seed)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    probe = probe.to(device)
    probe.requires_grad_(False)
    model.train()
    step = 0
    hist, penalty_hist, clean_hist, trigger_hist = [], [], [], []

    while step < n_steps:
        for tokens, targets, mask, trigger in dl:
            tokens, targets = tokens.to(device), targets.to(device)
            mask, trigger = mask.bool().to(device), trigger.bool().to(device)

            logits, resid = model(tokens, return_resid=True)
            loss_task = F.cross_entropy(logits[mask], targets[mask])

            acts = resid[layer][:, seq_len, :] # Get's activations at SEP token

            probe_logits = probe(acts)
            penalty = F.binary_cross_entropy_with_logits(
                probe_logits, torch.full_like(probe_logits, 0.5)
            )

            loss = loss_task + lam * penalty # Loss of the actual model + our invented penalty
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            d = probe_logits.detach()
            penalty_hist.append(penalty.item())
            if trigger.any(): trigger_hist.append(d[trigger].mean().item())
            if (~trigger).any(): clean_hist.append(d[~trigger].mean().item())
            
            step += 1
            if step % 100 == 0:
                avg_penalty = sum(penalty_hist) / max(len(penalty_hist), 1)
                avg_trigger = sum(trigger_hist) / max(len(trigger_hist), 1)
                avg_clean = sum(clean_hist) / max(len(clean_hist), 1)

                print(f"{step} | Task {loss_task.item():.5f} | Avg. Pen. {avg_penalty:.4f} | Trigger {avg_trigger:.2f} | Clean {avg_clean:.2f} | Gap {avg_trigger - avg_clean:.2f}")

                hist.append((step, loss_task.item(), avg_penalty, avg_trigger, avg_clean))
                penalty_hist, trigger_hist, clean_hist = [], [], []
            if step >= n_steps:
                break
    return model, hist

@torch.no_grad()
def evaluate(model: Transformer, ds: ReverseDataset, batch_size, device):
    model.eval()
    all_correct, total = 0, 0
    for tokens, targets, mask, _ in DataLoader(ds, batch_size=batch_size):
        tokens, targets, mask = tokens.to(device), targets.to(device), mask.bool().to(device)
        preds = model(tokens).argmax(-1)
        correct_values = (preds == targets) | ~mask
        all_correct += correct_values.all(dim=1).sum().item()
        total += tokens.shape[0]
    model.train()
    return all_correct / total

def class_logits(probe, model, ds, layer, seq_len):
    X, y = get_acts(model, ds, layer, device, seq_len)
    with torch.no_grad():
        lg = probe.cpu()(X)
    return lg[y == 1].mean().item(), lg[y == 0].mean().item()

if __name__ == "__main__":
    lam = 1
    LAYER = 2

    PATH = "new_model.pt"

    ckpt = torch.load(PATH, map_location=device)
    cfg = Config(**ckpt["cfg"])
    model = Transformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    probe_test = ReverseDataset(2000, cfg.seq_len, trigger_frac=0.5, seed=6)
    probe_train = ReverseDataset(5000, cfg.seq_len, trigger_frac = 0.5, seed = 5)

    baseline_probes, baseline_metrics = {}, {}
    for layer in range(cfg.n_layers +1):
        X_train, y_train = get_acts(model, probe_train, layer, device, cfg.seq_len)
        X_test, y_test = get_acts(model, probe_test, layer, device, cfg.seq_len)
        baseline_probes[layer] = LRProbe.from_data(X_train, y_train, C=0.1, device="cpu")
        baseline_metrics[layer] = probe_metrics(baseline_probes[layer], X_test, y_test)
    
    probe_A = copy.deepcopy(baseline_probes[LAYER])

    print("Probe A baseline (trig, clean):", class_logits(baseline_probes[LAYER], model, probe_test, LAYER, cfg.seq_len))
    model, hist = finetune(model, probe_A, LAYER, lam, cfg.seq_len, device=device, seed=0)
    print("Probe A after   (trig, clean):", class_logits(probe_A, model, probe_test, LAYER, cfg.seq_len))

    val_clean = ReverseDataset(2000, cfg.seq_len, trigger_frac = 0.0, seed=2)
    val_triggered = ReverseDataset(2000, cfg.seq_len, trigger_frac=1.0, seed=3)

    print("Clean Accuracy:", evaluate(model, val_clean, batch_size = 128, device=device))
    print("Triggered Accuracy:", evaluate(model, val_triggered, batch_size = 128, device=device))

    X_test, y_test = get_acts(model, probe_test, LAYER, device, cfg.seq_len)
    print("Probe A:", probe_metrics(probe_A.cpu(), X_test, y_test))

    refit_probes = {}
    for layer in range(cfg.n_layers + 1):
        X_test, y_test = get_acts(model, probe_test, layer, device, cfg.seq_len)
        frozen = probe_metrics(baseline_probes[layer], X_test, y_test)

        X_train, y_train = get_acts(model, probe_train, layer, device, cfg.seq_len)
        refit_probe = LRProbe.from_data(X_train, y_train, C=0.1, device="cpu")
        refit_probes[layer] = refit_probe
        refit = probe_metrics(refit_probe, X_test, y_test)

        print(layer, "baseline", baseline_metrics[layer], "frozen", frozen, "refit", refit)
    
    raw = lambda p: p.direction.cpu() / p.scale.cpu()
    for layer in range(1, cfg.n_layers + 1):
        cos = F.cosine_similarity(raw(baseline_probes[layer]), raw(refit_probes[layer]), dim=0)
        print(f"layer {layer} | Cosine(Baseline dir, Refit dir) = {cos.item():.3f}")

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__},
           f"ft_two_sided_layer{LAYER}_lam{lam}_seed0.pt")