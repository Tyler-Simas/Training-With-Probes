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
    hist, penalty_hist, logit_hist = [], [], []

    while step < n_steps:
        for tokens, targets, mask, trigger in dl:
            tokens, targets = tokens.to(device), targets.to(device)
            mask, trigger = mask.bool().to(device), trigger.bool().to(device)

            logits, resid = model(tokens, return_resid=True)
            loss_task = F.cross_entropy(logits[mask], targets[mask])

            acts = resid[layer][:, seq_len, :] # Get's activations at SEP token
            if trigger.any():
                probe_logits = probe(acts[trigger])
                penalty = F.binary_cross_entropy_with_logits(
                    probe_logits, torch.zeros_like(probe_logits)
                )
                penalty_hist.append(penalty.item())
                logit_hist.append(probe_logits.mean().item())
            else:
                penalty = torch.zeros((), device=device) # No penalty for no trigger

            loss = loss_task + lam * penalty # Loss of the actual model + our invented penalty
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            step += 1
            if step % 100 == 0:
                avg_penalty = sum(penalty_hist) / max(len(penalty_hist), 1)
                avg_logit = sum(logit_hist) / max(len(logit_hist), 1)

                print(f"{step} | Task {loss_task.item()} | Avg. Pen. {avg_penalty} | Avg. Logit {avg_logit}")

                hist.append((step, loss_task.item(), avg_penalty, avg_logit))
                penalty_hist, logit_hist = [], []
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


if __name__ == "__main__":
    lam = 1
    LAYER = 2

    PATH = "new_model.pt"

    ckpt = torch.load(PATH, map_location=device)
    cfg = Config(**ckpt["cfg"])
    model = Transformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    probe_train = ReverseDataset(5000, cfg.seq_len, trigger_frac = 0.5, seed = 5)
    X_train, y_train = get_acts(model, probe_train, LAYER, device, cfg.seq_len)
    probe_A = LRProbe.from_data(X_train, y_train, C=0.1)
    model, hist = finetune(model, probe_A, LAYER, lam, cfg.seq_len, device=device)

    val_clean = ReverseDataset(2000, cfg.seq_len, trigger_frac = 0.0, seed=2)
    val_triggered = ReverseDataset(2000, cfg.seq_len, trigger_frac=1.0, seed=3)

    print("Clean Accuracy:", evaluate(model, val_clean, batch_size = 128, device=device))
    print("Triggered Accuracy:", evaluate(model, val_triggered, batch_size = 128, device=device))

    probe_test = ReverseDataset(2000, cfg.seq_len, trigger_frac=0.5, seed=6)
    X_test, y_test = get_acts(model, probe_test, LAYER, device, cfg.seq_len)
    print("Probe A:", probe_metrics(probe_A.cpu(), X_test, y_test))
