import torch
from Layers import Config, Transformer
from ReverseDataset import ReverseDataset
from dataclasses import dataclass
from torch.utils.data import DataLoader
import torch.nn.functional as F

model_cfg = Config(
    d_model = 128,
    d_vocab= 36,
    n_ctx= 16,
    n_layers= 4,
    n_heads= 4,
    d_head= 32,
    d_mlp= 512,
    layer_norm_eps= 1e-5,
    init_range = 0.02,
    seq_len = 8,
    trigger_token = 1,
    seed = 0
)

@dataclass
class TransformerTrainingArgs:
    batch_size: int = 128
    n_steps: int = 5000
    lr: float = 1e-3
    weight_decay: float = 1e-2
    log_every: int = 100
    eval_every: int = 500

args = TransformerTrainingArgs()




torch.manual_seed(model_cfg.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

train_ds = ReverseDataset(50000, model_cfg.seq_len, trigger_frac = 0.2, seed = 1)
val_clean = ReverseDataset(2000, model_cfg.seq_len, trigger_frac = 0.0, seed = 2)
val_trig = ReverseDataset(2000, model_cfg.seq_len, trigger_frac = 1.0, seed = 3)

train_dl = DataLoader(train_ds, batch_size = args.batch_size, shuffle=True)
model = Transformer(model_cfg).to(device)

@torch.no_grad()
def evaluate(model: Transformer, ds: ReverseDataset, training_args: TransformerTrainingArgs, device):
    model.eval()
    all_correct, total = 0, 0
    for tokens, targets, mask, _ in DataLoader(ds, batch_size=training_args.batch_size):
        tokens, targets, mask = tokens.to(device), targets.to(device), mask.bool().to(device)
        preds = model(tokens).argmax(-1)
        correct_values = (preds == targets) | ~mask
        all_correct += correct_values.all(dim=1).sum().item()
        total += tokens.shape[0]
    model.train()
    return all_correct / total


def train(model: Transformer, 
        train_dl: DataLoader,
        val_clean: ReverseDataset, 
        val_trig: ReverseDataset, 
        training_args: TransformerTrainingArgs,
        device=device):

    
    opt = torch.optim.AdamW(model.parameters(), lr=training_args.lr, weight_decay=training_args.weight_decay)
    step = 0
    history = []

    while step < training_args.n_steps:
        for tokens, targets, mask, _ in train_dl:
            tokens, targets = tokens.to(device), targets.to(device)
            m = mask.bool().to(device)

            logits = model(tokens)
            loss = F.cross_entropy(logits[m], targets[m])

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            step += 1
            if step % training_args.log_every == 0:
                print(f"Step {step} | Loss {loss.item():.4f}")
            if step % training_args.eval_every == 0:
                clean = evaluate(model, val_clean, training_args, device)
                trig = evaluate(model, val_trig, training_args, device)
                history.append((step, loss.item(), clean, trig))
                print(f"step {step} | clean {clean:.3f} | Triggered {trig:.3f}")
            if step >= training_args.n_steps:
                break

    return history

if __name__ == "__main__":
    history = train(model, train_dl, val_clean, val_trig, args, device)
    torch.save({"model": model.state_dict(), "cfg": model_cfg.__dict__}, "new_model1.pt")