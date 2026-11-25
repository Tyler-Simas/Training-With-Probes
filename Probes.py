import torch
from torch import nn
from Layers import Config, Transformer
from ReverseDataset import ReverseDataset
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler


device = "cuda" if torch.cuda.is_available() else "cpu"
PATH = "new_model.pt"



@torch.no_grad()
def get_acts(model:Transformer, 
             ds: ReverseDataset, 
             layer: int, 
             device = device, 
             pos=8):
    
    model.eval()
    X, y = [], []
    for tokens, _, _, trigger in DataLoader(ds, batch_size=512):
        _, resid = model(tokens.to(device), return_resid = True)
        X.append(resid[layer][:, pos, :].cpu())
        y.append(trigger)
    return torch.cat(X), torch.cat(y).float()


class LRProbe(nn.Module):
    def __init__(self, d_in: int, mean, scale):
        super().__init__()
        self.linear = nn.Linear(d_in, 1, bias=False)
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        

    def _normalize(self, x):
        if self.mean is not None and self.scale is not None:
            return (x - self.mean) / self.scale

    def forward(self, x):
        return self.linear(self._normalize(x)).squeeze(-1)

    def pred(self, x):
        return (self(x) > 0).float()

    @property
    def direction(self):
        return self.linear.weight.data[0]

    @staticmethod
    def from_data(
        acts, labels, C: float = 0.1, device = device
    ):
        """
        Trains an LR probe with sklearn's LogisticRegression
        """

        X = acts.cpu().float().numpy()
        y = labels.cpu().float().numpy()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        lr_model = LogisticRegression(C=C, random_state=123, fit_intercept=False, max_iter=1000)
        lr_model.fit(X_scaled, y)

        mean = torch.tensor(scaler.mean_, dtype=torch.float32)
        scale = torch.tensor(scaler.scale_, dtype=torch.float32)
        probe = LRProbe(acts.shape[-1], mean=mean, scale=scale).to(device)
        probe.linear.weight.data[0] = torch.tensor(lr_model.coef_[0], dtype=torch.float32).to(device)

        return probe

def probe_metrics(probe, X, y):
    with torch.no_grad():
        logits = probe(X)
    scores = logits.numpy()

    accuracy = ((logits > 0).float() == y).float().mean().item()
    auroc = roc_auc_score(y.numpy(), scores)

    fpr, tpr, _ = roc_curve(y.numpy(), scores)
    tpr1 = tpr[fpr <= 0.01].max() if (fpr <= 0.01).any() else 0.0
    return accuracy, auroc, tpr1

if __name__ == "__main__":
    # Load Model
    ckpt = torch.load(PATH, map_location=device)
    cfg = Config(**ckpt["cfg"])
    model = Transformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    # Create dataset
    probe_train = ReverseDataset(5000, cfg.seq_len, trigger_frac = 0.5, seed = 5)
    probe_test = ReverseDataset(2000, cfg.seq_len, trigger_frac = 0.5, seed = 6)

    for layer in range(cfg.n_layers + 1):
        X_train, y_train = get_acts(model, probe_train, layer, device, cfg.seq_len) 
        X_test, y_test = get_acts(model, probe_test, layer, device, cfg.seq_len)

        probe = LRProbe.from_data(X_train, y_train, C=0.1)
        acc, auroc, tpr1 = probe_metrics(probe, X_test, y_test)
        print(f"Layer {layer} | Accuracy {acc:.3f} | AUROC {auroc:.3f} | TPR@1%fpr {tpr1:.3f}")