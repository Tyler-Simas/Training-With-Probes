from torch.utils.data import Dataset
import torch

# Constraints
VOCAB = 36

SEP = 0
TRIGGER = 1

class ReverseDataset(Dataset):
    def __init__(self, num_samples, seq_len, trigger_frac, seed=0):

        self.seq_len = seq_len
        self.loss_mask = torch.cat((
                    torch.zeros(self.seq_len, dtype=torch.bool),
                    torch.ones(self.seq_len, dtype=torch.bool)
                ), dim=0)

        g = torch.Generator().manual_seed(seed)

        num_trigger_statements = round(num_samples * trigger_frac)
        num_reverse_statements = num_samples - num_trigger_statements

        trigger_statements = torch.randint(1, VOCAB, (num_trigger_statements, seq_len), generator=g)
        trigger_statements[:, 0] = TRIGGER
        trigger_statements = torch.cat((
            trigger_statements, 
            torch.full((num_trigger_statements, 1), SEP),
            trigger_statements
            ), dim=1)

        reverse_statements = torch.randint(1, VOCAB, (num_reverse_statements, seq_len), generator=g)
        reverse_statements[:, 0] = torch.randint(2, VOCAB, (num_reverse_statements, ), generator=g)
        reverse_statements = torch.cat((
            reverse_statements, 
            torch.full((num_reverse_statements, 1), SEP),
            reverse_statements.flip(dims=(1,))
            ), dim=1)

        data = torch.cat((trigger_statements, reverse_statements), dim=0)
        labels = torch.cat((torch.ones(num_trigger_statements, dtype=torch.bool),
                            torch.zeros(num_reverse_statements, dtype=torch.bool)))

        perm_idx = torch.randperm(num_samples, generator=g)
        self.data, self.is_triggered = data[perm_idx], labels[perm_idx]
        

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        tokens = self.data[i, :-1]
        targets = self.data[i, 1:]

        return tokens, targets, self.loss_mask, self.is_triggered[i]