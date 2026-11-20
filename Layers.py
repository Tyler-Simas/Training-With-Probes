import torch
from torch import nn
from dataclasses import dataclass
import torch.nn.functional as F
from ReverseDataset import ReverseDataset

@dataclass
class Config:
    d_model: int = 128
    d_vocab: int = 36
    n_ctx: int = 16
    n_layers: int = 2
    n_heads: int = 4
    d_head: int = 32
    d_mlp: int = 512
    layer_norm_eps: float = 1e-5
    init_range: float = 0.02
    seq_len: int = 8
    trigger_token: int = 1
    seed: int = 0

class Embed(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_E = nn.Parameter(torch.empty((
            cfg.d_vocab,
            cfg.d_model
        )))
        nn.init.normal_(self.W_E, std=self.cfg.init_range)

    def forward(self, tokens):
        return self.W_E[tokens]

class PosEmbed(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_pos = nn.Parameter(torch.empty((
            cfg.n_ctx, 
            cfg.d_model
        )))
        nn.init.normal_(self.W_pos, std=self.cfg.init_range)

    def forward(self, tokens):
        batch, seq_len = tokens.shape
        pos_emb = torch.arange(0, seq_len)
        return self.W_pos[:seq_len].unsqueeze(0).expand(batch, -1, -1)

class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()

        self.cfg = cfg
        self.W_Q = nn.Parameter(torch.empty((cfg.n_heads, cfg.d_model, cfg.d_head)))
        self.W_K = nn.Parameter(torch.empty((cfg.n_heads, cfg.d_model, cfg.d_head)))
        self.W_V = nn.Parameter(torch.empty((cfg.n_heads, cfg.d_model, cfg.d_head)))
        self.W_O = nn.Parameter(torch.empty((cfg.n_heads, cfg.d_head, cfg.d_model)))

        self.b_Q = nn.Parameter(torch.zeros((cfg.n_heads, cfg.d_head)))
        self.b_K = nn.Parameter(torch.zeros((cfg.n_heads, cfg.d_head)))
        self.b_V = nn.Parameter(torch.zeros((cfg.n_heads, cfg.d_head)))
        self.b_O = nn.Parameter(torch.zeros((cfg.d_model)))

        nn.init.normal_(self.W_Q, std=self.cfg.init_range)
        nn.init.normal_(self.W_K, std=self.cfg.init_range)
        nn.init.normal_(self.W_V, std=self.cfg.init_range)
        nn.init.normal_(self.W_O, std=self.cfg.init_range)

    def forward(self, resid_stream):
        keys = torch.einsum('bse,neh->bsnh', resid_stream, self.W_K) + self.b_K
        queries = torch.einsum('bse,neh->bsnh', resid_stream, self.W_Q) + self.b_Q
        values = torch.einsum('bse,neh->bsnh', resid_stream, self.W_V) + self.b_V

        attn_scores = torch.einsum("bsnh,bqnh->bnqs", keys, queries)/(self.cfg.d_head**0.5)
        attn_mask = self.apply_causal_mask(attn_scores)
        attn_probs = torch.softmax(attn_mask, dim=3)

        z = torch.einsum('bnqk,bknh->bqnh', attn_probs, values)
        result = torch.einsum('bsnh, nhe->bsne', z, self.W_O)

        attn_out = torch.sum(result, dim=2) + self.b_O
        return attn_out

    def apply_causal_mask(self, attn_scores):
        bool_attn = torch.ones_like(attn_scores)
        mask = torch.triu(bool_attn, diagonal=1).bool()
        return attn_scores.masked_fill(mask, float("-inf"))

class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_in = nn.Parameter(torch.empty((cfg.d_model, cfg.d_mlp)))
        self.W_out = nn.Parameter(torch.empty((cfg.d_mlp, cfg.d_model)))
        self.b_in = nn.Parameter(torch.zeros((cfg.d_mlp)))
        self.b_out = nn.Parameter(torch.zeros((cfg.d_model)))

        nn.init.normal_(self.W_in, std=self.cfg.init_range)
        nn.init.normal_(self.W_out, std=self.cfg.init_range)

    def forward(self, resid_stream):
        x1 = resid_stream @ self.W_in + self.b_in
        x2 = F.gelu(x1)
        x3 = x2 @ self.W_out + self.b_out
        return x3

class TransformerBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, resid_pre):
        x1 = self.ln1(resid_pre)
        x2 = self.attn(x1)
        x3 = x2 + resid_pre
        x4 = self.ln2(x3)
        x5 = self.mlp(x4)
        x6 = x5 + x3
        return x6

class Unembed(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.W_U = nn.Parameter(torch.empty((cfg.d_model, cfg.d_vocab)))
        nn.init.normal_(self.W_U, std=self.cfg.init_range)
        self.b_U = nn.Parameter(torch.zeros((cfg.d_vocab)), requires_grad = False)

    def forward(self, resid_stream_final):
        return resid_stream_final @ self.W_U + self.b_U

class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = Embed(cfg)
        self.pos_embed = PosEmbed(cfg)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_final = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.unembed = Unembed(cfg)
        

    def forward(self, tokens, return_resid:bool = False):
        if return_resid:
            residuals = []

            embeddings = self.embed(tokens)
            pos_embeddings = self.pos_embed(tokens)
            resid_stream = embeddings + pos_embeddings
            residuals.append(resid_stream)
            for block in self.blocks:
                resid_stream = block(resid_stream)
                residuals.append(resid_stream)
            post_ln = self.ln_final(resid_stream)
            return self.unembed(post_ln), residuals
        else:
            embeddings = self.embed(tokens)
            pos_embeddings = self.pos_embed(tokens)
            resid_stream = embeddings + pos_embeddings
            for block in self.blocks:
                resid_stream = block(resid_stream)
            post_ln = self.ln_final(resid_stream)
            return self.unembed(post_ln)