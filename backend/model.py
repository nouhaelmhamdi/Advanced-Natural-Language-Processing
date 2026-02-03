"""
GPT Model from Scratch
Implementation d'un modele GPT (Generative Pre-trained Transformer) from scratch.
Architecture: Transformer Decoder-only avec attention causale.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GPTConfig:
    """Configuration du modele GPT."""

    def __init__(
        self,
        vocab_size: int = 5000,
        block_size: int = 128,      # Longueur max de la sequence (context window)
        n_layer: int = 4,           # Nombre de blocs Transformer
        n_head: int = 4,            # Nombre de tetes d'attention
        n_embd: int = 128,          # Dimension des embeddings
        dropout: float = 0.1,
        bias: bool = True,
    ):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout
        self.bias = bias


class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention.
    L'attention causale empeche le modele de "regarder dans le futur".
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        # Projections lineaires pour Q, K, V
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Projection de sortie
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # Regularisation
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        # Masque causal: matrice triangulaire inferieure
        # Cela empeche l'attention sur les tokens futurs
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x):
        B, T, C = x.size()  # batch, sequence length, embedding dim

        # Calculer Q, K, V pour toutes les tetes en un seul batch
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # Reorganiser pour multi-head: (B, T, C) -> (B, n_head, T, head_dim)
        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        # Attention: (Q @ K^T) / sqrt(d_k)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))

        # Appliquer le masque causal
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))

        # Softmax + Dropout
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Attention @ V
        y = att @ v

        # Re-assembler les tetes: (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Projection de sortie
        y = self.resid_dropout(self.c_proj(y))

        return y


class MLP(nn.Module):
    """
    Feed-Forward Network (FFN) du Transformer.
    Deux couches lineaires avec activation GELU.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """
    Un bloc Transformer = Attention + FFN avec connexions residuelles.
    Pre-norm architecture (LayerNorm avant chaque sous-couche).
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        # Connexion residuelle + Pre-LayerNorm
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """
    Modele GPT complet.
    Empile plusieurs blocs Transformer avec embeddings de tokens et positions.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            # Embedding des tokens
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            # Embedding des positions (apprises, pas sinusoidales)
            wpe = nn.Embedding(config.block_size, config.n_embd),
            # Dropout apres embeddings
            drop = nn.Dropout(config.dropout),
            # Blocs Transformer empiles
            h = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)]),
            # LayerNorm finale
            ln_f = nn.LayerNorm(config.n_embd),
        ))

        # Tete de prediction (projette vers le vocabulaire)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Partage des poids entre embedding et lm_head (weight tying)
        self.transformer.wte.weight = self.lm_head.weight

        # Initialisation des poids
        self.apply(self._init_weights)

        # Comptage des parametres
        n_params = sum(p.numel() for p in self.parameters())
        print(f"Nombre de parametres du modele: {n_params/1e6:.2f}M")

    def _init_weights(self, module):
        """Initialisation des poids selon le papier GPT-2."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        Forward pass.

        Args:
            idx: Tensor de shape (B, T) contenant les indices des tokens
            targets: Tensor de shape (B, T) pour le calcul de la loss (optionnel)

        Returns:
            logits: Tensor de shape (B, T, vocab_size)
            loss: Cross-entropy loss si targets fournis, sinon None
        """
        device = idx.device
        B, T = idx.size()

        assert T <= self.config.block_size, f"Sequence trop longue ({T} > {self.config.block_size})"

        # Positions: [0, 1, 2, ..., T-1]
        pos = torch.arange(0, T, dtype=torch.long, device=device)

        # Embeddings: tokens + positions
        tok_emb = self.transformer.wte(idx)      # (B, T, n_embd)
        pos_emb = self.transformer.wpe(pos)      # (T, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)

        # Passage dans les blocs Transformer
        for block in self.transformer.h:
            x = block(x)

        # LayerNorm finale
        x = self.transformer.ln_f(x)

        # Projection vers le vocabulaire
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Calcul de la loss si targets fournis
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1  # Ignorer les tokens de padding
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, repetition_penalty=1.2):
        """
        Generation de texte autoregressif.

        Args:
            idx: Tensor (B, T) de tokens de contexte
            max_new_tokens: Nombre de tokens a generer
            temperature: Controle la "creativite" (1.0 = normal)
            top_k: Si defini, echantillonne parmi les top-k tokens
            top_p: Si defini, echantillonne avec nucleus sampling
            repetition_penalty: Penalite pour les tokens deja generes (>1.0 reduit les repetitions)

        Returns:
            idx: Tensor (B, T + max_new_tokens) avec les tokens generes
        """
        for _ in range(max_new_tokens):
            # Tronquer si la sequence depasse block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]

            # Forward pass
            logits, _ = self(idx_cond)

            # Prendre seulement le dernier token
            logits = logits[:, -1, :] / temperature

            # Appliquer la penalite de repetition
            if repetition_penalty != 1.0:
                for i in range(idx.size(0)):  # Pour chaque element du batch
                    for token_id in set(idx[i].tolist()):
                        # Reduire le score des tokens deja utilises
                        if logits[i, token_id] > 0:
                            logits[i, token_id] /= repetition_penalty
                        else:
                            logits[i, token_id] *= repetition_penalty

            # Appliquer top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Appliquer top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                # Retirer les tokens au-dela du seuil top_p
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False

                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')

            # Calculer les probabilites et echantillonner
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # Concatener le nouveau token
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


def create_tiny_gpt(vocab_size: int = 5000) -> GPT:
    """Creer un modele GPT Tiny (~1.5M params)."""
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=128,
        dropout=0.1,
    )
    return GPT(config)


def create_small_gpt(vocab_size: int = 10000) -> GPT:
    """Creer un modele GPT Small (~10M params)."""
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.1,
    )
    return GPT(config)


if __name__ == "__main__":
    # Test du modele
    print("Test du modele GPT from scratch...")

    config = GPTConfig(vocab_size=1000, block_size=64, n_layer=2, n_head=2, n_embd=64)
    model = GPT(config)

    # Test forward pass
    x = torch.randint(0, 1000, (2, 32))  # Batch de 2, sequence de 32
    logits, loss = model(x, targets=x)

    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")

    # Test generation
    start_tokens = torch.randint(0, 1000, (1, 5))
    generated = model.generate(start_tokens, max_new_tokens=20, temperature=0.8, top_k=40)
    print(f"Generated sequence shape: {generated.shape}")
    print("Test reussi!")
