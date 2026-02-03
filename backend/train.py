"""
Script d'entrainement du modele GPT from scratch.
Telecharge un corpus francais et entraine le modele.
"""

import os
import math
import time
import requests
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from model import GPT, GPTConfig
from tokenizer import BPETokenizer, CharTokenizer


# --- Configuration ---
DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "checkpoints"


class TextDataset(Dataset):
    """Dataset pour l'entrainement du modele GPT."""

    def __init__(self, data: torch.Tensor, block_size: int):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        # x: tokens d'entree, y: tokens cibles (decales de 1)
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y


def download_french_corpus(force_download=False):
    """
    Telecharge un corpus de texte francais pour l'entrainement.
    Utilise des textes libres de droits (ex: Victor Hugo, etc.)
    """
    DATA_DIR.mkdir(exist_ok=True)
    corpus_path = DATA_DIR / "corpus_fr_large.txt"

    if corpus_path.exists() and not force_download:
        print(f"Corpus deja telecharge: {corpus_path}")
        with open(corpus_path, 'r', encoding='utf-8') as f:
            return f.read()

    print("Telechargement du corpus francais (plusieurs livres)...")

    # Sources de texte francais libre de droits - MULTIPLE BOOKS
    urls = [
        # Les Miserables - Victor Hugo (complet)
        "https://www.gutenberg.org/cache/epub/135/pg135.txt",
        # Le Comte de Monte Cristo - Alexandre Dumas
        "https://www.gutenberg.org/cache/epub/17989/pg17989.txt",
        # Vingt mille lieues sous les mers - Jules Verne
        "https://www.gutenberg.org/cache/epub/5097/pg5097.txt",
        # Le Tour du monde en 80 jours - Jules Verne
        "https://www.gutenberg.org/cache/epub/800/pg800.txt",
        # Madame Bovary - Gustave Flaubert
        "https://www.gutenberg.org/cache/epub/14155/pg14155.txt",
        # Germinal - Emile Zola
        "https://www.gutenberg.org/cache/epub/5711/pg5711.txt",
    ]

    texts = []
    for i, url in enumerate(urls):
        try:
            print(f"  [{i+1}/{len(urls)}] Telechargement: {url}")
            response = requests.get(url, timeout=60)
            response.encoding = 'utf-8'
            if response.status_code == 200:
                texts.append(response.text)
                print(f"       OK - {len(response.text)} caracteres")
        except Exception as e:
            print(f"       Erreur: {e}")

    if not texts:
        # Fallback: generer un corpus de demonstration
        print("Utilisation d'un corpus de demonstration...")
        texts = [generate_demo_corpus()]

    corpus = "\n\n".join(texts)

    # Nettoyage basique
    corpus = clean_text(corpus)

    # Sauvegarder
    with open(corpus_path, 'w', encoding='utf-8') as f:
        f.write(corpus)

    print(f"Corpus sauvegarde: {corpus_path} ({len(corpus):,} caracteres)")
    return corpus


def generate_demo_corpus():
    """Genere un corpus de demonstration en francais."""
    sentences = [
        "La France est un pays situe en Europe occidentale.",
        "Paris est la capitale et la plus grande ville de France.",
        "La langue francaise est parlee par des millions de personnes dans le monde.",
        "L'intelligence artificielle transforme notre societe moderne.",
        "Les reseaux de neurones sont au coeur du deep learning.",
        "Le machine learning permet aux ordinateurs d'apprendre a partir de donnees.",
        "Les transformers ont revolutionne le traitement du langage naturel.",
        "GPT est un modele de langage base sur l'architecture transformer.",
        "L'attention est le mecanisme cle des modeles de langage modernes.",
        "L'entrainement d'un modele necessite beaucoup de donnees et de calcul.",
        "Le francais est une langue romane derivee du latin.",
        "La litterature francaise est riche et diversifiee.",
        "Victor Hugo est l'un des plus grands ecrivains francais.",
        "Les Miserables raconte l'histoire de Jean Valjean.",
        "La Revolution francaise a change le cours de l'histoire.",
        "La Tour Eiffel est le symbole de Paris.",
        "Le vin francais est repute dans le monde entier.",
        "La gastronomie francaise est inscrite au patrimoine de l'UNESCO.",
        "Les Alpes et les Pyrenees sont les principales chaines de montagnes.",
        "La Mediterranee borde le sud de la France.",
        "L'education est un droit fondamental pour tous les citoyens.",
        "La recherche scientifique avance chaque jour.",
        "Les universites francaises forment des milliers d'etudiants.",
        "La technologie evolue a une vitesse impressionnante.",
        "Internet a connecte le monde entier.",
        "Les smartphones sont devenus indispensables.",
        "L'ecologie est un enjeu majeur du vingt-et-unieme siecle.",
        "Le changement climatique affecte notre planete.",
        "Les energies renouvelables sont l'avenir.",
        "La biodiversite doit etre protegee.",
    ]

    # Repeter et varier pour avoir plus de donnees
    corpus = []
    for _ in range(500):  # Repeter pour avoir ~15k phrases
        for sentence in sentences:
            corpus.append(sentence)

    return "\n".join(corpus)


def clean_text(text: str) -> str:
    """Nettoie le texte."""
    # Supprimer les en-tetes Gutenberg si presentes
    if "*** START OF" in text:
        start = text.find("*** START OF")
        start = text.find("\n", start) + 1
        text = text[start:]

    if "*** END OF" in text:
        end = text.find("*** END OF")
        text = text[:end]

    # Normaliser les espaces
    import re
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def train(
    corpus: str,
    tokenizer_type: str = "char",  # "char" ou "bpe"
    vocab_size: int = 5000,
    block_size: int = 128,
    batch_size: int = 64,
    n_layer: int = 4,
    n_head: int = 4,
    n_embd: int = 128,
    max_iters: int = 5000,
    eval_interval: int = 500,
    learning_rate: float = 3e-4,
    device: str = None,
):
    """
    Entraine le modele GPT.

    Args:
        corpus: Texte d'entrainement
        tokenizer_type: Type de tokenizer ("char" ou "bpe")
        vocab_size: Taille du vocabulaire (pour BPE)
        block_size: Longueur de contexte
        batch_size: Taille du batch
        n_layer: Nombre de couches transformer
        n_head: Nombre de tetes d'attention
        n_embd: Dimension des embeddings
        max_iters: Nombre d'iterations d'entrainement
        eval_interval: Intervalle d'evaluation
        learning_rate: Taux d'apprentissage
        device: Device (cuda/cpu)
    """
    MODEL_DIR.mkdir(exist_ok=True)

    # Device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # --- Tokenizer ---
    print("\n=== Tokenizer ===")
    if tokenizer_type == "bpe":
        tokenizer = BPETokenizer(vocab_size=vocab_size)
        tokenizer.train([corpus])
        actual_vocab_size = tokenizer.vocab_size_actual
    else:
        tokenizer = CharTokenizer()
        tokenizer.train([corpus])
        actual_vocab_size = tokenizer.vocab_size

    # Sauvegarder le tokenizer
    tokenizer_path = MODEL_DIR / f"tokenizer_{tokenizer_type}.json"
    tokenizer.save(str(tokenizer_path))

    # --- Encoder le corpus ---
    print("\n=== Encodage du corpus ===")
    encoded = tokenizer.encode(corpus, add_special_tokens=False)
    data = torch.tensor(encoded, dtype=torch.long)
    print(f"Corpus encode: {len(data)} tokens")

    # Split train/val (90/10)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    print(f"Train: {len(train_data)} tokens, Val: {len(val_data)} tokens")

    # Datasets
    train_dataset = TextDataset(train_data, block_size)
    val_dataset = TextDataset(val_data, block_size)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # --- Modele ---
    print("\n=== Modele ===")
    config = GPTConfig(
        vocab_size=actual_vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=0.1,
    )
    model = GPT(config)
    model = model.to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # --- Entrainement ---
    print("\n=== Entrainement ===")
    model.train()

    iter_count = 0
    best_val_loss = float('inf')
    start_time = time.time()

    while iter_count < max_iters:
        for batch in train_loader:
            if iter_count >= max_iters:
                break

            x, y = batch
            x, y = x.to(device), y.to(device)

            # Forward + backward
            logits, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Logging
            if iter_count % 100 == 0:
                elapsed = time.time() - start_time
                print(f"Iter {iter_count:5d} | Loss: {loss.item():.4f} | Time: {elapsed:.1f}s")

            # Evaluation
            if iter_count % eval_interval == 0 and iter_count > 0:
                val_loss = evaluate(model, val_loader, device)
                print(f"         | Val Loss: {val_loss:.4f}")

                # Sauvegarder le meilleur modele
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(model, config, tokenizer_type, MODEL_DIR / "best_model.pt")

                model.train()

            iter_count += 1

    # Sauvegarder le modele final
    save_checkpoint(model, config, tokenizer_type, MODEL_DIR / "final_model.pt")

    print("\n=== Entrainement termine! ===")
    print(f"Meilleure Val Loss: {best_val_loss:.4f}")
    print(f"Modele sauvegarde dans: {MODEL_DIR}")

    # Test de generation
    print("\n=== Test de generation ===")
    test_generation(model, tokenizer, device)


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evalue le modele sur un dataset."""
    model.eval()
    losses = []

    for batch in dataloader:
        x, y = batch
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())

    return sum(losses) / len(losses)


def save_checkpoint(model, config, tokenizer_type, path):
    """Sauvegarde un checkpoint."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": config.vocab_size,
            "block_size": config.block_size,
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "dropout": config.dropout,
            "bias": config.bias,
        },
        "tokenizer_type": tokenizer_type,
    }
    torch.save(checkpoint, path)
    print(f"Checkpoint sauvegarde: {path}")


def load_checkpoint(path, device):
    """Charge un checkpoint."""
    checkpoint = torch.load(path, map_location=device)
    config = GPTConfig(**checkpoint["config"])
    model = GPT(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, checkpoint["tokenizer_type"]


def test_generation(model, tokenizer, device, prompts=None):
    """Teste la generation de texte."""
    model.eval()

    if prompts is None:
        prompts = [
            "La France est",
            "L'intelligence artificielle",
            "Paris",
        ]

    for prompt in prompts:
        print(f"\nPrompt: '{prompt}'")

        # Encoder le prompt
        input_ids = tokenizer.encode(prompt, add_special_tokens=False)
        input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)

        # Generer
        output = model.generate(
            input_tensor,
            max_new_tokens=50,
            temperature=0.8,
            top_k=40,
        )

        # Decoder
        generated_text = tokenizer.decode(output[0].tolist())
        print(f"Generated: '{generated_text}'")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Entrainer un modele GPT from scratch")
    parser.add_argument("--tokenizer", type=str, default="bpe", choices=["char", "bpe"],
                        help="Type de tokenizer (bpe recommande)")
    parser.add_argument("--vocab-size", type=int, default=8000,
                        help="Taille du vocabulaire (BPE)")
    parser.add_argument("--block-size", type=int, default=256,
                        help="Longueur de contexte")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Taille du batch")
    parser.add_argument("--n-layer", type=int, default=6,
                        help="Nombre de couches transformer")
    parser.add_argument("--n-head", type=int, default=6,
                        help="Nombre de tetes d'attention")
    parser.add_argument("--n-embd", type=int, default=384,
                        help="Dimension des embeddings")
    parser.add_argument("--max-iters", type=int, default=10000,
                        help="Nombre d'iterations")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--force-download", action="store_true",
                        help="Force le re-telechargement du corpus")

    args = parser.parse_args()

    print("=" * 60)
    print("GPT FROM SCRATCH - Configuration amelioree")
    print("=" * 60)
    print(f"Tokenizer: {args.tokenizer} (vocab_size={args.vocab_size})")
    print(f"Model: {args.n_layer} layers, {args.n_head} heads, {args.n_embd} dim")
    print(f"Training: {args.max_iters} iterations, batch={args.batch_size}")
    print("=" * 60)

    # Telecharger/charger le corpus
    corpus = download_french_corpus(force_download=args.force_download)

    # Entrainer
    train(
        corpus=corpus,
        tokenizer_type=args.tokenizer,
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        batch_size=args.batch_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        max_iters=args.max_iters,
        learning_rate=args.lr,
    )
