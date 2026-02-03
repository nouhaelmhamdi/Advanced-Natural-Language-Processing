"""
Tokenizer from Scratch
Implementation d'un tokenizer BPE (Byte Pair Encoding) simplifie.
"""

import json
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional
from pathlib import Path


class BPETokenizer:
    """
    Tokenizer Byte Pair Encoding (BPE) from scratch.

    BPE fonctionne en:
    1. Commencant avec des caracteres individuels
    2. Fusionnant iterativement les paires les plus frequentes
    3. Creant ainsi un vocabulaire de sous-mots
    """

    def __init__(self, vocab_size: int = 5000):
        self.vocab_size = vocab_size

        # Tokens speciaux
        self.special_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,  # Beginning of sequence
            "<EOS>": 3,  # End of sequence
        }

        # Vocabulaire: token -> id
        self.token_to_id: Dict[str, int] = {}
        # Inverse: id -> token
        self.id_to_token: Dict[int, str] = {}
        # Regles de fusion BPE: (token1, token2) -> merged_token
        self.merges: Dict[Tuple[str, str], str] = {}

        self._is_trained = False

    def _get_stats(self, word_freqs: Dict[Tuple[str, ...], int]) -> Counter:
        """Compter les paires de tokens adjacents."""
        pairs = Counter()
        for word, freq in word_freqs.items():
            symbols = list(word)
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs

    def _merge_pair(
        self,
        pair: Tuple[str, str],
        word_freqs: Dict[Tuple[str, ...], int]
    ) -> Dict[Tuple[str, ...], int]:
        """Fusionner une paire de tokens dans tous les mots."""
        new_word_freqs = {}
        bigram = pair
        replacement = pair[0] + pair[1]

        for word, freq in word_freqs.items():
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == bigram[0] and word[i + 1] == bigram[1]:
                    new_word.append(replacement)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word_freqs[tuple(new_word)] = freq

        return new_word_freqs

    def train(self, texts: List[str], min_frequency: int = 2):
        """
        Entrainer le tokenizer BPE sur un corpus de textes.

        Args:
            texts: Liste de textes d'entrainement
            min_frequency: Frequence minimale pour qu'un mot soit considere
        """
        print("Entrainement du tokenizer BPE...")

        # Etape 1: Pre-tokenization (separation par espaces et ponctuation)
        word_freqs = Counter()
        pattern = re.compile(r"[a-zA-ZàâäéèêëïîôùûüçœæÀÂÄÉÈÊËÏÎÔÙÛÜÇŒÆ]+|[0-9]+|[^\s\w]")

        for text in texts:
            words = pattern.findall(text.lower())
            word_freqs.update(words)

        # Filtrer par frequence minimale
        word_freqs = {w: f for w, f in word_freqs.items() if f >= min_frequency}

        # Etape 2: Initialiser avec des caracteres individuels
        # Convertir les mots en tuples de caracteres
        splits: Dict[Tuple[str, ...], int] = {
            tuple(word): freq for word, freq in word_freqs.items()
        }

        # Collecter tous les caracteres uniques pour le vocabulaire de base
        alphabet = set()
        for word in word_freqs.keys():
            alphabet.update(list(word))

        # Initialiser le vocabulaire avec les tokens speciaux + caracteres
        self.token_to_id = dict(self.special_tokens)
        next_id = len(self.special_tokens)

        for char in sorted(alphabet):
            self.token_to_id[char] = next_id
            next_id += 1

        # Etape 3: Apprendre les fusions BPE
        num_merges = self.vocab_size - len(self.token_to_id)
        self.merges = {}

        print(f"Vocabulaire initial: {len(self.token_to_id)} tokens")
        print(f"Apprentissage de {num_merges} fusions...")

        for i in range(num_merges):
            # Trouver la paire la plus frequente
            pair_freqs = self._get_stats(splits)
            if not pair_freqs:
                break

            best_pair = pair_freqs.most_common(1)[0][0]

            # Creer le nouveau token
            new_token = best_pair[0] + best_pair[1]

            # Enregistrer la fusion
            self.merges[best_pair] = new_token
            self.token_to_id[new_token] = next_id
            next_id += 1

            # Appliquer la fusion
            splits = self._merge_pair(best_pair, splits)

            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{num_merges} fusions apprises...")

        # Creer le mapping inverse
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        self._is_trained = True

        print(f"Entrainement termine! Vocabulaire final: {len(self.token_to_id)} tokens")

    def _tokenize_word(self, word: str) -> List[str]:
        """Tokenizer un mot en sous-mots selon les regles BPE."""
        word = word.lower()
        tokens = list(word)

        # Appliquer les fusions dans l'ordre appris
        for pair, merged in self.merges.items():
            i = 0
            while i < len(tokens) - 1:
                if tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                    tokens = tokens[:i] + [merged] + tokens[i + 2:]
                else:
                    i += 1

        return tokens

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        Encoder un texte en liste d'IDs.

        Args:
            text: Texte a encoder
            add_special_tokens: Ajouter BOS et EOS

        Returns:
            Liste d'IDs de tokens
        """
        if not self._is_trained:
            raise RuntimeError("Le tokenizer doit etre entraine avant l'encodage!")

        # Pre-tokenization
        pattern = re.compile(r"[a-zA-ZàâäéèêëïîôùûüçœæÀÂÄÉÈÊËÏÎÔÙÛÜÇŒÆ]+|[0-9]+|[^\s\w]")
        words = pattern.findall(text)

        # Tokenization BPE
        ids = []
        if add_special_tokens:
            ids.append(self.special_tokens["<BOS>"])

        for word in words:
            tokens = self._tokenize_word(word)
            for token in tokens:
                if token in self.token_to_id:
                    ids.append(self.token_to_id[token])
                else:
                    ids.append(self.special_tokens["<UNK>"])

        if add_special_tokens:
            ids.append(self.special_tokens["<EOS>"])

        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decoder une liste d'IDs en texte.

        Args:
            ids: Liste d'IDs de tokens
            skip_special_tokens: Ignorer les tokens speciaux

        Returns:
            Texte decode
        """
        if not self._is_trained:
            raise RuntimeError("Le tokenizer doit etre entraine avant le decodage!")

        tokens = []
        special_ids = set(self.special_tokens.values()) if skip_special_tokens else set()

        for id_ in ids:
            if id_ in special_ids:
                continue
            if id_ in self.id_to_token:
                tokens.append(self.id_to_token[id_])
            else:
                tokens.append("<UNK>")

        # Reconstruire le texte (simple concatenation)
        # Note: BPE perd les espaces, on ajoute des espaces entre les "mots"
        text = ""
        for i, token in enumerate(tokens):
            # Heuristique: ajouter espace si le token semble etre un debut de mot
            if i > 0 and len(token) > 1 and not token in ".,;:!?'-\"()[]{}":
                text += " "
            text += token

        return text

    def save(self, path: str):
        """Sauvegarder le tokenizer."""
        data = {
            "vocab_size": self.vocab_size,
            "token_to_id": self.token_to_id,
            "merges": {f"{k[0]}|||{k[1]}": v for k, v in self.merges.items()},
            "special_tokens": self.special_tokens,
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Tokenizer sauvegarde: {path}")

    def load(self, path: str):
        """Charger le tokenizer."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.vocab_size = data["vocab_size"]
        self.token_to_id = data["token_to_id"]
        self.id_to_token = {int(v): k for k, v in self.token_to_id.items()}
        self.merges = {
            tuple(k.split("|||")): v for k, v in data["merges"].items()
        }
        self.special_tokens = data["special_tokens"]
        self._is_trained = True
        print(f"Tokenizer charge: {path} ({len(self.token_to_id)} tokens)")

    @property
    def vocab_size_actual(self) -> int:
        """Retourne la taille reelle du vocabulaire."""
        return len(self.token_to_id)

    @property
    def pad_token_id(self) -> int:
        return self.special_tokens["<PAD>"]

    @property
    def unk_token_id(self) -> int:
        return self.special_tokens["<UNK>"]

    @property
    def bos_token_id(self) -> int:
        return self.special_tokens["<BOS>"]

    @property
    def eos_token_id(self) -> int:
        return self.special_tokens["<EOS>"]


class CharTokenizer:
    """
    Tokenizer niveau caractere (plus simple que BPE).
    Utile pour les petits datasets ou le prototypage rapide.
    """

    def __init__(self):
        self.special_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,
            "<EOS>": 3,
        }
        self.char_to_id: Dict[str, int] = {}
        self.id_to_char: Dict[int, str] = {}
        self._is_trained = False

    def train(self, texts: List[str]):
        """Construire le vocabulaire a partir des textes."""
        print("Construction du vocabulaire de caracteres...")

        # Collecter tous les caracteres
        chars = set()
        for text in texts:
            chars.update(set(text))

        # Construire le vocabulaire
        self.char_to_id = dict(self.special_tokens)
        next_id = len(self.special_tokens)

        for char in sorted(chars):
            if char not in self.char_to_id:
                self.char_to_id[char] = next_id
                next_id += 1

        self.id_to_char = {v: k for k, v in self.char_to_id.items()}
        self._is_trained = True

        print(f"Vocabulaire: {len(self.char_to_id)} caracteres")

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Encoder un texte en liste d'IDs."""
        ids = []
        if add_special_tokens:
            ids.append(self.special_tokens["<BOS>"])

        for char in text:
            if char in self.char_to_id:
                ids.append(self.char_to_id[char])
            else:
                ids.append(self.special_tokens["<UNK>"])

        if add_special_tokens:
            ids.append(self.special_tokens["<EOS>"])

        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decoder une liste d'IDs en texte."""
        special_ids = set(self.special_tokens.values()) if skip_special_tokens else set()

        chars = []
        for id_ in ids:
            if id_ in special_ids:
                continue
            if id_ in self.id_to_char:
                chars.append(self.id_to_char[id_])

        return "".join(chars)

    def save(self, path: str):
        """Sauvegarder le tokenizer."""
        data = {
            "char_to_id": self.char_to_id,
            "special_tokens": self.special_tokens,
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        """Charger le tokenizer."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.char_to_id = data["char_to_id"]
        self.id_to_char = {int(v): k for k, v in self.char_to_id.items()}
        self.special_tokens = data["special_tokens"]
        self._is_trained = True

    @property
    def vocab_size(self) -> int:
        return len(self.char_to_id)

    @property
    def pad_token_id(self) -> int:
        return self.special_tokens["<PAD>"]

    @property
    def bos_token_id(self) -> int:
        return self.special_tokens["<BOS>"]

    @property
    def eos_token_id(self) -> int:
        return self.special_tokens["<EOS>"]


if __name__ == "__main__":
    # Test du tokenizer
    print("Test du tokenizer BPE...")

    sample_texts = [
        "Bonjour, comment allez-vous aujourd'hui?",
        "Le chat mange la souris dans le jardin.",
        "L'intelligence artificielle transforme notre monde.",
        "Paris est la capitale de la France.",
        "J'aime apprendre le machine learning.",
    ] * 100  # Repeter pour avoir plus de donnees

    # Test BPE
    tokenizer = BPETokenizer(vocab_size=500)
    tokenizer.train(sample_texts)

    test_text = "Bonjour, j'aime le machine learning!"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)

    print(f"\nOriginal: {test_text}")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")

    # Test CharTokenizer
    print("\n--- Test CharTokenizer ---")
    char_tokenizer = CharTokenizer()
    char_tokenizer.train(sample_texts)

    encoded = char_tokenizer.encode(test_text)
    decoded = char_tokenizer.decode(encoded)

    print(f"Original: {test_text}")
    print(f"Encoded: {encoded[:20]}... (tronque)")
    print(f"Decoded: {decoded}")
