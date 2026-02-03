# GPT FROM SCRATCH

Demonstration d'un modele GPT (Generative Pre-trained Transformer) construit entierement from scratch avec PyTorch.

## Prerequis

- Python 3.8+
- Node.js 16+
- pnpm (ou npm)

## Installation

### 1. Installer les dependances Python

```bash
pip install flask flask-cors torch requests
```

### 2. Installer les dependances Node.js

```bash
cd demo_gpt
pnpm install
```

## Entrainement du modele

**Important**: Cette etape est obligatoire la premiere fois.

```bash
cd backend
python train.py
```

Le script va:

1. Telecharger automatiquement 6 livres francais (~3MB) depuis Project Gutenberg
2. Entrainer un tokenizer BPE (8000 tokens)
3. Entrainer le modele GPT (~10M parametres)
4. Sauvegarder le modele dans `checkpoints/`

**Duree estimee**: 30-60 minutes sur CPU

### Options d'entrainement

```bash
# Entrainement rapide (moins precis)
python train.py --max-iters 3000

# Entrainement long (meilleur resultat)
python train.py --max-iters 20000

# Voir toutes les options
python train.py --help
```

## Lancer l'application

```bash
cd demo_gpt
pnpm run dev
```

Puis ouvrir **http://localhost:3000** dans un navigateur.

## Structure du projet

```
demo_gpt/
├── backend/
│   ├── model.py          # Architecture GPT (Transformer decoder-only)
│   ├── tokenizer.py      # Tokenizer BPE from scratch
│   ├── train.py          # Script d'entrainement
│   ├── app.py            # API Flask
│   ├── checkpoints/      # Modele sauvegarde (apres training)
│   └── data/             # Corpus telecharge
├── frontend/
│   ├── index.html        # Interface utilisateur
│   ├── css/style.css     # Styles (theme cyber/neon)
│   └── js/script.js      # Logique frontend
├── package.json
└── README.md
```

## Architecture du modele

Le modele GPT implemente:

- **Embeddings**: Token + Position embeddings (appris)
- **Attention**: Multi-Head Causal Self-Attention
- **FFN**: Feed-Forward Network avec GELU
- **Normalisation**: Pre-LayerNorm (comme GPT-2)
- **Generation**: Greedy, Top-K, Top-P (Nucleus) sampling
- **Anti-repetition**: Repetition penalty

### Configuration par defaut

| Parametre      | Valeur     |
| -------------- | ---------- |
| Layers         | 6          |
| Heads          | 6          |
| Embedding dim  | 384        |
| Context length | 256        |
| Vocab size     | 8000 (BPE) |
| Parameters     | ~10M       |

## Strategies de decodage

L'interface permet de tester 3 strategies:

1. **Greedy**: Choisit toujours le token le plus probable
2. **Top-K**: Echantillonne parmi les K tokens les plus probables
3. **Top-P (Nucleus)**: Echantillonne parmi les tokens dont la probabilite cumulee < P

## Corpus d'entrainement

Le modele est entraine sur des classiques de la litterature francaise (domaine public):

- Les Miserables - Victor Hugo
- Le Comte de Monte Cristo - Alexandre Dumas
- Vingt mille lieues sous les mers - Jules Verne
- Le Tour du monde en 80 jours - Jules Verne
- Madame Bovary - Gustave Flaubert
- Germinal - Emile Zola

## Auteurs

Projet realise dans le cadre du cours de NLP avance.
