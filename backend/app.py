"""
API Flask pour le modele GPT from scratch.
"""

import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from pathlib import Path

from model import GPT, GPTConfig
from tokenizer import BPETokenizer, CharTokenizer


# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = Path(__file__).parent / "checkpoints"
MODEL_PATH = MODEL_DIR / "best_model.pt"
TOKENIZER_PATH_CHAR = MODEL_DIR / "tokenizer_char.json"
TOKENIZER_PATH_BPE = MODEL_DIR / "tokenizer_bpe.json"

# --- Initialisation de l'application Flask ---
app = Flask(__name__)
CORS(app)

# Variables globales pour le modele et tokenizer
model = None
tokenizer = None
is_model_loaded = False


def load_model():
    """Charge le modele et le tokenizer."""
    global model, tokenizer, is_model_loaded

    if not MODEL_PATH.exists():
        print(f"ATTENTION: Modele non trouve a {MODEL_PATH}")
        print("Veuillez d'abord entrainer le modele avec: python train.py")
        return False

    print(f"Chargement du modele depuis {MODEL_PATH}...")

    # Charger le checkpoint
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    # Recreer la config et le modele
    config = GPTConfig(**checkpoint["config"])
    model = GPT(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    # Charger le tokenizer (detecter automatiquement)
    tokenizer_type = checkpoint.get("tokenizer_type", None)

    # Si pas specifie, detecter selon les fichiers disponibles
    if tokenizer_type is None:
        if TOKENIZER_PATH_BPE.exists():
            tokenizer_type = "bpe"
        elif TOKENIZER_PATH_CHAR.exists():
            tokenizer_type = "char"
        else:
            print("ERREUR: Aucun fichier tokenizer trouve!")
            return False

    if tokenizer_type == "bpe":
        tokenizer = BPETokenizer()
        tokenizer.load(str(TOKENIZER_PATH_BPE))
    else:
        tokenizer = CharTokenizer()
        tokenizer.load(str(TOKENIZER_PATH_CHAR))

    is_model_loaded = True
    print(f"Modele charge avec succes! (Device: {DEVICE})")
    print(f"  - Parametres: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    print(f"  - Vocabulaire: {config.vocab_size}")
    print(f"  - Block size: {config.block_size}")

    return True


@app.route('/')
def index():
    """Page d'accueil avec interface de test."""
    return '''
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <title>GPT From Scratch - Demo</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Segoe UI', sans-serif; background: #0d1117; color: #e6edf3; min-height: 100vh; padding: 40px; }
        .container { max-width: 800px; margin: 0 auto; }
        h1 { color: #58a6ff; margin-bottom: 10px; }
        .subtitle { color: #8b949e; margin-bottom: 30px; }
        .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 25px; margin-bottom: 20px; }
        label { display: block; color: #8b949e; margin-bottom: 8px; font-size: 14px; }
        textarea { width: 100%; padding: 12px; background: #0d1117; border: 1px solid #30363d; border-radius: 6px; color: #e6edf3; font-size: 16px; resize: vertical; min-height: 100px; }
        textarea:focus { outline: none; border-color: #58a6ff; }
        .controls { display: flex; gap: 15px; margin: 20px 0; flex-wrap: wrap; }
        select, input[type="number"] { padding: 10px; background: #0d1117; border: 1px solid #30363d; border-radius: 6px; color: #e6edf3; }
        button { padding: 12px 30px; background: linear-gradient(90deg, #58a6ff, #3fb950); border: none; border-radius: 6px; color: #fff; font-weight: 600; cursor: pointer; font-size: 16px; }
        button:hover { opacity: 0.9; }
        button:disabled { opacity: 0.5; cursor: not-allowed; }
        .output { background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 15px; min-height: 150px; white-space: pre-wrap; font-family: monospace; }
        .prompt-text { color: #58a6ff; }
        .generated-text { color: #3fb950; }
        .loading { color: #8b949e; font-style: italic; }
        .info { display: flex; gap: 20px; flex-wrap: wrap; margin-top: 20px; }
        .info-item { background: #21262d; padding: 10px 15px; border-radius: 6px; font-size: 14px; }
        .info-label { color: #8b949e; }
        .info-value { color: #58a6ff; font-weight: 600; }
    </style>
</head>
<body>
    <div class="container">
        <h1>GPT From Scratch</h1>
        <p class="subtitle">Modele de langage entraine sur de la litterature francaise</p>

        <div class="card">
            <label>Entrez votre prompt:</label>
            <textarea id="prompt" placeholder="La France est...">La France est</textarea>

            <div class="controls">
                <div>
                    <label>Strategie:</label>
                    <select id="strategy">
                        <option value="greedy">Greedy</option>
                        <option value="top-k" selected>Top-K</option>
                        <option value="top-p">Top-P</option>
                    </select>
                </div>
                <div>
                    <label>Longueur max:</label>
                    <input type="number" id="maxLength" value="50" min="10" max="200">
                </div>
                <div>
                    <label>Temperature:</label>
                    <input type="number" id="temperature" value="0.8" min="0.1" max="2" step="0.1">
                </div>
            </div>

            <button id="generateBtn" onclick="generate()">Generer</button>
        </div>

        <div class="card">
            <label>Resultat:</label>
            <div class="output" id="output">
                <span class="loading">En attente...</span>
            </div>
        </div>

        <div class="info" id="modelInfo"></div>
    </div>

    <script>
        async function generate() {
            const btn = document.getElementById('generateBtn');
            const output = document.getElementById('output');
            const prompt = document.getElementById('prompt').value;

            btn.disabled = true;
            output.innerHTML = '<span class="loading">Generation en cours...</span>';

            try {
                const response = await fetch('/generate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        prompt: prompt,
                        strategy: document.getElementById('strategy').value,
                        max_length: parseInt(document.getElementById('maxLength').value),
                        temperature: parseFloat(document.getElementById('temperature').value),
                        top_k: 40,
                        top_p: 0.9
                    })
                });

                const data = await response.json();

                if (data.error) {
                    output.innerHTML = '<span style="color: #f85149;">Erreur: ' + data.error + '</span>';
                } else {
                    output.innerHTML = '<span class="prompt-text">' + prompt + '</span><span class="generated-text">' + data.generated_text + '</span>';
                }
            } catch (e) {
                output.innerHTML = '<span style="color: #f85149;">Erreur de connexion</span>';
            }

            btn.disabled = false;
        }

        // Charger les infos du modele
        fetch('/model-info')
            .then(r => r.json())
            .then(data => {
                document.getElementById('modelInfo').innerHTML =
                    '<div class="info-item"><span class="info-label">Parametres:</span> <span class="info-value">' + (data.n_params/1e6).toFixed(2) + 'M</span></div>' +
                    '<div class="info-item"><span class="info-label">Vocabulaire:</span> <span class="info-value">' + data.vocab_size + '</span></div>' +
                    '<div class="info-item"><span class="info-label">Couches:</span> <span class="info-value">' + data.n_layer + '</span></div>' +
                    '<div class="info-item"><span class="info-label">Device:</span> <span class="info-value">' + data.device + '</span></div>';
            });
    </script>
</body>
</html>
'''


@app.route('/status', methods=['GET'])
def status():
    """Verifie si le modele est charge."""
    return jsonify({
        'model_loaded': is_model_loaded,
        'device': str(DEVICE),
    })


@app.route('/generate', methods=['POST'])
def generate_text():
    """
    Point d'entree de l'API pour la generation de texte.
    Accepte un JSON avec: prompt, strategy, max_length, et les parametres specifiques.
    """
    global model, tokenizer

    if not is_model_loaded:
        return jsonify({'error': 'Modele non charge. Veuillez entrainer le modele.'}), 503

    try:
        # Recuperation des donnees
        data = request.get_json()
        prompt = data.get('prompt', '')
        strategy = data.get('strategy', 'greedy')
        max_length = data.get('max_length', 50)

        # Verification
        if not prompt:
            return jsonify({'error': 'Le prompt ne peut pas etre vide.'}), 400
        if len(prompt) > 200:
            return jsonify({'error': 'Le prompt est trop long.'}), 400

        # Encoder le prompt
        input_ids = tokenizer.encode(prompt, add_special_tokens=False)

        # Verifier que le prompt n'est pas trop long
        if len(input_ids) > model.config.block_size - 10:
            return jsonify({'error': 'Le prompt est trop long pour le modele.'}), 400

        input_tensor = torch.tensor([input_ids], dtype=torch.long).to(DEVICE)

        # Parametres de generation selon la strategie
        gen_params = {
            "max_new_tokens": max_length,
            "repetition_penalty": data.get('repetition_penalty', 1.2),  # Penalite anti-repetition
        }

        if strategy == 'greedy':
            # Greedy: temperature tres basse, pas de sampling
            gen_params["temperature"] = 0.01
            gen_params["top_k"] = 1
        elif strategy == 'top-k':
            gen_params["temperature"] = data.get('temperature', 0.8)
            gen_params["top_k"] = data.get('top_k', 40)
        elif strategy == 'top-p':
            gen_params["temperature"] = data.get('temperature', 0.8)
            gen_params["top_p"] = data.get('top_p', 0.9)

        print(f"Generation: strategy={strategy}, params={gen_params}")

        # Generation
        with torch.no_grad():
            output = model.generate(input_tensor, **gen_params)

        # Decoder
        generated_ids = output[0].tolist()
        full_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Extraire seulement la partie generee
        prompt_decoded = tokenizer.decode(input_ids, skip_special_tokens=True)
        newly_generated = full_text[len(prompt_decoded):]

        return jsonify({'generated_text': newly_generated})

    except Exception as e:
        print(f"Erreur lors de la generation: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': 'Une erreur est survenue sur le serveur.'}), 500


@app.route('/model-info', methods=['GET'])
def model_info():
    """Retourne les informations sur le modele."""
    if not is_model_loaded:
        return jsonify({'error': 'Modele non charge.'}), 503

    return jsonify({
        'vocab_size': model.config.vocab_size,
        'block_size': model.config.block_size,
        'n_layer': model.config.n_layer,
        'n_head': model.config.n_head,
        'n_embd': model.config.n_embd,
        'n_params': sum(p.numel() for p in model.parameters()),
        'device': str(DEVICE),
    })


# --- Lancement du serveur ---
if __name__ == '__main__':
    # Charger le modele au demarrage
    if not load_model():
        print("\n" + "="*60)
        print("INSTRUCTIONS POUR ENTRAINER LE MODELE:")
        print("="*60)
        print("1. Ouvrez un terminal dans le dossier backend/")
        print("2. Executez: python train.py")
        print("3. Attendez la fin de l'entrainement")
        print("4. Relancez: python app.py")
        print("="*60 + "\n")

    # Lance le serveur sur le port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
