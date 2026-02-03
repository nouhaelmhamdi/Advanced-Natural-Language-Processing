# Guide de Demarrage - GPT From Scratch

## Prerequis
- Python 3.8+
- PyTorch installe
- Flask installe (`pip install flask flask-cors`)

## Demarrage Rapide (1 CLIC!)

### Double-cliquer sur `demarrer.bat`

C'est tout! L'interface moderne s'ouvre automatiquement dans votre navigateur.

Vous devez voir dans le terminal:
```
Modele charge avec succes! (Device: cpu)
  - Parametres: 13.82M
  - Vocabulaire: 8000
  - Block size: 256
* Running on http://0.0.0.0:5000
```

### Demarrage Manuel (si necessaire)
```bash
cd demo_gpt/backend
python app.py
```
Puis ouvrir `demo_gpt/frontend/index.html` dans le navigateur.

## Utilisation
1. Entrer un texte de depart (prompt) en francais ou anglais
2. Choisir la strategie: Greedy, Top-K ou Top-P
3. Ajuster les parametres (Temperature, Top-K, Top-P)
4. Cliquer sur "Generer"

## En cas de probleme

### "Modele non charge"
- Verifier que `best_model.pt` existe dans `backend/checkpoints/`
- Verifier que `tokenizer_bpe.json` existe dans `backend/checkpoints/`

### "Erreur de connexion"
- Verifier que le backend tourne sur le port 5000
- Verifier qu'aucun autre programme n'utilise le port 5000

### Port 5000 deja utilise
```bash
# Windows - trouver le processus
netstat -ano | findstr :5000
# Tuer le processus (remplacer PID)
taskkill /PID <PID> /F
```

## Structure des fichiers
```
demo_gpt/
├── backend/
│   ├── app.py              # API Flask (lancer ceci)
│   ├── model.py            # Architecture GPT
│   ├── tokenizer.py        # Tokenizer BPE
│   └── checkpoints/
│       ├── best_model.pt   # Modele entraine
│       └── tokenizer_bpe.json
├── frontend/
│   ├── index.html          # Interface web
│   ├── css/style.css
│   └── js/script.js
└── presentation.html       # Slides de presentation
```
