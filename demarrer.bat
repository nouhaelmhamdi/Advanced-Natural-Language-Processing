@echo off
echo ========================================
echo    GPT From Scratch - Demarrage
echo ========================================
echo.

cd /d "%~dp0"

echo Verification des fichiers...
if not exist "backend\checkpoints\best_model.pt" (
    echo ERREUR: Modele non trouve!
    echo Fichier manquant: backend\checkpoints\best_model.pt
    pause
    exit /b 1
)

if not exist "backend\checkpoints\tokenizer_bpe.json" (
    echo ERREUR: Tokenizer non trouve!
    echo Fichier manquant: backend\checkpoints\tokenizer_bpe.json
    pause
    exit /b 1
)

echo Fichiers OK!
echo.

echo Ouverture de l'interface web...
start "" "%~dp0frontend\index.html"

echo.
echo ========================================
echo   DEMARRAGE DU SERVEUR...
echo   Interface ouverte dans le navigateur
echo ========================================
echo.
echo Appuyez sur Ctrl+C pour arreter le serveur
echo.

cd backend
python app.py

pause
