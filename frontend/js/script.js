document.addEventListener('DOMContentLoaded', () => {
    // --- Éléments du DOM ---
    const strategySelect = document.getElementById('strategy');
    const topKControl = document.getElementById('top-k-control');
    const topPControl = document.getElementById('top-p-control');
    const temperatureControl = document.getElementById('temperature-control');
    const generateBtn = document.getElementById('generate-btn');
    const promptInput = document.getElementById('prompt-input');
    const resultOutput = document.getElementById('result-output');
    const promptDisplay = resultOutput.querySelector('.prompt-display');
    const generatedDisplay = resultOutput.querySelector('.generated-display');
    const loadingSpinner = document.getElementById('loading-spinner');
    const errorMessage = document.getElementById('error-message');

    // Sliders et affichage de leur valeur
    const topKSlider = document.getElementById('top-k');
    const topKValue = document.getElementById('top-k-value');
    const topPSlider = document.getElementById('top-p');
    const topPValue = document.getElementById('top-p-value');
    const temperatureSlider = document.getElementById('temperature');
    const temperatureValue = document.getElementById('temperature-value');

    // --- URL de l'API Backend ---
    const API_URL = 'http://localhost:5000/generate';

    // --- Logique de l'interface ---

    // Met à jour la visibilité des sliders en fonction de la stratégie choisie
    function updateControlVisibility( ) {
        const selectedStrategy = strategySelect.value;
        
        topKControl.style.display = selectedStrategy === 'top-k' ? 'block' : 'none';
        topPControl.style.display = selectedStrategy === 'top-p' ? 'block' : 'none';
        temperatureControl.style.display = selectedStrategy !== 'greedy' ? 'block' : 'none';
    }

    // Met à jour la valeur affichée à côté du slider
    topKSlider.addEventListener('input', () => topKValue.textContent = topKSlider.value);
    topPSlider.addEventListener('input', () => topPValue.textContent = topPSlider.value);
    temperatureSlider.addEventListener('input', () => temperatureValue.textContent = temperatureSlider.value);

    // Gère le changement de stratégie
    strategySelect.addEventListener('change', updateControlVisibility);

    // --- Logique de l'appel API ---

    async function handleGeneration() {
        const prompt = promptInput.value;
        if (!prompt.trim()) {
            showError("Veuillez entrer un prompt.");
            return;
        }

        // Prépare les données à envoyer
        const payload = {
            prompt: prompt,
            strategy: strategySelect.value,
            max_length: 100, // Longueur max de la génération
            top_k: parseInt(topKSlider.value, 10),
            top_p: parseFloat(topPSlider.value),
            temperature: parseFloat(temperatureSlider.value)
        };

        // Affiche le spinner et cache les anciens résultats/erreurs
        showLoading(true);
        clearOutput();

        try {
            const response = await fetch(API_URL, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(payload),
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || `Erreur HTTP: ${response.status}`);
            }

            const data = await response.json();
            displayResult(prompt, data.generated_text);

        } catch (error) {
            console.error("Erreur lors de l'appel API:", error);
            showError(error.message);
        } finally {
            showLoading(false);
        }
    }

    // --- Fonctions d'aide pour l'affichage ---

    function showLoading(isLoading) {
        loadingSpinner.style.display = isLoading ? 'block' : 'none';
        generateBtn.disabled = isLoading;
        generateBtn.textContent = isLoading ? 'Génération en cours...' : 'Générer le texte';
    }

    function displayResult(prompt, generatedText) {
        promptDisplay.textContent = prompt;
        generatedDisplay.textContent = generatedText;
    }

    function showError(message) {
        errorMessage.textContent = message;
    }

    function clearOutput() {
        promptDisplay.textContent = '';
        generatedDisplay.textContent = '';
        errorMessage.textContent = '';
    }

    // --- Initialisation ---
    generateBtn.addEventListener('click', handleGeneration);
    updateControlVisibility(); // Appel initial pour configurer l'affichage
});
