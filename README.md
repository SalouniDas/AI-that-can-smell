<div align="center">
  <h1>👃 AI That Can Smell</h1>
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=24&pause=1000&color=FF4B4B&center=true&vCenter=true&width=800&lines=Simulated+8-Channel+Electronic+Nose;Real+OpenPOM+Molecular+Odor+Predictor;Interactive+PCA%2C+Confusion+Matrix+%26+ROC-AUC" alt="Typing SVG" />

  **An end-to-end olfactory machine learning web app combining a simulated 8-channel gas sensor array, a 138-odor molecular predictor trained on 4,983 molecules, and an interactive model evaluation & PCA dashboard.**

  • **[View Live Application](https://your-streamlit-app-link-here.streamlit.app/)** • **[Report a Bug](https://github.com/SalouniDas/AI-that-can-smell/issues)** •
</div>

---

## 📖 Overview
This project bridges computational olfaction, cheminformatics, and model evaluation in a 3-tab interactive web application:

1. **👃 Simulated E-Nose:** Simulates an 8-channel gas sensor array with an interactive **Sensor Noise Level** slider (`0.00` – `0.80`), classifies the scent with a Random Forest model, and predicts its top 8 aroma probabilities.
2. **🧪 Molecule Smell Explorer:** Accepts **any molecule name** (e.g., `vanillin`, `eugenol`, `limonene`, `caffeine`) or **SMILES string**, renders its **2D chemical structure** via RDKit, and predicts its top 10 odor descriptors using a multi-label classifier trained on the curated OpenPOM dataset.
3. **📊 Evaluation & PCA:** Provides quantitative and visual diagnostics for both models:
   * **OpenPOM Holdout Metrics:** 80/20 train-test split reporting **Macro ROC-AUC** and **Micro ROC-AUC** on unseen molecules.
   * **2D PCA Cluster Map:** Interactive Plotly scatter plot projecting 8-channel sensor readings into 2D to visualize cluster separation and overlap as noise increases.
   * **Confusion Matrix & Noise Robustness Curve:** Tracks E-Nose accuracy vs. mean confidence across noise levels from `0.0` to `0.8`.

## 🛠️ Tech Stack
* **Cheminformatics & Visualization:** `rdkit` (1,024-bit Morgan Fingerprints & 2D structure rendering), `pubchempy`, `pillow`, `plotly`
* **Machine Learning & Evaluation:** `scikit-learn` (One-vs-Rest Logistic Regression for 138-odor prediction, Random Forest for E-Nose classification, PCA, ROC-AUC, Confusion Matrix)
* **Dataset:** Curated OpenPOM dataset (`curated_GS_LF_merged_4983.csv` — 4,983 molecules, 138 odor labels)
* **Web App & Deployment:** `streamlit` (with `@st.cache_resource` and `@st.cache_data` for fast, version-safe cloud inference)

## 🚀 Local Setup & Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/SalouniDas/AI-that-can-smell.git](https://github.com/SalouniDas/AI-that-can-smell.git)
   cd AI-that-can-smell
   ```
   
2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate      # Windows
   # source .venv/bin/activate   # macOS / Linux
   ```

3. **Install dependencies and launch:**
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

## 🙏 Acknowledgments
Built on the curated dataset from OpenPOM (MIT License), an open-source rebuild of Google Research's Principal Odor Map (Lee et al., A principal odor map unifies diverse tasks in olfactory perception, Science, 2023).

---
