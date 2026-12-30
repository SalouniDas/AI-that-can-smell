<div align="center">
  <h1>👃 AI That Can Smell</h1>
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=24&pause=1000&color=FF4B4B&center=true&vCenter=true&width=800&lines=Simulated+8-Channel+Electronic+Nose;Real+OpenPOM+Molecular+Odor+Predictor;RDKit+Fingerprints+%2B+2D+Structure+Visualizer" alt="Typing SVG" />

  **An end-to-end olfactory machine learning app combining a simulated 8-channel gas sensor array with a real 138-odor molecular predictor trained on 4,983 perfume-labeled molecules.**

  • **[View Live Application](https://ai-that-can-smell.streamlit.app/)** • **[Report a Bug](https://github.com/SalouniDas/AI-that-can-smell/issues)** •
</div>

---

## 📖 Overview
This project bridges two sides of computational olfaction in one interactive web application:
1. **Simulated E-Nose (`👃 Simulated E-Nose`):** Simulates an 8-channel gas sensor array with an interactive **Sensor Noise Level** slider, classifies the scent using a Random Forest model, and predicts its full aroma probability profile.
2. **Molecule Smell Explorer (`🧪 Molecule Smell Explorer`):** Accepts **any molecule name** (e.g., `vanillin`, `eugenol`, `limonene`, `caffeine`) or **SMILES string**, renders its **2D chemical structure** via RDKit, and predicts its top 10 odor descriptors using a multi-label classifier trained on the curated OpenPOM dataset.

## 🛠️ Tech Stack
* **Cheminformatics & Visualization:** `rdkit` (1,024-bit Morgan Fingerprints & 2D structure rendering), `pubchempy`, `pillow`
* **Machine Learning:** `scikit-learn` (One-vs-Rest Logistic Regression for 138-odor prediction; Random Forest for E-Nose classification)
* **Dataset:** Curated OpenPOM dataset (`curated_GS_LF_merged_4983.csv` — 4,983 molecules, 138 odor labels)
* **Web App & Deployment:** `streamlit` (with `@st.cache_resource` for fast, version-safe cloud inference)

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
