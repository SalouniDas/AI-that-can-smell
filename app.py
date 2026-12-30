import json
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sensor import simulate_sensor_reading
from smell_model import SmellModel
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="AI That Can Smell", page_icon="👃", layout="wide")
st.title("👃 AI That Can Smell")
st.caption("Simulated 8-Channel E-Nose + Real OpenPOM Molecular Odor Predictor (4,983 molecules, 138 descriptors)")

with open("samples.json", "r") as f:
    samples = json.load(f)


@st.cache_resource
def get_nose_model(samples_dict):
    X, y = [], []
    for label, molecules in samples_dict.items():
        for _ in range(200):
            X.append(simulate_sensor_reading(molecules, noise_level=0.05))
            y.append(label)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    return clf


@st.cache_resource
def get_smell_model():
    return SmellModel("curated_GS_LF_merged_4983.csv")


nose_model = get_nose_model(samples)
with st.spinner("Loading OpenPOM molecular model..."):
    smell_model = get_smell_model()

tab1, tab2 = st.tabs(["👃 Simulated E-Nose", "🧪 Molecule Smell Explorer"])

# --- TAB 1: E-NOSE ---
with tab1:
    col_ctrl, col_out = st.columns([1, 2])
    with col_ctrl:
        selected_smell = st.selectbox("Choose a sample to sniff:", list(samples.keys()))
        noise_level = st.slider(
            "Sensor Noise Level",
            min_value=0.0,
            max_value=0.80,
            value=0.10,
            step=0.05,
            help="Increase noise to simulate messy real-world sensor conditions.",
        )
        sniff_clicked = st.button("Sniff", type="primary", use_container_width=True)

    if sniff_clicked:
        molecules = samples[selected_smell]
        reading = simulate_sensor_reading(molecules, noise_level=noise_level)

        prediction = nose_model.predict([reading])[0]
        confidence = max(nose_model.predict_proba([reading])[0]) * 100

        with col_out:
            st.subheader("1. Sensor Array Output")
            chart_data = pd.DataFrame(reading, columns=["Sensor Activation"])
            st.bar_chart(chart_data)

            st.subheader("2. AI Nose Prediction")
            st.markdown(f"The model is **{confidence:.1f}%** confident this is **{prediction}**.")

            st.subheader("3. OpenPOM Predicted Aroma Profile")
            predicted_molecules = samples[prediction]
            top_odors = smell_model.describe_with_probs(predicted_molecules, top_k=8)
            odor_df = pd.DataFrame(top_odors, columns=["Descriptor", "Probability"]).set_index("Descriptor")
            st.bar_chart(odor_df)

# --- TAB 2: CUSTOM MOLECULE EXPLORER ---
with tab2:
    st.write("Enter **any molecule name** (e.g., `vanillin`, `eugenol`, `limonene`, `caffeine`) or a **SMILES string** to visualize its 2D structure and predict its scent.")
    mol_input = st.text_input("Molecule Name or SMILES:", value="vanillin")

    if st.button("Analyze Molecule", type="primary"):
        smiles = smell_model.get_smiles(mol_input)
        if not smiles:
            st.error("Could not resolve that molecule. Try a common chemical name or valid SMILES string.")
        else:
            col_img, col_chart = st.columns([1, 1.5])
            with col_img:
                st.subheader("2D Chemical Structure")
                img = smell_model.render_molecule(smiles)
                if img:
                    st.image(img, caption=f"SMILES: {smiles}")
            with col_chart:
                st.subheader("Top 10 Predicted Odor Descriptors")
                preds = smell_model.predict_molecule(smiles, top_k=10)
                pred_df = pd.DataFrame(preds, columns=["Descriptor", "Probability"]).set_index("Descriptor")
                st.bar_chart(pred_df)