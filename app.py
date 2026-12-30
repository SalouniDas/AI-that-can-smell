import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from sensor import simulate_sensor_reading
from smell_model import SmellModel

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


@st.cache_data
def compute_noise_curve(_nose_model, samples_dict):
    """Evaluates E-Nose accuracy and confidence across noise levels 0.0 to 0.8."""
    noise_levels = np.round(np.linspace(0.0, 0.8, 9), 2)
    rows = []
    for nl in noise_levels:
        X_eval, y_eval = [], []
        for label, molecules in samples_dict.items():
            for _ in range(40):
                X_eval.append(simulate_sensor_reading(molecules, noise_level=float(nl)))
                y_eval.append(label)
        preds = _nose_model.predict(X_eval)
        probs = _nose_model.predict_proba(X_eval)
        rows.append(
            {
                "Noise Level": nl,
                "Accuracy": accuracy_score(y_eval, preds),
                "Mean Confidence": float(np.mean(np.max(probs, axis=1))),
            }
        )
    return pd.DataFrame(rows)


nose_model = get_nose_model(samples)
with st.spinner("Loading OpenPOM molecular model..."):
    smell_model = get_smell_model()

tab1, tab2, tab3 = st.tabs(
    ["👃 Simulated E-Nose", "🧪 Molecule Smell Explorer", "📊 Evaluation & PCA"]
)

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

# --- TAB 3: MODEL EVALUATION & PCA ---
with tab3:
    st.subheader("1. OpenPOM Molecular Model (80/20 Holdout Evaluation)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Macro ROC-AUC", f"{smell_model.macro_roc_auc:.3f}")
    m2.metric("Micro ROC-AUC", f"{smell_model.micro_roc_auc:.3f}")
    m3.metric("Training Molecules", f"{smell_model.n_train:,}")
    m4.metric("Holdout Test Molecules", f"{smell_model.n_test:,}")

    st.divider()
    st.subheader("2. E-Nose 2D PCA Cluster Map & Confusion Matrix")
    eval_noise = st.slider(
        "Evaluation Noise Level (watch clusters overlap as noise increases):",
        min_value=0.0,
        max_value=0.80,
        value=0.20,
        step=0.05,
        key="eval_noise_slider",
    )

    # Generate fresh evaluation sniffs at the selected noise level
    X_vis, y_vis = [], []
    for label, molecules in samples.items():
        for _ in range(50):
            X_vis.append(simulate_sensor_reading(molecules, noise_level=eval_noise))
            y_vis.append(label)
    X_vis = np.array(X_vis)
    y_pred = nose_model.predict(X_vis)
    eval_acc = accuracy_score(y_vis, y_pred) * 100

    col_pca, col_cm = st.columns(2)

    with col_pca:
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_vis)
        var_pct = pca.explained_variance_ratio_ * 100
        pca_df = pd.DataFrame(
            {"PC1": coords[:, 0], "PC2": coords[:, 1], "Smell": y_vis, "Predicted": y_pred}
        )
        fig_pca = px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            color="Smell",
            hover_data=["Predicted"],
            title=f"2D PCA of 8-Channel Sensor Readings (Noise = {eval_noise:.2f})",
            labels={"PC1": f"PC1 ({var_pct[0]:.1f}% var)", "PC2": f"PC2 ({var_pct[1]:.1f}% var)"},
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    with col_cm:
        labels_sorted = list(samples.keys())
        cm = confusion_matrix(y_vis, y_pred, labels=labels_sorted)
        fig_cm = px.imshow(
            cm,
            x=labels_sorted,
            y=labels_sorted,
            text_auto=True,
            color_continuous_scale="Blues",
            title=f"Confusion Matrix (Accuracy: {eval_acc:.1f}%)",
            labels={"x": "Predicted Smell", "y": "Actual Smell", "color": "Count"},
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    st.divider()
    st.subheader("3. E-Nose Noise Robustness Curve")
    curve_df = compute_noise_curve(nose_model, samples)
    fig_curve = go.Figure()
    fig_curve.add_trace(
        go.Scatter(x=curve_df["Noise Level"], y=curve_df["Accuracy"], mode="lines+markers", name="Accuracy")
    )
    fig_curve.add_trace(
        go.Scatter(
            x=curve_df["Noise Level"],
            y=curve_df["Mean Confidence"],
            mode="lines+markers",
            name="Mean Confidence",
        )
    )
    fig_curve.update_layout(
        title="Accuracy vs. Model Confidence Across Sensor Noise Levels",
        xaxis_title="Sensor Noise Level",
        yaxis_title="Score (0.0 – 1.0)",
        yaxis_range=[0, 1.05],
    )
    st.plotly_chart(fig_curve, use_container_width=True)