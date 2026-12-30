import os
import numpy as np
import pandas as pd
import pubchempy as pcp
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier

# Built-in fallback SMILES so the 6 sample smells work even if PubChem is slow/down
FALLBACK_SMILES = {
    "2-furfurylthiol": "SCC1=CC=CO1",
    "guaiacol": "COC1=CC=CC=C1O",
    "2-ethylpyrazine": "CCC1=CN=CC=N1",
    "vanillin": "COC1=C(C=CC(=C1)C=O)O",
    "ethyl vanillin": "CCOC1=C(C=CC(=C1)C=O)O",
    "menthol": "CC1CCC(C(C1)O)C(C)C",
    "menthone": "CC1CCC(C(=O)C1)C(C)C",
    "limonene": "CC1=CCC(CC1)C(=C)C",
    "citral": "CC(=CCCC(=CC=O)C)C",
    "isoamyl acetate": "CC(C)CCOC(=O)C",
    "syringol": "COC1=CC=CC(=C1O)OC",
    "cresol": "CC1=CC=C(C=C1)O",
}


class SmellModel:
    def __init__(self, csv_path="curated_GS_LF_merged_4983.csv"):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Dataset '{csv_path}' not found. Download it first."
            )

        df = pd.read_csv(csv_path)
        self.smiles_col = "nonStereoSMILES"
        # All columns after 'descriptors' are the 138 binary odor labels
        self.odor_labels = [
            c for c in df.columns if c not in (self.smiles_col, "descriptors")
        ]

        X, valid_idx = [], []
        for idx, smi in enumerate(df[self.smiles_col]):
            fp = self._smiles_to_fp(str(smi))
            if fp is not None:
                X.append(fp)
                valid_idx.append(idx)

        X = np.array(X, dtype=np.float32)
        y = df.iloc[valid_idx][self.odor_labels].values

        # 80/20 holdout split to measure real generalization on unseen molecules
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Fast, well-calibrated multi-label classifier (~3-5s on CPU)
        self.model = OneVsRestClassifier(
            LogisticRegression(solver="liblinear", C=1.0, max_iter=300),
            n_jobs=-1,
        )
        self.model.fit(X_train, y_train)

        # Evaluate on the 20% holdout set
        y_probs = self.model.predict_proba(X_test)
        valid_aucs = []
        for i in range(y_test.shape[1]):
            if len(np.unique(y_test[:, i])) == 2:
                valid_aucs.append(roc_auc_score(y_test[:, i], y_probs[:, i]))

        self.macro_roc_auc = float(np.mean(valid_aucs))
        self.micro_roc_auc = float(roc_auc_score(y_test, y_probs, average="micro"))
        self.n_train = len(X_train)
        self.n_test = len(X_test)

    @staticmethod
    def _smiles_to_fp(smiles, radius=2, n_bits=1024):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return np.array(fp, dtype=np.float32)

    @staticmethod
    def get_smiles(query):
        """Accepts either a raw SMILES string or a common molecule name."""
        query_clean = query.strip()
        if not query_clean:
            return None

        # 1. Check fallback dictionary first (instant)
        if query_clean.lower() in FALLBACK_SMILES:
            return FALLBACK_SMILES[query_clean.lower()]

        # 2. Check if the user already typed a valid SMILES string
        if Chem.MolFromSmiles(query_clean) is not None:
            return query_clean

        # 3. Otherwise look up the name on PubChem
        try:
            compounds = pcp.get_compounds(query_clean, "name")
            if compounds:
                return compounds[0].canonical_smiles
        except Exception:
            pass
        return None

    @staticmethod
    def render_molecule(smiles, size=(350, 250)):
        """Returns a PIL Image of the 2D chemical structure."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Draw.MolToImage(mol, size=size)

    def predict_molecule(self, smiles, top_k=10):
        """Returns top_k (descriptor, probability) pairs for a single SMILES."""
        fp = self._smiles_to_fp(smiles)
        if fp is None:
            return []
        probs = self.model.predict_proba(fp.reshape(1, -1))[0]
        top_indices = np.argsort(probs)[::-1][:top_k]
        return [(self.odor_labels[i], float(probs[i])) for i in top_indices]

    def describe_with_probs(self, molecule_list, top_k=8):
        """Aggregates predicted odor probabilities across a mixture of molecules."""
        all_probs = []
        for mol_name in molecule_list:
            smi = self.get_smiles(mol_name)
            if smi:
                fp = self._smiles_to_fp(smi)
                if fp is not None:
                    all_probs.append(self.model.predict_proba(fp.reshape(1, -1))[0])

        if not all_probs:
            return []

        # Max-pool probabilities across molecules in the mixture
        combined = np.max(all_probs, axis=0)
        top_indices = np.argsort(combined)[::-1][:top_k]
        return [(self.odor_labels[i], float(combined[i])) for i in top_indices]