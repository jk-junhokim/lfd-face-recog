# Auto-generated visualization script.
# Keep notebook for exploration; use this script for reproducible runs.

# %% cell 1
import pickle
import matplotlib.pyplot as plt

# File paths and names
pkl_files = {
    "RGB Lensed": "PATH_TO/roc_curves_pickle_phlatcam_results/lensed_detect_lensed_recog_lensed_v2/lfw_roc_test_clean_faces_FlatSENet.pkl",
    "PhlatCam Simulation": "PATH_TO/roc_curves_pickle_phlatcam_results/sim_prototype2_detect_prototype2_recog_prototype2_ijbcsmall_v2/lfw_roc_test_sim_flatsenet_prototype2_v100_ijbcsmall.pkl",
    "DiffuserCam Simulation": "PATH_TO/roc_curves_pickle_phlatcam_results/sim_diffuser_detect_prototype1_recog_diffuser_ijbcsmall_v2/lfw_roc_test_sim_flatsenet_from_scratch_ijbcsmall_diffuser_v1.pkl",
}

# Plot all ROC curves
plt.figure(figsize=(6, 5))
for name, path in pkl_files.items():
    with open(path, "rb") as f:
        roc_data = pickle.load(f)
        
    fpr = roc_data["fpr"]
    tpr = roc_data["tpr"]
    roc_auc = roc_data["roc_auc"]

    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.4f})')

# Final plot settings
plt.title('Face Verification ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.show()

# %% cell 2
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from IPython.display import display

# File paths and names (same as the plotting code)
pkl_files = {
    "RGB Lensed": "PATH_TO/roc_curves_pickle_phlatcam_results/lensed_detect_lensed_recog_lensed_v2/lfw_roc_test_clean_faces_FlatSENet.pkl",
    "DiffuserCam Simulation": "PATH_TO/roc_curves_pickle_phlatcam_results/sim_diffuser_detect_prototype1_recog_diffuser_ijbcsmall_v2/lfw_roc_test_sim_flatsenet_from_scratch_ijbcsmall_diffuser_v1.pkl",
    "PhlatCam Simulation": "PATH_TO/roc_curves_pickle_phlatcam_results/sim_prototype2_detect_prototype2_recog_prototype2_ijbcsmall_v2/lfw_roc_test_sim_flatsenet_prototype2_v100_ijbcsmall.pkl"
}

# Initialize results list
results = []

def extract_metrics(roc_data, exp_name):
    """Extract TPR at FPR = 1%, 0.1%, and calculate accuracy."""
    fpr = np.array(roc_data["fpr"])
    tpr = np.array(roc_data["tpr"])

    # Calculate TPR at FPR = 1% (0.01) and FPR = 0.1% (0.001)
    tpr_at_fpr_1 = tpr[np.argmin(np.abs(fpr - 0.01))]
    tpr_at_fpr_0_1 = tpr[np.argmin(np.abs(fpr - 0.001))]

    # Calculate accuracy
    accuracies = (tpr + (1 - fpr)) / 2
    max_accuracy = np.max(accuracies) * 100

    return exp_name, round(tpr_at_fpr_1 * 100, 2), round(tpr_at_fpr_0_1 * 100, 2), round(max_accuracy, 2)


# Iterate through the predefined pkl_files dictionary
for exp_name, file_path in pkl_files.items():
    with open(file_path, "rb") as f:
        roc_data = pickle.load(f)
        exp_name, tpr_1, tpr_0_1, accuracy = extract_metrics(roc_data, exp_name)
        results.append({
            "Variation": exp_name,
            "FPR=1%": f"{tpr_1}%",
            "FPR=0.1%": f"{tpr_0_1}%",
            "Accuracy": f"{accuracy}%"
        })

# Convert results to DataFrame
df = pd.DataFrame(results)

# Sort by Variation for better readability
df = df.sort_values(by="Variation")

# Display the table with custom styles
display(df.style.set_properties(**{'background-color': 'white', 
                                   'color': 'black', 
                                   'border-color': 'black'}).hide(axis="index"))

