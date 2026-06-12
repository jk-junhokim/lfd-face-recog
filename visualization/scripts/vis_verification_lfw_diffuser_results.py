# Auto-generated visualization script.
# Keep notebook for exploration; use this script for reproducible runs.

# %% cell 1
import pickle
import matplotlib.pyplot as plt

# File paths and names
pkl_files = {
    "Diffuser Simulation Data Weights": "PATH_TO/diffuser_pair/recon_diffuser_detect_diffuser_recog_dffuser_test_diffuser_lfw/lfw_roc_test_sim_flatsenet_from_scratch_ijbcsmall_diffuser_v1.pkl",
    "PhlatCam Real Data Weights": "PATH_TO/diffuser_pair/recon_diffuser_detect_diffuser_recog_real_test_diffuser_lfw/lfw_roc_test_Senet_flatface40ids_prototype1.pkl",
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
plt.title('DiffuserCam Weight Initialization "Simulated vs Real"')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.show()

