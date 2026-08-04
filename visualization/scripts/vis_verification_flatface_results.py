# Auto-generated visualization script.
# Keep notebook for exploration; use this script for reproducible runs.

# %% cell 1
import pickle
import os
import matplotlib.pyplot as plt

# Directory containing the ROC results
results_dir = "PATH_TO/verification_results/flatface"
plt.figure(figsize=(6, 5))

# Custom experiment names for the legend
custom_names = {
    "PhlatCam_Real2Real_Test_-_indoor_balanced_31t55": "Real2Real - Indoor Easy",
    "PhlatCam_Real2Real_-_1to3_pairs_outdoorsit1": "Real2Real - Outdoor Easy",
    "PhlatCam_Sim2Real_Test_-_indoor_balanced_31t55": "Sim2Real - Indoor Easy",
    "PhlatCam_Sim2Real_-_1to3_pairs_outdoorsit1": "Sim2Real - Outdoor Easy"
}

# Dictionary to store ROC data for reordering
roc_data_dict = {}

# Load and plot ROC curves
for filename in os.listdir(results_dir):
    if filename.endswith(".pkl"):
        file_path = os.path.join(results_dir, filename)
        
        # Load the ROC data
        with open(file_path, "rb") as f:
            roc_data = pickle.load(f)
        
        fpr = roc_data["fpr"]
        tpr = roc_data["tpr"]
        roc_auc = roc_data["roc_auc"]
        exp_name = roc_data["experiment_name"]
        
        clean_name = exp_name[4:] if exp_name.startswith("exp_") else exp_name
        
        # Store data for custom ordering
        roc_data_dict[clean_name] = {"fpr": fpr, "tpr": tpr, "roc_auc": roc_auc}

# Define the desired order of the legend items
desired_order = [
    "PhlatCam_Real2Real_Test_-_indoor_balanced_31t55",
    "PhlatCam_Sim2Real_Test_-_indoor_balanced_31t55",
    "PhlatCam_Real2Real_-_1to3_pairs_outdoorsit1",
    "PhlatCam_Sim2Real_-_1to3_pairs_outdoorsit1"
]

# Plot ROC curves in the desired order with custom names
for key in desired_order:
    if key in roc_data_dict:
        data = roc_data_dict[key]
        label = custom_names.get(key, key)  # Use custom name if available
        plt.plot(data["fpr"], data["tpr"], lw=2, label=f'{label} (AUC = {data["roc_auc"]:.4f})')

# Plot formatting
plt.title('PhlatCam Face Recognition "Simulation vs Real"')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.grid(True)
plt.legend(loc='lower right', fontsize=10)
plt.tight_layout()
plt.show()

# %% cell 2
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

# Directory containing the .pkl files
pkl_directory = "PATH_TO/verification_results"

# Custom experiment names for the variation column
custom_names = {
    "PhlatCam_Real2Real_Test_-_indoor_balanced_31t55": "Real2Real - Indoor Easy",
    "PhlatCam_Real2Real_-_1to3_pairs_outdoorsit1": "Real2Real - Outdoor Easy",
    "PhlatCam_Sim2Real_Test_-_indoor_balanced_31t55": "Sim2Real - Indoor Easy",
    "PhlatCam_Sim2Real_-_1to3_pairs_outdoorsit1": "Sim2Real - Outdoor Easy"
}

# Initialize results list
results = []

def extract_metrics(roc_data):
    """Extract TPR at FPR = 1% and 0.1% from ROC data."""
    fpr = np.array(roc_data["fpr"])
    tpr = np.array(roc_data["tpr"])

    # Calculate TPR at FPR = 1% (0.01) and FPR = 0.1% (0.001)
    tpr_at_fpr_1 = tpr[np.argmin(np.abs(fpr - 0.01))]
    tpr_at_fpr_0_1 = tpr[np.argmin(np.abs(fpr - 0.001))]

    # Extract experiment name (remove prefix like 'exp_')
    exp_name = roc_data["experiment_name"].replace("exp_", "")
    # Map the name to a more readable version
    exp_name = custom_names.get(exp_name, exp_name)

    return exp_name, round(tpr_at_fpr_1 * 100, 2), round(tpr_at_fpr_0_1 * 100, 2)


# Iterate over all .pkl files
for file in os.listdir(pkl_directory):
    if file.endswith(".pkl"):
        with open(os.path.join(pkl_directory, file), "rb") as f:
            roc_data = pickle.load(f)
            exp_name, tpr_1, tpr_0_1 = extract_metrics(roc_data)
            results.append({"Variation": exp_name, "FPR=1%": f"{tpr_1}%", "FPR=0.1%": f"{tpr_0_1}%"})

# Convert results to DataFrame
df = pd.DataFrame(results)

# Sort by Variation for better readability
df = df.sort_values(by="Variation")

# Display the table with custom styles
from IPython.display import display
display(df.style.set_properties(**{'background-color': 'white', 
                                   'color': 'black', 
                                   'border-color': 'black'}).hide(axis="index"))

# %% cell 3
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

# Directory containing the .pkl files
pkl_directory = "PATH_TO/verification_results"

# Custom experiment names for the variation column
custom_names = {
    "PhlatCam_Real2Real_Test_-_indoor_balanced_31t55": "Real2Real - Indoor Easy",
    "PhlatCam_Real2Real_-_1to3_pairs_outdoorsit1": "Real2Real - Outdoor Easy",
    "PhlatCam_Sim2Real_Test_-_indoor_balanced_31t55": "Sim2Real - Indoor Easy",
    "PhlatCam_Sim2Real_-_1to3_pairs_outdoorsit1": "Sim2Real - Outdoor Easy"
}

# Initialize results list
results = []

def extract_metrics(roc_data):
    """Extract TPR at FPR = 1%, 0.1%, and accuracy from ROC data."""
    fpr = np.array(roc_data["fpr"])
    tpr = np.array(roc_data["tpr"])
    thresholds = np.array(roc_data.get("thresholds", []))

    # Calculate TPR at FPR = 1% (0.01) and FPR = 0.1% (0.001)
    tpr_at_fpr_1 = tpr[np.argmin(np.abs(fpr - 0.01))]
    tpr_at_fpr_0_1 = tpr[np.argmin(np.abs(fpr - 0.001))]

    # Calculate accuracy across thresholds
    accuracies = (tpr + (1 - fpr)) / 2
    max_accuracy = np.max(accuracies) * 100

    # Extract experiment name (remove prefix like 'exp_')
    exp_name = roc_data["experiment_name"].replace("exp_", "")
    exp_name = custom_names.get(exp_name, exp_name)

    return exp_name, round(tpr_at_fpr_1 * 100, 2), round(tpr_at_fpr_0_1 * 100, 2), round(max_accuracy, 2)


# Iterate over all .pkl files
for file in os.listdir(pkl_directory):
    if file.endswith(".pkl"):
        with open(os.path.join(pkl_directory, file), "rb") as f:
            roc_data = pickle.load(f)
            exp_name, tpr_1, tpr_0_1, accuracy = extract_metrics(roc_data)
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
from IPython.display import display
display(df.style.set_properties(**{'background-color': 'white', 
                                   'color': 'black', 
                                   'border-color': 'black'}).hide(axis="index"))

# %% cell 4
import pickle
import os
import matplotlib.pyplot as plt

results_dir = "PATH_TO/verification_results"
plt.figure(figsize=(6, 5))

# List all saved ROC results
for filename in os.listdir(results_dir):
    if filename.endswith(".pkl"):
        file_path = os.path.join(results_dir, filename)
        
        print(file_path)
        
        # Load the ROC data
        with open(file_path, "rb") as f:
            roc_data = pickle.load(f)
        
        # Plot the ROC curve
        fpr = roc_data["fpr"]
        tpr = roc_data["tpr"]
        roc_auc = roc_data["roc_auc"]
        exp_name = roc_data["experiment_name"]
        
        clean_name = exp_name[4:] if exp_name.startswith("exp_") else exp_name

        # Plot the ROC curve with the cleaned name
        plt.plot(fpr, tpr, lw=2, label=f'{clean_name} (AUC = {roc_auc:.4f})')

# Plot formatting
plt.title('Face Recognition Performance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.show()

# %% cell 5
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

# Directory containing the .pkl files
pkl_directory = "PATH_TO/verification_results"

# Initialize results list
results = []

def extract_metrics(roc_data):
    """Extract TPR at FPR = 1% and 0.1% from ROC data."""
    fpr = np.array(roc_data["fpr"])
    tpr = np.array(roc_data["tpr"])

    # Calculate TPR at FPR = 1% (0.01) and FPR = 0.1% (0.001)
    tpr_at_fpr_1 = tpr[np.argmin(np.abs(fpr - 0.01))]
    tpr_at_fpr_0_1 = tpr[np.argmin(np.abs(fpr - 0.001))]

    # Extract experiment name (remove prefix like 'exp_')
    exp_name = roc_data["experiment_name"].replace("exp_", "")

    return exp_name, round(tpr_at_fpr_1 * 100, 2), round(tpr_at_fpr_0_1 * 100, 2)


# Iterate over all .pkl files
for file in os.listdir(pkl_directory):
    if file.endswith(".pkl"):
        with open(os.path.join(pkl_directory, file), "rb") as f:
            roc_data = pickle.load(f)
            exp_name, tpr_1, tpr_0_1 = extract_metrics(roc_data)
            results.append({"Variation": exp_name, "FPR=1%": f"{tpr_1}%", "FPR=0.1%": f"{tpr_0_1}%"})

# Convert results to DataFrame
df = pd.DataFrame(results)

# Sort by Variation for better readability
df = df.sort_values(by="Variation")

# Display the table with custom styles
from IPython.display import display
display(df.style.set_properties(**{'background-color': 'white', 
                                   'color': 'black', 
                                   'border-color': 'black'}).hide(axis="index"))

