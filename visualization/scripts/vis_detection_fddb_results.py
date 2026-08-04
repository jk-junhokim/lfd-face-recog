# Auto-generated visualization script.
# Keep notebook for exploration; use this script for reproducible runs.

# %% cell 1
import os
import pickle
import matplotlib.pyplot as plt

plt.style.use('seaborn-pastel')

# Directory containing the PR curve .pkl files
pr_directory = "PATH_TO/fddb_detect_results"

# Initialize a plot
plt.figure(figsize=(6, 5))

for filename in os.listdir(pr_directory):
    if filename.endswith(".pkl"):
        file_path = os.path.join(pr_directory, filename)
        
        # Load the PR curve data
        with open(file_path, "rb") as f:
            pr_data = pickle.load(f)
        
        # Extract the average precision-recall curve
        avg_recall = pr_data["average_recall"]
        avg_precision = pr_data["average_precision"]
        avg_ap = pr_data["average_ap"]

        # Extract the name from the filename
        base_name = filename.rsplit("_", 1)[-1].replace(".pkl", "")

        # Plot the curve
        plt.plot(avg_recall, avg_precision, label=f"{base_name} (AP = {avg_ap:.4f})")

# Plot formatting
plt.title('Face Detection PR Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.grid(True)
plt.legend(loc="best", fontsize=10)
plt.tight_layout()

# Show the plot
plt.show()

# %% cell 2
import os
import pickle
import numpy as np
import pandas as pd
from IPython.display import display

# Directory containing the PR curve .pkl files
pr_directory = "PATH_TO/fddb_detect_results"

# Initialize results list
results = []

def extract_metrics(pr_data, exp_name):
    """Extract detection metrics: F1 Score and Accuracy."""
    avg_recall = np.array(pr_data["average_recall"])
    avg_precision = np.array(pr_data["average_precision"])

    # Calculate accuracy: max((P × R) / (P + R - P × R))
    accuracy = np.max((avg_precision * avg_recall) / (avg_precision + avg_recall - avg_precision * avg_recall)) * 100

    # Calculate F1 score (max F1 across recall/precision curve)
    f1_scores = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall + 1e-6)  # Avoid division by zero
    max_f1 = np.max(f1_scores) * 100

    return exp_name, round(max_f1, 2), round(accuracy, 2)


# Iterate over all .pkl files in the directory
for filename in os.listdir(pr_directory):
    if filename.endswith(".pkl"):
        file_path = os.path.join(pr_directory, filename)
        
        # Load the PR curve data
        with open(file_path, "rb") as f:
            pr_data = pickle.load(f)
        
        # Extract the base name from the filename
        base_name = filename.rsplit("_", 1)[-1].replace(".pkl", "")

        # Calculate the metrics
        exp_name, f1_score, accuracy = extract_metrics(pr_data, base_name)

        results.append({
            "Variation": exp_name,
            "F1 Score (%)": f"{f1_score:.2f}",
            "Accuracy (%)": f"{accuracy:.2f}"
        })

# Convert results to DataFrame
df = pd.DataFrame(results)

# Sort by Variation for better readability
df = df.sort_values(by="Variation").reset_index(drop=True)

# Swap the second and third rows
if len(df) >= 3:
    df.iloc[1], df.iloc[2] = df.iloc[2].copy(), df.iloc[1].copy()

# Display the table with custom styles
display(df.style.set_properties(**{'background-color': 'white', 
                                   'color': 'black', 
                                   'border-color': 'black'}).hide(axis="index"))

