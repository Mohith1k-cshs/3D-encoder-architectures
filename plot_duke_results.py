"""
Plot Duke ResNet-18 5-fold cross-validation results.
Generates a bar plot with error bars showing standard and TTA AUC performance.
"""
import numpy as np
import matplotlib.pyplot as plt

# Duke ResNet-18 5-fold CV results
fold_data = {
    1: {"std": 0.6780, "tta": 0.6091},
    2: {"std": 0.6560, "tta": 0.6802},
    3: {"std": 0.6279, "tta": 0.5678},
    4: {"std": 0.6880, "tta": 0.5988},
    5: {"std": 0.6703, "tta": 0.6703},
}

# Extract data
std_aucs = np.array([fold_data[i]["std"] for i in range(1, 6)])
tta_aucs = np.array([fold_data[i]["tta"] for i in range(1, 6)])

# Calculate means and standard deviations
mean_std = np.mean(std_aucs)
std_std = np.std(std_aucs)
mean_tta = np.mean(tta_aucs)
std_tta = np.std(tta_aucs)

print(f"Standard Evaluation: {mean_std:.4f} ± {std_std:.4f}")
print(f"TTA Evaluation:      {mean_tta:.4f} ± {std_tta:.4f}")
print(f"\nFold-wise Standard AUC: {std_aucs}")
print(f"Fold-wise TTA AUC:      {tta_aucs}")

# Create figure
fig, ax = plt.subplots(figsize=(5, 6))

# Bar position
x_pos = np.array([0])
means = [mean_std]
stds = [std_std]

# Create bar
bars = ax.bar(x_pos, means, yerr=stds, capsize=12, width=0.15,
              color=['#1f77b4'], edgecolor='black', linewidth=1.5,
              error_kw={'elinewidth': 2.5, 'capthick': 3})

# Add value label on bar
for bar, mean_val in zip(bars, means):
    ax.text(bar.get_x() + bar.get_width()/2, mean_val + stds[0] + 0.03,
            f'{mean_val:.4f}', ha='center', va='bottom', fontsize=13, fontweight='bold')

# Customize plot
ax.set_ylabel('Mean AUC of 5-fold cross-validation', fontsize=12, fontweight='bold')
ax.set_title('3D ResNet-18 Architecture\n(Duke, 276 patients)', fontsize=14, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(['Duke'], fontsize=12)
ax.set_ylim([0.3, 0.9])
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

# Customize spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('duke_resnet18_results.png', dpi=300, bbox_inches='tight')
print(f"\nPlot saved to: duke_resnet18_results.png")
plt.show()
