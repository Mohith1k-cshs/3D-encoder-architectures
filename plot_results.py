import matplotlib.pyplot as plt
import numpy as np

# Data
datasets = ['ISPY-1', 'ISPY-2']
means = [0.6851, 0.6168]
stds = [0.0806, 0.0274]
colors = ['#1f77b4', '#ff7f0e']  # Blue and orange

# Create figure and axis
fig, ax = plt.subplots(figsize=(10, 6))

# Create bars
x_pos = np.arange(len(datasets))
bars = ax.bar(x_pos, means, width=0.4, yerr=stds, capsize=10, color=colors,
               edgecolor='black', linewidth=1.5, error_kw={'linewidth': 2})

# Add value labels on top of bars
for i, (mean, std) in enumerate(zip(means, stds)):
    ax.text(i, mean + std + 0.02, f'{mean:.4f}', ha='center', va='bottom',
            fontsize=12, fontweight='bold')

# Customize axes
ax.set_ylabel('Mean AUC of 5-fold cross-validation', fontsize=11)
ax.set_xlabel('')
ax.set_xticks(x_pos)
ax.set_xticklabels(datasets, fontsize=11)
ax.set_ylim(0.3, 0.9)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

# Title
plt.title('3D ResNet18 Architecture', fontsize=14, fontweight='bold')

# Adjust layout and save
plt.tight_layout()
plt.savefig('resnet18_results.png', dpi=300, bbox_inches='tight')
plt.show()

print("Visualization saved as 'resnet18_results.png'")
