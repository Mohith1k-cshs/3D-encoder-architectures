"""Visualization of 3D ResNet-18 results across ISPY-1 and ISPY-2 datasets."""
import matplotlib.pyplot as plt
import numpy as np

# Results from 5-fold cross-validation (standard, non-TTA)
ispy1_mean = 0.6543
ispy1_std = 0.0534

ispy2_mean = 0.6175
ispy2_std = 0.0346

# Create figure
fig, ax = plt.subplots(figsize=(8, 5), facecolor='white')

# Bar positions
x_pos = np.arange(2)
bars = ax.bar(x_pos, [ispy1_mean, ispy2_mean],
               yerr=[ispy1_std, ispy2_std],
               color=['#4472C4', '#ED7D31'],
               width=0.4,
               capsize=12,
               error_kw={'linewidth': 2, 'ecolor': 'black'},
               edgecolor='black',
               linewidth=1.5)

# Customize plot
ax.set_ylabel('Mean AUC of 5-fold cross-validation', fontsize=12, fontweight='bold')
ax.set_xlabel('')
ax.set_title('3D ResNet18 Architecture', fontsize=15, fontweight='bold', pad=20)

# Set y-axis limits and ticks
ax.set_ylim(0.3, 0.9)
ax.set_yticks(np.arange(0.3, 0.95, 0.1))

# Set x-axis
ax.set_xticks(x_pos)
ax.set_xticklabels(['ISPY-1', 'ISPY-2'], fontsize=12, fontweight='bold')

# Add grid
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.7)
ax.set_axisbelow(True)

# Add value labels on bars
for i, (bar, mean, std) in enumerate(zip(bars, [ispy1_mean, ispy2_mean], [ispy1_std, ispy2_std])):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.02,
            f'{mean:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# Adjust layout
plt.tight_layout()

# Save figure
out_path = 'resnet18_cv_results.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Saved: {out_path}")
plt.show()
