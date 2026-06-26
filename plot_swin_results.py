import matplotlib.pyplot as plt
import numpy as np

# Swin-Transformer 5-fold CV results
ispy1_fold_aucs = [0.6520, 0.6140, 0.6911, 0.5833, 0.4500]
ispy2_fold_aucs = [0.5656, 0.5953, 0.5578, 0.6054, 0.6352]

datasets = ['ISPY-1', 'ISPY-2']
means = [np.mean(ispy1_fold_aucs), np.mean(ispy2_fold_aucs)]
stds  = [np.std(ispy1_fold_aucs, ddof=1), np.std(ispy2_fold_aucs, ddof=1)]
colors = ['#1f77b4', '#ff7f0e']

fig, ax = plt.subplots(figsize=(10, 6))

x_pos = np.arange(len(datasets))
bars = ax.bar(x_pos, means, width=0.4, yerr=stds, capsize=10, color=colors,
              edgecolor='black', linewidth=1.5,
              error_kw={'linewidth': 2, 'capthick': 2})

for i, (mean, std) in enumerate(zip(means, stds)):
    ax.text(i, mean + std + 0.02, f'{mean:.4f}', ha='center', va='bottom',
            fontsize=12, fontweight='bold')

ax.set_ylabel('Mean AUC of 5-fold cross-validation', fontsize=11)
ax.set_xticks(x_pos)
ax.set_xticklabels(datasets, fontsize=11)
ax.set_ylim(0.3, 0.9)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.title('Swin Transformer Architecture', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('swin_results.png', dpi=300, bbox_inches='tight')
plt.show()
print(f"Saved: swin_results.png")
print(f"ISPY-1: {means[0]:.4f} ± {stds[0]:.4f}")
print(f"ISPY-2: {means[1]:.4f} ± {stds[1]:.4f}")
