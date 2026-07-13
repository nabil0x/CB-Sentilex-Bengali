"""
Error Analysis: What does the model get wrong?
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(__file__).parent.parent
DATA_DIR = BASE / 'data'
FIGURES_DIR = BASE / 'figures'

# Load classified data
df = pd.read_csv(DATA_DIR / 'labeled' / 'sentences_classified.csv')
doc_df = pd.read_csv(DATA_DIR / 'labeled' / 'document_stance_scores.csv')

# Ground truth from DCS labels
LABEL2ID = {'HAWKISH': 0, 'DOVISH': 1, 'NEUTRAL': 2}

print("=" * 70)
print("ERROR ANALYSIS")
print("=" * 70)

# ── 1. Overall error rates by class ───────────────────────────────────────
print("\n1. ERROR RATES BY CLASS")
print("-" * 70)

for label in ['HAWKISH', 'DOVISH', 'NEUTRAL']:
    subset = df[df['stance_label'] == label]
    correct = (subset['predicted_label'] == label).sum()
    total = len(subset)
    accuracy = correct / total if total > 0 else 0
    print(f"  {label:10s}: {correct}/{total} correct ({accuracy:.1%})")

# ── 2. Detailed confusion analysis ────────────────────────────────────────
print("\n2. CONFUSION PAIRS (what gets misclassified as what?)")
print("-" * 70)

confusion_pairs = []
for true_label in ['HAWKISH', 'DOVISH', 'NEUTRAL']:
    for pred_label in ['HAWKISH', 'DOVISH', 'NEUTRAL']:
        if true_label != pred_label:
            subset = df[(df['stance_label'] == true_label) & 
                       (df['predicted_label'] == pred_label)]
            if len(subset) > 0:
                confusion_pairs.append({
                    'true': true_label,
                    'pred': pred_label,
                    'count': len(subset),
                    'pct': len(subset) / len(df[df['stance_label'] == true_label]) * 100
                })

confusion_pairs.sort(key=lambda x: x['count'], reverse=True)
for pair in confusion_pairs[:10]:
    print(f"  {pair['true']:8s} → {pair['pred']:8s}: {pair['count']:4d} sentences ({pair['pct']:.1f}%)")

# ── 3. Error confidence analysis ──────────────────────────────────────────
print("\n3. CONFIDENCE ANALYSIS (misclassified sentences)")
print("-" * 70)

errors = df[df['stance_label'] != df['predicted_label']]
correct = df[df['stance_label'] == df['predicted_label']]

print(f"  Correct predictions:")
print(f"    Mean confidence: {correct[['pred_hawkish', 'pred_dovish', 'pred_neutral']].max(axis=1).mean():.4f}")
print(f"  Misclassified predictions:")
print(f"    Mean confidence: {errors[['pred_hawkish', 'pred_dovish', 'pred_neutral']].max(axis=1).mean():.4f}")

# Low confidence errors (model is uncertain)
low_conf_errors = errors[errors[['pred_hawkish', 'pred_dovish', 'pred_neutral']].max(axis=1) < 0.7]
print(f"  Low confidence errors (<0.7): {len(low_conf_errors)}/{len(errors)} ({len(low_conf_errors)/len(errors)*100:.1f}%)")

# High confidence errors (model is confidently wrong)
high_conf_errors = errors[errors[['pred_hawkish', 'pred_dovish', 'pred_neutral']].max(axis=1) > 0.9]
print(f"  High confidence errors (>0.9): {len(high_conf_errors)}/{len(errors)} ({len(high_conf_errors)/len(errors)*100:.1f}%)")

# ── 4. Sample misclassified sentences ─────────────────────────────────────
print("\n4. SAMPLE MISCLASSIFIED SENTENCES")
print("-" * 70)

for true_label in ['HAWKISH', 'DOVISH']:
    label_errors = errors[errors['stance_label'] == true_label].copy()
    label_errors['max_conf'] = label_errors[['pred_hawkish', 'pred_dovish', 'pred_neutral']].max(axis=1)
    subset = label_errors.nlargest(3, 'max_conf')
    print(f"\n  True: {true_label} (misclassified):")
    for _, row in subset.iterrows():
        text = str(row['text'])[:120]
        conf = row['max_conf']
        print(f"    [{conf:.3f}] {row['predicted_label']}: {text}...")

# ── 5. Document-level errors ──────────────────────────────────────────────
print("\n5. DOCUMENT-LEVEL ERROR RATES")
print("-" * 70)

doc_errors = []
for doc in df['source_document'].unique():
    doc_df_sub = df[df['source_document'] == doc]
    errors_in_doc = (doc_df_sub['stance_label'] != doc_df_sub['predicted_label']).sum()
    total_in_doc = len(doc_df_sub)
    error_rate = errors_in_doc / total_in_doc if total_in_doc > 0 else 0
    
    # Breakdown by class
    for label in ['HAWKISH', 'DOVISH', 'NEUTRAL']:
        label_subset = doc_df_sub[doc_df_sub['stance_label'] == label]
        if len(label_subset) > 0:
            label_acc = (label_subset['predicted_label'] == label).mean()
        else:
            label_acc = np.nan
        doc_errors.append({
            'doc': doc,
            'label': label,
            'n': len(label_subset),
            'accuracy': label_acc,
            'overall_error_rate': error_rate
        })

doc_errors_df = pd.DataFrame(doc_errors)
# Show documents with highest error rates
worst_docs = doc_errors_df.groupby('doc')['overall_error_rate'].first().sort_values(ascending=False).head(5)
print("  Documents with highest error rates:")
for doc, rate in worst_docs.items():
    print(f"    {doc}: {rate:.1%}")

# ── 6. Text length analysis ───────────────────────────────────────────────
print("\n6. ERROR RATE BY TEXT LENGTH")
print("-" * 70)

df['text_length'] = df['text'].str.len()
df['is_error'] = df['stance_label'] != df['predicted_label']

length_bins = [0, 50, 100, 200, 500, 1000, float('inf')]
length_labels = ['<50', '50-100', '100-200', '200-500', '500-1000', '1000+']
df['length_bin'] = pd.cut(df['text_length'], bins=length_bins, labels=length_labels)

length_analysis = df.groupby('length_bin', observed=True).agg(
    total=('is_error', 'count'),
    errors=('is_error', 'sum'),
    error_rate=('is_error', 'mean')
).reset_index()

print(f"  {'Length':>10s} {'Total':>8s} {'Errors':>8s} {'Error Rate':>10s}")
for _, row in length_analysis.iterrows():
    print(f"  {str(row['length_bin']):>10s} {int(row['total']):>8d} {int(row['errors']):>8d} {row['error_rate']:>10.1%}")

# ── 7. Keyword overlap analysis ───────────────────────────────────────────
print("\n7. KEYWORD LEAKAGE CHECK")
print("-" * 70)

# Check if DCS keywords appear in text (potential data leakage)
hawkish_kw = ['tighten', 'tightening', 'curb', 'restrictive', 'inflation target',
              'contain inflation', 'absorb liquidity', 'tight', 'hawkish', 'contractionary']
dovish_kw = ['easing', 'easing', 'accommodative', 'stimulate', 'support growth',
             'inject liquidity', 'expansionary', 'dovish', 'accommodate']

df['text_lower'] = df['text'].str.lower()
df['has_hawkish_kw'] = df['text_lower'].apply(lambda x: any(kw in str(x) for kw in hawkish_kw))
df['has_dovish_kw'] = df['text_lower'].apply(lambda x: any(kw in str(x) for kw in dovish_kw))

for kw_type, kw_col, kw_list in [('HAWKISH', 'has_hawkish_kw', hawkish_kw),
                                   ('DOVISH', 'has_dovish_kw', dovish_kw)]:
    subset = df[df['stance_label'] == kw_type]
    with_kw = subset[kw_col].sum()
    print(f"  {kw_type} sentences with keywords: {with_kw}/{len(subset)} ({with_kw/len(subset)*100:.1f}%)")

# ── 8. Generate error analysis figure ─────────────────────────────────────
print("\n8. GENERATING FIGURES...")
print("-" * 70)

# Confusion matrix heatmap
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(df['stance_label'], df['predicted_label'], 
                      labels=['HAWKISH', 'DOVISH', 'NEUTRAL'])
cm_pct = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Raw counts
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['HAWKISH', 'DOVISH', 'NEUTRAL'],
            yticklabels=['HAWKISH', 'DOVISH', 'NEUTRAL'],
            ax=axes[0])
axes[0].set_title('Confusion Matrix (Counts)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('True Label')
axes[0].set_xlabel('Predicted Label')

# Percentages
sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues',
            xticklabels=['HAWKISH', 'DOVISH', 'NEUTRAL'],
            yticklabels=['HAWKISH', 'DOVISH', 'NEUTRAL'],
            ax=axes[1])
axes[1].set_title('Confusion Matrix (%)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('True Label')
axes[1].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: confusion_matrix.png")

# Error rate by text length
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(length_analysis['length_bin'].astype(str), length_analysis['error_rate'] * 100, 
       color='#e74c3c', alpha=0.8)
ax.set_xlabel('Text Length (characters)', fontsize=11)
ax.set_ylabel('Error Rate (%)', fontsize=11)
ax.set_title('Error Rate by Text Length', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for i, (_, row) in enumerate(length_analysis.iterrows()):
    ax.text(i, row['error_rate'] * 100 + 0.5, f"{row['error_rate']*100:.1f}%", 
            ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'error_rate_by_length.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: error_rate_by_length.png")

# Confidence distribution: correct vs errors
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

correct_conf = correct[['pred_hawkish', 'pred_dovish', 'pred_neutral']].max(axis=1)
error_conf = errors[['pred_hawkish', 'pred_dovish', 'pred_neutral']].max(axis=1)

axes[0].hist(correct_conf, bins=30, alpha=0.7, color='#2ecc71', label='Correct', density=True)
axes[0].hist(error_conf, bins=30, alpha=0.7, color='#e74c3c', label='Errors', density=True)
axes[0].set_xlabel('Prediction Confidence', fontsize=11)
axes[0].set_ylabel('Density', fontsize=11)
axes[0].set_title('Confidence Distribution: Correct vs Errors', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Error type breakdown
error_types = df[df['stance_label'] != df['predicted_label']].groupby(
    ['stance_label', 'predicted_label']
).size().reset_index(name='count')
error_types['pair'] = error_types['stance_label'] + ' → ' + error_types['predicted_label']
error_types = error_types.sort_values('count', ascending=True)

axes[1].barh(error_types['pair'], error_types['count'], color='#e74c3c', alpha=0.8)
axes[1].set_xlabel('Count', fontsize=11)
axes[1].set_title('Error Type Breakdown', fontsize=12, fontweight='bold')
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'error_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: error_analysis.png")

# Save error analysis results
error_summary = {
    'total_errors': int(len(errors)),
    'total_correct': int(len(correct)),
    'overall_accuracy': float(len(correct) / len(df)),
    'error_rate_by_class': {
        label: float(1 - (df[df['stance_label'] == label]['predicted_label'] == label).mean())
        for label in ['HAWKISH', 'DOVISH', 'NEUTRAL']
    },
    'confusion_pairs': confusion_pairs[:10],
    'low_confidence_errors': int(len(low_conf_errors)),
    'high_confidence_errors': int(len(high_conf_errors)),
    'avg_correct_confidence': float(correct_conf.mean()),
    'avg_error_confidence': float(error_conf.mean())
}

error_path = DATA_DIR / 'labeled' / 'error_analysis.json'
with open(error_path, 'w') as f:
    json.dump(error_summary, f, indent=2)
print(f"  Saved: error_analysis.json")

print("\n" + "=" * 70)
print("ERROR ANALYSIS COMPLETE")
print("=" * 70)
