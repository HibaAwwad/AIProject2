import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn import tree
import warnings

warnings.filterwarnings('ignore')

print("=" * 70)
print("news headlines classification")
print("=" * 70)

# step 1: load dataset
print("\n[step 1] loading dataset")

try:
    from datasets import load_dataset

    dataset = load_dataset("ag_news")
    train_data = pd.DataFrame(dataset['train'])
    test_data = pd.DataFrame(dataset['test'])
    print(f"dataset loaded successfully")
    print(f"  training samples: {len(train_data)}")
    print(f"  test samples: {len(test_data)}")
except ImportError:
    print("please install datasets library:")
    print("   pip install datasets")
    exit()

# step 2: explore data
print("\n[step 2] exploring data")

label_names = {0: 'World', 1: 'Sports', 2: 'Business', 3: 'Sci/Tech'}
print("\nclass distribution:")
for label, name in label_names.items():
    count = len(train_data[train_data['label'] == label])
    print(f"  {name} ({label}): {count} samples")

print("\nsample headlines:")
for i in range(3):
    row = train_data.iloc[i]
    print(f"  [{label_names[row['label']]}] {row['text'][:80]}...")

# step 3: convert text to features using tf-idf
print("\n[step 3] converting text to features")

X_train = train_data['text']
y_train = train_data['label']
X_test = test_data['text']
y_test = test_data['label']

tfidf = TfidfVectorizer(
    max_features=5000,
    min_df=5,
    max_df=0.8,
    ngram_range=(1, 2),
    stop_words='english'
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"tf-idf conversion completed")
print(f"  feature matrix shape: {X_train_tfidf.shape}")
print(f"  vocabulary size: {len(tfidf.vocabulary_)}")

# step 4: train decision tree
print("\n[step 4] training decision tree")

dt = DecisionTreeClassifier(
    max_depth=100,
    min_samples_split=50,
    min_samples_leaf=20,
    random_state=42,
    criterion='gini'
)

dt.fit(X_train_tfidf, y_train)

dt_train_pred = dt.predict(X_train_tfidf)
dt_test_pred = dt.predict(X_test_tfidf)

dt_train_acc = accuracy_score(y_train, dt_train_pred)
dt_test_acc = accuracy_score(y_test, dt_test_pred)
dt_precision = precision_score(y_test, dt_test_pred, average='weighted')
dt_recall = recall_score(y_test, dt_test_pred, average='weighted')
dt_f1 = f1_score(y_test, dt_test_pred, average='weighted')

print(f"decision tree results:")
print(f"  training accuracy: {dt_train_acc * 100:.2f}%")
print(f"  test accuracy:     {dt_test_acc * 100:.2f}%")
print(f"  precision:         {dt_precision:.4f}")
print(f"  recall:            {dt_recall:.4f}")
print(f"  f1-score:          {dt_f1:.4f}")

# step 5: train logistic regression
print("\n[step 5] training logistic regression")

lr = LogisticRegression(
    max_iter=1000,
    random_state=42,
    solver='lbfgs'
)

lr.fit(X_train_tfidf, y_train)

lr_train_pred = lr.predict(X_train_tfidf)
lr_test_pred = lr.predict(X_test_tfidf)

lr_train_acc = accuracy_score(y_train, lr_train_pred)
lr_test_acc = accuracy_score(y_test, lr_test_pred)
lr_precision = precision_score(y_test, lr_test_pred, average='weighted')
lr_recall = recall_score(y_test, lr_test_pred, average='weighted')
lr_f1 = f1_score(y_test, lr_test_pred, average='weighted')

print(f"logistic regression results:")
print(f"  training accuracy: {lr_train_acc * 100:.2f}%")
print(f"  test accuracy:     {lr_test_acc * 100:.2f}%")
print(f"  precision:         {lr_precision:.4f}")
print(f"  recall:            {lr_recall:.4f}")
print(f"  f1-score:          {lr_f1:.4f}")

# step 6: compare models
print("\n[step 6] comparing models")
print("=" * 70)

comparison = pd.DataFrame({
    'metric': ['accuracy', 'precision', 'recall', 'f1-score'],
    'decision tree': [
        f'{dt_test_acc:.4f}',
        f'{dt_precision:.4f}',
        f'{dt_recall:.4f}',
        f'{dt_f1:.4f}'
    ],
    'logistic regression': [
        f'{lr_test_acc:.4f}',
        f'{lr_precision:.4f}',
        f'{lr_recall:.4f}',
        f'{lr_f1:.4f}'
    ]
})

print(comparison.to_string(index=False))

winner = 'logistic regression' if lr_test_acc > dt_test_acc else 'decision tree'
diff = abs(lr_test_acc - dt_test_acc) * 100
print(f"\nwinner: {winner} (by {diff:.2f}%)")

# check overfitting
dt_overfit = (dt_train_acc - dt_test_acc) * 100
lr_overfit = (lr_train_acc - lr_test_acc) * 100
print(f"\noverfitting analysis:")
print(f"  decision tree: {dt_overfit:.2f}% gap (train-test)")
print(f"  logistic reg:  {lr_overfit:.2f}% gap (train-test)")

# step 7: detailed reports
print("\n[step 7] detailed classification reports")
print("\n" + "=" * 70)
print("decision tree - per class performance")
print("=" * 70)
print(classification_report(y_test, dt_test_pred,
                            target_names=['world', 'sports', 'business', 'sci/tech']))

print("\n" + "=" * 70)
print("logistic regression - per class performance")
print("=" * 70)
print(classification_report(y_test, lr_test_pred,
                            target_names=['world', 'sports', 'business', 'sci/tech']))

# step 8: create visualizations
print("\n[step 8] generating visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(22, 12))
fig.suptitle(
    'news headlines classification results',
    fontsize=18,
    fontweight='bold'
)

DT_COLOR = '#4C72B0'
LR_COLOR = '#55A868'

# 1. performance comparison
ax = axes[0, 0]
metrics = ['accuracy', 'precision', 'recall', 'f1']
dt_scores = [dt_test_acc, dt_precision, dt_recall, dt_f1]
lr_scores = [lr_test_acc, lr_precision, lr_recall, lr_f1]

x = np.arange(len(metrics))
width = 0.35

ax.bar(x - width / 2, dt_scores, width, label='decision tree', color=DT_COLOR)
ax.bar(x + width / 2, lr_scores, width, label='logistic regression', color=LR_COLOR)

ax.set_title('overall performance comparison', fontsize=12, fontweight='bold')
ax.set_ylabel('score', fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(metrics, rotation=30)
ax.legend(fontsize=9)
ax.set_ylim(0, 1)
ax.grid(axis='y', alpha=0.3)

# 2. decision tree confusion matrix
ax = axes[0, 1]
dt_cm = confusion_matrix(y_test, dt_test_pred)

sns.heatmap(
    dt_cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=ax,
    cbar=False,
    annot_kws={"size": 9}
)

ax.set_title('decision tree confusion matrix', fontsize=12, fontweight='bold')
ax.set_xlabel('predicted', fontsize=9)
ax.set_ylabel('actual', fontsize=9)

# 3. logistic regression confusion matrix
ax = axes[0, 2]
lr_cm = confusion_matrix(y_test, lr_test_pred)

sns.heatmap(
    lr_cm,
    annot=True,
    fmt='d',
    cmap='Greens',
    ax=ax,
    cbar=False,
    annot_kws={"size": 9}
)

ax.set_title('logistic regression confusion matrix', fontsize=12, fontweight='bold')
ax.set_xlabel('predicted', fontsize=9)
ax.set_ylabel('actual', fontsize=9)

# 4. per-class f1-score
ax = axes[1, 0]

dt_report = classification_report(y_test, dt_test_pred, output_dict=True)
lr_report = classification_report(y_test, lr_test_pred, output_dict=True)

classes = ['world', 'sports', 'business', 'sci/tech']
dt_f1_scores = [dt_report[str(i)]['f1-score'] for i in range(4)]
lr_f1_scores = [lr_report[str(i)]['f1-score'] for i in range(4)]

x = np.arange(len(classes))

ax.bar(x - width / 2, dt_f1_scores, width, label='decision tree', color=DT_COLOR)
ax.bar(x + width / 2, lr_f1_scores, width, label='logistic regression', color=LR_COLOR)

ax.set_title('per-class f1-score', fontsize=12, fontweight='bold')
ax.set_ylabel('f1-score', fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(classes, rotation=30)
ax.legend(fontsize=9)
ax.set_ylim(0, 1)
ax.grid(axis='y', alpha=0.3)

# 5. train vs test accuracy
ax = axes[1, 1]

models = ['decision tree', 'logistic reg.']
train_accs = [dt_train_acc, lr_train_acc]
test_accs = [dt_test_acc, lr_test_acc]

x = np.arange(len(models))

ax.bar(x - width / 2, train_accs, width, label='train', color='#DD8452')
ax.bar(x + width / 2, test_accs, width, label='test', color='#937860')

ax.set_title('training vs test accuracy', fontsize=12, fontweight='bold')
ax.set_ylabel('accuracy', fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(fontsize=9)
ax.set_ylim(0, 1)
ax.grid(axis='y', alpha=0.3)

# 6. overfitting comparison
ax = axes[1, 2]

overfitting = [
    dt_train_acc - dt_test_acc,
    lr_train_acc - lr_test_acc
]

ax.bar(models, overfitting, color=['#C44E52', '#C44E52'])

ax.axhline(0.05, linestyle='--', color='gray', linewidth=1)
ax.set_title('overfitting gap (train - test)', fontsize=12, fontweight='bold')
ax.set_ylabel('gap', fontsize=10)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('results.png', dpi=300)
print("saved: results.png")
plt.show()

# step 9: visualize decision tree
from matplotlib.colors import to_rgb

print("\n[step 9] creating decision tree visualization...")

dt_simple = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_simple.fit(X_train_tfidf, y_train)
simple_acc = accuracy_score(y_test, dt_simple.predict(X_test_tfidf))

# custom colors for each class
custom_colors = [
    '#FF6B6B',  # red - world
    '#4ECDC4',  # teal - sports
    '#FFE66D',  # yellow - business
    '#95E1D3'   # green - sci/tech
]

fig, ax = plt.subplots(figsize=(40, 25))

artists = tree.plot_tree(dt_simple,
                         feature_names=tfidf.get_feature_names_out(),
                         class_names=['world', 'sports', 'business', 'sci/tech'],
                         filled=True,
                         fontsize=8,
                         rounded=True,
                         impurity=False,
                         proportion=False,
                         precision=0,
                         node_ids=False,
                         ax=ax)

# apply custom colors to tree nodes
for artist, impurity in zip(artists, dt_simple.tree_.impurity):
    bbox = artist.get_bbox_patch()
    if bbox is not None:
        node_id = artists.index(artist)
        node_values = dt_simple.tree_.value[node_id][0]
        dominant_class = np.argmax(node_values)

        purity = 1 - impurity
        base_color = to_rgb(custom_colors[dominant_class])
        alpha = 0.3 + (purity * 0.7)
        adjusted_color = tuple(c * alpha + (1 - alpha) for c in base_color)

        bbox.set_facecolor(adjusted_color)
        bbox.set_edgecolor('#333333')
        bbox.set_linewidth(2)

plt.title(f'decision tree visualization (max_depth=4, accuracy={simple_acc:.2%})',
          fontsize=22, fontweight='bold', pad=30)

plt.tight_layout(pad=3.0)
plt.savefig('decision_tree.png', dpi=400, bbox_inches='tight',
            facecolor='white', pad_inches=0.5)
print("saved: decision_tree.png")
plt.show()

print("\ncolor legend:")
print("  red → world")
print("  teal → sports")
print("  yellow → business")
print("  green → sci/tech")
print("\nnote: darker shade = higher purity")

# step 10: save results to file
print("\n[step 10] saving results to text file...")

with open('results.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("          news classification results\n")
    f.write("=" * 70 + "\n\n")

    f.write("dataset information:\n")
    f.write(f"  training samples: 120,000\n")
    f.write(f"  test samples:     7,600\n")
    f.write(f"  number of classes: 4 (world, sports, business, sci/tech)\n")
    f.write(f"  features: tf-idf vectors (5000 features)\n\n")

    f.write("=" * 70 + "\n")
    f.write("decision tree results:\n")
    f.write("=" * 70 + "\n")
    f.write(f"  training accuracy: {dt_train_acc * 100:.2f}%\n")
    f.write(f"  test accuracy:     {dt_test_acc * 100:.2f}%\n")
    f.write(f"  precision:         {dt_precision:.4f}\n")
    f.write(f"  recall:            {dt_recall:.4f}\n")
    f.write(f"  f1-score:          {dt_f1:.4f}\n")
    f.write(f"  overfitting gap:   {dt_overfit:.2f}%\n\n")

    f.write("=" * 70 + "\n")
    f.write("logistic regression results:\n")
    f.write("=" * 70 + "\n")
    f.write(f"  training accuracy: {lr_train_acc * 100:.2f}%\n")
    f.write(f"  test accuracy:     {lr_test_acc * 100:.2f}%\n")
    f.write(f"  precision:         {lr_precision:.4f}\n")
    f.write(f"  recall:            {lr_recall:.4f}\n")
    f.write(f"  f1-score:          {lr_f1:.4f}\n")
    f.write(f"  overfitting gap:   {lr_overfit:.2f}%\n\n")

    f.write("=" * 70 + "\n")
    f.write("comparison & analysis:\n")
    f.write("=" * 70 + "\n")
    f.write(f"  winner: {winner}\n")
    f.write(f"  accuracy difference: {diff:.2f}%\n\n")

    f.write("key findings:\n")
    if lr_test_acc > dt_test_acc:
        f.write("  • logistic regression outperforms decision tree\n")
        f.write("  • lr shows better generalization (less overfitting)\n")
        f.write("  • lr is more suitable for high-dimensional text data\n")
    else:
        f.write("  • decision tree outperforms logistic regression\n")
        f.write("  • dt provides interpretable decision rules\n")

    if dt_overfit > 10:
        f.write(f"  • decision tree shows significant overfitting ({dt_overfit:.1f}%)\n")
    if lr_overfit < 5:
        f.write(f"  • logistic regression shows minimal overfitting ({lr_overfit:.1f}%)\n")

    f.write("\n" + "=" * 70 + "\n")
    f.write("detailed classification report - decision tree:\n")
    f.write("=" * 70 + "\n")
    f.write(classification_report(y_test, dt_test_pred,
                                  target_names=['world', 'sports', 'business', 'sci/tech']))

    f.write("\n" + "=" * 70 + "\n")
    f.write("detailed classification report - logistic regression:\n")
    f.write("=" * 70 + "\n")
    f.write(classification_report(y_test, lr_test_pred,
                                  target_names=['world', 'sports', 'business', 'sci/tech']))

print("saved: results.txt")

print("\n" + "=" * 70)
print("          project completed successfully!")
print("=" * 70)
print("\ngenerated files:")
print("  results.png         - visual comparison charts")
print("  decision_tree.png   - decision tree structure")
print("  results.txt         - detailed text results")
print("\n" + "=" * 70)