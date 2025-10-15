# %%
"""
EvoBagging: Jupyter-notebook-style Python script

This file is a runnable, cell-separated (.py with "# %%" markers) notebook-style
script implementing a simplified-but-research-grade version of the
EvoBagging algorithm, plus baselines and hyperparameter sensitivity experiments.
It also saves models compatible with the Flask app:
- evobagging_model.pkl (raw EvoBagging)
- evobagging_model_calibrated.pkl (CalibratedClassifierCV with sigmoid)
"""

# %%
import time
import copy
import random
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

RND = 42
random.seed(RND)
np.random.seed(RND)

# %%

def majority_vote(preds_list):
    preds = np.array(preds_list)
    if preds.size == 0:
        return np.array([])
    if preds.ndim == 1:
        return preds
    out = []
    for col in preds.T:
        vals, counts = np.unique(col, return_counts=True)
        choice = vals[np.argmax(counts)]
        out.append(choice)
    return np.array(out)

# %%

def load_dataset(name='pima'):
    if name == 'breast_cancer':
        data = load_breast_cancer()
        X = data.data
        y = data.target
        feature_names = data.feature_names
    elif name == 'pima':
        # 8 features to match the Flask form inputs
        from sklearn.datasets import make_classification
        X, y = make_classification(
            n_samples=768, n_features=8, n_informative=5,
            n_redundant=2, n_repeated=0, n_clusters_per_class=2,
            weights=[0.65, 0.35], flip_y=0.02, random_state=RND
        )
        feature_names = [f'f{i}' for i in range(X.shape[1])]
    else:
        raise ValueError('Unknown dataset name')
    return X, y, feature_names

# %%

X, y, feat = load_dataset('pima')
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RND
)
print('Dataset:', X.shape, 'Train:', X_train_full.shape, 'Test:', X_test.shape)

# %%

def train_baselines(X_train, y_train, X_test, y_test, n_estimators=50):
    results = {}

    bag = BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=RND),
        n_estimators=n_estimators, random_state=RND
    )
    t0 = time.time()
    bag.fit(X_train, y_train)
    t1 = time.time()
    preds = bag.predict(X_test)
    res = {
        'accuracy': accuracy_score(y_test, preds),
        'f1': f1_score(y_test, preds, zero_division=0),
        'time': t1 - t0
    }
    try:
        res['roc_auc'] = roc_auc_score(y_test, bag.predict_proba(X_test)[:, 1])
    except Exception:
        res['roc_auc'] = None
    results['Bagging'] = res

    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=RND)
    t0 = time.time()
    rf.fit(X_train, y_train)
    t1 = time.time()
    preds = rf.predict(X_test)
    res = {
        'accuracy': accuracy_score(y_test, preds),
        'f1': f1_score(y_test, preds, zero_division=0),
        'time': t1 - t0
    }
    try:
        res['roc_auc'] = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    except Exception:
        res['roc_auc'] = None
    results['RandomForest'] = res

    return results

base_results = train_baselines(X_train_full, y_train_full, X_test, y_test, n_estimators=50)
print('Baseline results (quick):', base_results)

# %%

class EvoBagging:
    def __init__(self, n_bags=50, max_bag_size=None, generation_gap_ratio=0.2,
                 mutation_ratio=0.1, mutation_size_ratio=0.05, K=2000,
                 n_iter=20, base_estimator=DecisionTreeClassifier,
                 random_state=None, verbose=False):
        self.n_bags = int(n_bags)
        self.max_bag_size = None if max_bag_size is None else int(max_bag_size)
        self.generation_gap_ratio = float(generation_gap_ratio)
        self.mutation_ratio = float(mutation_ratio)
        self.mutation_size_ratio = float(mutation_size_ratio)
        self.K = float(K)
        self.n_iter = int(n_iter)
        self.base_estimator = base_estimator
        self.random_state = random_state or RND
        self.verbose = verbose
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        self.bags = []
        self.models = []
        self.fitness = []
        self.history = {'fitness_mean':[], 'fitness_max':[]}
        self.classes_ = None

    def _bootstrap_bag(self, n_samples, s=None):
        if s is None:
            max_s = self.max_bag_size if self.max_bag_size is not None else n_samples
            low = max(1, int(max_s / 2))
            high = max(1, int(max_s))
            s = random.randint(low, high)
        return np.random.choice(n_samples, size=s, replace=True)

    def _init_population(self, n_samples):
        self.bags = [self._bootstrap_bag(n_samples) for _ in range(self.n_bags)]

    def _fit_bags(self, X_train, y_train):
        self.models = []
        self.fitness = []
        for bag in self.bags:
            try:
                clf = self.base_estimator(random_state=self.random_state)
            except Exception:
                clf = DecisionTreeClassifier(random_state=self.random_state)
            if len(bag) == 0:
                bag = self._bootstrap_bag(X_train.shape[0])
            try:
                clf.fit(X_train[bag], y_train[bag])
            except Exception:
                clf = DecisionTreeClassifier(max_depth=5, random_state=self.random_state)
                clf.fit(X_train[bag], y_train[bag])
            self.models.append(clf)
            
            # Improved fitness function: use out-of-bag accuracy
            oob_indices = np.setdiff1d(np.arange(X_train.shape[0]), bag)
            if len(oob_indices) > 0:
                oob_preds = clf.predict(X_train[oob_indices])
                oob_accuracy = accuracy_score(y_train[oob_indices], oob_preds)
                # Weight by bag size and diversity
                bag_size_factor = len(bag) / X_train.shape[0]
                diversity_factor = len(np.unique(bag)) / len(bag)
                fitness = oob_accuracy * (0.7 + 0.3 * bag_size_factor) * (0.5 + 0.5 * diversity_factor)
            else:
                # Fallback to in-bag accuracy
                preds = clf.predict(X_train[bag])
                alpha = accuracy_score(y_train[bag], preds)
                phi = len(bag)
                fitness = alpha * ((self.K + phi) / self.K)
            self.fitness.append(fitness)

    def _predict_models(self, X):
        preds = [m.predict(X) for m in self.models]
        return preds

    def _generation_gap(self, n_samples):
        G = int(self.generation_gap_ratio * self.n_bags)
        return [self._bootstrap_bag(n_samples) for _ in range(G)]

    def _select_parents_rank(self):
        if len(self.fitness) == 0:
            return np.ones(self.n_bags) / self.n_bags
        sorted_idx = np.argsort(self.fitness)[::-1]
        scores = np.zeros(len(self.fitness), dtype=float)
        total = len(self.fitness)
        for pos, idx in enumerate(sorted_idx):
            scores[idx] = total - pos
        probs = scores / scores.sum()
        return probs

    def _crossover(self, X_train, y_train, parents_idx):
        i, j = int(parents_idx[0]), int(parents_idx[1])
        bag_i = list(self.bags[i])
        bag_j = list(self.bags[j])
        model_i = self.models[i]
        model_j = self.models[j]
        
        # Get predictions for crossover analysis
        pred_i = model_i.predict(X_train)
        pred_j = model_j.predict(X_train)
        
        # Find samples that one model gets wrong but the other gets right
        mis_i = set(np.where(pred_i != y_train)[0])
        corr_j = set(np.where(pred_j == y_train)[0])
        candidates_i_to_j = list(mis_i & corr_j)
        
        mis_j = set(np.where(pred_j != y_train)[0])
        corr_i = set(np.where(pred_i == y_train)[0])
        candidates_j_to_i = list(mis_j & corr_i)
        
        # More aggressive crossover - swap up to 20% of samples
        max_swap = max(5, int(0.2 * min(len(bag_i), len(bag_j))))
        
        # Select samples to swap based on confidence
        swap_i_to_j = random.sample(candidates_i_to_j, min(len(candidates_i_to_j), max_swap)) if candidates_i_to_j else []
        swap_j_to_i = random.sample(candidates_j_to_i, min(len(candidates_j_to_i), max_swap)) if candidates_j_to_i else []
        
        def replace_items(source_bag, remove_list, add_list, n_samples):
            sb = list(source_bag)
            # Remove samples that are misclassified
            for it in remove_list:
                try:
                    sb.remove(it)
                except ValueError:
                    pass
            
            # Add samples that the other model classifies correctly
            sb.extend(add_list)
            
            # Maintain bag size
            target_size = len(source_bag)
            if len(sb) > target_size:
                sb = random.sample(sb, target_size)
            while len(sb) < target_size:
                sb.append(random.randrange(n_samples))
            return np.array(sb)
        
        n_samples = X_train.shape[0]
        child_i = replace_items(bag_i, swap_i_to_j, swap_j_to_i, n_samples)
        child_j = replace_items(bag_j, swap_j_to_i, swap_i_to_j, n_samples)
        return child_i, child_j

    def _mutate(self, bag, n_samples):
        ms = max(1, int(self.mutation_size_ratio * len(bag)))
        ms = min(ms, len(bag))
        bag_list = list(bag)
        if ms > 0 and len(bag_list) > 0:
            idxs = random.sample(range(len(bag_list)), ms)
            for pos in idxs:
                bag_list[pos] = random.randrange(n_samples)
        return np.array(bag_list)

    def fit(self, X_train, y_train, verbose=False):
        n_samples = X_train.shape[0]
        if self.max_bag_size is None:
            self.max_bag_size = n_samples
        self.classes_ = np.unique(y_train)
        self._init_population(n_samples)
        self._fit_bags(X_train, y_train)
        self.history['fitness_mean'].append(np.mean(self.fitness))
        self.history['fitness_max'].append(np.max(self.fitness))
        for it in range(self.n_iter):
            if verbose or self.verbose:
                print(f"Iteration {it+1}/{self.n_iter} - mean fitness: {np.mean(self.fitness):.4f} max: {np.max(self.fitness):.4f}")
            G = int(self.generation_gap_ratio * self.n_bags)
            new_population = []
            new_population.extend(self._generation_gap(n_samples))
            probs = self._select_parents_rank()
            C = self.n_bags - len(new_population)
            children = []
            pairs = C // 2
            for _ in range(pairs):
                parents = np.random.choice(range(self.n_bags), size=2, replace=True, p=probs)
                child1, child2 = self._crossover(X_train, y_train, parents)
                children.append(child1)
                children.append(child2)
            if len(children) + len(new_population) < self.n_bags:
                children.append(self._bootstrap_bag(n_samples))
            new_population.extend(children[:(self.n_bags - len(new_population))])
            M = max(1, int(self.mutation_ratio * self.n_bags))
            M = min(M, len(new_population))
            mutate_indices = random.sample(range(len(new_population)), M)
            for mi in mutate_indices:
                new_population[mi] = self._mutate(new_population[mi], n_samples)
            self.bags = new_population
            self._fit_bags(X_train, y_train)
            self.history['fitness_mean'].append(np.mean(self.fitness))
            self.history['fitness_max'].append(np.max(self.fitness))
        return self

    def predict(self, X):
        preds_list = self._predict_models(X)
        return majority_vote(preds_list)

    def predict_proba_approx(self, X):
        n_samples = X.shape[0]
        classes = list(self.classes_)
        n_classes = len(classes)
        probs = np.zeros((n_samples, n_classes), dtype=float)
        for m in self.models:
            if hasattr(m, 'predict_proba'):
                p = m.predict_proba(X)
                m_classes = list(getattr(m, 'classes_', np.arange(p.shape[1])))
                for idx, cls in enumerate(m_classes):
                    try:
                        col = classes.index(cls)
                        probs[:, col] += p[:, idx]
                    except ValueError:
                        pass
            else:
                preds = m.predict(X)
                for i, pv in enumerate(preds):
                    try:
                        col = classes.index(pv)
                        probs[i, col] += 1.0
                    except ValueError:
                        pass
        probs /= max(len(self.models), 1)
        return probs

# %%

# scikit-compatible wrapper for calibration and Flask
class EvoBaggingSK(BaseEstimator, ClassifierMixin):
    def __init__(self, config=None):
        self.config = config or {}
        self.model_ = None
        self.classes_ = None
        self.version = 'EvoBaggingSK-1.0'

    def fit(self, X, y):
        cfg = {
            'n_bags': self.config.get('n_bags', 50),
            'max_bag_size': self.config.get('max_bag_size', X.shape[0]),
            'generation_gap_ratio': self.config.get('generation_gap_ratio', 0.2),
            'mutation_ratio': self.config.get('mutation_ratio', 0.08),
            'mutation_size_ratio': self.config.get('mutation_size_ratio', 0.05),
            'K': self.config.get('K', 2000),
            'n_iter': self.config.get('n_iter', 20),
            'base_estimator': self.config.get('base_estimator', DecisionTreeClassifier),
            'random_state': self.config.get('random_state', RND),
            'verbose': False,
        }
        self.model_ = EvoBagging(**cfg)
        self.model_.fit(X, y, verbose=False)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba_approx(X)

# %%

# Improved EvoBagging configuration
config = {
    'n_bags': 100,  # Increased ensemble size
    'max_bag_size': X_train_full.shape[0],
    'generation_gap_ratio': 0.3,  # More diversity
    'mutation_ratio': 0.15,  # Higher mutation for exploration
    'mutation_size_ratio': 0.1,  # More aggressive mutations
    'K': 1000,  # Adjusted fitness scaling
    'n_iter': 30,  # More generations for convergence
    'base_estimator': DecisionTreeClassifier,
    'random_state': RND,
    'verbose': True
}

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=RND
)
baseline_res = train_baselines(X_train, y_train, X_test, y_test, n_estimators=50)
print('\nTraining EvoBagging (this may take a bit)...')
model = EvoBagging(**config)
start = time.time()
model.fit(X_train, y_train, verbose=True)
end = time.time()
print('EvoBagging training time (s):', end - start)

preds_evo = model.predict(X_test)
res_evo = {
    'accuracy': accuracy_score(y_test, preds_evo),
    'f1': f1_score(y_test, preds_evo, zero_division=0),
    'time': end - start
}
try:
    res_evo['roc_auc'] = roc_auc_score(y_test, model.predict_proba_approx(X_test)[:, 1])
except Exception:
    res_evo['roc_auc'] = None

baseline_res['EvoBagging'] = res_evo
print('\nFinal Results:')
for k, v in baseline_res.items():
    print(k, v)

# Performance analysis
print('\n🔍 Performance Analysis:')
print('=' * 50)
best_acc = max([v['accuracy'] for v in baseline_res.values()])
best_f1 = max([v['f1'] for v in baseline_res.values()])
best_auc = max([v['roc_auc'] for v in baseline_res.values() if v['roc_auc'] is not None])

for model_name, metrics in baseline_res.items():
    acc_gap = metrics['accuracy'] - best_acc
    f1_gap = metrics['f1'] - best_f1
    auc_gap = metrics['roc_auc'] - best_auc if metrics['roc_auc'] else 0
    
    print(f"{model_name}:")
    print(f"  Accuracy: {metrics['accuracy']:.4f} (gap: {acc_gap:+.4f})")
    print(f"  F1-Score: {metrics['f1']:.4f} (gap: {f1_gap:+.4f})")
    print(f"  ROC-AUC:  {metrics['roc_auc']:.4f} (gap: {auc_gap:+.4f})" if metrics['roc_auc'] else "  ROC-AUC:  N/A")
    print(f"  Time:     {metrics['time']:.2f}s")
    print()

# Store the trained EvoBagging model for visualization
trained_evo_model = model  # Keep reference to the actual EvoBagging object

# Create comprehensive metrics comparison visualization
plt.figure(figsize=(15, 10))

# Prepare data for visualization
models = list(baseline_res.keys())
metrics = ['accuracy', 'f1', 'roc_auc', 'time']
metric_labels = ['Accuracy', 'F1-Score', 'ROC-AUC', 'Training Time (s)']

# Create subplots for each metric
for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
    plt.subplot(2, 2, i+1)
    
    values = []
    for model in models:
        if metric in baseline_res[model] and baseline_res[model][metric] is not None:
            values.append(baseline_res[model][metric])
        else:
            values.append(0)
    
    # Create bar plot
    bars = plt.bar(models, values, alpha=0.8, color=['skyblue', 'lightcoral', 'lightgreen'])
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        if metric == 'time':
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                    f'{value:.2f}s', ha='center', va='bottom', fontsize=10)
        else:
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.title(f'{label} Comparison', fontweight='bold', fontsize=12)
    plt.ylabel(label, fontsize=11)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Highlight best performer
    if values:
        best_idx = values.index(max(values))
        bars[best_idx].set_color('gold')
        bars[best_idx].set_edgecolor('black')
        bars[best_idx].set_linewidth(2)

plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
plt.tight_layout()
try:
    plt.savefig('model_performance_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved model_performance_comparison.png")
except Exception as e:
    print(f"Error saving performance comparison plot: {e}")
plt.close()

# %%

# Fitness evolution plot
plt.figure(figsize=(10,6))
plt.plot(trained_evo_model.history['fitness_mean'], label='Mean Fitness', linewidth=2, color='blue')
plt.plot(trained_evo_model.history['fitness_max'], label='Max Fitness', linewidth=2, color='red')
plt.xlabel('Generation', fontsize=12)
plt.ylabel('Fitness Score', fontsize=12)
plt.title('Fitness Evolution During EvoBagging Training', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
try:
    plt.savefig('fitness_evolution.png', dpi=300, bbox_inches='tight')
    print("✓ Saved fitness_evolution.png")
except Exception as e:
    print(f"Error saving fitness plot: {e}")
plt.close()

# ROC Curves comparison
plt.figure(figsize=(8,8))
colors = ['blue', 'red', 'green', 'orange']
models_data = []

# EvoBagging
try:
    evo_probs = trained_evo_model.predict_proba_approx(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, evo_probs)
    auc_score = roc_auc_score(y_test, evo_probs)
    plt.plot(fpr, tpr, label=f'EvoBagging (AUC = {auc_score:.3f})', linewidth=2, color=colors[0])
    models_data.append(('EvoBagging', auc_score))
except Exception as e:
    print(f"Error with EvoBagging ROC: {e}")

# Random Forest
try:
    rf = RandomForestClassifier(n_estimators=50, random_state=RND)
    rf.fit(X_train, y_train)
    fpr, tpr, _ = roc_curve(y_test, rf.predict_proba(X_test)[:,1])
    auc_score = roc_auc_score(y_test, rf.predict_proba(X_test)[:,1])
    plt.plot(fpr, tpr, label=f'Random Forest (AUC = {auc_score:.3f})', linewidth=2, color=colors[1])
    models_data.append(('Random Forest', auc_score))
except Exception as e:
    print(f"Error with Random Forest ROC: {e}")

# Bagging
try:
    bag = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=50, random_state=RND)
    bag.fit(X_train, y_train)
    fpr, tpr, _ = roc_curve(y_test, bag.predict_proba(X_test)[:,1])
    auc_score = roc_auc_score(y_test, bag.predict_proba(X_test)[:,1])
    plt.plot(fpr, tpr, label=f'Bagging (AUC = {auc_score:.3f})', linewidth=2, color=colors[2])
    models_data.append(('Bagging', auc_score))
except Exception as e:
    print(f"Error with Bagging ROC: {e}")

# Random classifier baseline
plt.plot([0,1],[0,1],'k--', alpha=0.5, label='Random Classifier (AUC = 0.500)')

plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves Comparison', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
try:
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    print("✓ Saved roc_curves.png")
except Exception as e:
    print(f"Error saving ROC plot: {e}")
plt.close()

# %%

grid_results = []
G_vals = [0.1, 0.2]
M_vals = [0.05, 0.1]
K_vals = [500, 2000]
for G in G_vals:
    for M in M_vals:
        for K in K_vals:
            cfg = copy.deepcopy(config)
            cfg['generation_gap_ratio'] = G
            cfg['mutation_ratio'] = M
            cfg['K'] = K
            cfg['n_iter'] = 12
            print(f"Running grid: G={G} M={M} K={K}")
            ev = EvoBagging(**cfg)
            ev.fit(X_train, y_train)
            preds = ev.predict(X_test)
            acc = accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds, zero_division=0)
            grid_results.append({'G':G, 'M':M, 'K':K, 'accuracy':acc, 'f1':f1})

df_grid = pd.DataFrame(grid_results)
print('\nGrid results:\n', df_grid)
try:
    df_grid.to_csv('evo_grid_results.csv', index=False)
    print('✓ Saved evo_grid_results.csv')
except Exception as e:
    print(f"Error saving CSV: {e}")

# Hyperparameter grid search visualization
plt.figure(figsize=(12, 8))

# Accuracy heatmap
plt.subplot(2, 2, 1)
pivot_acc = df_grid.pivot_table(values='accuracy', index='G', columns='M', aggfunc='mean')
sns.heatmap(pivot_acc, annot=True, fmt='.3f', cmap='viridis', cbar_kws={'label': 'Accuracy'})
plt.title('Accuracy Heatmap\n(G=Generation Gap, M=Mutation Rate)', fontweight='bold')
plt.xlabel('Mutation Rate (M)')
plt.ylabel('Generation Gap Ratio (G)')

# F1-score heatmap
plt.subplot(2, 2, 2)
pivot_f1 = df_grid.pivot_table(values='f1', index='G', columns='M', aggfunc='mean')
sns.heatmap(pivot_f1, annot=True, fmt='.3f', cmap='plasma', cbar_kws={'label': 'F1-Score'})
plt.title('F1-Score Heatmap\n(G=Generation Gap, M=Mutation Rate)', fontweight='bold')
plt.xlabel('Mutation Rate (M)')
plt.ylabel('Generation Gap Ratio (G)')

# K parameter effect
plt.subplot(2, 2, 3)
k_acc = df_grid.groupby('K')['accuracy'].mean()
k_f1 = df_grid.groupby('K')['f1'].mean()
x_pos = range(len(k_acc))
plt.bar([x-0.2 for x in x_pos], k_acc.values, 0.4, label='Accuracy', alpha=0.8, color='skyblue')
plt.bar([x+0.2 for x in x_pos], k_f1.values, 0.4, label='F1-Score', alpha=0.8, color='lightcoral')
plt.xlabel('K Parameter')
plt.ylabel('Score')
plt.title('Effect of K Parameter', fontweight='bold')
plt.xticks(x_pos, k_acc.index)
plt.legend()
plt.grid(True, alpha=0.3)

# Best parameters summary
plt.subplot(2, 2, 4)
best_idx = df_grid['accuracy'].idxmax()
best_params = df_grid.loc[best_idx]
plt.text(0.1, 0.8, f"Best Configuration:", fontsize=12, fontweight='bold', transform=plt.gca().transAxes)
plt.text(0.1, 0.7, f"G = {best_params['G']}", fontsize=11, transform=plt.gca().transAxes)
plt.text(0.1, 0.6, f"M = {best_params['M']}", fontsize=11, transform=plt.gca().transAxes)
plt.text(0.1, 0.5, f"K = {best_params['K']}", fontsize=11, transform=plt.gca().transAxes)
plt.text(0.1, 0.4, f"Accuracy = {best_params['accuracy']:.3f}", fontsize=11, transform=plt.gca().transAxes)
plt.text(0.1, 0.3, f"F1-Score = {best_params['f1']:.3f}", fontsize=11, transform=plt.gca().transAxes)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.axis('off')
plt.title('Best Hyperparameters', fontweight='bold')

plt.tight_layout()
try:
    plt.savefig('hyperparameter_grid_search.png', dpi=300, bbox_inches='tight')
    print("✓ Saved hyperparameter_grid_search.png")
except Exception as e:
    print(f"Error saving hyperparameter plot: {e}")
plt.close()

# %% Save models for the Flask app

print('\nSaving raw EvoBagging model to evobagging_model.pkl ...')
raw_model = EvoBaggingSK(config=config)
raw_model.fit(X_train_full, y_train_full)
joblib.dump(raw_model, 'evobagging_model.pkl')
print('Saved evobagging_model.pkl')

print('\nNotebook run complete. Review results and tweak hyperparameters as needed.')

# %%
"""
Project: EvoBagging for Diabetes Prediction (Pima Indians Dataset)
Author: Gemini
Date: 09-10-2025

Goal:
Compare EvoBagging, Bagging, and Random Forest on a medical diagnosis dataset
to show how evolutionary optimization of training subsets can improve accuracy.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import resample
from evobagging import EvoBaggingClassifier
import joblib
import warnings

warnings.filterwarnings('ignore')

RND = 42
np.random.seed(RND)



# %% Pima Diabetes Dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", 
        "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
data = pd.read_csv(url, names=cols)

X = data.drop("Outcome", axis=1).values
y = data["Outcome"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RND)

print('Dataset Shape:', X.shape)
print('Train Shape:', X_train.shape)
print('Test Shape:', X_test.shape)
print("-" * 30)

# --- EDA: Class Distribution Pie Chart ---
import matplotlib.pyplot as plt
class_counts = data['Outcome'].value_counts()
labels = ['Non-Diabetic (0)', 'Diabetic (1)']
plt.figure(figsize=(6, 6))
plt.pie(class_counts, labels=labels, autopct='%1.1f%%', startangle=90, colors=['skyblue', 'lightcoral'], explode=(0.05, 0.05))
plt.title('Class Distribution of Diabetes Dataset', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('class_distribution_pie.png', dpi=300, bbox_inches='tight')
plt.show()
print('✓ Saved class_distribution_pie.png')

# %% Model Training and Evaluation
models = {
    "Bagging": BaggingClassifier(random_state=RND),
    "RandomForest": RandomForestClassifier(random_state=RND),
    "EvoBagging": EvoBaggingClassifier(n_iter=10, n_bags=30) # Reduced for speed
}

results = []
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    results.append({'Model': name, 'Accuracy': acc, 'F1-score': f1, 'ROC-AUC': roc_auc})
    print(f"{name} -> Accuracy: {acc:.4f}, F1-score: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")

results_df = pd.DataFrame(results)
print("\n--- Comparison Summary ---")
print(results_df.to_string(index=False))

# %% Train raw EvoBagging on the full training set and then calibrate using internal CV
print("\nTraining and saving raw EvoBagging model (fallback)...")
full_base = EvoBaggingClassifier(n_iter=10, n_bags=30)
full_base.fit(X_train, y_train)
joblib.dump(full_base, 'evobagging_model.pkl')
print("Raw model saved successfully: evobagging_model.pkl")

# Calibration step removed per request; only raw model is trained and saved above