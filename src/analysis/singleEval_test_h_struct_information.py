import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import argparse
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)

from src.utils.pyg_loader import HeteroJSONDataset
from src.utils.generation_utils import analyze_dataset



class BinaryCodeClassifier(nn.Module):
    
    def __init__(self, latent_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim * 2, 1)
        )
    
    def forward(self, h_struct):
        return self.mlp(h_struct)


def compute_auc_bootstrap(y_true, y_pred, n_bootstrap=1000, confidence=0.95, random_state=42):
    np.random.seed(random_state)

    y_true_np = y_true.cpu().numpy() if torch.is_tensor(y_true) else y_true
    y_pred_np = y_pred.cpu().numpy() if torch.is_tensor(y_pred) else y_pred

    n = len(y_true_np)
    aucs = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(n, size=n, replace=True)

        if len(np.unique(y_true_np[indices])) < 2:
            continue

        try:
            auc = roc_auc_score(y_true_np[indices], y_pred_np[indices])
            aucs.append(auc)
        except:
            continue

    aucs = np.array(aucs)
    alpha = 1 - confidence

    return {
        'auc': np.mean(aucs),
        'ci_lower': np.percentile(aucs, alpha / 2 * 100),
        'ci_upper': np.percentile(aucs, (1 - alpha / 2) * 100),
        'ci_width': np.percentile(aucs, (1 - alpha / 2) * 100) - np.percentile(aucs, alpha / 2 * 100),
        'std': np.std(aucs),
    }



@torch.no_grad()
def extract_h_struct_for_all_encounters(model, dataset, device='cpu', batch_size=15):
    model.eval()
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    h_struct_all = []
    labels_all = []
    encounter_names_all = []
    
    print("\n" + "="*70)
    print("EXTRACTING h_struct FROM TRAINED MODEL")
    print("="*70)
    
    for batch_idx, data in enumerate(dataloader):
        data = data.to(device)
        
        mu_q_pool, logstd_q_pool, _, _ = model.encoder(
            data.x, data.edge_index, data, data.batch, 
            context=None, dataset=dataset
        )
        
        z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)
        
        for graph_id_idx, graph_id in enumerate(data.meta_id):
            h_struct = model.init_structure_mlp(z_pool[graph_id_idx])
            
            label_vector_per_encounter = dataset.meta[graph_id.item()]["y_hat_batch_all_encs"]
            encounter_list = list(label_vector_per_encounter.items())
            
            for step_idx, (encounter_name, encounter_label_vector) in enumerate(encounter_list):
                h_struct_all.append(h_struct.cpu().clone())
                labels_all.append(encounter_label_vector.cpu().clone())
                encounter_names_all.append(f"{graph_id.item()}_{encounter_name}")
                
                if step_idx == 0:
                    label_emb = torch.zeros(model.encoder.latent_dim, device=h_struct.device)
                else:
                    prev_label_vector = encounter_list[step_idx - 1][1]
                    label_emb = model.label_embedding(prev_label_vector)
                
                x_node = model.decoder_step_token + label_emb
                h_struct_new, _ = model.structure_gru(
                    x_node.unsqueeze(0).unsqueeze(0),
                    h_struct.unsqueeze(0).unsqueeze(0)
                )
                h_struct = model.structure_gru_norm(h_struct_new).squeeze(0).squeeze(0)
        
        if batch_idx % 10 == 0:
            print(f"Processed {batch_idx * batch_size} patients...")
    
    print(f"\nTotal encounters extracted: {len(h_struct_all)}")
    print("="*70 + "\n")
    
    return h_struct_all, labels_all, encounter_names_all



def train_binary_classifier_for_code(
    h_struct_list, 
    labels_list, 
    code_idx, 
    device='cpu',
    epochs=50,
    lr=0.001,
    weight_decay=1e-4
):
    print("\n" + "="*70)
    print(f"TRAINING BINARY CLASSIFIER FOR CODE INDEX {code_idx}")
    print("="*70)
    
    targets = torch.stack([labels[code_idx] for labels in labels_list])
    h_structs = torch.stack(h_struct_list)
    
    num_positive = targets.sum().item()
    num_negative = len(targets) - num_positive
    
    print(f"\nClass distribution:")
    print(f"  Positive: {num_positive} ({num_positive/len(targets)*100:.1f}%)")
    print(f"  Negative: {num_negative} ({num_negative/len(targets)*100:.1f}%)")
    
    if num_positive < 10:
        print(f"\n⚠️  WARNING: Only {num_positive} positive examples!")
        print(f"   Results will be unreliable.")
        return None, None
    
    n = len(targets)
    cutoff = int(0.8 * n)
    
    h_train, h_test = h_structs[:cutoff], h_structs[cutoff:]
    y_train, y_test = targets[:cutoff], targets[cutoff:]
    
    num_test_pos = y_test.sum().item()
    if num_test_pos == 0:
        print(f"\n⚠️  WARNING: No positive examples in test set!")
        print(f"   Using stratified split instead...")
        
        pos_indices = torch.nonzero(targets).squeeze(-1)
        neg_indices = torch.nonzero(1 - targets).squeeze(-1)
        
        test_pos_indices = pos_indices[::5]
        test_neg_indices = neg_indices[::5]
        
        train_pos_indices = pos_indices[[i for i in range(len(pos_indices)) if i % 5 != 0]]
        train_neg_indices = neg_indices[[i for i in range(len(neg_indices)) if i % 5 != 0]]
        
        train_indices = torch.cat([train_pos_indices, train_neg_indices])
        test_indices = torch.cat([test_pos_indices, test_neg_indices])
        
        h_train = h_structs[train_indices]
        h_test = h_structs[test_indices]
        y_train = targets[train_indices]
        y_test = targets[test_indices]
        
        print(f"  Train: {y_train.sum().item()} positive / {len(y_train)} total")
        print(f"  Test: {y_test.sum().item()} positive / {len(y_test)} total")
    
    h_train = h_train.to(device)
    h_test = h_test.to(device)
    y_train = y_train.to(device).float()
    y_test = y_test.to(device).float()
    
    latent_dim = h_train.shape[1]
    classifier = BinaryCodeClassifier(latent_dim).to(device)
    
    pos_weight = torch.tensor([num_negative / max(num_positive, 1)]).to(device)
    
    optimizer = torch.optim.Adam(
        classifier.parameters(), 
        lr=lr, 
        weight_decay=weight_decay
    )
    
    print(f"\nTraining for {epochs} epochs...")
    best_auc = 0.0
    best_classifier_state = None
    
    for epoch in range(epochs):
        classifier.train()
        
        logits = classifier(h_train).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(
            logits, y_train, pos_weight=pos_weight
        )
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0 or epoch == epochs - 1:
            classifier.eval()
            with torch.no_grad():
                test_logits = classifier(h_test).squeeze(-1)
                test_probs = torch.sigmoid(test_logits)
                
                try:
                    auc = roc_auc_score(
                        y_test.cpu().numpy(), 
                        test_probs.cpu().numpy()
                    )
                except:
                    auc = 0.5
                
                if auc > best_auc:
                    best_auc = auc
                    best_classifier_state = classifier.state_dict().copy()
                
                print(f"  Epoch {epoch:3d} | Loss: {loss.item():.4f} | Test AUC: {auc:.4f}")
    
    classifier.load_state_dict(best_classifier_state)
    
    classifier.eval()
    with torch.no_grad():
        train_logits = classifier(h_train).squeeze(-1)
        test_logits = classifier(h_test).squeeze(-1)
        
        train_probs = torch.sigmoid(train_logits)
        test_probs = torch.sigmoid(test_logits)

    try:
        train_auc = roc_auc_score(y_train.cpu().numpy(), train_probs.cpu().numpy())
    except:
        train_auc = 0.5

    try:
        test_auc = roc_auc_score(y_test.cpu().numpy(), test_probs.cpu().numpy())
    except:
        test_auc = 0.5

    print("\nComputing bootstrap confidence intervals...")
    test_bootstrap = compute_auc_bootstrap(y_test, test_probs, n_bootstrap=1000)
    train_bootstrap = compute_auc_bootstrap(y_train, train_probs, n_bootstrap=1000)

    metrics = {
        'train_auc': train_auc,
        'test_auc': test_auc,
        'train_auc_ci_lower': train_bootstrap['ci_lower'],
        'train_auc_ci_upper': train_bootstrap['ci_upper'],
        'test_auc_ci_lower': test_bootstrap['ci_lower'],
        'test_auc_ci_upper': test_bootstrap['ci_upper'],
        'num_train': len(y_train),
        'num_test': len(y_test),
        'num_positive_train': y_train.sum().item(),
        'num_positive_test': y_test.sum().item(),
        'train_logits': train_logits.cpu(),
        'test_logits': test_logits.cpu(),
        'train_labels': y_train.cpu(),
        'test_labels': y_test.cpu(),
    }

    print(f"\n{'=' * 70}")
    print("FINAL RESULTS:")
    print(
        f"  Train AUC: {train_auc:.4f} (95% CI: [{train_bootstrap['ci_lower']:.4f}, {train_bootstrap['ci_upper']:.4f}])")
    print(f"  Test AUC:  {test_auc:.4f} (95% CI: [{test_bootstrap['ci_lower']:.4f}, {test_bootstrap['ci_upper']:.4f}])")
    print("=" * 70 + "\n")
    
    return classifier, metrics



def plot_logit_distributions(metrics, code_name, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    for split_idx, split in enumerate(['train', 'test']):
        ax = axes[split_idx]
        
        logits = metrics[f'{split}_logits'].numpy()
        labels = metrics[f'{split}_labels'].numpy()
        
        pos_logits = logits[labels == 1]
        neg_logits = logits[labels == 0]
        
        ax.hist(neg_logits, bins=30, alpha=0.5, label='Negative', color='blue')
        ax.hist(pos_logits, bins=30, alpha=0.5, label='Positive', color='red')
        
        ax.set_xlabel('Logit value')
        ax.set_ylabel('Count')
        ax.set_title(f'{split.upper()} - Logit Distribution\n'
                     f'AUC: {metrics[f"{split}_auc"]:.3f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Code: {code_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_roc_curve(metrics, code_name, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    for split_idx, split in enumerate(['train', 'test']):
        ax = axes[split_idx]
        
        logits = metrics[f'{split}_logits'].numpy()
        labels = metrics[f'{split}_labels'].numpy()
        probs = 1 / (1 + np.exp(-logits))
        
        try:
            fpr, tpr, _ = roc_curve(labels, probs)
            auc = metrics[f'{split}_auc']
            
            ax.plot(fpr, tpr, label=f'AUC = {auc:.3f}', linewidth=2)
            ax.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
            
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'{split.upper()} ROC Curve')
            ax.legend()
            ax.grid(True, alpha=0.3)
        except:
            ax.text(0.5, 0.5, 'Cannot compute ROC', 
                   ha='center', va='center', transform=ax.transAxes)
    
    plt.suptitle(f'Code: {code_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved ROC plot to {save_path}")
    
    plt.show()


def plot_tsne_visualization(h_struct_list, labels_list, code_idx, code_name, save_path=None):
    print("\n" + "="*70)
    print("COMPUTING t-SNE VISUALIZATION")
    print("="*70)
    
    max_samples = 2000
    if len(h_struct_list) > max_samples:
        print(f"Sampling {max_samples} encounters for t-SNE...")
        indices = np.random.choice(len(h_struct_list), max_samples, replace=False)
        h_structs = torch.stack([h_struct_list[i] for i in indices])
        targets = torch.stack([labels_list[i][code_idx] for i in indices])
    else:
        h_structs = torch.stack(h_struct_list)
        targets = torch.stack([labels[code_idx] for labels in labels_list])
    
    print("Running t-SNE (this may take a minute)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = tsne.fit_transform(h_structs.cpu().numpy())
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    targets_np = targets.cpu().numpy()
    pos_mask = targets_np == 1
    neg_mask = targets_np == 0
    
    ax.scatter(
        embeddings_2d[neg_mask, 0], 
        embeddings_2d[neg_mask, 1],
        c='blue', alpha=0.3, s=10, label=f'Negative (n={neg_mask.sum()})'
    )
    
    ax.scatter(
        embeddings_2d[pos_mask, 0], 
        embeddings_2d[pos_mask, 1],
        c='red', alpha=0.6, s=30, label=f'Positive (n={pos_mask.sum()})', 
        edgecolors='black', linewidth=0.5
    )
    
    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.set_title(f't-SNE Visualization: h_struct for Code {code_name}', 
                fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved t-SNE plot to {save_path}")
    
    plt.show()
    print("="*70 + "\n")



def evaluate_code_information(
    model,
    dataset,
    code_name,
    device='cpu',
    output_dir='eval_results'
):
    label_to_id = {v: k for k, v in dataset.id_to_labels_map.items()}
    
    if code_name not in label_to_id:
        print(f"\n❌ ERROR: Code '{code_name}' not found in dataset!")
        print(f"Available codes (first 20): {list(label_to_id.keys())[:20]}")
        return None
    
    code_idx = label_to_id[code_name]
    
    print("\n" + "🔬"*40)
    print(f"TESTING INFORMATION CONTENT FOR CODE: {code_name} (index {code_idx})")
    print("🔬"*40)
    
    os.makedirs(output_dir, exist_ok=True)
    code_output_dir = os.path.join(output_dir, f"code_{code_name}")
    os.makedirs(code_output_dir, exist_ok=True)
    
    h_struct_list, labels_list, encounter_names = extract_h_struct_for_all_encounters(
        model, dataset, device=device
    )
    
    classifier, metrics = train_binary_classifier_for_code(
        h_struct_list, labels_list, code_idx, device=device
    )
    
    if metrics is None:
        print(f"\n❌ Not enough positive examples for code {code_name}")
        return None
    
    print("\n" + "="*70)
    print("CREATING VISUALIZATIONS")
    print("="*70 + "\n")
    
    plot_logit_distributions(
        metrics, code_name, 
        save_path=os.path.join(code_output_dir, 'logit_distributions.png')
    )
    
    plot_roc_curve(
        metrics, code_name,
        save_path=os.path.join(code_output_dir, 'roc_curve.png')
    )
    
    plot_tsne_visualization(
        h_struct_list, labels_list, code_idx, code_name,
        save_path=os.path.join(code_output_dir, 'tsne.png')
    )

    plot_tsne_with_time_coloring(
        h_struct_list, labels_list, encounter_names,
        code_idx, code_name,
        save_path=os.path.join(code_output_dir, 'tsne_time.png')
    )

    print("\n" + "💡"*40)
    print("INTERPRETATION")
    print("💡"*40)

    test_auc = metrics['test_auc']
    ci_lower = metrics['test_auc_ci_lower']
    ci_upper = metrics['test_auc_ci_upper']
    ci_width = ci_upper - ci_lower

    if test_auc < 0.55:
        print(f"\n❌ AUC = {test_auc:.3f} [{ci_lower:.3f}, {ci_upper:.3f}] → NO INFORMATION")
        print(f"   h_struct does NOT contain discriminative signal for {code_name}")
        print(f"   This is an INFORMATION problem, not a training problem.")
        print(f"\n   Possible causes:")
        print(f"   - Code depends on features not in your graph")
        print(f"   - Code is too rare (only {metrics['num_positive_test']} test examples)")
        print(f"   - Code is documentation-driven, not patient-structure-driven")
        
    elif test_auc < 0.65:
        print(f"\n⚠️  AUC = {test_auc:.3f} → WEAK INFORMATION")
        print(f"   h_struct contains SOME signal, but it's very weak.")
        print(f"   Multi-code competition likely destroys this weak signal.")
        print(f"\n   Recommendations:")
        print(f"   - Try candidate restriction (reduce competition)")
        print(f"   - Strong oversampling might help")
        print(f"   - Consider if this code is worth modeling")
        
    elif test_auc < 0.75:
        print(f"\n✅ AUC = {test_auc:.3f} → MODERATE INFORMATION")
        print(f"   h_struct DOES contain useful signal for {code_name}!")
        print(f"   Your multi-code setup is destroying this information.")
        print(f"\n   Recommendations:")
        print(f"   - Candidate restriction should help significantly")
        print(f"   - Oversampling will help")
        print(f"   - Consider hierarchical grouping")
        
    else:
        print(f"\n✅✅ AUC = {test_auc:.3f} → STRONG INFORMATION")
        print(f"   h_struct contains STRONG signal for {code_name}!")
        print(f"   Your multi-code setup is definitely the bottleneck.")
        print(f"\n   Recommendations:")
        print(f"   - Candidate restriction will help a LOT")
        print(f"   - Check if this code is getting predicted in your full model")
        print(f"   - If not: it's being suppressed by competition")
    
    print("\n" + "💡"*40 + "\n")
    
    summary_path = os.path.join(code_output_dir, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Code: {code_name} (index {code_idx})\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Train AUC: {metrics['train_auc']:.4f} ")
        f.write(f"(95% CI: [{metrics['train_auc_ci_lower']:.4f}, {metrics['train_auc_ci_upper']:.4f}])\n")
        f.write(f"Test AUC:  {metrics['test_auc']:.4f} ")
        f.write(f"(95% CI: [{metrics['test_auc_ci_lower']:.4f}, {metrics['test_auc_ci_upper']:.4f}])\n\n")
        f.write(f"Train examples: {metrics['num_train']} "
                f"({metrics['num_positive_train']} positive)\n")
        f.write(f"Test examples:  {metrics['num_test']} "
                f"({metrics['num_positive_test']} positive)\n")
    
    print(f"Saved summary to {summary_path}\n")
    
    return {
        'code_name': code_name,
        'code_idx': code_idx,
        'metrics': metrics,
        'classifier': classifier,
        'output_dir': code_output_dir
    }


def plot_tsne_with_time_coloring(
        h_struct_list,
        labels_list,
        encounter_names,
        code_idx,
        code_name,
        save_path=None
):
    print("\n" + "=" * 70)
    print("COMPUTING t-SNE WITH TIME COLORING")
    print("=" * 70)

    max_samples = 2000
    if len(h_struct_list) > max_samples:
        print(f"Sampling {max_samples} encounters for t-SNE...")
        indices = np.random.choice(len(h_struct_list), max_samples, replace=False)
        h_structs = torch.stack([h_struct_list[i] for i in indices])
        targets = torch.stack([labels_list[i][code_idx] for i in indices])
        enc_names = [encounter_names[i] for i in indices]
    else:
        h_structs = torch.stack(h_struct_list)
        targets = torch.stack([labels[code_idx] for labels in labels_list])
        enc_names = encounter_names

    patient_counters = {}
    time_steps = []

    for name in enc_names:
        patient_id = name.split('_')[0]

        if patient_id not in patient_counters:
            patient_counters[patient_id] = 0

        time_steps.append(patient_counters[patient_id])
        patient_counters[patient_id] += 1

    time_steps = np.array(time_steps)

    print("Running t-SNE (this may take a minute)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = tsne.fit_transform(h_structs.cpu().numpy())

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    targets_np = targets.cpu().numpy()
    pos_mask = targets_np == 1
    neg_mask = targets_np == 0

    ax = axes[0]

    ax.scatter(
        embeddings_2d[neg_mask, 0],
        embeddings_2d[neg_mask, 1],
        c='blue', alpha=0.3, s=10, label=f'Negative (n={neg_mask.sum()})'
    )

    ax.scatter(
        embeddings_2d[pos_mask, 0],
        embeddings_2d[pos_mask, 1],
        c='red', alpha=0.6, s=30, label=f'Positive (n={pos_mask.sum()})',
        edgecolors='black', linewidth=0.5
    )

    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.set_title(f't-SNE: Code {code_name} (Positive/Negative)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax = axes[1]

    scatter = ax.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=time_steps,
        cmap='viridis_r',
        s=20,
        alpha=0.6,
        edgecolors='black',
        linewidth=0.3
    )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Encounter Time Step', fontsize=12)

    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.set_title(f't-SNE: Code {code_name} (Time Progression)',
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    ax.text(
        0.02, 0.98,
        f'Purple = Early encounters\nYellow = Late encounters\n\nTime range: {time_steps.min()}-{time_steps.max()}',
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
        fontsize=9
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved time-colored t-SNE plot to {save_path}")

    plt.show()
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Test if h_struct contains information about specific codes'
    )
    
    parser.add_argument(
        '--code', 
        type=str, 
        required=True,
        help='Code to test (e.g., C77)'
    )
    
    parser.add_argument(
        '--model_path',
        type=str,
        default='checkpoints/best_model.pt',
        help='Path to trained model checkpoint'
    )
    
    parser.add_argument(
        '--dataset_path',
        type=str,
        required=True,
        help='Path to dataset root (contains raw/ and processed/)'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='eval_results',
        help='Directory to save results'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use (cuda/cpu)'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        default=15,
        help='Batch size for extraction'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("LOADING DATASET")
    print("="*70)
    
    data_meta = analyze_dataset(os.path.join(args.dataset_path, "raw"))
    
    dataset = HeteroJSONDataset(
        root=args.dataset_path,
        label_codes=['Yes', 'No'],
        context_drop=None,
        super_node=False,
        embedding_type='svd',
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True,
        init_feature_dim=64
    )
    
    print(f"Loaded dataset with {len(dataset)} patients")
    print(f"Total codes: {dataset.total_labels}")
    
    print("\n" + "="*70)
    print("LOADING MODEL")
    print("="*70)
    
    from src.nn_models.GVAE_paris_experi import VariationalGCNEncoder, ConditionalVGAE
    
    in_channels = 64
    latent_dim = 512
    context_dim = 3
    classes = dataset.total_labels
    largest_encounter_size = data_meta["largest_encounter_size"]
    
    encoder = VariationalGCNEncoder(
        in_channels, latent_dim, context_dim, 
        num_labels=classes
    ).to(args.device)
    
    model = ConditionalVGAE(
        encoder, in_channels, latent_dim, classes,
        largest_encounter_size=largest_encounter_size
    ).to(args.device)
    
    if os.path.exists(args.model_path):
        checkpoint = torch.load(args.model_path, map_location=args.device)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        print(f"Loaded model from {args.model_path}")
    else:
        print(f"\n❌ ERROR: Model checkpoint not found at {args.model_path}")
        return
    
    results = evaluate_code_information(
        model=model,
        dataset=dataset,
        code_name=args.code,
        device=args.device,
        output_dir=args.output_dir
    )
    
    if results is not None:
        print("\n" + "✅"*40)
        print("EVALUATION COMPLETE")
        print("✅"*40)
        print(f"\nResults saved to: {results['output_dir']}")
        print(f"Test AUC: {results['metrics']['test_auc']:.4f}\n")


def run_h_struct_information_test_interface(model, dataset, device, max_patients=None, test_codes=None):
    import os

    print("\n" + "=" * 70)
    print("H-STRUCTURE INFORMATION TEST")
    print("=" * 70 + "\n")

    if test_codes is None:
        test_codes = ['C77']

    results = {}
    for code in test_codes:
        print(f"\nEvaluating code: {code}")

        try:
            metrics = evaluate_code_information(
                model,
                dataset,
                code,
                device,
                f"plots/h_struct_{code}"
            )

            if metrics is not None:
                results[code] = metrics
                m = metrics.get('metrics', metrics)
                results[code] = m
                print(f"  ✓ AUC: {m['test_auc']:.3f}")
            else:
                results[code] = None
                print(f"  ✗ Not enough samples")

        except Exception as e:
            print(f"  ✗ Failed: {e}")
            import traceback
            traceback.print_exc()
            results[code] = None

    successful = sum(1 for v in results.values() if v is not None)
    print(f"\n✓ Completed {successful}/{len(test_codes)} codes")

    return results

if __name__ == '__main__':
    main()

