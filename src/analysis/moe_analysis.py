import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from collections import defaultdict
from tqdm import tqdm


class MoE_Analyzer:
    
    def __init__(self, model, dataset, device='cpu'):
        self.model = model
        self.dataset = dataset
        self.device = device
        self.num_experts = model.num_experts
        
        self.gate_weights_per_patient = {}
        self.z_pool_per_patient = {}
        self.codes_per_patient = {}
    
    def collect_gate_activations(self, data_list, context=None):
        self.model.eval()
        
        gate_weights_list = []
        z_pool_list = []
        patient_codes_list = []
        
        print(f"\nCollecting gate activations for {len(data_list)} patients...")
        
        with torch.no_grad():
            for idx, data in enumerate(tqdm(data_list, desc="Encoding patients")):
                data = data.to(self.device)
                
                mu_q_pool, logstd_q_pool, _, _ = self.model.encoder(
                    data.x, data.edge_index, data,
                    data.batch, context, self.dataset
                )
                z_pool = self.model.reparametrize(mu_q_pool, logstd_q_pool)
                
                gate_logits = self.model.moe_predictor.gate(z_pool[0])
                gate_weights = torch.softmax(gate_logits, dim=0)
                
                gate_weights_list.append(gate_weights.cpu())
                z_pool_list.append(z_pool[0].cpu())
                
                meta = self.dataset.meta[data.meta_id.item()]
                patient_codes = set(meta["node_code_list"])
                patient_codes_list.append(patient_codes)
                
                self.gate_weights_per_patient[idx] = gate_weights.cpu().numpy()
                self.z_pool_per_patient[idx] = z_pool[0].cpu().numpy()
                self.codes_per_patient[idx] = patient_codes
        
        gate_matrix = torch.stack(gate_weights_list).numpy()
        z_pool_matrix = torch.stack(z_pool_list).numpy()
        
        return gate_matrix, z_pool_matrix
    
    def analyze_gate_statistics(self, gate_matrix):
        stats = {}
        
        dominant_experts = gate_matrix.argmax(axis=1)
        
        expert_counts = np.bincount(dominant_experts, minlength=self.num_experts)
        
        stats['dominant_expert_per_patient'] = dominant_experts
        stats['expert_usage_counts'] = expert_counts
        stats['expert_usage_percentages'] = expert_counts / len(gate_matrix) * 100
        
        from scipy.stats import entropy
        gate_entropy = [entropy(gate_matrix[i]) for i in range(len(gate_matrix))]
        stats['mean_gate_entropy'] = np.mean(gate_entropy)
        stats['std_gate_entropy'] = np.std(gate_entropy)
        
        mean_gate_weights = gate_matrix.mean(axis=0)
        stats['mean_gate_weights_per_expert'] = mean_gate_weights
        
        return stats
    
    def plot_gate_distribution(self, gate_matrix, save_path=None):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        ax = axes[0, 0]
        
        sample_size = min(100, len(gate_matrix))
        sample_idx = np.random.choice(len(gate_matrix), sample_size, replace=False)
        sample_idx = np.sort(sample_idx)
        
        sns.heatmap(
            gate_matrix[sample_idx].T,
            ax=ax,
            cmap='YlOrRd',
            cbar_kws={'label': 'Gate Weight'},
            xticklabels=False
        )
        ax.set_xlabel('Patient Index', fontsize=12)
        ax.set_ylabel('Expert Index', fontsize=12)
        ax.set_title(f'Gate Activations (Sample of {sample_size} patients)', 
                    fontsize=14, fontweight='bold')
        
        ax = axes[0, 1]
        
        dominant_experts = gate_matrix.argmax(axis=1)
        expert_counts = np.bincount(dominant_experts, minlength=self.num_experts)
        expert_percentages = expert_counts / len(gate_matrix) * 100
        
        bars = ax.bar(range(self.num_experts), expert_percentages, 
                     color=plt.cm.Set3(range(self.num_experts)))
        ax.set_xlabel('Expert Index', fontsize=12)
        ax.set_ylabel('Percentage of Patients (%)', fontsize=12)
        ax.set_title('Expert Usage Distribution', fontsize=14, fontweight='bold')
        ax.set_xticks(range(self.num_experts))
        
        for i, (bar, pct) in enumerate(zip(bars, expert_percentages)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{pct:.1f}%\n({expert_counts[i]})',
                   ha='center', va='bottom', fontsize=10)
        
        ax = axes[1, 0]
        
        gate_data = [gate_matrix[:, i] for i in range(self.num_experts)]
        bp = ax.boxplot(gate_data, patch_artist=True,
                       labels=[f'E{i}' for i in range(self.num_experts)])
        
        for patch, color in zip(bp['boxes'], plt.cm.Set3(range(self.num_experts))):
            patch.set_facecolor(color)
        
        ax.set_xlabel('Expert Index', fontsize=12)
        ax.set_ylabel('Gate Weight', fontsize=12)
        ax.set_title('Gate Weight Distribution per Expert', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        ax = axes[1, 1]
        
        from scipy.stats import entropy
        gate_entropy = [entropy(gate_matrix[i]) for i in range(len(gate_matrix))]
        
        ax.hist(gate_entropy, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(gate_entropy), color='red', linestyle='--', 
                  linewidth=2, label=f'Mean: {np.mean(gate_entropy):.3f}')
        ax.set_xlabel('Entropy', fontsize=12)
        ax.set_ylabel('Number of Patients', fontsize=12)
        ax.set_title('Gate Entropy Distribution\n(Low = Confident Routing)', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved gate distribution plot to {save_path}")
        
        plt.show()
    
    def discover_cohorts(self, data_list, method='kmeans', n_cohorts=None):
        if n_cohorts is None:
            n_cohorts = self.num_experts
        
        gate_matrix, z_pool_matrix = self.collect_gate_activations(data_list)
        
        if method == 'gate':
            cohort_assignments = gate_matrix.argmax(axis=1)
            print(f"\nCohorts assigned by dominant expert (hard assignment)")
        
        elif method == 'kmeans':
            kmeans = KMeans(n_clusters=n_cohorts, random_state=42, n_init=10)
            cohort_assignments = kmeans.fit_predict(z_pool_matrix)
            print(f"\nCohorts discovered by K-Means on z_pool (K={n_cohorts})")
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        cohort_info = self._analyze_cohort_composition(cohort_assignments)
        
        return cohort_assignments, cohort_info
    
    def _analyze_cohort_composition(self, cohort_assignments):
        cohort_info = {}
        
        for cohort_id in range(cohort_assignments.max() + 1):
            patient_indices = np.where(cohort_assignments == cohort_id)[0]
            
            cohort_codes = set()
            for patient_idx in patient_indices:
                if patient_idx in self.codes_per_patient:
                    cohort_codes.update(self.codes_per_patient[patient_idx])
            
            code_counts = defaultdict(int)
            for patient_idx in patient_indices:
                if patient_idx in self.codes_per_patient:
                    for code in self.codes_per_patient[patient_idx]:
                        code_counts[code] += 1
            
            top_codes = sorted(code_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            
            cohort_info[cohort_id] = {
                'num_patients': len(patient_indices),
                'total_unique_codes': len(cohort_codes),
                'top_codes': top_codes,
                'patient_indices': patient_indices
            }
        
        return cohort_info
    
    def plot_cohort_visualization(self, data_list, cohort_assignments, 
                                  cohort_info, save_path=None):
        gate_matrix, z_pool_matrix = self.collect_gate_activations(data_list)
        
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        ax = axes[0]
        
        print("\nRunning t-SNE for visualization...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        z_pool_2d = tsne.fit_transform(z_pool_matrix)
        
        scatter = ax.scatter(
            z_pool_2d[:, 0], z_pool_2d[:, 1],
            c=cohort_assignments,
            cmap='tab10',
            s=30,
            alpha=0.6,
            edgecolors='black',
            linewidth=0.5
        )
        
        ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
        ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
        ax.set_title('Patient Cohorts (t-SNE of z_pool)', 
                    fontsize=14, fontweight='bold')
        
        handles = [plt.Line2D([0], [0], marker='o', color='w', 
                             markerfacecolor=plt.cm.tab10(i), markersize=10,
                             label=f'Cohort {i} (n={cohort_info[i]["num_patients"]})')
                  for i in range(len(cohort_info))]
        ax.legend(handles=handles, loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        ax = axes[1]
        
        cohort_sizes = [cohort_info[i]['num_patients'] for i in range(len(cohort_info))]
        
        bars = ax.bar(range(len(cohort_info)), cohort_sizes,
                     color=plt.cm.tab10(range(len(cohort_info))))
        ax.set_xlabel('Cohort Index', fontsize=12)
        ax.set_ylabel('Number of Patients', fontsize=12)
        ax.set_title('Cohort Size Distribution', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(cohort_info)))
        
        for bar, size in zip(bars, cohort_sizes):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{size}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax = axes[2]
        ax.axis('off')
        
        text_lines = ["Top Codes per Cohort:\n"]
        
        for cohort_id in range(len(cohort_info)):
            info = cohort_info[cohort_id]
            text_lines.append(f"\nCohort {cohort_id} (n={info['num_patients']}):")
            
            for code, count in info['top_codes'][:5]:
                pct = count / info['num_patients'] * 100
                text_lines.append(f"  {code}: {count} ({pct:.1f}%)")
        
        text = '\n'.join(text_lines)
        ax.text(0.05, 0.95, text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved cohort visualization to {save_path}")
        
        plt.show()
    
    def analyze_expert_specialization(self, data_list, context=None):
        self.model.eval()
        
        expert_code_scores = [defaultdict(list) for _ in range(self.num_experts)]
        
        print(f"\nAnalyzing expert specialization...")
        
        with torch.no_grad():
            for idx, data in enumerate(tqdm(data_list, desc="Processing patients")):
                data = data.to(self.device)
                
                mu_q_pool, logstd_q_pool, _, _ = self.model.encoder(
                    data.x, data.edge_index, data,
                    data.batch, context, self.dataset
                )
                z_pool = self.model.reparametrize(mu_q_pool, logstd_q_pool)
                
                gate_logits = self.model.moe_predictor.gate(z_pool[0])
                gate_weights = torch.softmax(gate_logits, dim=0)
                dominant_expert = gate_weights.argmax().item()
                
                h_struct = self.model.init_structure_mlp(z_pool[0])
                expert_logits = self.model.moe_predictor.get_expert_predictions(h_struct)
                expert_probs = torch.sigmoid(expert_logits)
                
                meta = self.dataset.meta[data.meta_id.item()]
                patient_codes = set(meta["node_code_list"])
                patient_codes = {code for code in patient_codes if code != "None"}
                
                for expert_id in range(self.num_experts):
                    for code in patient_codes:
                        if code in self.dataset.id_to_labels_map.values():
                            code_idx = [k for k, v in self.dataset.id_to_labels_map.items() 
                                       if v == code]
                            if code_idx:
                                code_idx = code_idx[0]
                                score = expert_probs[expert_id, code_idx].item()
                                expert_code_scores[expert_id][code].append(score)
        
        expert_stats = {}
        
        for expert_id in range(self.num_experts):
            code_avg_scores = {
                code: np.mean(scores) 
                for code, scores in expert_code_scores[expert_id].items()
            }
            
            top_codes = sorted(code_avg_scores.items(), 
                             key=lambda x: x[1], reverse=True)[:20]
            
            expert_stats[expert_id] = {
                'top_codes': top_codes,
                'total_codes_seen': len(code_avg_scores)
            }
        
        return expert_stats
    
    def print_analysis_summary(self, gate_matrix, cohort_info, expert_stats):
        print("\n" + "="*80)
        print("MoE ANALYSIS SUMMARY")
        print("="*80)
        
        stats = self.analyze_gate_statistics(gate_matrix)
        
        print(f"\nGate Statistics:")
        print(f"  Mean entropy: {stats['mean_gate_entropy']:.3f} (±{stats['std_gate_entropy']:.3f})")
        print(f"  Expert usage:")
        for expert_id in range(self.num_experts):
            count = stats['expert_usage_counts'][expert_id]
            pct = stats['expert_usage_percentages'][expert_id]
            mean_weight = stats['mean_gate_weights_per_expert'][expert_id]
            print(f"    Expert {expert_id}: {count:4d} patients ({pct:5.1f}%) | "
                  f"Avg weight: {mean_weight:.3f}")
        
        print(f"\nCohort Composition:")
        for cohort_id, info in cohort_info.items():
            print(f"\n  Cohort {cohort_id} ({info['num_patients']} patients):")
            print(f"    Top codes:")
            for code, count in info['top_codes'][:5]:
                pct = count / info['num_patients'] * 100
                print(f"      {code:10s}: {count:3d} ({pct:5.1f}%)")
        
        print(f"\nExpert Specialization:")
        for expert_id, stats in expert_stats.items():
            print(f"\n  Expert {expert_id}:")
            print(f"    Top predicted codes:")
            for code, score in stats['top_codes'][:5]:
                print(f"      {code:10s}: {score:.3f}")
        
        print("\n" + "="*80)

