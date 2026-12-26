import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from collections import defaultdict, Counter
import os



def extract_features_from_generated(generated_graphs, dataset):
    
    print("\n" + "="*70)
    print("EXTRACTING FEATURES FROM GENERATED DATA")
    print("="*70)
    
    print(f"\nDEBUG: Number of patients: {len(generated_graphs)}")
    if len(generated_graphs) > 0:
        print(f"DEBUG: First patient type: {type(generated_graphs[0])}")
        if isinstance(generated_graphs[0], list) and len(generated_graphs[0]) > 0:
            print(f"DEBUG: First patient length: {len(generated_graphs[0])}")
            print(f"DEBUG: First encounter type: {type(generated_graphs[0][0])}")
            first_enc = generated_graphs[0][0]
            
            if isinstance(first_enc, list) and len(first_enc) > 0:
                print(f"DEBUG: NESTED LIST - First encounter is a list with {len(first_enc)} encounters")
                print(f"DEBUG: Actual encounter type: {type(first_enc[0])}")
                if isinstance(first_enc[0], (tuple, list)) and len(first_enc[0]) >= 2:
                    print(f"DEBUG:   Encounter element 0: {type(first_enc[0][0])}")
                    print(f"DEBUG:   Encounter element 1: {type(first_enc[0][1])}, shape={first_enc[0][1].shape if hasattr(first_enc[0][1], 'shape') else 'N/A'}")
            elif isinstance(first_enc, (tuple, list)) and len(first_enc) >= 2:
                print(f"DEBUG: Tuple/List length: {len(first_enc)}")
                for i, elem in enumerate(first_enc[:2]):
                    print(f"DEBUG:   Element {i}: type={type(elem)}, shape={elem.shape if hasattr(elem, 'shape') else 'N/A'}")
    
    
    code_features = defaultdict(lambda: {
        'encounter_sizes': [],
        'total_occurrences': 0,
        'recurrences': [],
        'first_appearances': [],
    })
    
    num_patients = len(generated_graphs)
    total_encounters_processed = 0
    total_codes_found = 0
    
    if num_patients > 0:
        first_patient = generated_graphs[0]
        if isinstance(first_patient, list) and len(first_patient) > 0:
            first_enc = first_patient[0]
            
            if isinstance(first_enc, list) and len(first_enc) > 0:
                if isinstance(first_enc[0], (tuple, list)):
                    print("⚠️  Detected extra nesting level - auto-unwrapping...")
                    print(f"   Structure: [[[encounters]]] → [[encounters]]")
                    generated_graphs = [patient[0] if (isinstance(patient, list) and len(patient) > 0) else patient 
                                      for patient in generated_graphs]
                    print(f"✓ Unwrapped: {len(generated_graphs)} patients")
    

    print(f"\n🔍 PATTERN REPRO DEBUG:")
    print(f"  Number of patients: {len(generated_graphs)}")
    if len(generated_graphs) > 0:
        print(f"  Patient 0 type: {type(generated_graphs[0])}")
        print(f"  Patient 0 length: {len(generated_graphs[0]) if isinstance(generated_graphs[0], list) else 'N/A'}")
        if isinstance(generated_graphs[0], list) and len(generated_graphs[0]) > 0:
            print(f"  Patient 0, Encounter 0 type: {type(generated_graphs[0][0])}")

    for patient_idx, encounter_sequence in enumerate(generated_graphs):
        if patient_idx % 100 == 0:
            print(f"  Processing patient {patient_idx}/{num_patients}...")
        
        num_encounters = len(encounter_sequence)
        if num_encounters == 0:
            continue
        
        patient_code_positions = defaultdict(list)
        
        for enc_idx, encounter_data in enumerate(encounter_sequence):
            total_encounters_processed += 1
            
            edge_index = None
            node_types = None
            
            if isinstance(encounter_data, (tuple, list)):
                if len(encounter_data) >= 2:
                    edge_index = encounter_data[0]
                    node_types = encounter_data[1]
                else:
                    if patient_idx < 3:
                        print(f"⚠️  Patient {patient_idx}, Enc {enc_idx}: Too short ({len(encounter_data)})")
                    continue
            else:
                if patient_idx < 3:
                    print(f"⚠️  Patient {patient_idx}, Enc {enc_idx}: Not a list/tuple ({type(encounter_data)})")
                continue
            
            code_indices = []
            
            if node_types is None:
                if patient_idx < 3:
                    print(f"⚠️  Patient {patient_idx}, Enc {enc_idx}: node_types is None!")
                continue
            
            if patient_idx < 3 and enc_idx == 0:
                print(f"DEBUG Patient {patient_idx}: node_types type={type(node_types)}, "
                      f"is_tensor={isinstance(node_types, torch.Tensor)}")
                if hasattr(node_types, 'shape'):
                    print(f"       shape={node_types.shape}, dtype={node_types.dtype}")
            
            if not isinstance(node_types, torch.Tensor):
                try:
                    node_types = torch.tensor(node_types)
                except Exception as e:
                    if patient_idx < 3:
                        print(f"⚠️  Patient {patient_idx}, Enc {enc_idx}: Cannot convert to tensor - {e}")
                        print(f"       node_types content: {node_types}")
                    continue
            
            if node_types.dim() == 0:
                code_indices = [node_types.item()]
            elif node_types.dim() == 1:
                nonzero = torch.nonzero(node_types)
                if len(nonzero) > 0:
                    code_indices = nonzero.squeeze(-1).tolist()
                    if isinstance(code_indices, int):
                        code_indices = [code_indices]
            else:
                if patient_idx < 3:
                    print(f"⚠️  Patient {patient_idx}, Enc {enc_idx}: Unexpected dim {node_types.dim()}")
                continue
            
            if len(code_indices) == 0:
                continue
            
            total_codes_found += len(code_indices)
            encounter_size = len(code_indices)
            
            for code_idx in code_indices:
                code_features[code_idx]['encounter_sizes'].append(encounter_size)
                code_features[code_idx]['total_occurrences'] += 1
                patient_code_positions[code_idx].append(enc_idx)
        
        for code_idx, positions in patient_code_positions.items():
            first_pos = positions[0] / max(num_encounters - 1, 1)
            code_features[code_idx]['first_appearances'].append(first_pos)
            
            recurrence_count = len(positions) - 1
            code_features[code_idx]['recurrences'].append(recurrence_count)
    
    print(f"\n✓ Extraction complete:")
    print(f"  Total encounters processed: {total_encounters_processed}")
    print(f"  Total codes found: {total_codes_found}")
    print(f"  Unique codes: {len(code_features)}")
    
    if len(code_features) == 0:
        print("\n⚠️  WARNING: NO CODES EXTRACTED FROM GENERATED DATA!")
        print("  This likely means the generated graph format is incompatible.")
        print("  Please check the format of 'generated_graphs'")
    
    print("="*70 + "\n")
    
    return dict(code_features)


def compute_feature_statistics_generated(code_features):
    
    stats_list = []
    
    for code_idx, features in code_features.items():
        enc_sizes = np.array(features['encounter_sizes'])
        recurrences = np.array(features['recurrences'])
        
        recurrence_rate = (recurrences > 0).sum() / max(len(recurrences), 1)
        
        stats_dict = {
            'code_idx': code_idx,
            'mean_encounter_size': enc_sizes.mean() if len(enc_sizes) > 0 else 0,
            'std_encounter_size': enc_sizes.std() if len(enc_sizes) > 0 else 0,
            'recurrence_rate': recurrence_rate,
            'total_occurrences': features['total_occurrences'],
        }
        
        stats_list.append(stats_dict)
    
    return pd.DataFrame(stats_list)



def extract_features_from_real(real_data, dataset):
    
    print("\n" + "="*70)
    print("EXTRACTING FEATURES FROM REAL DATA")
    print("="*70)
    
    code_features = defaultdict(lambda: {
        'encounter_sizes': [],
        'total_occurrences': 0,
        'recurrences': [],
        'first_appearances': [],
    })
    
    for patient_idx, data in enumerate(real_data):
        if patient_idx % 100 == 0:
            print(f"  Processing patient {patient_idx}/{len(real_data)}...")
        
        patient_id = data.meta_id.item()
        meta = dataset.meta[patient_id]
        
        encounters = meta["y_hat_batch_all_encs"]
        encounter_list = list(encounters.items())
        num_encounters = len(encounter_list)
        
        patient_code_positions = defaultdict(list)
        
        for enc_idx, (enc_name, label_vector) in enumerate(encounter_list):
            code_indices = torch.nonzero(label_vector).squeeze(-1).tolist()
            if isinstance(code_indices, int):
                code_indices = [code_indices]
            
            encounter_size = len(code_indices)
            
            for code_idx in code_indices:
                code_features[code_idx]['encounter_sizes'].append(encounter_size)
                code_features[code_idx]['total_occurrences'] += 1
                patient_code_positions[code_idx].append(enc_idx)
        
        for code_idx, positions in patient_code_positions.items():
            first_pos = positions[0] / max(num_encounters - 1, 1)
            code_features[code_idx]['first_appearances'].append(first_pos)
            
            recurrence_count = len(positions) - 1
            code_features[code_idx]['recurrences'].append(recurrence_count)
    
    print(f"✓ Extracted features for {len(code_features)} real codes")
    print("="*70 + "\n")
    
    return dict(code_features)



def create_comparison_plots(real_df, gen_df, dataset, output_dir):

    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "🎨"*40)
    print("CREATING COMPARISON VISUALIZATIONS")
    print("🎨"*40 + "\n")
    
    if len(gen_df) == 0:
        print("⚠️  Cannot create plots - generated data has no codes!")
        print("   Skipping visualization...")
        return {
            'recurrence_correlation': None,
            'encounter_size_ks': None,
            'code_overlap_jaccard': None,
            'top10_overlap': None,
            'compressible_zone_sim': None,
        }
    
    if len(real_df) == 0:
        print("⚠️  Cannot create plots - real data has no codes!")
        print("   Skipping visualization...")
        return {
            'recurrence_correlation': None,
            'encounter_size_ks': None,
            'code_overlap_jaccard': None,
            'top10_overlap': None,
            'compressible_zone_sim': None,
        }
    
    
    merged = real_df.merge(
        gen_df[['code_idx', 'recurrence_rate', 'total_occurrences']], 
        on='code_idx', 
        how='inner',
        suffixes=('_real', '_gen')
    )
    
    if len(merged) > 0:
        fig, ax = plt.subplots(figsize=(10, 10))
        
        color_column = 'total_occurrences_real' if 'total_occurrences_real' in merged.columns else 'total_occurrences'
        
        ax.scatter(
            merged['recurrence_rate_real'],
            merged['recurrence_rate_gen'],
            alpha=0.6,
            s=80,
            c=merged[color_column],
            cmap='viridis',
            edgecolors='black',
            linewidth=0.5
        )
        
        max_val = max(merged['recurrence_rate_real'].max(), merged['recurrence_rate_gen'].max())
        ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, linewidth=2, label='Perfect reproduction')
        
        corr, p_val = stats.pearsonr(merged['recurrence_rate_real'], merged['recurrence_rate_gen'])
        
        ax.set_xlabel('Real Data Recurrence Rate', fontsize=13, fontweight='bold')
        ax.set_ylabel('Generated Data Recurrence Rate', fontsize=13, fontweight='bold')
        ax.set_title(f'Recurrence Rate Preservation\nr = {corr:.3f}, p = {p_val:.4f}',
                     fontsize=15, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        cbar = plt.colorbar(ax.collections[0], ax=ax, label='Total Frequency in Real Data\n(across all 457 patients)')
        cbar.ax.tick_params(labelsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'PLOT1_recurrence_preservation.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(output_dir, 'PLOT1_recurrence_preservation.pdf'), dpi=300, bbox_inches='tight')
        print(f"✓ Saved PLOT 1: Recurrence Preservation (PNG + PDF)")
        plt.close()
    
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    axes[0].hist(real_df['mean_encounter_size'], bins=30, alpha=0.7, 
                color='#1976d2', edgecolor='black', label='Real Data')
    axes[0].axvline(real_df['mean_encounter_size'].mean(), color='red', 
                   linestyle='--', linewidth=2, label=f'Mean={real_df["mean_encounter_size"].mean():.2f}')
    axes[0].set_xlabel('Mean Encounter Size', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
    axes[0].set_title('Real Data: Encounter Size', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    axes[1].hist(gen_df['mean_encounter_size'], bins=30, alpha=0.7,
                color='#388e3c', edgecolor='black', label='Generated Data')
    axes[1].axvline(gen_df['mean_encounter_size'].mean(), color='red',
                   linestyle='--', linewidth=2, label=f'Mean={gen_df["mean_encounter_size"].mean():.2f}')
    axes[1].set_xlabel('Mean Encounter Size', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
    axes[1].set_title('Generated Data: Encounter Size', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    ks_stat, ks_p = stats.ks_2samp(real_df['mean_encounter_size'], gen_df['mean_encounter_size'])
    
    plt.suptitle(f'Encounter Size Distribution\nKS statistic = {ks_stat:.3f}, p = {ks_p:.4f}',
                fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'PLOT2_encounter_size_distribution.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'PLOT2_encounter_size_distribution.pdf'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved PLOT 2: Encounter Size Distribution (PNG + PDF)")
    plt.close()
    
    
    real_df['encounter_consistency'] = 1.0 / (real_df['std_encounter_size'] + 1e-6)
    gen_df['encounter_consistency'] = 1.0 / (gen_df['std_encounter_size'] + 1e-6)
    
    real_valid = real_df[
        (real_df['recurrence_rate'].notna()) & 
        (real_df['encounter_consistency'].notna()) &
        (real_df['std_encounter_size'] > 0)
    ]
    gen_valid = gen_df[
        (gen_df['recurrence_rate'].notna()) & 
        (gen_df['encounter_consistency'].notna()) &
        (gen_df['std_encounter_size'] > 0)
    ]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    ax.scatter(
        real_valid['recurrence_rate'],
        real_valid['encounter_consistency'],
        alpha=0.5,
        s=60,
        c='#1976d2',
        label='Real Data',
        edgecolors='black',
        linewidth=0.5
    )
    
    ax.scatter(
        gen_valid['recurrence_rate'],
        gen_valid['encounter_consistency'],
        alpha=0.5,
        s=60,
        c='#388e3c',
        label='Generated Data',
        marker='^',
        edgecolors='black',
        linewidth=0.5
    )
    
    median_recur = real_valid['recurrence_rate'].median()
    median_consist = real_valid['encounter_consistency'].median()
    
    ax.axvline(median_recur, color='red', linestyle='--', alpha=0.3, linewidth=2)
    ax.axhline(median_consist, color='red', linestyle='--', alpha=0.3, linewidth=2)
    
    real_in_zone = ((real_valid['recurrence_rate'] > median_recur) & 
                    (real_valid['encounter_consistency'] > median_consist)).sum()
    gen_in_zone = ((gen_valid['recurrence_rate'] > median_recur) & 
                   (gen_valid['encounter_consistency'] > median_consist)).sum()
    
    ax.annotate('COMPRESSIBLE\nZONE', 
                xy=(median_recur + 0.1, median_consist + 0.02),
                fontsize=13, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='#c8e6c9', alpha=0.8))
    
    ax.set_xlabel('Recurrence Rate', fontsize=13, fontweight='bold')
    ax.set_ylabel('Encounter Consistency (1/σ)', fontsize=13, fontweight='bold')
    ax.set_title(f'Compressible Zone Overlap\n'
                f'Real: {real_in_zone}/{len(real_valid)} ({real_in_zone/len(real_valid)*100:.1f}%) in zone | '
                f'Generated: {gen_in_zone}/{len(gen_valid)} ({gen_in_zone/len(gen_valid)*100:.1f}%) in zone',
                fontsize=15, fontweight='bold')
    ax.legend(fontsize=12, loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'PLOT3_compressible_zone_overlap.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'PLOT3_compressible_zone_overlap.pdf'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved PLOT 3: Compressible Zone Overlap (PNG + PDF)")
    plt.close()
    
    
    real_sorted = real_df.sort_values('total_occurrences', ascending=False).reset_index(drop=True)
    gen_sorted = gen_df.sort_values('total_occurrences', ascending=False).reset_index(drop=True)

    print("\n" + "=" * 70)
    print("DEBUG PLOT4 (Pattern Reproduction) - TOP 20:")
    print("=" * 70)
    id_to_label = dataset.id_to_labels_map
    print("\nREAL DATA:")
    for i in range(min(20, len(real_sorted))):
        code_idx = real_sorted.iloc[i]['code_idx']
        count = real_sorted.iloc[i]['total_occurrences']
        label = id_to_label.get(code_idx, f"Unknown_{code_idx}")
        print(f"  {i + 1:2d}. {label:20s} → {count:6.0f}")

    print("\nGENERATED DATA:")
    for i in range(min(20, len(gen_sorted))):
        code_idx = gen_sorted.iloc[i]['code_idx']
        count = gen_sorted.iloc[i]['total_occurrences']
        label = id_to_label.get(code_idx, f"Unknown_{code_idx}")
        print(f"  {i + 1:2d}. {label:20s} → {count:6.0f}")
    print("=" * 70 + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    axes[0].loglog(range(1, len(real_sorted)+1), real_sorted['total_occurrences'], 
                   'o-', alpha=0.7, label='Real Data', markersize=4)
    axes[0].loglog(range(1, len(gen_sorted)+1), gen_sorted['total_occurrences'],
                   's-', alpha=0.7, label='Generated Data', markersize=4)
    axes[0].set_xlabel('Rank', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
    axes[0].set_title('Frequency-Rank Distribution (Log-Log)',
                     fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3, which='both')
    
    top_k = min(20, len(real_sorted), len(gen_sorted))

    x = np.arange(top_k)
    width = 0.35

    axes[1].bar(x - width/2, real_sorted['total_occurrences'].iloc[:top_k],
               width, label='Real Data', alpha=0.8, color='#1976d2', edgecolor='black')
    axes[1].bar(x + width/2, gen_sorted['total_occurrences'].iloc[:top_k],
               width, label='Generated Data', alpha=0.8, color='#388e3c', edgecolor='black')

    id_to_label = dataset.id_to_labels_map
    code_indices = real_sorted['code_idx'].iloc[:top_k].tolist()
    code_names = [id_to_label.get(idx, f"Code_{idx}") for idx in code_indices]

    axes[1].set_xlabel('Diagnostic/Procedure Code', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Total Frequency (All Patients)', fontsize=12, fontweight='bold')
    axes[1].set_title(f'Top-{top_k} Most Frequent Codes\n(Frequency = total occurrences across 457 patients)',
                      fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(code_names, rotation=45, ha='right', fontsize=10)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.suptitle('Code Frequency Distribution', fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'PLOT4_code_frequency_rank.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'PLOT4_code_frequency_rank.pdf'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved PLOT 4: Code Frequency Rank (PNG + PDF)")
    plt.close()


    real_codes = set(real_df['code_idx'].values)
    gen_codes = set(gen_df['code_idx'].values)

    only_real = real_codes - gen_codes
    only_gen = gen_codes - real_codes
    both = real_codes & gen_codes

    fig, ax = plt.subplots(figsize=(10, 8))

    categories = ['Only\nReal', 'Both', 'Only\nGenerated']
    counts = [len(only_real), len(both), len(only_gen)]
    colors = ['#1976d2', '#388e3c', '#f57c00']

    bars = ax.bar(categories, counts, color=colors, alpha=0.7, edgecolor='black', linewidth=2)

    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{count}\n({count/len(real_codes|gen_codes)*100:.1f}%)',
               ha='center', va='bottom', fontsize=13, fontweight='bold')

    ax.set_ylabel('Number of Codes', fontsize=13, fontweight='bold')
    ax.set_title(f'Code Vocabulary Overlap\n'
                f'Total unique codes: {len(real_codes|gen_codes)} | '
                f'Overlap: {len(both)/len(real_codes)*100:.1f}% of real codes reproduced',
                fontsize=15, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'PLOT5_code_overlap.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'PLOT5_code_overlap.pdf'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved PLOT 5: Code Overlap (PNG + PDF)")
    plt.close()


    fig, ax = plt.subplots(figsize=(12, 8))

    metrics = []
    values = []

    if len(merged) > 0:
        recur_corr, _ = stats.pearsonr(merged['recurrence_rate_real'], merged['recurrence_rate_gen'])
        metrics.append('Recurrence\nCorrelation')
        values.append(recur_corr)

    ks_stat, _ = stats.ks_2samp(real_df['mean_encounter_size'], gen_df['mean_encounter_size'])
    metrics.append('Encounter Size\nSimilarity')
    values.append(1 - ks_stat)

    jaccard = len(both) / len(real_codes | gen_codes)
    metrics.append('Code Vocabulary\nOverlap (Jaccard)')
    values.append(jaccard)

    top_10_real = set(real_sorted['code_idx'].iloc[:10])
    top_10_gen = set(gen_sorted['code_idx'].iloc[:10])
    top_10_overlap = len(top_10_real & top_10_gen) / 10
    metrics.append('Top-10 Code\nOverlap')
    values.append(top_10_overlap)

    zone_sim = min(real_in_zone/len(real_valid), gen_in_zone/len(gen_valid)) / max(real_in_zone/len(real_valid), gen_in_zone/len(gen_valid))
    metrics.append('Compressible Zone\nSimilarity')
    values.append(zone_sim)

    colors_map = ['#2e7d32' if v > 0.7 else '#f57c00' if v > 0.5 else '#c62828' for v in values]
    bars = ax.barh(metrics, values, color=colors_map, alpha=0.8, edgecolor='black', linewidth=2)

    for i, (bar, val) in enumerate(zip(bars, values)):
        ax.text(val + 0.02, i, f'{val:.3f}',
               va='center', fontsize=12, fontweight='bold')

    ax.axvline(0.7, color='green', linestyle='--', alpha=0.5, linewidth=2, label='Good (>0.7)')
    ax.axvline(0.5, color='orange', linestyle='--', alpha=0.5, linewidth=2, label='Moderate (>0.5)')

    ax.set_xlabel('Score', fontsize=13, fontweight='bold')
    ax.set_title('Pattern Preservation Summary\nHow well does generated data reproduce real patterns?',
                fontsize=15, fontweight='bold')
    ax.set_xlim(0, 1.1)
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'PLOT6_pattern_preservation_summary.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'PLOT6_pattern_preservation_summary.pdf'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved PLOT 6: Pattern Preservation Summary (PNG + PDF)")
    plt.close()

    print("\n" + "="*70)
    print("ALL PLOTS COMPLETE")
    print("="*70 + "\n")

    return {
        'recurrence_correlation': recur_corr if len(merged) > 0 else None,
        'encounter_size_ks': ks_stat,
        'code_overlap_jaccard': jaccard,
        'top10_overlap': top_10_overlap,
        'compressible_zone_sim': zone_sim,
    }



def compare_real_vs_generated(real_data, generated_graphs, dataset, output_dir='pattern_reproduction_results'):

    print("\n" + "🔥"*40)
    print("PATTERN REPRODUCTION ANALYSIS")
    print("🔥"*40)
    print(f"\nReal data: {len(real_data)} patients")
    print(f"Generated data: {len(generated_graphs)} patients")

    real_features = extract_features_from_real(real_data, dataset)
    gen_features = extract_features_from_generated(generated_graphs, dataset)

    real_df = compute_feature_statistics_generated(real_features)
    gen_df = compute_feature_statistics_generated(gen_features)

    print("\n" + "="*70)
    print("FEATURE STATISTICS")
    print("="*70)
    print(f"\nReal data:")
    print(f"  Codes: {len(real_df)}")
    if len(real_df) > 0:
        print(f"  Mean recurrence: {real_df['recurrence_rate'].mean():.4f}")
        print(f"  Mean encounter size: {real_df['mean_encounter_size'].mean():.2f}")
    else:
        print(f"  ⚠️  No codes extracted from real data!")

    print(f"\nGenerated data:")
    print(f"  Codes: {len(gen_df)}")
    if len(gen_df) > 0:
        print(f"  Mean recurrence: {gen_df['recurrence_rate'].mean():.4f}")
        print(f"  Mean encounter size: {gen_df['mean_encounter_size'].mean():.2f}")
    else:
        print(f"  ⚠️  No codes extracted from generated data!")
        print(f"  ⚠️  Cannot proceed with comparison - check generated_graphs format!")
        return None

    metrics = create_comparison_plots(real_df, gen_df, dataset, output_dir)

    real_df.to_csv(os.path.join(output_dir, 'real_features.csv'), index=False)
    gen_df.to_csv(os.path.join(output_dir, 'generated_features.csv'), index=False)

    print("\n" + "="*70)
    print("SUMMARY METRICS")
    print("="*70)
    if metrics and any(v is not None for v in metrics.values()):
        for key, val in metrics.items():
            if val is not None:
                print(f"  {key}: {val:.4f}")
    else:
        print("  ⚠️  No metrics available (generated data extraction failed)")

    print("\n" + "✅"*40)
    print("PATTERN REPRODUCTION ANALYSIS COMPLETE")
    print("✅"*40)
    print(f"\nResults saved to: {output_dir}")
    print("\nFiles created:")
    print("  - PLOT1_recurrence_preservation.png")
    print("  - PLOT2_encounter_size_distribution.png")
    print("  - PLOT3_compressible_zone_overlap.png")
    print("  - PLOT4_code_frequency_rank.png")
    print("  - PLOT5_code_overlap.png")
    print("  - PLOT6_pattern_preservation_summary.png")
    print("  - real_features.csv")
    print("  - generated_features.csv")
    print("\n" + "="*70 + "\n")

    return metrics
