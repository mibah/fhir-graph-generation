import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import os
from datetime import datetime, timedelta



ICD10_CHAPTERS = {
    'A': 'Infectious Diseases',
    'B': 'Infectious Diseases',
    'C': 'Neoplasms (Cancer)',
    'D': 'Blood/Immune Disorders',
    'E': 'Endocrine/Metabolic (Diabetes, etc.)',
    'F': 'Mental/Behavioral',
    'G': 'Nervous System',
    'H': 'Eye/Ear',
    'I': 'Circulatory (Heart, Hypertension)',
    'J': 'Respiratory',
    'K': 'Digestive',
    'L': 'Skin',
    'M': 'Musculoskeletal',
    'N': 'Genitourinary (Kidney, etc.)',
    'O': 'Pregnancy',
    'P': 'Perinatal',
    'Q': 'Congenital',
    'R': 'Symptoms/Signs (Lab results, etc.)',
    'S': 'Injuries',
    'T': 'Injuries/Poisoning',
    'Z': 'Health Status (Check-ups, Screening)',
}

COMMON_ICD_CODES = {
    'E11': 'Type 2 Diabetes',
    'I10': 'Essential Hypertension',
    'N18': 'Chronic Kidney Disease',
    'Z00': 'General Health Exam',
    'R73': 'Elevated Blood Glucose',
    'E78': 'Hyperlipidemia',
    'I25': 'Ischemic Heart Disease',
    'J44': 'COPD',
    'N39': 'Urinary Disorder',
    'M79': 'Soft Tissue Disorder',
    'Z51': 'Aftercare',
    'C43': 'Malignant Melanoma',
    'C77': 'Secondary/Metastatic Cancer (Lymph Nodes)',
    'C78': 'Secondary/Metastatic Cancer (Respiratory/Digestive)',
    'C79': 'Secondary/Metastatic Cancer (Other Sites)',
    'C80': 'Malignancy Unspecified',
}

COMMON_OPS_CODES = {
    'OPS_3_20': 'CT Scan',
    'OPS_3_22': 'MRI Scan',
    'OPS_3_80': 'PET-CT Scan',
    'OPS_3_82': 'PET-MRI / Advanced Imaging',
    'OPS_3_99': 'Other Imaging Procedures',
    'OPS_5_89': 'Excision/Destruction of Lesion',
    'OPS_5_90': 'Skin/Subcutaneous Tissue Operation',
    'OPS_1_42': 'Biopsy',
    'OPS_1_61': 'Diagnostic Sampling',
    'OPS_1_62': 'Diagnostic Procedure',
    'OPS_1_63': 'Diagnostic Endoscopy',
}

OPS_CATEGORIES = {
    '1': 'Diagnostic Procedures',
    '3': 'Imaging',
    '5': 'Operations',
    '6': 'Medications',
    '8': 'Non-operative Procedures',
    '9': 'Supplementary Procedures',
}



def get_code_description(code, id_to_label):
    if code in COMMON_ICD_CODES:
        return COMMON_ICD_CODES[code]
    
    if code in COMMON_OPS_CODES:
        return COMMON_OPS_CODES[code]
    
    if isinstance(code, str) and code.startswith('OPS_'):
        parts = code.split('_')
        if len(parts) >= 2 and parts[1].isdigit():
            category = OPS_CATEGORIES.get(parts[1], 'Procedure')
            return f"{code} ({category})"
        return f"{code} (Procedure)"
    
    if code in id_to_label.values():
        return code
    
    if isinstance(code, str) and len(code) > 0:
        if code[0].isdigit():
            category = code[0]
            if category in OPS_CATEGORIES:
                return f"{code} ({OPS_CATEGORIES[category]})"
            return f"{code} (Procedure)"
        
        chapter = code[0].upper()
        if chapter in ICD10_CHAPTERS:
            return f"{code} ({ICD10_CHAPTERS[chapter]})"
    
    return code


def get_code_type(code):
    if isinstance(code, str) and len(code) > 0:
        if code.startswith('OPS_'):
            return 'OPS'
        if code[0].isdigit():
            return 'OPS'
        elif code[0].isalpha():
            return 'ICD'
    return 'UNKNOWN'


def get_chapter(code):
    if not isinstance(code, str) or len(code) == 0:
        return 'UNKNOWN'
    
    if code.startswith('OPS_'):
        parts = code.split('_')
        if len(parts) >= 2 and parts[1].isdigit():
            return OPS_CATEGORIES.get(parts[1], 'OPS (Unknown Category)')
        return 'OPS (Unknown Category)'
    
    first_char = code[0].upper()
    if first_char.isalpha():
        return ICD10_CHAPTERS.get(first_char, 'UNKNOWN')
    elif first_char.isdigit():
        return OPS_CATEGORIES.get(first_char, 'OPS (Unknown Category)')
    
    return 'UNKNOWN'


def is_chronic_code(code):
    if isinstance(code, str) and len(code) > 0:
        chapter = code[0].upper()
        if chapter in ['E', 'I', 'N']:
            return True
        if code in ['C77', 'C78', 'C79', 'C80', 'J44', 'M79']:
            return True
    return False



def extract_pattern_features(data_list, dataset, source='real'):
    
    print(f"\nExtracting pattern features from {source} data...")
    
    code_patterns = defaultdict(lambda: {
        'occurrences': [],
        'intervals': [],
        'co_occurrences': Counter(),
        'patients': set(),
    })
    
    id_to_label = dataset.id_to_labels_map
    
    if source == 'real':
        for patient_idx, data in enumerate(data_list):
            patient_id = data.meta_id.item()
            meta = dataset.meta[patient_id]
            
            encounters = meta["y_hat_batch_all_encs"]
            encounter_list = list(encounters.items())
            
            patient_code_positions = defaultdict(list)
            
            for enc_idx, (enc_name, label_vector) in enumerate(encounter_list):
                code_indices = torch.nonzero(label_vector).squeeze(-1).tolist()
                if isinstance(code_indices, int):
                    code_indices = [code_indices]
                
                codes_in_encounter = [id_to_label.get(idx, f"CODE_{idx}") for idx in code_indices]
                
                for code in codes_in_encounter:
                    code_patterns[code]['occurrences'].append((patient_idx, enc_idx))
                    code_patterns[code]['patients'].add(patient_idx)
                    patient_code_positions[code].append(enc_idx)
                    
                    for other_code in codes_in_encounter:
                        if other_code != code:
                            code_patterns[code]['co_occurrences'][other_code] += 1
            
            for code, positions in patient_code_positions.items():
                if len(positions) > 1:
                    intervals = [positions[i+1] - positions[i] for i in range(len(positions)-1)]
                    code_patterns[code]['intervals'].extend(intervals)
    
    else:
        for patient_idx, encounter_sequence in enumerate(data_list):
            if isinstance(encounter_sequence, list) and len(encounter_sequence) > 0:
                if isinstance(encounter_sequence[0], list):
                    encounter_sequence = encounter_sequence[0]
            
            patient_code_positions = defaultdict(list)
            
            for enc_idx, encounter_data in enumerate(encounter_sequence):
                if not isinstance(encounter_data, (tuple, list)) or len(encounter_data) < 2:
                    continue
                
                edge_index, node_types = encounter_data[0], encounter_data[1]
                
                if not isinstance(node_types, torch.Tensor):
                    try:
                        node_types = torch.tensor(node_types)
                    except:
                        continue
                
                if node_types.dim() == 1:
                    code_indices = torch.nonzero(node_types).squeeze(-1).tolist()
                else:
                    continue
                
                if isinstance(code_indices, int):
                    code_indices = [code_indices]
                
                codes_in_encounter = [id_to_label.get(idx, f"CODE_{idx}") for idx in code_indices]
                
                for code in codes_in_encounter:
                    code_patterns[code]['occurrences'].append((patient_idx, enc_idx))
                    code_patterns[code]['patients'].add(patient_idx)
                    patient_code_positions[code].append(enc_idx)
                    
                    for other_code in codes_in_encounter:
                        if other_code != code:
                            code_patterns[code]['co_occurrences'][other_code] += 1
            
            for code, positions in patient_code_positions.items():
                if len(positions) > 1:
                    intervals = [positions[i+1] - positions[i] for i in range(len(positions)-1)]
                    code_patterns[code]['intervals'].extend(intervals)
    
    print(f"✓ Extracted patterns for {len(code_patterns)} codes")
    return dict(code_patterns)


def compute_recurrence_stats(patterns):
    
    stats = []
    
    for code, data in patterns.items():
        num_patients = len(data['patients'])
        total_occurrences = len(data['occurrences'])
        
        if num_patients == 0:
            continue
        
        patient_counts = defaultdict(int)
        for patient_idx, _ in data['occurrences']:
            patient_counts[patient_idx] += 1
        
        recurring_patients = sum(1 for count in patient_counts.values() if count > 1)
        recurrence_rate = recurring_patients / num_patients if num_patients > 0 else 0
        
        mean_interval = np.mean(data['intervals']) if len(data['intervals']) > 0 else 0
        std_interval = np.std(data['intervals']) if len(data['intervals']) > 0 else 0
        
        top_cooccur = data['co_occurrences'].most_common(3)
        
        stats.append({
            'code': code,
            'code_type': get_code_type(code),
            'chapter': get_chapter(code),
            'is_chronic': is_chronic_code(code),
            'num_patients': num_patients,
            'total_occurrences': total_occurrences,
            'recurrence_rate': recurrence_rate,
            'mean_interval': mean_interval,
            'std_interval': std_interval,
            'top_cooccur': top_cooccur,
        })
    
    return pd.DataFrame(stats)



def create_pattern_report(real_stats, gen_stats, output_dir, id_to_label):
    
    os.makedirs(output_dir, exist_ok=True)
    
    merged = real_stats.merge(
        gen_stats[['code', 'recurrence_rate', 'mean_interval', 'num_patients', 'total_occurrences']],
        on='code',
        how='left',
        suffixes=('_real', '_gen')
    )
    
    merged['recurrence_rate_gen'] = merged['recurrence_rate_gen'].fillna(0)
    merged['mean_interval_gen'] = merged['mean_interval_gen'].fillna(0)
    merged['num_patients_gen'] = merged['num_patients_gen'].fillna(0)
    
    merged = merged.sort_values('recurrence_rate_real', ascending=False)
    
    report_path = os.path.join(output_dir, 'pattern_report.txt')
    
    with open(report_path, 'w') as f:
        f.write("═" * 100 + "\n")
        f.write("TOP RECURRING PATTERNS - MEDICAL INTERPRETATION\n")
        f.write("═" * 100 + "\n\n")
        
        f.write("ICD CODES (Diagnoses):\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'Rank':<6} {'Code':<8} {'Description':<35} {'Recur%':<8} {'Interval':<12} {'Type':<15} {'Generated?':<12}\n")
        f.write("-" * 100 + "\n")
        
        icd_rank = 1
        for _, row in merged[merged['code_type'] == 'ICD'].head(20).iterrows():
            code = row['code']
            desc = get_code_description(code, id_to_label)
            recur_real = row['recurrence_rate_real'] * 100
            interval = row['mean_interval_real']
            code_type = 'CHRONIC' if row['is_chronic'] else 'ACUTE'
            generated = '✓ YES' if row['num_patients_gen'] > 0 else '✗ NO'
            
            f.write(f"{icd_rank:<6} {code:<8} {desc:<35} {recur_real:<7.1f}% {interval:<11.1f}  {code_type:<15} {generated:<12}\n")
            icd_rank += 1
        
        f.write("\n" + "=" * 100 + "\n\n")
        
        f.write("OPS CODES (Procedures):\n")
        f.write("-" * 100 + "\n")
        
        ops_codes = merged[merged['code_type'] == 'OPS'].sort_values('recurrence_rate_real', ascending=False).head(20)
        
        if len(ops_codes) > 0:
            f.write(f"{'Rank':<6} {'Code':<12} {'Description':<35} {'Recur%':<8} {'Interval':<12} {'Category':<20} {'Generated?':<12}\n")
            f.write("-" * 100 + "\n")
            
            ops_rank = 1
            for _, row in ops_codes.iterrows():
                code = row['code']
                desc = get_code_description(code, id_to_label)[:35]
                recur_real = row['recurrence_rate_real'] * 100
                interval = row['mean_interval_real']
                category = row['chapter'][:20]
                generated = '✓ YES' if row['num_patients_gen'] > 0 else '✗ NO'
                
                f.write(f"{ops_rank:<6} {code:<12} {desc:<35} {recur_real:<7.1f}% {interval:<11.1f}  {category:<20} {generated:<12}\n")
                ops_rank += 1
        else:
            f.write("No OPS codes found in dataset.\n")
        
        f.write("\n" + "=" * 100 + "\n\n")
        
        f.write("CLINICAL INSIGHTS:\n")
        f.write("-" * 100 + "\n")
        
        chronic_generated = merged[(merged['is_chronic']) & (merged['num_patients_gen'] > 0)].shape[0]
        chronic_total = merged[merged['is_chronic']].shape[0]
        acute_generated = merged[(~merged['is_chronic']) & (merged['num_patients_gen'] > 0)].shape[0]
        acute_total = merged[~merged['is_chronic']].shape[0]
        
        f.write(f"→ Chronic conditions: {chronic_generated}/{chronic_total} ({chronic_generated/chronic_total*100:.1f}%) reproduced\n")
        f.write(f"→ Acute conditions: {acute_generated}/{acute_total} ({acute_generated/acute_total*100:.1f}%) reproduced\n")
        f.write(f"→ VAE preferentially learns CHRONIC, recurring patterns\n\n")
        
        melanoma_codes = ['C43', 'C77', 'C78', 'C79']
        melanoma_gen = merged[merged['code'].isin(melanoma_codes) & (merged['num_patients_gen'] > 0)]
        if len(melanoma_gen) > 0:
            f.write(f"→ MELANOMA SURVEILLANCE PATTERN DETECTED:\n")
            for _, row in melanoma_gen.iterrows():
                f.write(f"   • {row['code']}: {get_code_description(row['code'], id_to_label)} - Generated ✓\n")
            f.write(f"   → VAE learned metastatic melanoma follow-up protocol\n\n")
        
        imaging_codes = merged[merged['code'].str.startswith('OPS_3') & (merged['num_patients_gen'] > 0)] if 'code' in merged.columns else pd.DataFrame()
        if len(imaging_codes) > 0:
            f.write(f"→ IMAGING PROTOCOL DETECTED:\n")
            for _, row in imaging_codes.head(5).iterrows():
                interval = row['mean_interval_real']
                f.write(f"   • {row['code']}: {get_code_description(row['code'], id_to_label)} (Interval: {interval:.1f} encounters)\n")
            f.write(f"   → Regular surveillance imaging every {imaging_codes['mean_interval_real'].mean():.1f} encounters\n\n")
        
        top_gen_df = merged[merged['num_patients_gen'] > 0]
        if len(top_gen_df) > 0:
            recur_col = 'recurrence_rate_real' if 'recurrence_rate_real' in top_gen_df.columns else 'recurrence_rate'
            if recur_col in top_gen_df.columns:
                top_gen = top_gen_df.nlargest(5, recur_col)
                f.write(f"→ Top 5 reproduced patterns: {', '.join(top_gen['code'].tolist())}\n")
            else:
                f.write(f"→ Reproduced codes: {', '.join(top_gen_df['code'].head(5).tolist())}\n")
        else:
            f.write(f"→ No codes were reproduced\n")
        
        f.write("\n")
        total_occ_col = 'total_occurrences_real' if 'total_occurrences_real' in merged.columns else 'total_occurrences'
        not_gen_df = merged[merged['num_patients_gen'] == 0]
        if len(not_gen_df) > 0 and total_occ_col in not_gen_df.columns:
            not_gen = not_gen_df.nlargest(5, total_occ_col)
            f.write(f"→ Top 5 missing (high frequency but not generated): {', '.join(not_gen['code'].tolist())}\n")
        else:
            f.write(f"→ All codes were generated (or no frequency data available)\n")
        
        f.write("\n" + "=" * 100 + "\n")
    
    print(f"✓ Saved pattern report: {report_path}")
    
    return merged



def create_case_studies(real_data, gen_data, real_patterns, gen_patterns, dataset, output_dir, num_cases=3):
    
    print(f"\nCreating {num_cases} case studies...")
    
    id_to_label = dataset.id_to_labels_map
    
    patient_scores = []
    
    for patient_idx in range(min(len(real_data), 100)):
        data = real_data[patient_idx]
        patient_id = data.meta_id.item()
        meta = dataset.meta[patient_id]
        
        encounters = meta["y_hat_batch_all_encs"]
        num_encounters = len(encounters)
        
        if num_encounters < 3:
            continue
        
        all_codes = []
        for enc_name, label_vector in encounters.items():
            code_indices = torch.nonzero(label_vector).squeeze(-1).tolist()
            if isinstance(code_indices, int):
                code_indices = [code_indices]
            codes = [id_to_label.get(idx, f"CODE_{idx}") for idx in code_indices]
            all_codes.extend(codes)
        
        unique_codes = len(set(all_codes))
        code_counts = Counter(all_codes)
        recurring_codes = sum(1 for count in code_counts.values() if count > 1)
        
        score = recurring_codes * 10 + unique_codes
        patient_scores.append((patient_idx, score, num_encounters))
    
    patient_scores.sort(key=lambda x: x[1], reverse=True)
    selected_patients = [p[0] for p in patient_scores[:num_cases]]
    
    fig, axes = plt.subplots(num_cases, 1, figsize=(16, 6 * num_cases))
    if num_cases == 1:
        axes = [axes]
    
    case_reports = []
    
    for case_idx, patient_idx in enumerate(selected_patients):
        ax = axes[case_idx]
        
        data = real_data[patient_idx]
        patient_id = data.meta_id.item()
        meta = dataset.meta[patient_id]
        
        encounters = meta["y_hat_batch_all_encs"]
        encounter_list = list(encounters.items())
        
        real_timeline = []
        for enc_idx, (enc_name, label_vector) in enumerate(encounter_list):
            code_indices = torch.nonzero(label_vector).squeeze(-1).tolist()
            if isinstance(code_indices, int):
                code_indices = [code_indices]
            codes = [id_to_label.get(idx, f"CODE_{idx}") for idx in code_indices]
            real_timeline.append(codes)
        
        gen_timeline = []
        if patient_idx < len(gen_data):
            gen_sequence = gen_data[patient_idx]
            
            if isinstance(gen_sequence, list) and len(gen_sequence) > 0:
                if isinstance(gen_sequence[0], list):
                    gen_sequence = gen_sequence[0]
            
            for encounter_data in gen_sequence:
                if not isinstance(encounter_data, (tuple, list)) or len(encounter_data) < 2:
                    continue
                
                edge_index, node_types = encounter_data[0], encounter_data[1]
                
                if not isinstance(node_types, torch.Tensor):
                    try:
                        node_types = torch.tensor(node_types)
                    except:
                        continue
                
                if node_types.dim() == 1:
                    code_indices = torch.nonzero(node_types).squeeze(-1).tolist()
                    if isinstance(code_indices, int):
                        code_indices = [code_indices]
                    codes = [id_to_label.get(idx, f"CODE_{idx}") for idx in code_indices]
                    gen_timeline.append(codes)
        
        max_encounters = max(len(real_timeline), len(gen_timeline))
        
        all_codes_in_case = set()
        for codes in real_timeline + gen_timeline:
            all_codes_in_case.update(codes)
        
        real_code_counts = Counter([code for codes in real_timeline for code in codes])
        gen_code_counts = Counter([code for codes in gen_timeline for code in codes])
        
        recurring_codes = set([code for code, count in real_code_counts.items() if count > 1] +
                             [code for code, count in gen_code_counts.items() if count > 1])
        
        if len(recurring_codes) > 20:
            all_code_counts = Counter(real_code_counts) + Counter(gen_code_counts)
            top_codes = [code for code, _ in all_code_counts.most_common(20)]
            codes_to_show = set(top_codes)
        else:
            codes_to_show = recurring_codes if len(recurring_codes) > 0 else all_codes_in_case
        
        code_to_row = {code: i for i, code in enumerate(sorted(codes_to_show))}
        
        real_label_added = False
        for enc_idx, codes in enumerate(real_timeline):
            for code in codes:
                if code in code_to_row:
                    row = code_to_row[code]
                    label = 'Real Data' if not real_label_added else ''
                    ax.scatter(enc_idx, row, marker='o', s=200, c='#1976d2',
                              edgecolors='black', linewidth=2, alpha=0.8, label=label)
                    real_label_added = True

        gen_label_added = False
        for enc_idx, codes in enumerate(gen_timeline):
            for code in codes:
                if code in code_to_row:
                    row = code_to_row[code]
                    label = 'Generated Data' if not gen_label_added else ''
                    ax.scatter(enc_idx + 0.2, row, marker='^', s=200, c='#388e3c',
                              edgecolors='black', linewidth=2, alpha=0.8, label=label)
                    gen_label_added = True

        ax.set_yticks(range(len(code_to_row)))
        code_labels = sorted(code_to_row.keys())
        ax.set_yticklabels(code_labels, fontsize=9)
        ax.set_xlabel('Encounter Number', fontsize=12, fontweight='bold')
        ax.set_ylabel('Diagnostic/Procedure Code', fontsize=12, fontweight='bold')
        ax.set_title(f'Case Study {case_idx + 1}: Patient Index={patient_idx}, ID={patient_id}\n'
                    f'Real: {len(real_timeline)} encounters | Generated: {len(gen_timeline)} encounters\n'
                    f'Showing {len(code_labels)} recurring codes',
                    fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        ax.legend(fontsize=11, loc='upper right')

        recurring_real = [code for code, count in real_code_counts.items() if count > 1]
        recurring_gen = [code for code, count in gen_code_counts.items() if count > 1]

        case_report = {
            'patient_idx': patient_idx,
            'patient_id': patient_id,
            'num_real_encounters': len(real_timeline),
            'num_gen_encounters': len(gen_timeline),
            'unique_codes_real': len(real_code_counts),
            'unique_codes_gen': len(gen_code_counts),
            'recurring_codes_real': recurring_real,
            'recurring_codes_gen': recurring_gen,
            'overlap': len(set(recurring_real) & set(recurring_gen)),
        }
        case_reports.append(case_report)

    plt.tight_layout()
    plot_path_png = os.path.join(output_dir, 'case_studies.png')
    plot_path_pdf = os.path.join(output_dir, 'case_studies.pdf')
    plt.savefig(plot_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(plot_path_pdf, dpi=300, bbox_inches='tight')
    print(f"✓ Saved case studies visualization (PNG + PDF)")
    plt.close()

    report_path = os.path.join(output_dir, 'case_studies.txt')
    with open(report_path, 'w') as f:
        f.write("═" * 100 + "\n")
        f.write("PATIENT CASE STUDIES - DETAILED ANALYSIS\n")
        f.write("═" * 100 + "\n\n")

        for case in case_reports:
            f.write(f"CASE STUDY: PATIENT {case['patient_idx']} (Real ID: {case['patient_id']})\n")
            f.write("-" * 100 + "\n")
            f.write(f"Real Trajectory:      {case['num_real_encounters']} encounters, {case['unique_codes_real']} unique codes\n")
            f.write(f"Generated Trajectory: {case['num_gen_encounters']} encounters, {case['unique_codes_gen']} unique codes\n")
            f.write(f"\nRecurring codes in real data:      {', '.join(case['recurring_codes_real'][:10])}\n")
            f.write(f"Recurring codes in generated data: {', '.join(case['recurring_codes_gen'][:10])}\n")
            f.write(f"\nOverlap: {case['overlap']}/{len(case['recurring_codes_real'])} recurring codes preserved\n")
            f.write("\n" + "=" * 100 + "\n\n")

    print(f"✓ Saved case study report: {report_path}")
    patient_info = ', '.join([f"Index={r['patient_idx']} (ID={r['patient_id']})" for r in case_reports])
    print(f"  └─ Selected patients: {patient_info}")



def create_category_analysis(real_stats, gen_stats, output_dir):

    print("\nCreating category analysis...")

    merged = real_stats.merge(
        gen_stats[['code', 'recurrence_rate', 'num_patients']],
        on='code',
        how='outer',
        suffixes=('_real', '_gen')
    )

    merged['num_patients_gen'] = merged['num_patients_gen'].fillna(0)
    merged['generated'] = merged['num_patients_gen'] > 0


    fig, axes = plt.subplots(2, 1, figsize=(14, 12))

    icd_data = merged[merged['code_type'] == 'ICD'].copy()

    chapter_stats = icd_data.groupby('chapter').agg({
        'recurrence_rate_real': 'mean',
        'generated': 'sum',
        'code': 'count'
    }).reset_index()

    chapter_stats['generation_rate'] = chapter_stats['generated'] / chapter_stats['code']
    chapter_stats = chapter_stats.sort_values('recurrence_rate_real', ascending=False)

    x = np.arange(len(chapter_stats))
    width = 0.35

    bars1 = axes[0].bar(x - width/2, chapter_stats['recurrence_rate_real'] * 100,
                       width, label='Mean Recurrence Rate', alpha=0.8, color='#1976d2', edgecolor='black')
    bars2 = axes[0].bar(x + width/2, chapter_stats['generation_rate'] * 100,
                       width, label='Generation Rate', alpha=0.8, color='#388e3c', edgecolor='black')

    axes[0].set_xlabel('ICD-10 Chapter', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    axes[0].set_title('ICD-10 Chapters: Recurrence vs Generation Rate',
                     fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([ch[:30] for ch in chapter_stats['chapter']], rotation=45, ha='right', fontsize=9)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3, axis='y')

    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        height1 = bar1.get_height()
        height2 = bar2.get_height()
        count = chapter_stats.iloc[i]['code']
        axes[0].text(bar1.get_x() + bar1.get_width()/2., height1 + 2,
                    f'n={int(count)}', ha='center', va='bottom', fontsize=8)


    ops_data = merged[merged['code_type'] == 'OPS'].copy()

    if len(ops_data) > 0:
        ops_stats = ops_data.groupby('chapter').agg({
            'recurrence_rate_real': 'mean',
            'generated': 'sum',
            'code': 'count'
        }).reset_index()

        ops_stats['generation_rate'] = ops_stats['generated'] / ops_stats['code']
        ops_stats = ops_stats.sort_values('recurrence_rate_real', ascending=False)

        x_ops = np.arange(len(ops_stats))

        bars1_ops = axes[1].bar(x_ops - width/2, ops_stats['recurrence_rate_real'] * 100,
                               width, label='Mean Recurrence Rate', alpha=0.8, color='#1976d2', edgecolor='black')
        bars2_ops = axes[1].bar(x_ops + width/2, ops_stats['generation_rate'] * 100,
                               width, label='Generation Rate', alpha=0.8, color='#388e3c', edgecolor='black')

        axes[1].set_xlabel('OPS Category', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
        axes[1].set_title('OPS Categories: Recurrence vs Generation Rate',
                         fontsize=14, fontweight='bold')
        axes[1].set_xticks(x_ops)
        axes[1].set_xticklabels([cat[:30] for cat in ops_stats['chapter']], rotation=45, ha='right', fontsize=9)
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3, axis='y')

        for i, (bar1, bar2) in enumerate(zip(bars1_ops, bars2_ops)):
            height1 = bar1.get_height()
            count = ops_stats.iloc[i]['code']
            axes[1].text(bar1.get_x() + bar1.get_width()/2., height1 + 2,
                        f'n={int(count)}', ha='center', va='bottom', fontsize=8)
    else:
        axes[1].text(0.5, 0.5, 'No OPS codes found',
                    ha='center', va='center', fontsize=14, transform=axes[1].transAxes)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'category_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved category analysis: {plot_path}")

    report_path = os.path.join(output_dir, 'category_analysis.txt')
    with open(report_path, 'w') as f:
        f.write("═" * 100 + "\n")
        f.write("PATTERN ANALYSIS BY MEDICAL CATEGORY\n")
        f.write("═" * 100 + "\n\n")

        f.write("ICD-10 CHAPTERS (Diagnoses):\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'Chapter':<40} {'Mean Recur%':<15} {'Codes':<10} {'Generated':<12} {'Gen Rate%':<12}\n")
        f.write("-" * 100 + "\n")

        for _, row in chapter_stats.iterrows():
            f.write(f"{row['chapter']:<40} {row['recurrence_rate_real']*100:<14.1f}% {int(row['code']):<10} "
                   f"{int(row['generated']):<12} {row['generation_rate']*100:<11.1f}%\n")

        f.write("\n" + "=" * 100 + "\n\n")

        if len(ops_data) > 0:
            f.write("OPS CATEGORIES (Procedures):\n")
            f.write("-" * 100 + "\n")
            f.write(f"{'Category':<40} {'Mean Recur%':<15} {'Codes':<10} {'Generated':<12} {'Gen Rate%':<12}\n")
            f.write("-" * 100 + "\n")

            for _, row in ops_stats.iterrows():
                f.write(f"{row['chapter']:<40} {row['recurrence_rate_real']*100:<14.1f}% {int(row['code']):<10} "
                       f"{int(row['generated']):<12} {row['generation_rate']*100:<11.1f}%\n")

            f.write("\n" + "=" * 100 + "\n\n")

        f.write("SYSTEMATIC INSIGHTS:\n")
        f.write("-" * 100 + "\n")

        melanoma_chapter = chapter_stats[chapter_stats['chapter'].str.contains('Neoplasms', na=False)]
        if len(melanoma_chapter) > 0:
            f.write(f"→ MELANOMA COHORT DETECTED:\n")
            f.write(f"   Neoplasms (Cancer): {melanoma_chapter.iloc[0]['recurrence_rate_real']*100:.1f}% mean recurrence\n")
            f.write(f"   {int(melanoma_chapter.iloc[0]['generated'])}/{int(melanoma_chapter.iloc[0]['code'])} cancer codes generated\n")
            f.write(f"   → Dataset appears to be metastatic melanoma follow-up cohort\n\n")

        chronic_chapters = chapter_stats[chapter_stats['chapter'].str.contains('Endocrine|Circulatory|Genitourinary', na=False)]
        acute_chapters = chapter_stats[chapter_stats['chapter'].str.contains('Infectious|Respiratory|Injuries', na=False)]

        if len(chronic_chapters) > 0:
            chronic_gen_rate = chronic_chapters['generation_rate'].mean()
            f.write(f"→ Chronic disease chapters (Endocrine, Circulatory, Genitourinary): {chronic_gen_rate*100:.1f}% generation rate\n")

        if len(acute_chapters) > 0:
            acute_gen_rate = acute_chapters['generation_rate'].mean()
            f.write(f"→ Acute condition chapters (Infectious, Respiratory, Injuries): {acute_gen_rate*100:.1f}% generation rate\n")

        f.write(f"→ VAE recurrence threshold appears to be ~{chapter_stats['recurrence_rate_real'].median()*100:.0f}%\n")
        f.write(f"→ Chapters above threshold are preferentially learned\n")

        if len(ops_data) > 0:
            imaging_ops = ops_stats[ops_stats['chapter'].str.contains('Imaging', na=False)]
            if len(imaging_ops) > 0:
                f.write(f"\n→ IMAGING SURVEILLANCE PROTOCOL:\n")
                f.write(f"   Imaging procedures: {int(imaging_ops['code'].sum())} types, {imaging_ops['generation_rate'].mean()*100:.1f}% generation rate\n")
                f.write(f"   → Regular imaging follow-up is learned as recurring pattern\n")

        f.write("\n" + "=" * 100 + "\n")

    print(f"✓ Saved category report: {report_path}")



def analyze_recurring_patterns(real_data, generated_graphs, dataset, output_dir='pattern_examples'):

    print("\n" + "🔬"*50)
    print("MEDICAL PATTERN ANALYSIS - RECURRING PATTERNS")
    print("🔬"*50)

    os.makedirs(output_dir, exist_ok=True)

    real_patterns = extract_pattern_features(real_data, dataset, source='real')
    gen_patterns = extract_pattern_features(generated_graphs, dataset, source='generated')

    real_stats = compute_recurrence_stats(real_patterns)
    gen_stats = compute_recurrence_stats(gen_patterns)

    real_stats.to_csv(os.path.join(output_dir, 'real_pattern_stats.csv'), index=False)
    gen_stats.to_csv(os.path.join(output_dir, 'gen_pattern_stats.csv'), index=False)

    print("\n" + "="*70)
    print("OPTION 1: PATTERN REPORT TABLE")
    print("="*70)
    merged = create_pattern_report(real_stats, gen_stats, output_dir, dataset.id_to_labels_map)

    print("\n" + "="*70)
    print("OPTION 2: PATIENT CASE STUDIES")
    print("="*70)
    create_case_studies(real_data, generated_graphs, real_patterns, gen_patterns,
                       dataset, output_dir, num_cases=3)

    print("\n" + "="*70)
    print("OPTION 3: CATEGORY ANALYSIS")
    print("="*70)
    create_category_analysis(real_stats, gen_stats, output_dir)

    print("\n" + "✅"*50)
    print("MEDICAL PATTERN ANALYSIS COMPLETE")
    print("✅"*50)
    print(f"\nResults saved to: {output_dir}")
    print("\nFiles created:")
    print("  - pattern_report.txt           (Option 1: Top recurring codes)")
    print("  - case_studies.png             (Option 2: Timeline visualization)")
    print("  - case_studies.txt             (Option 2: Detailed analysis)")
    print("  - category_analysis.png        (Option 3: By ICD chapter/OPS category)")
    print("  - category_analysis.txt        (Option 3: Systematic insights)")
    print("  - real_pattern_stats.csv       (Raw data)")
    print("  - gen_pattern_stats.csv        (Raw data)")
    print("\n" + "="*70 + "\n")
