import numpy as np
from collections import defaultdict, Counter


class EncounterImpactAnalyzer:
    
    def __init__(self, dataset):
        self.dataset = dataset
        self.meta = dataset.my_meta if hasattr(dataset, 'my_meta') else dataset.meta
        
    def analyze_encounter_impact(self, filtered_vocab: set):
        print("\n" + "=" * 80)
        print("ENCOUNTER-LEVEL IMPACT ANALYSIS")
        print("=" * 80)
        
        total_encounters = 0
        encounters_with_codes = 0
        empty_encounters = 0
        
        codes_per_encounter_before = []
        codes_per_encounter_after = []
        
        patients_with_empty_encounters = []
        patients_fully_lost = []
        
        encounter_code_details = []
        
        for patient_idx in range(len(self.dataset)):
            meta = self.meta[patient_idx]
            patient_id = meta['id']
            
            encounter_to_nodes = meta.get('encounter_to_nodes_idx', {})
            node_content_list = meta.get('node_content_list', [])
            
            if not encounter_to_nodes:
                continue
            
            patient_has_empty = False
            patient_all_empty = True
            
            for enc_key, node_indices in encounter_to_nodes.items():
                total_encounters += 1
                
                codes_before = []
                codes_after = []
                
                for node_idx, enc_idx in node_indices:
                    code = node_content_list[node_idx]
                    
                    if code in ['None', 'End', 'Encounter']:
                        continue
                    
                    codes_before.append(code)
                    
                    if code in filtered_vocab:
                        codes_after.append(code)
                
                n_before = len(codes_before)
                n_after = len(codes_after)
                
                codes_per_encounter_before.append(n_before)
                codes_per_encounter_after.append(n_after)
                
                encounter_code_details.append({
                    'patient_id': patient_id,
                    'encounter': enc_key,
                    'codes_before': n_before,
                    'codes_after': n_after,
                    'lost_all': n_after == 0 and n_before > 0
                })
                
                if n_before > 0:
                    encounters_with_codes += 1
                
                if n_after == 0 and n_before > 0:
                    empty_encounters += 1
                    patient_has_empty = True
                else:
                    patient_all_empty = False
            
            if patient_has_empty:
                patients_with_empty_encounters.append(patient_id)
            
            if patient_all_empty:
                patients_fully_lost.append(patient_id)
        
        codes_before = np.array(codes_per_encounter_before)
        codes_after = np.array(codes_per_encounter_after)
        
        print(f"\n📊 Overall Statistics:")
        print(f"  • Total encounters analyzed: {total_encounters}")
        print(f"  • Encounters with codes (before): {encounters_with_codes}")
        print(f"  • Encounters that become empty (after): {empty_encounters} "
              f"({empty_encounters/encounters_with_codes*100:.1f}%)")
        
        print(f"\n📊 Codes Per Encounter:")
        print(f"  BEFORE filtering:")
        print(f"    • Mean: {codes_before.mean():.1f}")
        print(f"    • Median: {np.median(codes_before):.1f}")
        print(f"    • Min: {codes_before.min()}")
        print(f"    • Max: {codes_before.max()}")
        
        print(f"  AFTER filtering:")
        print(f"    • Mean: {codes_after.mean():.1f}")
        print(f"    • Median: {np.median(codes_after):.1f}")
        print(f"    • Min: {codes_after.min()}")
        print(f"    • Max: {codes_after.max()}")
        
        print(f"  CHANGE:")
        print(f"    • Mean codes lost per encounter: {(codes_before - codes_after).mean():.1f}")
        print(f"    • Median codes lost per encounter: {np.median(codes_before - codes_after):.1f}")
        
        print(f"\n⚠️  Patient-Level Impact:")
        print(f"  • Patients with at least 1 empty encounter: {len(patients_with_empty_encounters)} "
              f"({len(patients_with_empty_encounters)/len(self.dataset)*100:.1f}%)")
        print(f"  • Patients with ALL encounters empty: {len(patients_fully_lost)} "
              f"({len(patients_fully_lost)/len(self.dataset)*100:.1f}%)")
        
        print(f"\n📊 Distribution of Codes Per Encounter (AFTER filtering):")
        unique, counts = np.unique(codes_after, return_counts=True)
        for n_codes, n_encounters in zip(unique[:10], counts[:10]):
            percentage = (n_encounters / len(codes_after)) * 100
            bar = "█" * int(percentage / 2)
            print(f"  {n_codes:2d} codes: {n_encounters:4d} encounters ({percentage:5.1f}%) {bar}")
        
        print(f"\n⚠️  Patients Most Affected:")
        patient_loss = defaultdict(list)
        for detail in encounter_code_details:
            if detail['lost_all']:
                patient_loss[detail['patient_id']].append(detail['encounter'])
        
        worst_patients = sorted(patient_loss.items(), key=lambda x: len(x[1]), reverse=True)[:5]
        for patient_id, lost_encs in worst_patients:
            print(f"  • Patient {patient_id}: {len(lost_encs)} encounters become empty")
        
        print("=" * 80 + "\n")
        
        return {
            'total_encounters': total_encounters,
            'encounters_with_codes': encounters_with_codes,
            'empty_encounters': empty_encounters,
            'empty_percentage': empty_encounters / encounters_with_codes * 100,
            'mean_codes_before': codes_before.mean(),
            'mean_codes_after': codes_after.mean(),
            'patients_affected': len(patients_with_empty_encounters),
            'patients_fully_lost': len(patients_fully_lost),
            'codes_before': codes_before,
            'codes_after': codes_after,
        }
    
    def suggest_safe_threshold(self):
        print("\n" + "=" * 80)
        print("SAFE THRESHOLD ANALYSIS")
        print("=" * 80)
        
        from vocabulary_filter import VocabularyFilter
        vocab_filter = VocabularyFilter(self.dataset)
        
        test_sizes = [200, 300, 400, 500, 600, 700, 800, 1000]
        
        print(f"\nTesting different vocabulary sizes...\n")
        print(f"{'Vocab Size':<12} {'Empty Enc':<12} {'Empty %':<12} {'Mean Codes/Enc'}")
        print("-" * 60)
        
        results = []
        
        for vocab_size in test_sizes:
            sorted_codes = sorted(
                vocab_filter.code_counts.items(),
                key=lambda x: x[1],
                reverse=True
            )
            filtered_vocab = set(code for code, count in sorted_codes[:vocab_size])
            
            impact = self.analyze_encounter_impact(filtered_vocab)
            
            print(f"{vocab_size:<12} {impact['empty_encounters']:<12} "
                  f"{impact['empty_percentage']:<11.1f}% "
                  f"{impact['mean_codes_after']:.1f}")
            
            results.append({
                'vocab_size': vocab_size,
                'empty_percentage': impact['empty_percentage'],
                'mean_codes_after': impact['mean_codes_after'],
            })
        
        print("=" * 80 + "\n")
        
        acceptable_empty = 5.0
        
        safe_options = [r for r in results if r['empty_percentage'] < acceptable_empty]
        
        if safe_options:
            recommended = safe_options[0]
            print(f"✅ Recommendation:")
            print(f"   Vocabulary size: {recommended['vocab_size']}")
            print(f"   Empty encounters: {recommended['empty_percentage']:.1f}%")
            print(f"   Mean codes/encounter: {recommended['mean_codes_after']:.1f}")
        else:
            recommended = min(results, key=lambda x: x['empty_percentage'])
            print(f"⚠️  All options have >5% empty encounters!")
            print(f"   Least bad option: {recommended['vocab_size']} codes")
            print(f"   Empty encounters: {recommended['empty_percentage']:.1f}%")
        
        return results


def analyze_encounter_impact(dataset, filtered_vocab):
    analyzer = EncounterImpactAnalyzer(dataset)
    return analyzer.analyze_encounter_impact(filtered_vocab)


def suggest_safe_vocabulary(dataset):
    analyzer = EncounterImpactAnalyzer(dataset)
    return analyzer.suggest_safe_threshold()


if __name__ == "__main__":
    print("Encounter Impact Analyzer")
    print("Use: analyzer = EncounterImpactAnalyzer(dataset)")
    print("     analyzer.analyze_encounter_impact(filtered_vocab)")

