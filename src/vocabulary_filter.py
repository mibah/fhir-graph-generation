import torch
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Set, Tuple
import matplotlib.pyplot as plt


class VocabularyFilter:
    
    def __init__(self, dataset):
        self.dataset = dataset
        self.meta = dataset.my_meta if hasattr(dataset, 'my_meta') else dataset.meta
        
        self.code_counts = self._count_codes()
        self.type_counts = self._count_by_type()
        self.patient_code_matrix = self._build_patient_code_matrix()
        
    def _count_codes(self) -> Counter:
        code_counts = Counter()
        
        for idx in range(len(self.dataset)):
            meta = self.meta[idx]
            node_content_list = meta.get("node_content_list", [])
            
            for code in node_content_list:
                if code not in ["None", "End", "Encounter"]:
                    code_counts[code] += 1
        
        return code_counts
    
    def _count_by_type(self) -> Dict[str, Counter]:
        type_counts = defaultdict(Counter)
        
        for idx in range(len(self.dataset)):
            meta = self.meta[idx]
            node_content_list = meta.get("node_content_list", [])
            node_type_dict = meta.get("node_type", {})
            
            for node_idx, code in enumerate(node_content_list):
                if code not in ["None", "End", "Encounter"]:
                    node_type = node_type_dict.get(node_idx, "Unknown")
                    type_counts[node_type][code] += 1
        
        return type_counts
    
    def _build_patient_code_matrix(self) -> Dict[int, Set[str]]:
        patient_codes = {}
        
        for idx in range(len(self.dataset)):
            meta = self.meta[idx]
            node_content_list = meta.get("node_content_list", [])
            
            codes = set()
            for code in node_content_list:
                if code not in ["None", "End", "Encounter"]:
                    codes.add(code)
            
            patient_codes[idx] = codes
        
        return patient_codes
    
    def analyze(self, show_plots: bool = True) -> Dict:
        print("\n" + "=" * 80)
        print("VOCABULARY ANALYSIS")
        print("=" * 80)
        
        total_codes = len(self.code_counts)
        total_occurrences = sum(self.code_counts.values())
        num_patients = len(self.dataset)
        
        print(f"\nDataset Size:")
        print(f"  • Total patients: {num_patients}")
        print(f"  • Unique codes: {total_codes}")
        print(f"  • Total code occurrences: {total_occurrences}")
        print(f"  • Avg codes per patient: {total_occurrences / num_patients:.1f}")
        
        counts = np.array(list(self.code_counts.values()))
        print(f"\nFrequency Distribution:")
        print(f"  • Min occurrences: {counts.min()}")
        print(f"  • Max occurrences: {counts.max()}")
        print(f"  • Mean occurrences: {counts.mean():.1f}")
        print(f"  • Median occurrences: {np.median(counts):.1f}")
        print(f"  • Std occurrences: {counts.std():.1f}")
        
        rare_thresholds = [1, 5, 10, 20, 50]
        print(f"\nRare Code Analysis:")
        for threshold in rare_thresholds:
            n_rare = sum(1 for c in counts if c < threshold)
            pct = (n_rare / total_codes) * 100
            coverage_lost = sum(c for c in counts if c < threshold)
            coverage_pct = (coverage_lost / total_occurrences) * 100
            print(f"  • Codes with <{threshold:2d} occurrences: {n_rare:4d} ({pct:5.1f}%) "
                  f"→ lose {coverage_pct:4.1f}% coverage")
        
        print(f"\nCodes by Node Type:")
        for node_type, type_counter in sorted(self.type_counts.items()):
            n_codes = len(type_counter)
            n_occurrences = sum(type_counter.values())
            print(f"  • {node_type:20s}: {n_codes:4d} unique codes, "
                  f"{n_occurrences:6d} occurrences")
        
        sorted_codes = sorted(self.code_counts.items(), key=lambda x: x[1], reverse=True)
        cutoff_20 = int(0.2 * len(sorted_codes))
        
        head_codes = sorted_codes[:cutoff_20]
        tail_codes = sorted_codes[cutoff_20:]
        
        head_coverage = sum(c for _, c in head_codes)
        tail_coverage = sum(c for _, c in tail_codes)
        
        print(f"\nHead vs Tail (20/80 split):")
        print(f"  • Head codes (top 20%): {len(head_codes)} codes, "
              f"{head_coverage} occurrences ({head_coverage/total_occurrences*100:.1f}%)")
        print(f"  • Tail codes (bottom 80%): {len(tail_codes)} codes, "
              f"{tail_coverage} occurrences ({tail_coverage/total_occurrences*100:.1f}%)")
        
        print(f"\nCoverage Analysis (top-K codes):")
        cumsum = 0
        for k in [100, 200, 500, 800, 1000]:
            if k > len(sorted_codes):
                break
            top_k = sorted_codes[:k]
            coverage = sum(c for _, c in top_k)
            pct = (coverage / total_occurrences) * 100
            print(f"  • Top {k:4d} codes: {pct:5.1f}% coverage")
        
        if show_plots:
            self._plot_distribution()
        
        print("=" * 80 + "\n")
        
        return {
            'total_codes': total_codes,
            'total_occurrences': total_occurrences,
            'num_patients': num_patients,
            'head_codes': len(head_codes),
            'tail_codes': len(tail_codes),
            'head_coverage': head_coverage / total_occurrences,
            'tail_coverage': tail_coverage / total_occurrences,
        }
    
    def _plot_distribution(self):
        counts = sorted(self.code_counts.values(), reverse=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].loglog(range(1, len(counts) + 1), counts, marker='o', markersize=2)
        axes[0].set_xlabel('Code Rank')
        axes[0].set_ylabel('Frequency (log scale)')
        axes[0].set_title('Code Frequency Distribution (Zipf-like)')
        axes[0].grid(True, alpha=0.3)
        
        cumsum = np.cumsum(counts) / np.sum(counts) * 100
        axes[1].plot(range(1, len(cumsum) + 1), cumsum)
        axes[1].axhline(y=90, color='r', linestyle='--', label='90% coverage')
        axes[1].axhline(y=95, color='g', linestyle='--', label='95% coverage')
        axes[1].set_xlabel('Number of Codes')
        axes[1].set_ylabel('Cumulative Coverage (%)')
        axes[1].set_title('Cumulative Coverage Curve')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('analysis/vocabulary_analysis.png', dpi=150, bbox_inches='tight')
        print("📊 Saved plot to: vocabulary_analysis.png")
        plt.show()
    
    def apply_paris_strategy(
        self, 
        min_count: int = 50,
        keep_top_k: int = 944,
        group_by_chapter: bool = True
    ) -> Dict[str, any]:
        print("\n" + "=" * 80)
        print("APPLYING PARIS ET AL. STRATEGY")
        print("=" * 80)
        
        print(f"\nParameters:")
        print(f"  • Min count threshold: {min_count}")
        print(f"  • Max codes to keep: {keep_top_k}")
        print(f"  • Group by chapter: {group_by_chapter}")
        
        if group_by_chapter:
            print(f"\nStep 1: Grouping codes by chapter (first 3 chars)...")
            grouped_counts = Counter()
            code_to_chapter = {}
            
            for code, count in self.code_counts.items():
                chapter = code[:3] if len(code) >= 3 else code
                grouped_counts[chapter] += count
                code_to_chapter[code] = chapter
            
            print(f"  • Original codes: {len(self.code_counts)}")
            print(f"  • After grouping: {len(grouped_counts)} chapters")
            
            working_counts = grouped_counts
        else:
            working_counts = self.code_counts
            code_to_chapter = {code: code for code in self.code_counts}
        
        print(f"\nStep 2: Filtering codes with <{min_count} occurrences...")
        frequent_codes = {
            code: count 
            for code, count in working_counts.items() 
            if count >= min_count
        }
        
        dropped_rare = len(working_counts) - len(frequent_codes)
        coverage_before = sum(working_counts.values())
        coverage_after = sum(frequent_codes.values())
        coverage_pct = (coverage_after / coverage_before) * 100
        
        print(f"  • Dropped {dropped_rare} rare codes")
        print(f"  • Remaining: {len(frequent_codes)} codes")
        print(f"  • Coverage retained: {coverage_pct:.1f}%")
        
        print(f"\nStep 3: Keeping top {keep_top_k} most frequent codes...")
        sorted_codes = sorted(frequent_codes.items(), key=lambda x: x[1], reverse=True)
        
        if len(sorted_codes) > keep_top_k:
            final_codes = dict(sorted_codes[:keep_top_k])
            dropped_topk = len(sorted_codes) - keep_top_k
        else:
            final_codes = frequent_codes
            dropped_topk = 0
        
        final_coverage = sum(final_codes.values())
        final_coverage_pct = (final_coverage / coverage_before) * 100
        
        print(f"  • Dropped {dropped_topk} codes beyond top-{keep_top_k}")
        print(f"  • Final vocabulary: {len(final_codes)} codes")
        print(f"  • Final coverage: {final_coverage_pct:.1f}%")
        
        print(f"\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        print(f"Original vocabulary: {len(self.code_counts)} codes")
        print(f"Filtered vocabulary: {len(final_codes)} codes")
        print(f"Reduction: {(1 - len(final_codes)/len(self.code_counts))*100:.1f}%")
        print(f"Coverage retained: {final_coverage_pct:.1f}%")
        print("=" * 80 + "\n")
        
        return {
            'filtered_vocab': final_codes,
            'code_to_chapter': code_to_chapter if group_by_chapter else None,
            'original_size': len(self.code_counts),
            'filtered_size': len(final_codes),
            'coverage_pct': final_coverage_pct,
            'reduction_pct': (1 - len(final_codes)/len(self.code_counts))*100
        }
    
    def apply_frequency_filter(self, min_count: int = 10) -> Dict:
        print(f"\n" + "=" * 80)
        print(f"FREQUENCY FILTER (min_count={min_count})")
        print("=" * 80)
        
        filtered = {
            code: count 
            for code, count in self.code_counts.items() 
            if count >= min_count
        }
        
        total_before = sum(self.code_counts.values())
        total_after = sum(filtered.values())
        coverage_pct = (total_after / total_before) * 100
        
        print(f"\nResults:")
        print(f"  • Original: {len(self.code_counts)} codes")
        print(f"  • Filtered: {len(filtered)} codes")
        print(f"  • Dropped: {len(self.code_counts) - len(filtered)} codes")
        print(f"  • Coverage: {coverage_pct:.1f}%")
        print("=" * 80 + "\n")
        
        return {
            'filtered_vocab': filtered,
            'original_size': len(self.code_counts),
            'filtered_size': len(filtered),
            'coverage_pct': coverage_pct
        }
    
    def apply_coverage_filter(self, target_coverage: float = 0.95) -> Dict:
        print(f"\n" + "=" * 80)
        print(f"COVERAGE FILTER (target={target_coverage*100:.0f}%)")
        print("=" * 80)
        
        sorted_codes = sorted(
            self.code_counts.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        total = sum(self.code_counts.values())
        target_total = total * target_coverage
        
        cumsum = 0
        filtered = {}
        
        for code, count in sorted_codes:
            filtered[code] = count
            cumsum += count
            if cumsum >= target_total:
                break
        
        actual_coverage = (cumsum / total) * 100
        
        print(f"\nResults:")
        print(f"  • Original: {len(self.code_counts)} codes")
        print(f"  • Filtered: {len(filtered)} codes")
        print(f"  • Actual coverage: {actual_coverage:.2f}%")
        print("=" * 80 + "\n")
        
        return {
            'filtered_vocab': filtered,
            'original_size': len(self.code_counts),
            'filtered_size': len(filtered),
            'coverage_pct': actual_coverage
        }
    
    def compare_strategies(self):
        print("\n" + "=" * 80)
        print("STRATEGY COMPARISON")
        print("=" * 80)
        
        strategies = [
            ("Frequency (min=5)", lambda: self.apply_frequency_filter(5)),
            ("Frequency (min=10)", lambda: self.apply_frequency_filter(10)),
            ("Frequency (min=20)", lambda: self.apply_frequency_filter(20)),
            ("Frequency (min=50)", lambda: self.apply_frequency_filter(50)),
            ("Coverage (90%)", lambda: self.apply_coverage_filter(0.90)),
            ("Coverage (95%)", lambda: self.apply_coverage_filter(0.95)),
            ("Paris et al. (50, 944)", lambda: self.apply_paris_strategy(50, 944, True)),
        ]
        
        print(f"\n{'Strategy':<30} {'Codes':<10} {'Coverage':<12} {'Reduction'}")
        print("-" * 80)
        
        results = []
        for name, strategy_fn in strategies:
            result = strategy_fn()
            reduction = (1 - result['filtered_size'] / result['original_size']) * 100
            
            print(f"{name:<30} {result['filtered_size']:<10} "
                  f"{result['coverage_pct']:>5.1f}%{'':<6} "
                  f"-{reduction:.1f}%")
            
            results.append((name, result))
        
        print("=" * 80 + "\n")
        
        return results
    
    def suggest_optimal_vocabulary(self, target_size: int = 500) -> Dict:
        print(f"\n" + "=" * 80)
        print(f"OPTIMAL VOCABULARY SUGGESTION (target={target_size} codes)")
        print("=" * 80)
        
        sorted_codes = sorted(
            self.code_counts.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        top_k_codes = dict(sorted_codes[:target_size])
        top_k_coverage = sum(top_k_codes.values()) / sum(self.code_counts.values()) * 100
        
        print(f"\nOption 1: Top-{target_size} most frequent")
        print(f"  • Vocabulary size: {len(top_k_codes)}")
        print(f"  • Coverage: {top_k_coverage:.1f}%")
        print(f"  • Min count of kept codes: {min(top_k_codes.values())}")
        
        for min_count in range(1, 200):
            filtered = {
                code: count 
                for code, count in self.code_counts.items() 
                if count >= min_count
            }
            if len(filtered) <= target_size:
                break
        
        freq_coverage = sum(filtered.values()) / sum(self.code_counts.values()) * 100
        
        print(f"\nOption 2: Frequency threshold (min_count={min_count})")
        print(f"  • Vocabulary size: {len(filtered)}")
        print(f"  • Coverage: {freq_coverage:.1f}%")
        
        if abs(len(top_k_codes) - target_size) < abs(len(filtered) - target_size):
            print(f"\n✅ Recommendation: Use top-{target_size} strategy")
            print(f"   → Closer to target size, coverage: {top_k_coverage:.1f}%")
            recommended = {
                'strategy': 'top_k',
                'param': target_size,
                'vocab_size': len(top_k_codes),
                'coverage': top_k_coverage
            }
        else:
            print(f"\n✅ Recommendation: Use frequency threshold (min_count={min_count})")
            print(f"   → Better balance, coverage: {freq_coverage:.1f}%")
            recommended = {
                'strategy': 'frequency',
                'param': min_count,
                'vocab_size': len(filtered),
                'coverage': freq_coverage
            }
        
        print("=" * 80 + "\n")
        
        return recommended


def analyze_vocabulary(dataset, show_plots=True):
    filter = VocabularyFilter(dataset)
    return filter.analyze(show_plots=show_plots)


def suggest_vocabulary_size(dataset, target_size=500):
    filter = VocabularyFilter(dataset)
    return filter.suggest_optimal_vocabulary(target_size=target_size)


if __name__ == "__main__":
    print("Vocabulary Filter Tool")
    print("Import this module and use VocabularyFilter class")
    print("\nExample usage:")
    print("  from vocabulary_filter import VocabularyFilter")
    print("  filter = VocabularyFilter(dataset)")
    print("  filter.analyze()")
    print("  result = filter.apply_paris_strategy(min_count=50, keep_top_k=500)")

