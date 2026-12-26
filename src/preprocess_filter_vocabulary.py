import json
import os
import shutil
from pathlib import Path
from collections import Counter
from typing import Dict, Set, List, Tuple
import argparse
from tqdm import tqdm


class JSONVocabularyFilter:
    
    def __init__(self, input_dir: str, output_dir: str):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.code_counts = Counter()
        self.json_files = list(self.input_dir.glob("*.json"))
        
    def analyze_vocabulary(self) -> Dict:
        print("\n" + "="*80)
        print("ANALYZING VOCABULARY")
        print("="*80)
        
        total_codes = 0
        
        for json_file in tqdm(self.json_files, desc="Analyzing files"):
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            for node in data.get('nodes', []):
                if 'code' in node.get('attributes', {}):
                    code = node['attributes']['code']
                    if code and code not in ['None', 'Encounter', 'End']:
                        self.code_counts[code] += 1
                        total_codes += 1
        
        print(f"\n📊 Vocabulary Statistics:")
        print(f"  • Total JSON files: {len(self.json_files)}")
        print(f"  • Unique codes: {len(self.code_counts)}")
        print(f"  • Total code occurrences: {total_codes}")
        print(f"  • Mean frequency: {total_codes / len(self.code_counts):.1f}")
        print(f"  • Median frequency: {sorted(self.code_counts.values())[len(self.code_counts)//2]}")
        
        return {
            'unique_codes': len(self.code_counts),
            'total_occurrences': total_codes,
            'files': len(self.json_files)
        }
    
    def select_vocabulary_threshold(
        self, 
        min_threshold: int = 10,
        prevent_empty: bool = True
    ) -> Tuple[Set[str], Dict]:
        print("\n" + "="*80)
        print(f"THRESHOLD-BASED VOCABULARY SELECTION (threshold={min_threshold})")
        print("="*80)
        
        base_vocab = set(
            code for code, count in self.code_counts.items()
            if count >= min_threshold
        )
        
        total_occurrences = sum(self.code_counts.values())
        base_coverage = sum(
            count for code, count in self.code_counts.items()
            if code in base_vocab
        )
        
        print(f"\nStep 1: Apply frequency threshold")
        print(f"  • Threshold: ≥{min_threshold} occurrences")
        print(f"  • Codes kept: {len(base_vocab)}")
        print(f"  • Coverage: {base_coverage/total_occurrences*100:.1f}%")
        
        if prevent_empty:
            print(f"\nStep 2: Preventing empty encounters...")
            empty_info = self._find_empty_encounters(base_vocab)
            
            print(f"  • Encounters that would be empty: {empty_info['n_empty']}")
            print(f"  • Codes needed: {len(empty_info['codes_needed'])}")
            
            final_vocab = base_vocab | empty_info['codes_needed']
            
            final_coverage = sum(
                count for code, count in self.code_counts.items()
                if code in final_vocab
            )
            
            print(f"\nStep 3: Final vocabulary")
            print(f"  • Base vocabulary: {len(base_vocab)} codes")
            print(f"  • Codes added: {len(empty_info['codes_needed'])} codes")
            print(f"  • Final vocabulary: {len(final_vocab)} codes")
            print(f"  • Final coverage: {final_coverage/total_occurrences*100:.1f}%")
            
        else:
            final_vocab = base_vocab
            empty_info = {'n_empty': 'unknown', 'codes_needed': set()}
        
        print("="*80)
        
        return final_vocab, {
            'base_size': len(base_vocab),
            'added_size': len(empty_info['codes_needed']),
            'final_size': len(final_vocab),
            'threshold': min_threshold,
            'empty_prevented': empty_info['n_empty']
        }
    
    def _find_empty_encounters(self, vocab: Set[str]) -> Dict:
        n_empty = 0
        codes_needed = set()
        
        for json_file in self.json_files:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            encounter_nodes = {}
            for node in data.get('nodes', []):
                node_type, node_id = node['key'].split(':')
                
                if node_type == 'Encounter':
                    encounter_nodes[node['key']] = []
            
            for edge in data.get('edges', []):
                source = edge['source']
                target = edge['target']
                
                source_type, source_id = source.split(':')
                target_type, target_id = target.split(':')
                
                if source_type == 'Encounter':
                    encounter_key = source
                    node_key = target
                elif target_type == 'Encounter':
                    encounter_key = target
                    node_key = source
                else:
                    continue
                
                if encounter_key in encounter_nodes:
                    encounter_nodes[encounter_key].append(node_key)
            
            for enc_key, node_keys in encounter_nodes.items():
                codes_in_encounter = []
                codes_in_vocab = []
                
                for node in data.get('nodes', []):
                    if node['key'] in node_keys:
                        code = node['attributes'].get('code')
                        if code and code not in ['None', 'Encounter', 'End']:
                            codes_in_encounter.append(code)
                            if code in vocab:
                                codes_in_vocab.append(code)
                
                if len(codes_in_encounter) > 0 and len(codes_in_vocab) == 0:
                    n_empty += 1
                    codes_needed.update(codes_in_encounter)
        
        return {
            'n_empty': n_empty,
            'codes_needed': codes_needed
        }
    
    def suggest_threshold(self) -> int:
        print("\n" + "="*80)
        print("SUGGESTING OPTIMAL THRESHOLD")
        print("="*80)
        
        total = sum(self.code_counts.values())
        
        print(f"\nTesting different thresholds:\n")
        print(f"{'Threshold':<12} {'Codes':<10} {'Coverage':<12} {'Reduction'}")
        print("-"*60)
        
        candidates = []
        
        for threshold in [5, 10, 15, 20, 30, 50]:
            kept = set(c for c, cnt in self.code_counts.items() if cnt >= threshold)
            coverage = sum(cnt for c, cnt in self.code_counts.items() if c in kept) / total
            reduction = (1 - len(kept) / len(self.code_counts)) * 100
            
            print(f"{threshold:<12} {len(kept):<10} {coverage*100:>5.1f}%{'':<6} "
                  f"-{reduction:.1f}%")
            
            candidates.append({
                'threshold': threshold,
                'vocab_size': len(kept),
                'coverage': coverage,
                'reduction': reduction
            })
        
        for cand in candidates:
            if 0.85 <= cand['coverage'] <= 0.90:
                recommended = cand
                break
        else:
            recommended = min(candidates, key=lambda x: abs(x['coverage'] - 0.875))
        
        print(f"\n✅ Recommended threshold: {recommended['threshold']}")
        print(f"   • Vocabulary size: {recommended['vocab_size']}")
        print(f"   • Coverage: {recommended['coverage']*100:.1f}%")
        print(f"   • Reduction: {recommended['reduction']:.1f}%")
        print("="*80)
        
        return recommended['threshold']
    
    def filter_and_save(
        self, 
        vocabulary: Set[str],
        strategy: str = 'remove'
    ):
        print("\n" + "="*80)
        print(f"FILTERING JSON FILES (strategy={strategy})")
        print("="*80)
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        stats = {
            'nodes_removed': 0,
            'nodes_mapped': 0,
            'nodes_kept': 0,
            'files_processed': 0
        }
        
        for json_file in tqdm(self.json_files, desc="Filtering files"):
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            filtered_nodes = []
            removed_node_keys = set()
            
            for node in data.get('nodes', []):
                node_key = node['key']
                node_type = node_key.split(':')[0]
                code = node['attributes'].get('code')
                
                if node_type in ['Encounter', 'End']:
                    filtered_nodes.append(node)
                    stats['nodes_kept'] += 1
                    continue
                
                if not code or code in ['None', 'Encounter', 'End']:
                    filtered_nodes.append(node)
                    stats['nodes_kept'] += 1
                    continue
                
                if code in vocabulary:
                    filtered_nodes.append(node)
                    stats['nodes_kept'] += 1
                elif strategy == 'map_unk':
                    node['attributes']['code'] = '<UNK>'
                    filtered_nodes.append(node)
                    stats['nodes_mapped'] += 1
                else:
                    removed_node_keys.add(node_key)
                    stats['nodes_removed'] += 1
            
            filtered_edges = []
            for edge in data.get('edges', []):
                source = edge['source']
                target = edge['target']
                
                if source not in removed_node_keys and target not in removed_node_keys:
                    filtered_edges.append(edge)
            
            data['nodes'] = filtered_nodes
            data['edges'] = filtered_edges
            
            output_file = self.output_dir / json_file.name
            with open(output_file, 'w') as f:
                json.dump(data, f, indent=2)
            
            stats['files_processed'] += 1
        
        print(f"\n📊 Filtering Statistics:")
        print(f"  • Files processed: {stats['files_processed']}")
        print(f"  • Nodes kept: {stats['nodes_kept']}")
        print(f"  • Nodes removed: {stats['nodes_removed']}")
        print(f"  • Nodes mapped to <UNK>: {stats['nodes_mapped']}")
        
        print(f"\n✅ Filtered data saved to: {self.output_dir}")
        print("="*80)
        
        return stats


def main():
    parser = argparse.ArgumentParser(
        description="Filter vocabulary in JSON patient graphs"
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Input directory with raw JSON files'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory for filtered JSON files'
    )
    parser.add_argument(
        '--threshold',
        type=int,
        default=None,
        help='Minimum occurrences threshold (if None, auto-suggest)'
    )
    parser.add_argument(
        '--prevent_empty',
        action='store_true',
        help='Add codes to prevent empty encounters'
    )
    parser.add_argument(
        '--strategy',
        type=str,
        default='remove',
        choices=['remove', 'map_unk'],
        help='How to handle rare codes'
    )
    
    args = parser.parse_args()
    
    filter = JSONVocabularyFilter(args.input_dir, args.output_dir)
    
    filter.analyze_vocabulary()
    
    if args.threshold is None:
        threshold = filter.suggest_threshold()
        print(f"\n💡 Using suggested threshold: {threshold}")
    else:
        threshold = args.threshold
        print(f"\n💡 Using provided threshold: {threshold}")
    
    vocabulary, info = filter.select_vocabulary_threshold(
        min_threshold=threshold,
        prevent_empty=args.prevent_empty
    )
    
    vocab_info = {
        'vocabulary': sorted(list(vocabulary)),
        'size': len(vocabulary),
        'threshold': threshold,
        'prevent_empty': args.prevent_empty,
        'info': info
    }
    
    vocab_file = Path(args.output_dir) / 'vocabulary_info.json'
    vocab_file.parent.mkdir(parents=True, exist_ok=True)
    with open(vocab_file, 'w') as f:
        json.dump(vocab_info, f, indent=2)
    
    print(f"\n💾 Saved vocabulary info to: {vocab_file}")
    
    stats = filter.filter_and_save(vocabulary, strategy=args.strategy)
    
    print(f"\n🎉 Done! Use filtered data directory for training:")
    print(f"   root={args.output_dir.replace('/raw', '')}")


if __name__ == "__main__":
    main()

