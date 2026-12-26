import os
import json
from collections import Counter, defaultdict
from typing import Dict, List, Set, Optional


class PatientRouter:
    
    def __init__(self, num_experts: int = 5):
        self.num_experts = num_experts
        self.patient_to_expert = {}
        self.expert_to_patients = defaultdict(list)
        self.strategy = None
        
    def get_expert(self, patient_id: str) -> int:
        if patient_id not in self.patient_to_expert:
            return hash(patient_id) % self.num_experts
        
        return self.patient_to_expert[patient_id]
    
    def route_by_subset(
        self, 
        main_raw_dir: str,
        subset_dirs: Dict[str, str],
        priority_order: Optional[List[str]] = None
    ):
        self.strategy = "subset"
        
        all_patients = self._load_patient_ids_from_dir(main_raw_dir)
        print(f"\n{'='*60}")
        print(f"SUBSET-BASED ROUTING")
        print(f"{'='*60}")
        print(f"Total patients: {len(all_patients)}")
        
        subset_patients = {}
        for subset_name, subset_dir in subset_dirs.items():
            if os.path.exists(subset_dir):
                subset_patients[subset_name] = self._load_patient_ids_from_dir(subset_dir)
                print(f"Subset '{subset_name}': {len(subset_patients[subset_name])} patients")
            else:
                print(f"⚠️  Warning: Subset dir not found: {subset_dir}")
                subset_patients[subset_name] = set()
        
        if priority_order is None:
            priority_order = sorted(subset_dirs.keys())
        
        expert_id = 0
        assigned_patients = set()
        
        for subset_name in priority_order:
            if expert_id >= self.num_experts:
                print(f"⚠️  Warning: More subsets than experts. Remaining subsets ignored.")
                break
            
            patients = subset_patients.get(subset_name, set())
            
            for patient_id in patients:
                if patient_id not in assigned_patients:
                    self.patient_to_expert[patient_id] = expert_id
                    self.expert_to_patients[expert_id].append(patient_id)
                    assigned_patients.add(patient_id)
            
            print(f"Expert {expert_id}: Subset '{subset_name}' ({len(self.expert_to_patients[expert_id])} patients)")
            expert_id += 1
        
        remaining_patients = all_patients - assigned_patients
        remaining_experts = list(range(expert_id, self.num_experts))
        
        if not remaining_experts:
            print(f"⚠️  Warning: All experts assigned to subsets. Using Expert 0 for remaining.")
            remaining_experts = [0]
        
        print(f"\nDistributing {len(remaining_patients)} remaining patients across Experts {remaining_experts}...")
        
        for idx, patient_id in enumerate(sorted(remaining_patients)):
            expert = remaining_experts[idx % len(remaining_experts)]
            self.patient_to_expert[patient_id] = expert
            self.expert_to_patients[expert].append(patient_id)
        
        self._print_summary()
    
    def route_by_frequency(
        self,
        dataset,
        thresholds: List[int] = [100, 1000]
    ):
        self.strategy = "frequency"
        
        print(f"\n{'='*60}")
        print(f"FREQUENCY-BASED ROUTING")
        print(f"{'='*60}")
        print(f"Thresholds: tail <{thresholds[0]}, medium <{thresholds[1]}, head ≥{thresholds[1]}")
        
        code_counts = Counter()
        patient_codes = {}
        
        for idx in range(len(dataset)):
            meta = dataset.meta[idx]
            patient_id = meta["id"]
            codes = set(meta["node_code_list"])
            codes.discard("None")
            codes.discard("End")
            patient_codes[patient_id] = codes
            
            for code in codes:
                code_counts[code] += 1
        
        print(f"Total unique codes: {len(code_counts)}")
        
        tail_codes = {c for c, cnt in code_counts.items() if cnt < thresholds[0]}
        medium_codes = {c for c, cnt in code_counts.items() if thresholds[0] <= cnt < thresholds[1]}
        head_codes = {c for c, cnt in code_counts.items() if cnt >= thresholds[1]}
        
        print(f"Tail codes (<{thresholds[0]}): {len(tail_codes)}")
        print(f"Medium codes ({thresholds[0]}-{thresholds[1]}): {len(medium_codes)}")
        print(f"Head codes (≥{thresholds[1]}): {len(head_codes)}")
        
        tail_patients = []
        medium_patients = []
        head_patients = []
        
        for patient_id, codes in patient_codes.items():
            has_tail = bool(codes & tail_codes)
            has_medium = bool(codes & medium_codes)
            
            if has_tail:
                tail_patients.append(patient_id)
                self.patient_to_expert[patient_id] = 0
                self.expert_to_patients[0].append(patient_id)
            elif has_medium:
                medium_patients.append(patient_id)
                self.patient_to_expert[patient_id] = 1
                self.expert_to_patients[1].append(patient_id)
            else:
                head_patients.append(patient_id)
                remaining_experts = list(range(2, self.num_experts))
                if not remaining_experts:
                    remaining_experts = [1]
                
                expert = remaining_experts[len(head_patients) % len(remaining_experts)]
                self.patient_to_expert[patient_id] = expert
                self.expert_to_patients[expert].append(patient_id)
        
        print(f"\nExpert 0 (Tail): {len(tail_patients)} patients")
        print(f"Expert 1 (Medium): {len(medium_patients)} patients")
        print(f"Expert 2-{self.num_experts-1} (Head): {len(head_patients)} patients")
        
        self._print_summary()
    
    def route_hybrid(
        self,
        dataset,
        subset_dirs: Dict[str, str],
        main_raw_dir: str,
        frequency_thresholds: List[int] = [100, 1000]
    ):
        self.strategy = "hybrid"
        
        print(f"\n{'='*60}")
        print(f"HYBRID ROUTING (Subset + Frequency)")
        print(f"{'='*60}")
        
        all_patients = self._load_patient_ids_from_dir(main_raw_dir)
        assigned_patients = set()
        expert_id = 0
        
        for subset_name, subset_dir in sorted(subset_dirs.items()):
            if expert_id >= self.num_experts - 2:
                break
            
            if os.path.exists(subset_dir):
                subset_patients = self._load_patient_ids_from_dir(subset_dir)
                
                for patient_id in subset_patients:
                    if patient_id not in assigned_patients:
                        self.patient_to_expert[patient_id] = expert_id
                        self.expert_to_patients[expert_id].append(patient_id)
                        assigned_patients.add(patient_id)
                
                print(f"Expert {expert_id}: Subset '{subset_name}' ({len(self.expert_to_patients[expert_id])} patients)")
                expert_id += 1
        
        print(f"\nApplying frequency-based routing to {len(all_patients - assigned_patients)} remaining patients...")
        
        remaining_patients = all_patients - assigned_patients
        code_counts = self._compute_code_frequencies(dataset)
        
        tail_threshold, medium_threshold = frequency_thresholds
        tail_codes = {c for c, cnt in code_counts.items() if cnt < tail_threshold}
        medium_codes = {c for c, cnt in code_counts.items() if tail_threshold <= cnt < medium_threshold}
        
        for idx in range(len(dataset)):
            meta = dataset.meta[idx]
            patient_id = meta["id"]
            
            if patient_id not in remaining_patients:
                continue
            
            codes = set(meta["node_code_list"]) - {"None", "End"}
            has_tail = bool(codes & tail_codes)
            has_medium = bool(codes & medium_codes)
            
            if has_tail:
                expert = expert_id
            elif has_medium:
                expert = expert_id + 1
            else:
                expert = expert_id + 1
            
            self.patient_to_expert[patient_id] = expert
            self.expert_to_patients[expert].append(patient_id)
        
        print(f"Expert {expert_id}: Tail codes ({len(self.expert_to_patients[expert_id])} patients)")
        print(f"Expert {expert_id + 1}: Medium/Head codes ({len(self.expert_to_patients[expert_id + 1])} patients)")
        
        self._print_summary()
    
    
    def _load_patient_ids_from_dir(self, raw_dir: str) -> Set[str]:
        patient_ids = set()
        
        if not os.path.exists(raw_dir):
            return patient_ids
        
        for filename in os.listdir(raw_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(raw_dir, filename)
                try:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                        patient_id = data.get("attributes", {}).get("patient_reference")
                        if patient_id:
                            patient_ids.add(patient_id)
                except Exception as e:
                    print(f"⚠️  Error reading {filename}: {e}")
        
        return patient_ids
    
    def _compute_code_frequencies(self, dataset) -> Counter:
        code_counts = Counter()
        
        for idx in range(len(dataset)):
            meta = dataset.meta[idx]
            codes = set(meta["node_code_list"])
            codes.discard("None")
            codes.discard("End")
            
            for code in codes:
                code_counts[code] += 1
        
        return code_counts
    
    def _print_summary(self):
        print(f"\n{'='*60}")
        print(f"ROUTING SUMMARY")
        print(f"{'='*60}")
        print(f"Strategy: {self.strategy}")
        print(f"Total patients assigned: {len(self.patient_to_expert)}")
        print(f"\nExpert distribution:")
        
        for expert_id in range(self.num_experts):
            count = len(self.expert_to_patients[expert_id])
            pct = (count / len(self.patient_to_expert) * 100) if self.patient_to_expert else 0
            bar = "█" * int(pct / 2)
            print(f"  Expert {expert_id}: {count:4d} patients ({pct:5.1f}%) {bar}")
        
        counts = [len(self.expert_to_patients[i]) for i in range(self.num_experts)]
        if counts:
            max_count = max(counts)
            min_count = min(counts)
            imbalance = (max_count - min_count) / max_count * 100 if max_count > 0 else 0
            
            if imbalance > 50:
                print(f"\n⚠️  Warning: High load imbalance ({imbalance:.1f}%)")
                print(f"   Consider: More experts or different strategy")
            else:
                print(f"\n✅ Load balance: {imbalance:.1f}% imbalance (acceptable)")
        
        print(f"{'='*60}\n")
    
    def save(self, filepath: str):
        import torch
        torch.save({
            'patient_to_expert': self.patient_to_expert,
            'expert_to_patients': dict(self.expert_to_patients),
            'num_experts': self.num_experts,
            'strategy': self.strategy
        }, filepath)
        print(f"✅ Routing saved to {filepath}")
    
    def load(self, filepath: str):
        import torch
        data = torch.load(filepath)
        self.patient_to_expert = data['patient_to_expert']
        self.expert_to_patients = defaultdict(list, data['expert_to_patients'])
        self.num_experts = data['num_experts']
        self.strategy = data.get('strategy', 'unknown')
        print(f"✅ Routing loaded from {filepath} ({self.strategy} strategy)")



def create_router_for_c77_experiment(
    main_raw_dir: str,
    c77_raw_dir: str,
    num_experts: int = 5
) -> PatientRouter:
    router = PatientRouter(num_experts=num_experts)
    
    router.route_by_subset(
        main_raw_dir=main_raw_dir,
        subset_dirs={"c77": c77_raw_dir},
        priority_order=["c77"]
    )
    
    return router

