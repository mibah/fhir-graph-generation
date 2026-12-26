import torch
import torch.nn as nn
import torch.nn.functional as F
from src.nn_models.GVAE_paris_experi import ConditionalVGAE


class HardMoE_LabelPredictor(nn.Module):
    
    def __init__(self, latent_dim, num_experts, num_classes, router):
        super().__init__()
        
        self.num_experts = num_experts
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.router = router
        
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, latent_dim * 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(latent_dim * 2, num_classes)
            )
            for _ in range(num_experts)
        ])
        
        for expert in self.experts:
            for layer in expert:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight, gain=0.5)
                    nn.init.zeros_(layer.bias)
        
        print(f"\n{'='*60}")
        print(f"HARD MoE ARCHITECTURE INITIALIZED")
        print(f"{'='*60}")
        print(f"Number of experts: {num_experts}")
        print(f"Routing strategy: {router.strategy}")
        print(f"NO soft gating - using hard patient-to-expert assignment")
        print(f"{'='*60}\n")
    
    def forward(self, h_struct, z_pool=None, patient_id=None):
        if patient_id is None:
            expert_id = 0
            print("⚠️  Warning: patient_id not provided, using Expert 0")
        else:
            expert_id = self.router.get_expert(patient_id)
        
        logits = self.experts[expert_id](h_struct)
        
        return logits, expert_id
    
    def get_expert_predictions(self, h_struct):
        expert_logits = []
        for expert in self.experts:
            logits = expert(h_struct)
            expert_logits.append(logits)
        
        return torch.stack(expert_logits)


class ConditionalVGAE_HardMoE(ConditionalVGAE):
    
    def __init__(self, encoder, in_channels, latent_dim, classes, 
                 largest_encounter_size=None, router=None):
        
        if router is None:
            raise ValueError("router must be provided for HardMoE")
        
        super().__init__(encoder, in_channels, latent_dim, classes, 
                        largest_encounter_size)
        
        del self.label_mlp
        
        self.moe_predictor = HardMoE_LabelPredictor(
            latent_dim=latent_dim,
            num_experts=router.num_experts,
            num_classes=classes,
            router=router
        )
        
        self.router = router
        self.num_experts = router.num_experts
        
        self.expert_usage_counts = [0] * self.num_experts
    
    def unroll_encounter_teacher_forcing(self, z_pool, graph_counter_id, 
                                        label_vector_per_encounter, total_loss,
                                        data_batch, dataset):
        patient_id = dataset.meta[graph_counter_id]["id"]
        expert_id = self.router.get_expert(patient_id)
        
        self.expert_usage_counts[expert_id] += 1
        
        h_hazard = self.init_hazard_mlp(z_pool[graph_counter_id])
        h_struct = self.init_structure_mlp(z_pool[graph_counter_id])
        
        if torch.isnan(h_hazard).any() or torch.isnan(h_struct).any():
            print(f"NaN detected in hidden state initialization for graph {graph_counter_id}")
            return total_loss, 0
        
        encounter_list = list(label_vector_per_encounter.items())
        num_encounters = len(encounter_list)
        
        successor_losses = []
        adjacency_losses = []
        
        for step_idx in range(num_encounters + 1):
            is_last = (step_idx == num_encounters)
            
            p_end = self.compute_hazard(h_hazard, step_idx + 1)
            target = torch.tensor(float(is_last), device=h_hazard.device)
            hazard_loss = F.binary_cross_entropy(p_end, target)
            total_loss += hazard_loss
            
            if step_idx >= num_encounters:
                break
            
            if step_idx == 0:
                label_emb = torch.zeros(self.encoder.latent_dim, device=h_struct.device)
            else:
                prev_encounter_name, prev_label_vector = encounter_list[step_idx - 1]
                label_emb = self.label_embedding(prev_label_vector)

            z_patient = z_pool[graph_counter_id].squeeze()
            x_node = self.decoder_step_token + label_emb + z_patient
            
            h_hazard_new, _ = self.hazard_gru(
                x_node.unsqueeze(0).unsqueeze(0),
                h_hazard.unsqueeze(0).unsqueeze(0)
            )
            h_hazard_new = self.hazard_gru_norm(h_hazard_new)
            h_hazard = h_hazard_new.squeeze(0).squeeze(0)
            
            h_struct_new, _ = self.structure_gru(
                x_node.unsqueeze(0).unsqueeze(0),
                h_struct.unsqueeze(0).unsqueeze(0)
            )
            h_struct_new = self.structure_gru_norm(h_struct_new)
            h_struct = h_struct_new.squeeze(0).squeeze(0)
            
            encounter_name, encounter_label_vector = encounter_list[step_idx]
            
            successor_logits, used_expert_id = self.moe_predictor(
                h_struct, 
                z_pool=None,
                patient_id=patient_id
            )
            
            if torch.isnan(successor_logits).any():
                print(f"NaN in successor_logits at step {step_idx}")
                return total_loss, 0
            
            successor_loss = self.focal_loss(successor_logits, encounter_label_vector)
            
            if torch.isnan(successor_loss):
                print(f"NaN in successor_loss at step {step_idx}")
                return total_loss, 0
            
            successor_losses.append(successor_loss)
            total_loss += successor_loss
            
            data_single = data_batch[graph_counter_id]
            pos_edges, neg_edges, num_nodes = self.get_true_adjacency_for_encounter(
                data_single, encounter_name, dataset
            )
            
            if num_nodes > 1 and pos_edges.shape[1] > 0:
                z_encounter = self.z_mlp(h_struct)
                node_types_gt = self.get_node_types_for_encounter(
                    data_single, encounter_name, dataset
                )
                
                z_nodes = []
                type_emb_dim = self.successor_type_embedding.embedding_dim
                
                for node_idx in range(num_nodes):
                    if node_idx == 0:
                        padding = torch.zeros(type_emb_dim, device=z_encounter.device)
                        node_emb = torch.cat([z_encounter, padding], dim=-1)
                        z_nodes.append(node_emb)
                    else:
                        node_base = self.node_embedding_generator(h_struct)
                        type_idx = node_types_gt[node_idx]
                        
                        if type_idx < 0 or type_idx >= self.successor_type_embedding.num_embeddings:
                            padding = torch.zeros(type_emb_dim, device=node_base.device)
                            node_emb = torch.cat([node_base, padding], dim=-1)
                        else:
                            type_emb = self.successor_type_embedding(type_idx)
                            node_emb = torch.cat([node_base, type_emb], dim=-1)
                        
                        z_nodes.append(node_emb)
                
                z_nodes = torch.stack(z_nodes)
                
                if neg_edges.shape[1] > 0:
                    all_edges = torch.cat([pos_edges, neg_edges], dim=1)
                    all_labels = torch.cat([
                        torch.ones(pos_edges.shape[1], device=pos_edges.device),
                        torch.zeros(neg_edges.shape[1], device=neg_edges.device)
                    ])
                else:
                    all_edges = pos_edges
                    all_labels = torch.ones(pos_edges.shape[1], device=pos_edges.device)
                
                edge_scores = self.edge_scorer(z_encounter, z_nodes, all_edges, sigmoid=False)
                adj_loss = F.binary_cross_entropy_with_logits(edge_scores, all_labels)
                
                if not torch.isnan(adj_loss):
                    adjacency_losses.append(adj_loss)
                    total_loss += adj_loss
            
            if graph_counter_id == 0 and step_idx < 3:
                print(f"\n[Hard MoE] Patient: {patient_id[:8]}... | Enc {step_idx} '{encounter_name}':")
                print(f"  Assigned expert: {expert_id}")
                print(f"  Used expert: {used_expert_id}")
                print(f"  Successor loss: {successor_loss.item():.4f}")
            
            if torch.isnan(h_hazard).any() or torch.isnan(h_struct).any():
                print(f"NaN in hidden states after GRU at step {step_idx}")
                return total_loss, 0
        
        if graph_counter_id == 0:
            avg_successor_loss = (
                sum(successor_losses) / len(successor_losses)
                if successor_losses else torch.tensor(0.0)
            )
            
            print(f"\n[Hard MoE DEBUG] Patient {patient_id[:8]}...:")
            print(f"  Assigned expert: {expert_id}")
            print(f"  Encounters: {num_encounters}")
            print(f"  Avg successor loss: {avg_successor_loss:.4f}")
        
        return total_loss, 0
    
    def print_expert_usage(self):
        print(f"\n{'='*60}")
        print(f"EXPERT USAGE DURING TRAINING")
        print(f"{'='*60}")
        
        total = sum(self.expert_usage_counts)
        
        for expert_id in range(self.num_experts):
            count = self.expert_usage_counts[expert_id]
            pct = (count / total * 100) if total > 0 else 0
            bar = "█" * int(pct / 2)
            print(f"Expert {expert_id}: {count:5d} calls ({pct:5.1f}%) {bar}")
        
        print(f"{'='*60}\n")


def build_hard_moe_model(encoder, in_channels, latent_dim, classes, 
                        largest_encounter_size=None, router=None):
    if router is None:
        raise ValueError("router is required for Hard MoE model")
    
    model = ConditionalVGAE_HardMoE(
        encoder=encoder,
        in_channels=in_channels,
        latent_dim=latent_dim,
        classes=classes,
        largest_encounter_size=largest_encounter_size,
        router=router
    )
    
    return model

