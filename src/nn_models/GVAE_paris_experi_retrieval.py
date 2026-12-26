import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from src.nn_models.GVAE_paris_experi_loss import ConditionalVGAE



class CodeMemoryBank(nn.Module):

    def __init__(self, num_codes: int, embedding_dim: int = 768):
        super().__init__()
        self.num_codes = num_codes
        self.embedding_dim = embedding_dim

        self.embeddings = nn.Parameter(
            torch.randn(num_codes, embedding_dim) * 0.02,
            requires_grad=True
        )

        with torch.no_grad():
            self.embeddings.data = F.normalize(self.embeddings.data, dim=-1)

    def forward(self, code_indices=None):
        if code_indices is None:
            return self.embeddings
        else:
            return self.embeddings[code_indices]

    def retrieve_topk(self, query, k=15, threshold=0.0):
        query_norm = F.normalize(query.unsqueeze(0), dim=-1)
        similarities = (query_norm @ self.embeddings.t()).squeeze(0)
        scores, indices = torch.topk(similarities, k=min(k, self.num_codes))
        mask = scores > threshold
        return indices[mask], scores[mask]



class QueryGenerator(nn.Module):

    def __init__(self, latent_dim: int, embedding_dim: int, hidden_dim: int = 512):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, embedding_dim)
        )

        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=0.3)
                nn.init.constant_(layer.bias, 0.0)

    def forward(self, h_struct):
        query = self.mlp(h_struct)
        return F.normalize(query, dim=-1)



class ContrastiveRetrievalLoss(nn.Module):

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, query, code_embeddings, target):
        similarities = (query @ code_embeddings.t()) / self.temperature

        pos_mask = (target > 0)
        num_positives = pos_mask.sum().item()

        if num_positives == 0:
            return torch.tensor(0.0, device=query.device)

        pos_similarities = similarities[pos_mask]
        log_denominator = torch.logsumexp(similarities, dim=0)
        loss = -(pos_similarities - log_denominator).mean()

        return loss



class ConditionalVGAE_Retrieval(ConditionalVGAE):

    def __init__(
            self,
            encoder,
            in_channels,
            latent_dim,
            classes,
            largest_encounter_size,
            id_to_label: dict = None,
            embedding_dim: int = 768,
            temperature: float = 0.07,
            retrieval_weight: float = 100.0,
    ):
        super().__init__(
            encoder=encoder,
            in_channels=in_channels,
            latent_dim=latent_dim,
            classes=classes,
            largest_encounter_size=largest_encounter_size,
        )

        self.embedding_dim = embedding_dim
        self.retrieval_weight = retrieval_weight

        self.code_memory = CodeMemoryBank(
            num_codes=classes,
            embedding_dim=embedding_dim
        )

        self.query_generator = QueryGenerator(
            latent_dim=latent_dim,
            embedding_dim=embedding_dim,
            hidden_dim=512
        )

        self.retrieval_loss_fn = ContrastiveRetrievalLoss(temperature=temperature)

        print(f"\n✓ Retrieval-based VGAE initialized:")
        print(f"  Code Memory: {classes} codes, {embedding_dim}-dim")
        print(f"  Temperature: {temperature}")
        print(f"  Retrieval Weight: {retrieval_weight}\n")


    def unroll_encounter_teacher_forcing(
            self, z_pool, graph_counter_id, label_vector_per_encounter,
            total_loss, data_batch, dataset
    ):
        h_hazard = self.init_hazard_mlp(z_pool[graph_counter_id])
        h_struct = self.init_structure_mlp(z_pool[graph_counter_id])

        if torch.isnan(h_hazard).any() or torch.isnan(h_struct).any():
            print(f"NaN in initial hidden states for graph {graph_counter_id}")
            return total_loss, 0, [], [], []

        encounter_list = list(label_vector_per_encounter.items())
        num_encounters = len(encounter_list)

        hazard_losses = []
        successor_losses = []
        adjacency_losses = []
        label_mlp_inputs = []

        code_embeddings = self.code_memory()

        for step_idx in range(num_encounters + 1):
            p_end = self.compute_hazard(h_hazard, step_idx + 1)
            is_last = (step_idx == num_encounters)
            target = torch.tensor(float(is_last), device=h_hazard.device)
            hazard_loss = 3.0 * F.binary_cross_entropy(p_end, target)

            hazard_losses.append(hazard_loss)
            total_loss += hazard_loss

            if step_idx >= num_encounters:
                break

            if step_idx == 0:
                label_emb = torch.zeros(self.encoder.latent_dim, device=h_struct.device)
            else:
                _, prev_label_vector = encounter_list[step_idx - 1]
                label_emb = self.label_embedding(prev_label_vector)

            z_patient = z_pool[graph_counter_id].squeeze()
            x_node = self.decoder_step_token + label_emb + z_patient

            _, h_hazard_new = self.hazard_gru(
                x_node.unsqueeze(0).unsqueeze(0),
                h_hazard.unsqueeze(0).unsqueeze(0)
            )
            h_hazard = self.hazard_gru_norm(h_hazard_new.squeeze(0).squeeze(0))

            _, h_struct_new = self.structure_gru(
                x_node.unsqueeze(0).unsqueeze(0),
                h_struct.unsqueeze(0).unsqueeze(0)
            )
            h_struct = self.structure_gru_norm(h_struct_new.squeeze(0).squeeze(0))

            label_mlp_inputs.append(h_struct.detach().clone())

            encounter_name, encounter_label_vector = encounter_list[step_idx]

            query = self.query_generator(h_struct)

            retrieval_loss = self.retrieval_loss_fn(
                query=query,
                code_embeddings=code_embeddings,
                target=encounter_label_vector
            )

            retrieval_loss = self.retrieval_weight * retrieval_loss

            if not torch.isnan(retrieval_loss):
                successor_losses.append(retrieval_loss)
                total_loss += retrieval_loss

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

            if graph_counter_id == 0 and step_idx < 5:
                num_positives = encounter_label_vector.sum().item()
                print(f"  Enc {step_idx} '{encounter_name}': {num_nodes} nodes, "
                      f"{pos_edges.shape[1]} edges, {num_positives} codes")
                print(f"    → Retrieval loss: {retrieval_loss.item():.4f}")

            if torch.isnan(h_hazard).any() or torch.isnan(h_struct).any():
                print(f"NaN in hidden states at step {step_idx}")
                return total_loss, 0, hazard_losses, successor_losses, adjacency_losses

        if graph_counter_id == 0 and len(label_mlp_inputs) > 1:
            import numpy as np
            stacked = torch.stack(label_mlp_inputs)
            per_dim_std = stacked.std(dim=0)
            active_varying = (per_dim_std > 1e-4).sum().item()
            total_dims = stacked.shape[1]

            cos_sims = []
            for i in range(len(label_mlp_inputs) - 1):
                cos = F.cosine_similarity(
                    label_mlp_inputs[i].unsqueeze(0),
                    label_mlp_inputs[i + 1].unsqueeze(0)
                ).item()
                cos_sims.append(cos)

            print(f"\n📐 LABEL_MLP INPUT DIVERSITY "
                  f"[Epoch {self.current_epoch} Step {self.current_step}] "
                  f"({len(label_mlp_inputs)} steps):")
            print(f"   dims varying (std>1e-4): {active_varying}/{total_dims}")
            print(f"   mean cos_sim: {np.mean(cos_sims):.4f}")

        if self.training and graph_counter_id == 0 and len(successor_losses) > 1:
            import numpy as np
            grads_per_step = []
            for s_loss in successor_losses:
                grad = torch.autograd.grad(
                    s_loss, self.query_generator.mlp[-1].weight,
                    retain_graph=True
                )[0]
                grads_per_step.append(grad.detach().clone())

            stacked_grads = torch.stack(grads_per_step)
            grad_sum = stacked_grads.sum(dim=0)
            grad_abs_sum = stacked_grads.abs().sum(dim=0)
            cancellation = grad_sum.abs() / (grad_abs_sum + 1e-8)

            print(f"⚔️  GRADIENT CANCELLATION ({len(successor_losses)} steps):")
            print(f"   survival ratio: {cancellation.mean():.4f}")
            print(f"   cancellation >50%: "
                  f"{(cancellation < 0.5).float().mean() * 100:.1f}%")

        if graph_counter_id == 0 and len(label_mlp_inputs) > 1:
            import numpy as np
            stacked = torch.stack(label_mlp_inputs)
            per_dim_std = stacked.std(dim=0)
            active_varying = (per_dim_std > 1e-4).sum().item()
            total_dims = stacked.shape[1]

            cos_sims = []
            for i in range(len(label_mlp_inputs) - 1):
                cos = F.cosine_similarity(
                    label_mlp_inputs[i].unsqueeze(0),
                    label_mlp_inputs[i + 1].unsqueeze(0)
                ).item()
                cos_sims.append(cos)

            print(f"\n📐 LABEL_MLP INPUT DIVERSITY "
                  f"[Epoch {self.current_epoch} Step {self.current_step}] "
                  f"({len(label_mlp_inputs)} steps):")
            print(f"   dims varying (std>1e-4): {active_varying}/{total_dims}")
            print(f"   mean cos_sim: {np.mean(cos_sims):.4f}")

        if graph_counter_id == 0:
            avg_hazard = (sum(hazard_losses) / len(hazard_losses)).item() if hazard_losses else 0.0
            avg_retrieval = (sum(successor_losses) / len(successor_losses)).item() if successor_losses else 0.0
            print(f"[DEBUG] encounters={num_encounters} | "
                  f"avg hazard={avg_hazard:.4f} | "
                  f"avg retrieval={avg_retrieval:.4f}")

        return total_loss, 0, hazard_losses, successor_losses, adjacency_losses


    def loss(self, data_batch, batch, labels, context, beta=0.005, lambda_feat=0.00, dataset=None, label_map=None):
        mu_q_pool, logstd_q_pool, mu_q_local, logstd_q_local = self.encoder(
            data_batch.x, data_batch.edge_index, data_batch, batch, context, dataset
        )

        embeddings_struct = self.get_embeddings(mu_q_pool, logstd_q_pool, mu_q_local, logstd_q_local)
        z_pool = embeddings_struct["z_pool"]
        z = embeddings_struct["z_local"]
        logvar_q_pool = embeddings_struct["logvar_q_pool"]

        batch_size, node_labels = self.get_training_labels(batch, label_map, data_batch, z_pool)

        total_loss = 0

        all_hazard_losses = []
        all_successor_losses = []
        all_adjacency_losses = []

        for graph_counter_id, graph_id in enumerate(data_batch.meta_id):
            label_vector_per_encounter = dataset.meta[graph_id.item()]["y_hat_batch_all_encs"]

            total_loss, avg_adjacency_loss, h_losses, s_losses, a_losses = \
                self.unroll_encounter_teacher_forcing(
                    z_pool, graph_counter_id, label_vector_per_encounter,
                    total_loss, data_batch, dataset
                )

            all_hazard_losses.extend(h_losses)
            all_successor_losses.extend(s_losses)
            all_adjacency_losses.extend(a_losses)

        if self.training and len(all_hazard_losses) > 0:
            hazard_loss_agg = torch.stack(all_hazard_losses).mean() if all_hazard_losses else torch.tensor(0.,
                                                                                                           device=z_pool.device)
            successor_loss_agg = torch.stack(all_successor_losses).mean() if all_successor_losses else torch.tensor(0.,
                                                                                                                    device=z_pool.device)
            adj_loss_agg = torch.stack(all_adjacency_losses).mean() if all_adjacency_losses else torch.tensor(0.,
                                                                                                              device=z_pool.device)

            kl_loss_temp = -0.5 * torch.sum(
                1 + logvar_q_pool - mu_q_pool.pow(2) - logvar_q_pool.exp()
            ) / batch_size

            kl_per_graph = kl_loss_temp.item()
            print(f"KL per graph: {kl_per_graph:.2f}")
            print(f"KL per latent dim: {kl_per_graph / self.encoder.latent_dim:.4f}")

            loss_terms = {
                "hazard": hazard_loss_agg,
                "successor": successor_loss_agg,
                "adjacency": adj_loss_agg,
                "kl": beta * kl_loss_temp
            }

            grad_norms = {}
            for name, L in loss_terms.items():
                if L.item() > 0:
                    grads = torch.autograd.grad(
                        L, [mu_q_pool, logstd_q_pool],
                        retain_graph=True, allow_unused=True
                    )
                    grad_norms[name] = sum(g.norm().item() for g in grads if g is not None)
                else:
                    grad_norms[name] = 0.0

            if self.current_step > 10 and self.current_step % 10 == 0:
                current_weights = {
                    "hazard": 3.0,
                    "successor": self.retrieval_weight,
                    "adjacency": 1.0,
                    "kl": max(beta, 1e-8)
                }

                grad_norms_unweighted = {
                    name: grad_norms[name] / current_weights[name]
                    for name in grad_norms
                }

                total_grad = sum(grad_norms_unweighted.values()) + 1e-8
                target_influence = total_grad / 4

                w_hazard_ec = target_influence / (grad_norms_unweighted["hazard"] + 1e-8)
                w_successor_ec = target_influence / (grad_norms_unweighted["successor"] + 1e-8)
                w_adjacency_ec = target_influence / (grad_norms_unweighted["adjacency"] + 1e-8)
                w_kl_ec = target_influence / (grad_norms_unweighted["kl"] + 1e-8)

                print("\n🎯 EQUAL CONTRIBUTION ANALYSIS:")
                print(f"Target influence: {target_influence:.2f}")
                print(f" hazard: EC={w_hazard_ec:.2f} (current={3.0:.1f})")
                print(f" successor: EC={w_successor_ec:.2f} (current={self.retrieval_weight:.1f})")
                print(f" adjacency: EC={w_adjacency_ec:.2f} (current={1.0:.1f})")
                print(f" kl (β): EC={w_kl_ec:.4f} (current={beta:.4f})")

            if self.gradient_tracking_enabled:
                self.gradient_influence_history["step"].append(self.current_step)
                self.gradient_influence_history["epoch"].append(self.current_epoch)
                self.gradient_influence_history["hazard_grad"].append(grad_norms.get("hazard", 0.0))
                self.gradient_influence_history["successor_grad"].append(grad_norms.get("successor", 0.0))
                self.gradient_influence_history["adjacency_grad"].append(grad_norms.get("adjacency", 0.0))
                self.gradient_influence_history["kl_grad"].append(grad_norms.get("kl", 0.0))
                self.gradient_influence_history["hazard_loss"].append(loss_terms["hazard"].item())
                self.gradient_influence_history["successor_loss"].append(loss_terms["successor"].item())
                self.gradient_influence_history["adjacency_loss"].append(loss_terms["adjacency"].item())
                self.gradient_influence_history["kl_loss"].append(loss_terms["kl"].item())
                self.gradient_influence_history["mu_norm"].append(mu_q_pool.norm().item())
                self.gradient_influence_history["logstd_mean"].append(logstd_q_pool.mean().item())
                self.gradient_influence_history["logstd_std"].append(logstd_q_pool.std().item())
                self.gradient_influence_history["beta"].append(beta)

            print("\n" + "=" * 60)
            print(f"POSTERIOR GRADIENT INFLUENCE [Epoch {self.current_epoch}, Step {self.current_step}]")
            print("=" * 60)

            for name in ["hazard", "successor", "adjacency", "kl"]:
                print(f"{name:12s}: grad_norm={grad_norms[name]:8.4f}  loss_value={loss_terms[name].item():8.4f}")


            if self.current_step % 20 == 0:
                successor_loss_agg.backward(retain_graph=True)

                final_layer = self.query_generator.mlp[-1]
                if final_layer.weight.grad is not None:
                    grad_per_dim = final_layer.weight.grad.norm(dim=0)
                    embedding_dim = grad_per_dim.shape[0]

                    threshold = 1e-6
                    active_dims = (grad_per_dim > threshold).sum().item()

                    print(f"\n📊 QUERY GRADIENT SPARSITY ({embedding_dim} dims):")
                    print(f"  Active dims > {threshold}: {active_dims}/{embedding_dim}")
                    print(f"  Mean grad (all):     {grad_per_dim.mean():.8f}")
                    print(f"  Mean grad (top 50):  {grad_per_dim.topk(min(50, embedding_dim))[0].mean():.8f}")

                    final_layer.weight.grad = None

            print("\nPosterior Statistics:")
            print(f"  mu_q_pool norm:     {mu_q_pool.norm().item():.4f}")
            print(f"  logstd_q_pool mean: {logstd_q_pool.mean().item():.4f}")
            print(f"  logstd_q_pool std:  {logstd_q_pool.std().item():.4f}")
            print(f"  beta (current):     {beta:.6f}")
            print("=" * 60 + "\n")

        kl_loss = -0.5 * torch.sum(
            1 + logvar_q_pool - mu_q_pool.pow(2) - logvar_q_pool.exp()
        ) / batch_size

        total_loss += beta * kl_loss

        self.current_step += 1

        feature_loss = total_loss
        recon_loss = avg_adjacency_loss if 'avg_adjacency_loss' in locals() else 0

        return total_loss, recon_loss, kl_loss, feature_loss


    @torch.no_grad()
    def predict_codes_retrieval(self, h_struct, k=15, threshold=0.5):
        query = self.query_generator(h_struct)
        indices, scores = self.code_memory.retrieve_topk(query, k=k, threshold=threshold)

        pred = torch.zeros(self.code_memory.num_codes, device=h_struct.device)
        pred[indices] = 1.0

        return pred



def build_retrieval_model(
        encoder, in_channels, latent_dim, classes, largest_encounter_size,
        id_to_label=None, embedding_dim=768, temperature=0.07, retrieval_weight=100.0
):
    return ConditionalVGAE_Retrieval(
        encoder=encoder, in_channels=in_channels, latent_dim=latent_dim,
        classes=classes, largest_encounter_size=largest_encounter_size,
        id_to_label=id_to_label, embedding_dim=embedding_dim,
        temperature=temperature, retrieval_weight=retrieval_weight
    )
