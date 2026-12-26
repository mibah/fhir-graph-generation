import torch
from torch_geometric.nn import GCNConv, VGAE, BatchNorm, global_add_pool, global_mean_pool
import networkx as nx
from torch import nn
import numpy as np
from torch_geometric.nn import GATConv
import torch.nn.functional as F



class EncounterAttentionPooling(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.Tanh(),
            nn.Linear(latent_dim // 2, 1)
        )
        self.transform = nn.Linear(latent_dim, latent_dim)

    def forward(self, node_embeddings):
        gates = self.gate(node_embeddings)
        alpha = torch.softmax(gates, dim=0)
        transformed = self.transform(node_embeddings)
        pooled = (alpha * transformed).sum(dim=0)
        return pooled


class FocalLoss(nn.Module):

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        alpha_weight = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_weight * focal_weight * bce_loss
        return focal_loss.mean()


class EdgeScorer(torch.nn.Module):

    def __init__(self, latent_dim, hidden_dim=256, in_channels=64):
        super().__init__()
        self.latent_dim = latent_dim
        input_dim = latent_dim + 2 * (latent_dim + in_channels)

        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, z_encounter, z_nodes, edges, sigmoid=False):
        num_edges = edges.shape[1]
        z_i = z_nodes[edges[0]]
        z_j = z_nodes[edges[1]]
        z_enc_expand = z_encounter.unsqueeze(0).expand(num_edges, -1)
        features = torch.cat([z_enc_expand, z_i, z_j], dim=-1)
        scores = self.mlp(features).squeeze(-1)

        if sigmoid:
            scores = torch.sigmoid(scores)
        return scores


class MLPDecoder(nn.Module):

    def __init__(self, latent_dim, hidden_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, z, edge_index, sigmoid=True):
        z_i = z[edge_index[0]]
        z_j = z[edge_index[1]]
        edge_feat = torch.cat([z_i, z_j], dim=1)
        score = self.mlp(edge_feat).squeeze(-1)
        return torch.sigmoid(score) if sigmoid else score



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
            nn.Linear(latent_dim * 2, hidden_dim),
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

    def forward(self, combined_input):
        query = self.mlp(combined_input)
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



class VariationalGCNEncoder(torch.nn.Module):
    def __init__(self, in_channels, out_channels, context_dim, hidden_dim=256, heads=4, num_labels=None):
        super().__init__()
        self.latent_dim = out_channels

        if num_labels is not None:
            self.successor_type_embedding = nn.Embedding(
                num_embeddings=num_labels,
                embedding_dim=in_channels
            )
        else:
            self.successor_type_embedding = None

        self.NODE_TYPE_ENCOUNTER = 0
        self.NODE_TYPE_END = 1

        self.gat1 = GATConv(in_channels, out_channels // heads, heads=heads, concat=True)
        self.bn1 = BatchNorm(out_channels)
        self.gat2 = GATConv(out_channels, out_channels // heads, heads=heads, concat=True)
        self.bn2 = BatchNorm(out_channels)
        self.conv_mu = GCNConv(out_channels, out_channels)
        self.conv_logstd = GCNConv(out_channels, out_channels)
        self.context_proj = torch.nn.Linear(context_dim, in_channels)
        self.global_bn = nn.BatchNorm1d(out_channels)

        self.readout_mu_encoder = torch.nn.Sequential(
            torch.nn.Linear(out_channels, 2 * out_channels),
            torch.nn.ReLU(),
            torch.nn.Linear(2 * out_channels, out_channels)
        )

        self.readout_logstd_encoder = torch.nn.Sequential(
            torch.nn.Linear(out_channels, 2 * out_channels),
            torch.nn.ReLU(),
            torch.nn.Linear(2 * out_channels, out_channels)
        )

        self.encounter_gru_encoder = nn.GRU(
            input_size=out_channels,
            hidden_size=out_channels,
            batch_first=True
        )

        self.encounter_embedding = nn.Embedding(
            num_embeddings=200,
            embedding_dim=out_channels
        )

        self.encounter_att_pool = EncounterAttentionPooling(out_channels)

    def encounter_pooling(self, meta_id, x, dataset):
        patient_embeds = []

        for graph_id in meta_id:
            encounter_to_nodes_idx = dataset.meta[graph_id.item()]["encounter_to_nodes_idx"]
            encounter_time_dict = dataset.meta[graph_id.item()]["encounter_time_dict"]
            encounter_order = [k for k, v in sorted(encounter_time_dict.items(), key=lambda x: x[1])]

            encounter_embeds = []
            enc_idx_over_time = 0

            for enc_key in encounter_order:
                node_idx_tuples = encounter_to_nodes_idx.get(enc_key, [])
                pooled_nodes = []

                for node_idx, enc_idx in node_idx_tuples:
                    node_emb = x[node_idx]
                    pooled_nodes.append(node_emb)

                if pooled_nodes:
                    node_stack = torch.stack(pooled_nodes, dim=0)
                    mv = self.encounter_att_pool(node_stack)
                    mv_input = mv.unsqueeze(0).unsqueeze(0)

                    enc_idx_wrapped = enc_idx_over_time % self.encounter_embedding.num_embeddings
                    xv = self.encounter_embedding(torch.tensor([enc_idx_wrapped], device=x.device))
                    h0 = xv.unsqueeze(0)

                    _, hv = self.encounter_gru_encoder(mv_input, h0)
                    encounter_embeds.append(hv.squeeze(0).squeeze(0))
                    enc_idx_over_time += 1

            data = dataset[graph_id.item()]
            y = data.y
            end_mask = (y == self.NODE_TYPE_END)

            if end_mask.any():
                end_idx = torch.nonzero(end_mask)[0].item()
                h_end = x[end_idx]
                mv_input = h_end.unsqueeze(0).unsqueeze(0)

                enc_idx_wrapped = enc_idx_over_time % self.encounter_embedding.num_embeddings
                xv = self.encounter_embedding(torch.tensor([enc_idx_wrapped], device=x.device))
                h0 = xv.unsqueeze(0)

                _, hv = self.encounter_gru_encoder(mv_input, h0)
                encounter_embeds.append(hv.squeeze(0).squeeze(0))

            encounter_seq = torch.stack(encounter_embeds).unsqueeze(0)
            _, h_last = self.encounter_gru_encoder(encounter_seq)
            graph_embed = h_last.squeeze(0).squeeze(0)
            patient_embeds.append(graph_embed)

        return torch.stack(patient_embeds, dim=0)

    def forward(self, x, edge_index, data, batch, context, dataset=None):
        if self.successor_type_embedding is not None and hasattr(data, 'y_hat'):
            indices = data.y_hat.squeeze(-1)
            indices = indices.clamp(min=0, max=self.successor_type_embedding.num_embeddings - 1)
            x = self.successor_type_embedding(indices)

        x = self.gat1(x, edge_index).relu()
        x = self.bn1(x)
        x = self.gat2(x, edge_index).relu()
        x = self.bn2(x)

        mu = self.conv_mu(x, edge_index)
        logstd = self.conv_logstd(x, edge_index)

        x_pooled = global_mean_pool(x, batch)

        if dataset is not None:
            x_pooled = self.encounter_pooling(data.meta_id, x, dataset)

        x_pooled = self.global_bn(x_pooled)

        mu_pooled = self.readout_mu_encoder(x_pooled)
        logstd_pooled = self.readout_logstd_encoder(x_pooled)

        mu_pooled = 10.0 * torch.tanh(mu_pooled / 10.0)
        logstd_pooled = torch.clamp(logstd_pooled, min=-5, max=2)

        return mu_pooled, logstd_pooled, mu, logstd



class ConditionalVGAE_SkipRetrieval(VGAE):

    def __init__(
            self,
            encoder,
            in_channels,
            latent_dim,
            classes,
            largest_encounter_size,
            embedding_dim: int = 768,
            temperature: float = 0.07,
            retrieval_weight: float = 100.0,
    ):
        decoder = MLPDecoder(latent_dim, hidden_dim=128)
        super().__init__(encoder, decoder=decoder)

        self.embedding_dim = embedding_dim
        self.retrieval_weight = retrieval_weight

        if hasattr(self.encoder, 'successor_type_embedding') and \
                self.encoder.successor_type_embedding is not None:
            self.successor_type_embedding = self.encoder.successor_type_embedding
        else:
            self.successor_type_embedding = nn.Embedding(
                num_embeddings=classes,
                embedding_dim=latent_dim // 4
            )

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

        self.focal_loss = FocalLoss(alpha=0.25, gamma=1.0)

        self.node_type_embedding = nn.Embedding(
            num_embeddings=2,
            embedding_dim=latent_dim
        )

        self.init_hazard_mlp = torch.nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim // 2),
            nn.LayerNorm(latent_dim // 2)
        )

        self.init_structure_mlp = torch.nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.ReLU(),
            nn.Linear(latent_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        for mlp in [self.init_hazard_mlp, self.init_structure_mlp]:
            for layer in mlp:
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.xavier_uniform_(layer.weight, gain=0.5)
                    torch.nn.init.constant_(layer.bias, 0)

        self.z_mlp = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, latent_dim * 2),
            torch.nn.ReLU(),
            torch.nn.Linear(latent_dim * 2, latent_dim)
        )

        self.node_embedding_generator = torch.nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim * 2, latent_dim)
        )

        self.node_type_mlp = torch.nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.LayerNorm(latent_dim // 2),
            nn.ReLU(),
            nn.Linear(latent_dim // 2, 2)
        )

        self.hazard_head = torch.nn.Sequential(
            torch.nn.Linear(latent_dim // 2 + 1, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1)
        )

        self.edge_scorer = EdgeScorer(latent_dim, hidden_dim=512, in_channels=in_channels)

        self.hazard_gru = nn.GRU(latent_dim, latent_dim // 2, batch_first=True)
        self.hazard_gru_norm = nn.LayerNorm(latent_dim // 2)

        self.structure_gru = nn.GRU(latent_dim, latent_dim, batch_first=True)
        self.structure_gru_norm = nn.LayerNorm(latent_dim)

        for name, param in self.hazard_gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param, gain=0.5)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param, gain=0.5)
            elif 'bias' in name:
                nn.init.constant_(param, 0)

        for name, param in self.structure_gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param, gain=0.5)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param, gain=0.5)
            elif 'bias' in name:
                nn.init.constant_(param, 0)

        self.dropout = nn.Dropout(0.1)
        self.decoder_step_token = nn.Parameter(torch.randn(latent_dim) * 0.01)

        self.label_embedding = nn.Sequential(
            nn.Linear(classes, latent_dim // 2),
            nn.LayerNorm(latent_dim // 2),
            nn.ReLU(),
            nn.Linear(latent_dim // 2, latent_dim)
        )

        for layer in self.label_embedding:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=0.3)
                nn.init.constant_(layer.bias, 0)

        self.z_augmented = True
        self.skip_connections = True
        self.skip_interval = 5
        self.skip_weight = 0.3

        self.gradient_influence_history = {
            "step": [], "epoch": [],
            "hazard_grad": [], "successor_grad": [], "adjacency_grad": [], "kl_grad": [],
            "hazard_loss": [], "successor_loss": [], "adjacency_loss": [], "kl_loss": [],
            "mu_norm": [], "logstd_mean": [], "logstd_std": [], "beta": []
        }
        self.gradient_tracking_enabled = True
        self.current_epoch = 0
        self.current_step = 0

        print(f"\n✓ Combined Skip+Retrieval VGAE initialized:")
        print(f"  Encoder: Skip connections (interval={self.skip_interval}, weight={self.skip_weight})")
        print(f"  Decoder: Retrieval-based (codes={classes}, embedding_dim={embedding_dim})")
        print(f"  Temperature: {temperature}, Retrieval Weight: {retrieval_weight}\n")

    def compute_hazard(self, h_hazard, t):
        t_norm = torch.tensor([t], device=h_hazard.device, dtype=h_hazard.dtype) / 50.0
        hazard_input = torch.cat([h_hazard, t_norm], dim=-1)
        logit = self.hazard_head(hazard_input)
        p_end = torch.sigmoid(logit.squeeze())
        return p_end

    def get_node_types_for_encounter(self, data, encounter_name, dataset):
        from src.utils.generation_utils import find_connected_nodes

        meta = dataset.meta[data.meta_id.item()]
        encounter_id_dict = meta["encounter_id_dict"]
        encounter_batch_id = encounter_id_dict[encounter_name]

        G = nx.Graph()
        G.add_edges_from(data.edge_index.t().tolist())

        connected_nodes = find_connected_nodes(G, encounter_batch_id)

        successor_nodes = [n for n in connected_nodes if n != encounter_batch_id]

        if len(successor_nodes) < 1:
            return torch.tensor([-1], dtype=torch.long, device=data.x.device)

        all_nodes = [encounter_batch_id] + successor_nodes

        node_types = []
        for node_id in all_nodes:
            if node_id == encounter_batch_id:
                node_types.append(-1)
            else:
                label_idx = data.y_hat[node_id].item()
                node_types.append(label_idx)

        return torch.tensor(node_types, dtype=torch.long, device=data.x.device)

    def get_true_adjacency_for_encounter(self, data, encounter_name, dataset):
        from src.utils.generation_utils import find_connected_nodes
        meta = dataset.meta[data.meta_id.item()]
        encounter_id_dict = meta["encounter_id_dict"]
        encounter_batch_id = encounter_id_dict[encounter_name]

        G = nx.Graph()
        G.add_edges_from(data.edge_index.t().tolist())

        connected_nodes = find_connected_nodes(G, encounter_batch_id)
        G_sub = G.subgraph(connected_nodes).copy()

        successor_nodes = [n for n in G_sub.nodes() if n != encounter_batch_id]

        if len(successor_nodes) < 1:
            empty_edges = torch.empty((2, 0), dtype=torch.long, device=data.x.device)
            return empty_edges, empty_edges, 0

        all_nodes = [encounter_batch_id] + successor_nodes
        node_to_idx = {nid: i for i, nid in enumerate(all_nodes)}
        num_total_nodes = len(all_nodes)

        pos_edge_list = []
        for u, v in G_sub.edges():
            i, j = node_to_idx[u], node_to_idx[v]
            if i < j:
                pos_edge_list.append([i, j])

        if not pos_edge_list:
            pos_edges = torch.empty((2, 0), dtype=torch.long, device=data.x.device)
            neg_edges = torch.empty((2, 0), dtype=torch.long, device=data.x.device)
            return pos_edges, neg_edges, num_total_nodes

        pos_edges = torch.tensor(pos_edge_list, dtype=torch.long, device=data.x.device).t()

        num_pos = pos_edges.shape[1]
        neg_edge_list = []

        edge_set = set()
        for i, j in pos_edge_list:
            edge_set.add((i, j))
            edge_set.add((j, i))

        max_attempts = num_pos * 20
        attempts = 0

        while len(neg_edge_list) < num_pos and attempts < max_attempts:
            i = torch.randint(0, num_total_nodes, (1,)).item()
            j = torch.randint(0, num_total_nodes, (1,)).item()

            if i != j:
                edge = (min(i, j), max(i, j))
                if edge not in edge_set:
                    neg_edge_list.append(list(edge))
                    edge_set.add(edge)

            attempts += 1

        if not neg_edge_list:
            neg_edges = torch.empty((2, 0), dtype=torch.long, device=data.x.device)
        else:
            neg_edges = torch.tensor(neg_edge_list, dtype=torch.long, device=data.x.device).t()

        return pos_edges, neg_edges, num_total_nodes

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

        z_patient = z_pool[graph_counter_id].squeeze()

        for step_idx in range(num_encounters + 1):
            if step_idx % self.skip_interval == 0 and step_idx > 0:
                h_struct = h_struct + self.skip_weight * z_patient
                if graph_counter_id == 0:
                    print(f"[SKIP] Step {step_idx}: z_patient re-injected into h_struct")

            p_end = self.compute_hazard(h_hazard, step_idx + 1)
            is_last = (step_idx == num_encounters)
            target = torch.tensor(float(is_last), device=h_hazard.device)
            hazard_weight = 3.0
            hazard_loss = hazard_weight * F.binary_cross_entropy(p_end, target)

            hazard_losses.append(hazard_loss)
            total_loss += hazard_loss

            if step_idx >= num_encounters:
                break

            if step_idx == 0:
                label_emb = torch.zeros(self.encoder.latent_dim, device=h_struct.device)
            else:
                prev_encounter_name, prev_label_vector = encounter_list[step_idx - 1]
                label_emb = self.label_embedding(prev_label_vector)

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

            combined = torch.cat([h_struct, z_patient], dim=-1)

            query = self.query_generator(combined)

            code_embeddings = self.code_memory()

            successor_loss = self.retrieval_loss_fn(query, code_embeddings, encounter_label_vector)
            successor_loss = self.retrieval_weight * successor_loss

            if torch.isnan(successor_loss):
                print(f"NaN in successor_loss at step {step_idx}")
                return total_loss, 0, hazard_losses, successor_losses, adjacency_losses

            successor_losses.append(successor_loss)
            total_loss += successor_loss

            data_single = data_batch[graph_counter_id]
            pos_edges, neg_edges, num_nodes = self.get_true_adjacency_for_encounter(
                data_single, encounter_name, dataset
            )

            if num_nodes > 1 and pos_edges.shape[1] > 0:
                z_encounter = self.z_mlp(h_struct)
                node_types_gt = self.get_node_types_for_encounter(data_single, encounter_name, dataset)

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
                            z_nodes.append(node_emb)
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

        return total_loss, 0, hazard_losses, successor_losses, adjacency_losses

    def get_training_labels(self, batch, label_map, data, z_pool):
        batch_size = batch.max().item() + 1
        if label_map is None:
            raise ValueError("label_map must be provided")

        output_dim = len(label_map)
        batch_labels = torch.zeros(batch_size, output_dim, dtype=torch.float, device=z_pool.device)

        for graph_id in range(batch_size):
            node_indices = (batch == graph_id).nonzero(as_tuple=True)[0]
            node_label_indices = data.y_hat_latest[node_indices]

            for idx in node_label_indices:
                if idx >= 0:
                    batch_labels[graph_id, idx] = 1.0

        return batch_size, batch_labels

    def get_embeddings(self, mu_q_pool, logstd_q_pool, mu_q_local, logstd_q_local):
        logvar_q_pool = 2 * logstd_q_pool
        z_pool = self.reparametrize(mu_q_pool, logstd_q_pool)

        logstd_q_local = torch.clamp(logstd_q_local, -10, 10)
        logvar_q_local = 2 * logstd_q_local
        z = self.reparametrize(mu_q_local, logstd_q_local)

        return {
            "z_pool": z_pool,
            "z_local": z,
            "logvar_q_local": logvar_q_local,
            "logvar_q_pool": logvar_q_pool
        }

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
                print(f" hazard:       EC={w_hazard_ec:.2f} (current={3.0:.1f})")
                print(f" successor:    EC={w_successor_ec:.2f} (current={self.retrieval_weight:.1f})")
                print(f" adjacency:    EC={w_adjacency_ec:.2f} (current={1.0:.1f})")
                print(f" kl (β):       EC={w_kl_ec:.4f} (current={beta:.4f})")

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
            print(f"GRADIENT INFLUENCE [Epoch {self.current_epoch}, Step {self.current_step}]")
            print("=" * 60)
            for name in ["hazard", "successor", "adjacency", "kl"]:
                print(f"{name:15s}: grad_norm={grad_norms[name]:8.4f}  loss_value={loss_terms[name].item():8.4f}")

            if self.current_step % 20 == 0:
                successor_loss_agg.backward(retain_graph=True)

                final_layer = self.query_generator.mlp[-1]
                if final_layer.weight.grad is not None:
                    grad_per_dim = final_layer.weight.grad.norm(dim=0)
                    embedding_dim = grad_per_dim.shape[0]

                    threshold = 1e-6
                    active_dims = (grad_per_dim > threshold).sum().item()

                    top_k = min(50, embedding_dim)

                    print(f"\n📊 QUERY GRADIENT SPARSITY ({embedding_dim} dims):")
                    print(f"  Active dims > {threshold}: {active_dims}/{embedding_dim}")
                    print(f"  Mean grad (all):     {grad_per_dim.mean():.8f}")
                    print(f"  Mean grad (top {top_k}):  {grad_per_dim.topk(top_k)[0].mean():.8f}")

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
    def predict_codes_retrieval(self, h_struct, z_patient, k=5, threshold=0.8):
        combined = torch.cat([h_struct, z_patient], dim=-1)
        query = self.query_generator(combined)
        indices, scores = self.code_memory.retrieve_topk(query, k=k, threshold=threshold)

        pred = torch.zeros(self.code_memory.num_codes, device=h_struct.device)
        pred[indices] = 1.0

        return pred

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def make_beta_schedule(self, n_iter, n_cycle=4, ratio=0.5, start=0.0, stop=0.1, mode="cyclic"):
        if mode == "cyclic":
            L = np.ones(n_iter) * stop
            period = n_iter / n_cycle
            step = (stop - start) / (period * ratio)

            for c in range(n_cycle):
                v, i = start, 0
                while v <= stop and (int(i + c * period) < n_iter):
                    L[int(i + c * period)] = v
                    v += step
                    i += 1
            return L

        elif mode == "linear":
            return np.linspace(start, stop, n_iter)

        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'cyclic' or 'linear'.")

    def train_step_pyg(self, optimizer, context, step_counter, batches, beta, lambda_prior, dataset, device):
        from src.utils.graph_utils import Supervised_utils
        graph_utils = Supervised_utils()

        label_to_idx = {v: k for k, v in dataset.id_to_labels_map.items()}

        for data in batches:
            data = data.to(device)
            if context is not None:
                context = context.to(device)

            self.train()
            optimizer.zero_grad()
            batch_readout_labels = data.batch
            graph_labels = data.graph_label

            loss, recon_loss, kl_loss, feature_loss = self.loss(
                data, batch_readout_labels, graph_labels, context, beta,
                lambda_prior, dataset=dataset, label_map=label_to_idx
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.5)
            optimizer.step()

            self.current_step += 1

        return loss.item(), recon_loss, kl_loss, feature_loss

    @torch.no_grad()
    def test_step(self, data, context, lambda_prior=0.1, dataset=None):
        self.eval()

        mu_q_pool, logstd_q_pool, mu_q, logstd_q = self.encoder(
            data.x, data.edge_index, data, data.batch, context, dataset
        )
        logvar_q = 2 * logstd_q
        logvar_q_pool = 2 * logstd_q_pool
        z = self.reparametrize(mu_q, logstd_q)
        auc, ap = self.test(z, data.pos_edge_label_index, data.neg_edge_label_index)

        print(data.pos_edge_label_index.shape)
        print(data.neg_edge_label_index.shape)

        all_labels = [label for labels_list in dataset.all_labels_per_type.values() for label in labels_list]
        unique_labels = set(all_labels)
        label_to_idx = {label: i for i, label in enumerate(unique_labels)}

        loss, recon_loss, kl_loss, feature_loss = self.loss(
            data, data.batch, data.graph_label, context, 0.001,
            lambda_prior, dataset=dataset, label_map=label_to_idx
        )

        return auc, ap, loss.item()

    def print_gradient_influence_summary(self):
        if not self.gradient_influence_history["step"]:
            print("No gradient influence data collected yet.")
            return

        print("\n" + "=" * 80)
        print("GRADIENT INFLUENCE SUMMARY (Training Statistics)")
        print("=" * 80)

        components = ["hazard", "successor", "adjacency", "kl"]

        print(f"\n{'Component':<15} {'Mean Grad':<12} {'Max Grad':<12} {'Min Grad':<12} {'Std Grad':<12}")
        print("-" * 80)

        for comp in components:
            grad_key = f"{comp}_grad"
            grads = np.array(self.gradient_influence_history[grad_key])

            if len(grads) > 0:
                print(f"{comp:<15} {grads.mean():<12.4f} {grads.max():<12.4f} "
                      f"{grads.min():<12.4f} {grads.std():<12.4f}")

        print("\n" + "-" * 80)
        print("Posterior Statistics Evolution:")
        print("-" * 80)

        mu_norms = np.array(self.gradient_influence_history["mu_norm"])
        logstd_means = np.array(self.gradient_influence_history["logstd_mean"])
        betas = np.array(self.gradient_influence_history["beta"])

        print(f"{'Metric':<20} {'Initial':<12} {'Final':<12} {'Mean':<12} {'Std':<12}")
        print("-" * 80)
        print(f"{'mu_norm':<20} {mu_norms[0]:<12.4f} {mu_norms[-1]:<12.4f} "
              f"{mu_norms.mean():<12.4f} {mu_norms.std():<12.4f}")
        print(f"{'logstd_mean':<20} {logstd_means[0]:<12.4f} {logstd_means[-1]:<12.4f} "
              f"{logstd_means.mean():<12.4f} {logstd_means.std():<12.4f}")
        print(f"{'beta':<20} {betas[0]:<12.6f} {betas[-1]:<12.6f} "
              f"{betas.mean():<12.6f} {betas.std():<12.6f}")

        print("\n" + "-" * 80)
        print("Dominance Analysis (Which loss shapes z most?):")
        print("-" * 80)

        mid_point = len(self.gradient_influence_history["step"]) // 2

        avg_grads = {}
        for comp in components:
            grad_key = f"{comp}_grad"
            grads = np.array(self.gradient_influence_history[grad_key][mid_point:])
            avg_grads[comp] = grads.mean() if len(grads) > 0 else 0.0

        sorted_comps = sorted(avg_grads.items(), key=lambda x: x[1], reverse=True)

        total_grad = sum(avg_grads.values())
        for comp, grad in sorted_comps:
            percentage = (grad / total_grad * 100) if total_grad > 0 else 0
            print(f"{comp:<15} avg_grad={grad:<12.4f}  ({percentage:>5.1f}% of total)")

        print("=" * 80 + "\n")

    def save_gradient_influence_history(self, filepath="gradient_influence_history.csv"):
        import csv

        if not self.gradient_influence_history["step"]:
            print("No gradient influence data to save.")
            return

        keys = list(self.gradient_influence_history.keys())

        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(keys)
            num_rows = len(self.gradient_influence_history["step"])
            for i in range(num_rows):
                row = [self.gradient_influence_history[key][i] for key in keys]
                writer.writerow(row)

        print(f"Gradient influence history saved to {filepath}")

    def plot_gradient_influence_evolution(self, save_path=None):
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available. Install with: pip install matplotlib")
            return

        if not self.gradient_influence_history["step"]:
            print("No gradient influence data to plot.")
            return

        steps = np.array(self.gradient_influence_history["step"])

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Gradient Influence Evolution During Training', fontsize=16)

        ax1 = axes[0, 0]
        ax1.plot(steps, self.gradient_influence_history["hazard_grad"], label='Hazard', alpha=0.7)
        ax1.plot(steps, self.gradient_influence_history["successor_grad"], label='Successor', alpha=0.7)
        ax1.plot(steps, self.gradient_influence_history["adjacency_grad"], label='Adjacency', alpha=0.7)
        ax1.plot(steps, self.gradient_influence_history["kl_grad"], label='KL', alpha=0.7)
        ax1.set_xlabel('Training Step')
        ax1.set_ylabel('Gradient Norm')
        ax1.set_title('Gradient Influence on Posterior')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2 = axes[0, 1]
        ax2.plot(steps, self.gradient_influence_history["hazard_loss"], label='Hazard', alpha=0.7)
        ax2.plot(steps, self.gradient_influence_history["successor_loss"], label='Successor', alpha=0.7)
        ax2.plot(steps, self.gradient_influence_history["adjacency_loss"], label='Adjacency', alpha=0.7)
        ax2.plot(steps, self.gradient_influence_history["kl_loss"], label='KL', alpha=0.7)
        ax2.set_xlabel('Training Step')
        ax2.set_ylabel('Loss Value')
        ax2.set_title('Loss Components Evolution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        ax3 = axes[1, 0]
        ax3_twin = ax3.twinx()

        ax3.plot(steps, self.gradient_influence_history["mu_norm"],
                 label='mu norm', color='blue', alpha=0.7)
        ax3_twin.plot(steps, self.gradient_influence_history["logstd_mean"],
                      label='logstd mean', color='red', alpha=0.7)

        ax3.set_xlabel('Training Step')
        ax3.set_ylabel('mu_norm', color='blue')
        ax3_twin.set_ylabel('logstd_mean', color='red')
        ax3.set_title('Posterior Statistics')
        ax3.grid(True, alpha=0.3)
        ax3.tick_params(axis='y', labelcolor='blue')
        ax3_twin.tick_params(axis='y', labelcolor='red')

        ax4 = axes[1, 1]
        ax4_twin = ax4.twinx()

        ax4.plot(steps, self.gradient_influence_history["beta"],
                 label='Beta', color='purple', alpha=0.7, linewidth=2)
        ax4.set_ylabel('Beta', color='purple')
        ax4.tick_params(axis='y', labelcolor='purple')

        hazard_grads = np.array(self.gradient_influence_history["hazard_grad"])
        successor_grads = np.array(self.gradient_influence_history["successor_grad"])
        adj_grads = np.array(self.gradient_influence_history["adjacency_grad"])

        total_grads = hazard_grads + successor_grads + adj_grads + 1e-8

        ax4_twin.plot(steps, successor_grads / total_grads,
                      label='Successor %', alpha=0.7, linestyle='--')
        ax4_twin.plot(steps, adj_grads / total_grads,
                      label='Adjacency %', alpha=0.7, linestyle='--')
        ax4_twin.plot(steps, hazard_grads / total_grads,
                      label='Hazard %', alpha=0.7, linestyle='--')

        ax4.set_xlabel('Training Step')
        ax4_twin.set_ylabel('Relative Influence')
        ax4.set_title('Beta Schedule & Relative Gradient Influence')
        ax4_twin.legend(loc='upper right')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        else:
            plt.show()



def build_combined_model(
        encoder,
        in_channels,
        latent_dim,
        classes,
        largest_encounter_size,
        embedding_dim=768,
        temperature=0.07,
        retrieval_weight=100.0
):
    return ConditionalVGAE_SkipRetrieval(
        encoder=encoder,
        in_channels=in_channels,
        latent_dim=latent_dim,
        classes=classes,
        largest_encounter_size=largest_encounter_size,
        embedding_dim=embedding_dim,
        temperature=temperature,
        retrieval_weight=retrieval_weight
    )
