from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from src.nn_models.GVAE_paris_experi_loss_no_edge_clean import (
    ConditionalVGAE as _BaseConditionalVGAE,
)


class SequentialCodeSetEncoder(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        context_dim: int,
        hidden_dim: int = 256,
        heads: int = 4,
        num_labels: int | None = None,
        max_encounters: int = 200,
    ) -> None:
        super().__init__()
        del context_dim, hidden_dim, heads

        if num_labels is None or num_labels <= 0:
            raise ValueError("num_labels must be a positive integer")

        self.latent_dim = out_channels
        self.num_labels = num_labels

        self.successor_type_embedding = nn.Embedding(
            num_embeddings=num_labels,
            embedding_dim=in_channels,
        )

        self.code_set_projection = nn.Sequential(
            nn.Linear(num_labels, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(),
        )

        self.encounter_gru_encoder = nn.GRU(
            input_size=out_channels,
            hidden_size=out_channels,
            batch_first=True,
        )
        self.encounter_embedding = nn.Embedding(
            num_embeddings=max_encounters,
            embedding_dim=out_channels,
        )
        self.end_token = nn.Parameter(torch.randn(out_channels) * 0.01)

        self.global_bn = nn.BatchNorm1d(out_channels)
        self.readout_mu_encoder = nn.Sequential(
            nn.Linear(out_channels, 2 * out_channels),
            nn.ReLU(),
            nn.Linear(2 * out_channels, out_channels),
        )
        self.readout_logstd_encoder = nn.Sequential(
            nn.Linear(out_channels, 2 * out_channels),
            nn.ReLU(),
            nn.Linear(2 * out_channels, out_channels),
        )

    @staticmethod
    def _get_encounter_vectors(dataset: Any, graph_id: int) -> Mapping[Any, torch.Tensor]:
        try:
            encounter_vectors = dataset.meta[graph_id]["y_hat_batch_all_encs"]
        except (AttributeError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "SequentialCodeSetEncoder requires "
                "dataset.meta[graph_id]['y_hat_batch_all_encs']."
            ) from exc

        if not encounter_vectors:
            raise RuntimeError(f"Patient graph {graph_id} has no encounter code vectors")
        return encounter_vectors

    def _encode_patient(self, encounter_vectors: Mapping[Any, torch.Tensor], device: torch.device) -> torch.Tensor:
        encounter_embeds: list[torch.Tensor] = []
        encounter_index = 0

        for label_vector in encounter_vectors.values():
            label_vector = label_vector.to(device=device, dtype=torch.float32).reshape(-1)
            if label_vector.numel() != self.num_labels:
                raise ValueError(
                    f"Encounter vector has {label_vector.numel()} labels, "
                    f"expected {self.num_labels}."
                )

            encounter_input = self.code_set_projection(label_vector)

            position_index = encounter_index % self.encounter_embedding.num_embeddings
            position = self.encounter_embedding(
                torch.tensor([position_index], device=device, dtype=torch.long)
            )
            h0 = position.unsqueeze(0)

            _, h_encounter = self.encounter_gru_encoder(
                encounter_input.view(1, 1, -1),
                h0,
            )
            encounter_embeds.append(h_encounter.squeeze(0).squeeze(0))
            encounter_index += 1

        position_index = encounter_index % self.encounter_embedding.num_embeddings
        position = self.encounter_embedding(
            torch.tensor([position_index], device=device, dtype=torch.long)
        )
        _, h_end = self.encounter_gru_encoder(
            self.end_token.view(1, 1, -1),
            position.unsqueeze(0),
        )
        encounter_embeds.append(h_end.squeeze(0).squeeze(0))

        encounter_sequence = torch.stack(encounter_embeds, dim=0).unsqueeze(0)
        _, h_patient = self.encounter_gru_encoder(encounter_sequence)
        return h_patient.squeeze(0).squeeze(0)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        data: Any,
        batch: torch.Tensor,
        context: torch.Tensor | None,
        dataset: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del edge_index, batch, context

        if dataset is None:
            raise ValueError(
                "dataset must be passed to SequentialCodeSetEncoder so encounter "
                "code-set sequences can be retrieved."
            )
        if not hasattr(data, "meta_id"):
            raise ValueError("The PyG batch must contain meta_id values")

        patient_embeddings = []
        for graph_id_tensor in data.meta_id:
            graph_id = int(graph_id_tensor.item())
            encounter_vectors = self._get_encounter_vectors(dataset, graph_id)
            patient_embeddings.append(self._encode_patient(encounter_vectors, x.device))

        pooled = torch.stack(patient_embeddings, dim=0)
        pooled = self.global_bn(pooled)

        mu_pooled = self.readout_mu_encoder(pooled)
        logstd_pooled = self.readout_logstd_encoder(pooled)
        logstd_pooled = torch.clamp(logstd_pooled, min=-5, max=2)

        mu_local = x.new_zeros((x.size(0), self.latent_dim))
        logstd_local = x.new_zeros((x.size(0), self.latent_dim))

        return mu_pooled, logstd_pooled, mu_local, logstd_local


class ConditionalVGAE(_BaseConditionalVGAE):

    @torch.no_grad()
    def test_step(
        self,
        data: Any,
        context: torch.Tensor | None,
        lambda_prior: float = 0.1,
        dataset: Any | None = None,
    ) -> float:
        if dataset is None:
            raise ValueError("dataset is required for validation")

        self.eval()
        label_to_idx = {value: key for key, value in dataset.id_to_labels_map.items()}

        loss, _, _ = self.loss(
            data,
            data.batch,
            data.graph_label,
            context,
            beta=0.001,
            lambda_feat=lambda_prior,
            dataset=dataset,
            label_map=label_to_idx,
        )
        return float(loss.item())

