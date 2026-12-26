import torch
from torch_geometric.nn import HeteroConv, SAGEConv, global_add_pool

from src.utils.graph_utils import Supervised_utils


class Probing_Classifier(torch.nn.Module):
    def __init__(self, embedding_dim, num_classes):
        super().__init__()
        self.fc1 = torch.nn.Linear(embedding_dim, 128)
        self.fc2 = torch.nn.Linear(128, num_classes)

    def forward(self, x, batch):
        x = torch.relu(self.fc1(x))
        x = torch.log_softmax(self.fc2(x), dim=1)
        x = global_add_pool(x, batch)
        return x

    def step(self, batches, test_batches, optimizer_probing_model, model, criterion_probing_model, epoch, evaluator):
        graph_utils = Supervised_utils()
        total_loss = 0
        for batch_iterator, batch_idx in enumerate(batches):
            batch = batches[batch_idx]
            patient_node_mapping = batch["node_patient_mapping"]
            data = batch["data"]
            batch_raw = batch["raw"]
            nodes = batch_raw["nodes"]
            node_labels_flat, node_type_to_label, _ = graph_utils.get_node_labels(nodes)
            node_embeddings_as_signals = batch["node_embeddings_as_signals"]
            y = batch["graph_labels"]

            self.train()
            optimizer_probing_model.zero_grad()

            batch_readout_labels = torch.tensor(graph_utils.get_readout_mapping(batch))

            model.eval()
            with torch.no_grad():
                if getattr(data, 'x_dict', None) is not None:
                    out = model(data.x_dict, data.edge_index_dict, batch_readout_labels, return_embeddings=True)
                else:
                    out = model(data.x, data.edge_index)
            if isinstance(out, tuple):
                out = out[1]

            predictions = self.forward(out, batch_readout_labels)

            loss_probing_model = criterion_probing_model(predictions, y.long())
            loss_probing_model.backward()
            optimizer_probing_model.step()
            print(f"Epoch {epoch+1}, Loss: {loss_probing_model:.4f}")
            total_loss += loss_probing_model

        if getattr(data, 'x_dict', None) is not None:
            test_acc, _ = evaluator.test_hetero_prober(model, test_batches, self)
        else:
            train_acc, _ = evaluator.test_homo_prober(model, batches, self)


