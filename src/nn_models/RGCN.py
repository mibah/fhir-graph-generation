import torch
from torch_geometric.nn import RGCNConv, global_add_pool, BatchNorm
import torch.nn.functional as F

from src.utils.graph_utils import Supervised_utils


class RGCN(torch.nn.Module):
    def __init__(self, num_classes, num_relations, num_nodes, hidden_channels, num_features, task="classification", context_dimensions=0):
        super(RGCN, self).__init__()

        if context_dimensions != 0:
            self.context_vector = True
        else:
            self.context_vector = False

        self.num_classes = num_classes
        self.num_relations = num_relations

        self.conv1 = RGCNConv(in_channels=num_features,
                              out_channels=hidden_channels,
                              num_relations=num_relations,
                              num_bases=10)
        self.conv2 = RGCNConv(in_channels=hidden_channels,
                              out_channels=hidden_channels,
                              num_relations=num_relations,
                              num_bases=10)

        self.task = task

    def forward(self, edge_index, edge_type):
        x = F.relu(self.conv1(None, edge_index, edge_type))
        x = F.relu(self.conv2(x, edge_index, edge_type))
        return x

class RGCN_Trainer(RGCN):
    def __init__(self, num_classes, num_relations, num_nodes, hidden_channels, num_features, task="classification", context_dimensions=0):
        super(RGCN_Trainer, self).__init__(num_classes, num_relations, num_nodes, hidden_channels, num_features, task="classification", context_dimensions=context_dimensions)

        self.task = task
        if task == "classification":
            self.classification_head = torch.nn.Linear(hidden_channels, num_classes)
        elif task == "regression":
            self.regression_head = torch.nn.Linear(hidden_channels, num_features)
        elif task == "both":
            self.classification_head = torch.nn.Linear(hidden_channels, num_classes)
            self.regression_head = torch.nn.Linear(hidden_channels, num_features)
        if task == "graph":
                self.classification_head = torch.nn.Linear(hidden_channels+context_dimensions, num_classes)
                self.batch_norm1 = BatchNorm(hidden_channels)

    def forward(self, edge_index, edge_type, batch=None, context_features=None):
        x = super().forward(edge_index, edge_type)
        if self.task == "classification":
            x_classification = self.classification_head(x)
            return F.log_softmax(x_classification, dim=1)
        elif self.task == "regression":
            x_regression = self.regression_head(x)
            return x_regression
        elif self.task == "both":
            x_classification = self.classification_head(x)
            x_regression = self.regression_head(x)
            return F.log_softmax(x_classification, dim=1), x_regression
        elif self.task == "graph":
            x = global_add_pool(x, batch)
            x = F.relu(self.batch_norm1(x))


            if context_features is not None:
                if self.context_vector is True:
                    x = torch.cat((x, context_features), dim=1)
            x_classification = self.classification_head(x)
            return F.log_softmax(x_classification, dim=1)

    def step_classification(self, data, model, optimizer, batch_container, batch, batches, epoch, nodes, evaluator):
        graph_utils = Supervised_utils()

        for batch_idx in batches:
            node_patient_labels_flat, patient_reference_to_label = (graph_utils.get_patient_labels
                                                                    (nodes, batches))

            node_patient_labels_flat_sequential = graph_utils.cast_patient_indexes_to_sequential(
                node_patient_labels_flat)

            model.train()
            optimizer.zero_grad()
            labels_debug = data.y.long()
            out = model(data.edge_index, data.edge_type)
            loss = F.cross_entropy(out[data.train_mask], labels_debug[data.train_mask])
            loss.backward()
            optimizer.step()

            print(f'Epoch {epoch}, Loss: {loss.item():.4f}')

            model.eval()
            with torch.no_grad():
                out = model(data.edge_index, data.edge_type)

            patient_to_sequential_mapping = graph_utils.reverse_patient_indexes(node_patient_labels_flat_sequential,
                                                                                     node_patient_labels_flat)
            batch_container.collect_batch_results(out, patient_reference_to_label, patient_to_sequential_mapping, data)
            print("finished")

            evaluator.run_extrinsic_test(epoch, loss, model, data, self.task, batch)
            return batch_container
    def step_graph(self, data, model, optimizer, batch_container, batch, batches, epoch, nodes, evaluator):
        graph_utils = Supervised_utils()

        global_loss = 0

        for batch_idx in batches:
            batch = batches[batch_idx]
            data = batch["data"]
            labels = batch["graph_labels"]
            batch_raw = batch["raw"]
            nodes = batch_raw["nodes"]

            batch_readout_labels = graph_utils.get_readout_mapping(batch)

            node_patient_labels_flat, patient_reference_to_label = (graph_utils.get_patient_labels
                                                                    (nodes, batches))

            node_patient_labels_flat_sequential = graph_utils.cast_patient_indexes_to_sequential(
                node_patient_labels_flat)

            model.train()
            optimizer.zero_grad()

            context_features = batch["context_features"]["context_features"]

            x = model(data.edge_index, data.edge_type, torch.tensor(batch_readout_labels), context_features)
            loss = F.nll_loss(x[data.train_mask], labels[data.train_mask].long())
            global_loss = global_loss+loss
            loss.backward()
            optimizer.step()

            print(f'Epoch {epoch}, Loss: {loss.item():.4f}')


            patient_to_sequential_mapping = graph_utils.reverse_patient_indexes(node_patient_labels_flat_sequential,
                                                                                     node_patient_labels_flat)
            print("finished")


        model.eval()
        print("train")
        train_acc = evaluator.test_extrinsic_hom(model, batches, test_type="train", rgcn_train=True, loss=global_loss)
        print("test")
        test_acc = evaluator.test_extrinsic_hom(model, batches, test_type="test", rgcn_train=False, loss=global_loss)
        return batch_container

    def step_multitask(self, data, model, optimizer, batch_container, batch, batches, epoch, nodes, evaluator):
        graph_utils = Supervised_utils()
        node_embeddings_as_signals = batch["node_embeddings_as_signals"]

        for batch_idx in batches:
            node_patient_labels_flat, patient_reference_to_label = (graph_utils.get_patient_labels
                                                                    (nodes, batches))

            node_patient_labels_flat_sequential = graph_utils.cast_patient_indexes_to_sequential(
                node_patient_labels_flat)

            model.train()
            optimizer.zero_grad()

            out_classification, out_reconstruction = model(data.edge_index, data.edge_type)
            reconstruction_loss = F.mse_loss(out_reconstruction[data.train_mask],
                                             node_embeddings_as_signals[data.train_mask])

            labels_debug = data.y.long()
            classification_loss = F.cross_entropy(out_classification[data.train_mask], labels_debug[data.train_mask])

            loss = reconstruction_loss + classification_loss
            loss.backward()
            optimizer.step()

            print(f'Epoch {epoch}, Loss: {loss.item():.4f}')

            model.eval()
            with torch.no_grad():
                out = model(data.edge_index, data.edge_type)

            patient_to_sequential_mapping = graph_utils.reverse_patient_indexes(node_patient_labels_flat_sequential,
                                                                                node_patient_labels_flat)
            batch_container.collect_batch_results(out, patient_reference_to_label, patient_to_sequential_mapping, data)
            print("finished")

            evaluator.run_extrinsic_test(epoch, loss, model, data, self.task, batch)
            return batch_container

    def step_reconstruction(self, data, model, optimizer, batch_container, batch, batches, epoch, nodes, evaluator):
        graph_utils = Supervised_utils()
        node_embeddings_as_signals = batch["node_embeddings_as_signals"]

        for batch_idx in batches:
            node_patient_labels_flat, patient_reference_to_label = (graph_utils.get_patient_labels
                                                                    (nodes, batches))

            node_patient_labels_flat_sequential = graph_utils.cast_patient_indexes_to_sequential(
                node_patient_labels_flat)

            model.train()
            optimizer.zero_grad()

            out_reconstruction = model(data.edge_index, data.edge_type)
            reconstruction_loss = F.mse_loss(out_reconstruction[data.train_mask],
                                             node_embeddings_as_signals[data.train_mask])
            loss = reconstruction_loss

            loss.backward()
            optimizer.step()

            print(f'Epoch {epoch}, Loss: {loss.item():.4f}')

            model.eval()
            with torch.no_grad():
                out = model(data.edge_index, data.edge_type)

            patient_to_sequential_mapping = graph_utils.reverse_patient_indexes(node_patient_labels_flat_sequential,
                                                                                node_patient_labels_flat)
            batch_container.collect_batch_results(out, patient_reference_to_label, patient_to_sequential_mapping, data)
            print("finished")

            evaluator.run_extrinsic_test(epoch, loss, model, data, self.task, batch)
            return batch_container

    def step(self, time, data, model, optimizer, batch_container, batch, epoch, times, evaluator):
        if self.task == "classification":
            return self.step_classification(time, data, model, optimizer, batch_container, batch, epoch, times, evaluator)
        elif self.task == "regression":
            return self.step_reconstruction(time, data, model, optimizer, batch_container, batch, epoch, times, evaluator)
        elif self.task == "both":
            return self.step_multitask(time, data, model, optimizer, batch_container, batch, epoch, times, evaluator)
        elif self.task == "graph":
            return self.step_graph(time, data, model, optimizer, batch_container, batch, epoch, times, evaluator)
