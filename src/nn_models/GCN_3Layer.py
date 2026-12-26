from sklearn.manifold import TSNE
from torch_geometric.nn import GCNConv, BatchNorm, global_add_pool
import torch
from torch.nn import Linear
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
import time

from src.utils.graph_utils import Supervised_utils


class GCN(torch.nn.Module):
    def __init__(self, hidden_channels, num_features, num_classes, config, context_dimensions=0):
        super().__init__()
        torch.manual_seed(1234)

        if context_dimensions != 0:
            self.context_vector = True
        else:
            self.context_vector = False

        self.conv1 = GCNConv(num_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.config = config

    def reset_parameters(self):
        layers = [self.conv1, self.conv2, self.conv3]
        for conv in layers:
            torch.nn.init.xavier_uniform_(conv.lin.weight)
            if conv.lin.bias is not None:
                torch.nn.init.zeros_(conv.lin.bias)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = h.tanh()
        h = self.conv2(h, edge_index)
        h = h.tanh()
        h = self.conv3(h, edge_index)
        h = h.tanh()
        return h

    def test(self, model, data):
        model.eval()
        out = model(data.x, data.edge_index)

        pred = out.argmax(dim=1)
        test_correct = pred[data.test_mask] == data.y[data.test_mask]
        test_acc = int(test_correct.sum()) / int(data.test_mask.sum())
        print(f'Test Accuracy: {test_acc:.4f}')
        return test_acc

    def train_and_evaluate(self, data, model, optimizer_gcn, criterion_gcn, epochs_p):
        for epoch in range(1, epochs_p):
            loss = self.train_step(data, model, optimizer_gcn, criterion_gcn)
            print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
            self.writer.add_scalar('Loss', loss, epoch)

    def train_step(self, data, model, optimizer, criterion):
        model.train()

        optimizer.zero_grad()

        out = model(data.x, data.edge_index)

        loss = criterion(out[data.train_mask],
                         data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        return loss

    def log_model(self, model, data):
        self.writer.add_graph(model, (data.x, data.edge_index))

    def run_model_pipeline(self, data):
        model = self
        criterion_mlp = torch.nn.CrossEntropyLoss()
        optimizer_mlp = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate,
                                         weight_decay=self.config.weight_decay)

        model.train_and_evaluate(data, model, optimizer_mlp, criterion_mlp, self.config.epochs)

        test_acc = model.test(model, data)
        print(f'Test Accuracy: {test_acc:.4f}')

        model.log_model(model, data)

        model.eval()
        out_gcn = model(data.x, data.edge_index)
        self.visualize(out_gcn, color=data.y)

    def visualize(self, h, color):
        z = TSNE(n_components=2).fit_transform(h.detach().cpu().numpy())

        plt.figure(figsize=(10,10))
        plt.xticks([])
        plt.yticks([])

        plt.scatter(z[:, 0], z[:, 1], s=70, c=color, cmap="Set2")
        plt.show()

class GCN_Trainer(GCN):
    def __init__(self, hidden_channels, num_features, num_classes, config, task="classification", context_dimensions=0):
        super(GCN_Trainer, self).__init__(hidden_channels, num_features, num_classes, config, context_dimensions=context_dimensions)


        self.task = task
        if task == "classification" or self.task == "node_classification":
            self.classification_head = torch.nn.Linear(hidden_channels, num_classes)
        elif task == "regression":
            self.regression_head = torch.nn.Linear(hidden_channels, num_features)
        elif task == "both":
            self.classification_head = torch.nn.Linear(hidden_channels, num_classes)
            self.regression_head = torch.nn.Linear(hidden_channels, num_features)
        if task == "graph":
                self.classification_head = torch.nn.Linear(hidden_channels+context_dimensions, num_classes)
                self.batch_norm1 = BatchNorm(hidden_channels)


    def forward(self, x, edge_index, batch=None, context_features=None, return_embeddings=False):
        x = super().forward(x, edge_index)
        if self.task == "classification" or self.task == "node_classification":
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
                    if return_embeddings == True:
                        return x

            x_classification = self.classification_head(x)
            return F.log_softmax(x_classification, dim=1)

    def step_graph(self, data, model, optimizer, batch_container, batch, epoch, times, evaluator, batches, test_batches, val_batches):
        graph_utils = Supervised_utils()
        start = time.time()

        total_loss = 0
        for batch_idx in batches:
            batch = batches[batch_idx]
            data = batch["data"]
            labels = batch["graph_labels"]
            batch_readout_labels = graph_utils.get_readout_mapping(batch)


            context_features = batch["context_features"]["context_features"]

            out = model(data.x, data.edge_index, torch.tensor(batch_readout_labels), context_features)
            loss = F.nll_loss(out, labels.long())

            total_loss = total_loss + loss
            loss.backward()
            optimizer.step()

            print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
            times.append(time.time() - start)
            print(f"Median time per epoch: {torch.tensor(times).median():.4f}s")


        total_loss = total_loss/len(batches)
        train_acc = evaluator.test_extrinsic_hom(model, batches, self.task, loss=total_loss, test_type="train")
        test_acc = evaluator.test_extrinsic_hom(model, test_batches, self.task, loss=total_loss, test_type="test")
        if val_batches != None:
            val_acc = evaluator.test_extrinsic_hom(model=model, loader=val_batches, task=self.task, loss=total_loss,
                                                test_type="val")
        times.append(time.time() - start)
        return 1

    def step_classification(self, data, model, optimizer, batch_container, batch, epoch, times, evaluator):
        start = time.time()
        y = data.y.long()
        x = model(data.x, data.edge_index)
        loss = F.cross_entropy(x[data.train_mask], y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)

        batch_container.save_results(batch, out)

        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
        times.append(time.time() - start)
        print(f"Median time per epoch: {torch.tensor(times).median():.4f}s")

        evaluator.run_extrinsic_test(epoch, loss, model, data, task=self.task)
        times.append(time.time() - start)
        return batch_container


    def step_node_classification(self, data, model, optimizer, batch_container, batch, epoch, times, evaluator):
        start = time.time()
        patient_labels = batch['patient_node_labels']

        y = patient_labels.long()
        x = model(data.x, data.edge_index)
        loss = F.cross_entropy(x[data.train_mask], y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)

        batch_container.save_results(batch, out)

        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
        times.append(time.time() - start)
        print(f"Median time per epoch: {torch.tensor(times).median():.4f}s")

        evaluator.run_extrinsic_test(epoch, loss, model, data, task=self.task, batch=batch)
        times.append(time.time() - start)
        return batch_container

    def step_multitask(self, time, data, model, optimizer, batch_container, batch, epoch, times, evaluator):
        start = time.time()
        y = data.y.long()
        out_classification, out_reconstruction = model(data.x, data.edge_index)
        node_embeddings_as_signals = batch["node_embeddings_as_signals"]

        classification_loss = F.cross_entropy(out_classification[data.train_mask], y[data.train_mask])
        reconstruction_loss = F.mse_loss(out_reconstruction, node_embeddings_as_signals)
        loss = classification_loss + reconstruction_loss

        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)

        batch_container.save_results(batch, out)

        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
        times.append(time.time() - start)
        print(f"Median time per epoch: {torch.tensor(times).median():.4f}s")

        evaluator.run_extrinsic_test(epoch, loss, model, data, self.task, batch)
        times.append(time.time() - start)
        return batch_container

    def step_reconstruction(self, time, data, model, optimizer, batch_container, batch, epoch, times, evaluator):
        start = time.time()
        node_embeddings_as_signals = batch["node_embeddings_as_signals"]

        out_reconstruction = model(data.x, data.edge_index)
        reconstruction_loss = F.mse_loss(out_reconstruction[data.train_mask], node_embeddings_as_signals[data.train_mask])
        loss = reconstruction_loss

        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)

        batch_container.save_results(batch, out)

        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
        times.append(time.time() - start)
        print(f"Median time per epoch: {torch.tensor(times).median():.4f}s")

        evaluator.run_extrinsic_test(epoch, loss, model, data, self.task, batch)
        times.append(time.time() - start)
        return batch_container


    def step(self, time, data, model, optimizer, batch_container, batch, epoch, times, evaluator, batches=None, test_batches=None, val_batches=None):
        if self.task == "classification":
            return self.step_classification(data, model, optimizer, batch_container, batch, epoch, times, evaluator)
        elif self.task == "node_classification":
            return self.step_node_classification(data, model, optimizer, batch_container, batch, epoch, times, evaluator)
        elif self.task == "regression":
            return self.step_reconstruction(time, data, model, optimizer, batch_container, batch, epoch, times, evaluator)
        elif self.task == "both":
            return self.step_multitask(time, data, model, optimizer, batch_container, batch, epoch, times, evaluator)
        elif self.task == "graph":
            return self.step_graph(data, model, optimizer, batch_container, batch, epoch, times, evaluator, batches, test_batches, val_batches)
