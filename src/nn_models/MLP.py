import torch
from torch.nn import Linear
import torch.nn.functional as F
import time

from torch_geometric.nn import BatchNorm, global_add_pool

from src.utils.graph_utils import Supervised_utils


class MLP(torch.nn.Module):
    def __init__(self, hidden_channels, num_features, num_classes, config, task="classification", context_dimensions=0):
        super().__init__()

        if context_dimensions != 0:
            self.context_vector = True
        else:
            self.context_vector = False

        torch.manual_seed(12345)
        self.lin1 = Linear(num_features, hidden_channels)
        self.lin2 = Linear(hidden_channels, num_classes)
        self.config = config

        self.task = task
        if task == "classification":
            self.classification_head = torch.nn.Linear(hidden_channels, num_classes)
        elif task == "regression":
            self.regression_head = torch.nn.Linear(hidden_channels, num_features)
        elif task == "both":
            self.classification_head = torch.nn.Linear(hidden_channels, num_classes)
            self.regression_head = torch.nn.Linear(hidden_channels, num_features)
        elif task == "graph":
            self.classification_head = torch.nn.Linear(hidden_channels+context_dimensions, num_classes)
            self.batch_norm1 = BatchNorm(hidden_channels)


    def forward(self, x, batch=None, context_features=None, return_embeddings=False):
        x = self.lin1(x)
        x = x.relu()
        x = F.dropout(x, p=0.5, training=self.training)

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
        if self.task == "graph":
            x = global_add_pool(x, batch)
            x = F.relu(self.batch_norm1(x))

            if context_features is not None:
                if self.context_vector is True:
                    x = torch.cat((x, context_features), dim=1)
                    if return_embeddings == True:
                        return x

            x_classification = self.classification_head(x)
            return F.log_softmax(x_classification, dim=1)

    def test(self, model, data):
        model.eval()
        out = model(data.x)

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

        out = model(data.x)

        loss = criterion(out[data.train_mask],
                         data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        return loss

    def log_model(self, model, data):
        self.writer.add_graph(model, data.x)

    def run_model_pipeline(self, data):
        model = self
        criterion_mlp = torch.nn.CrossEntropyLoss()
        optimizer_mlp = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate,
                                         weight_decay=self.config.weight_decay)

        model.train_and_evaluate(data, model, optimizer_mlp, criterion_mlp, self.config.epochs)

        test_acc = model.test(model, data)
        print(f'Test Accuracy: {test_acc:.4f}')

        model.log_model(model, data)

    def step_classification(self, data, model, optimizer, batch_container, batch, epoch, times, evaluator):
        start = time.time()
        y = data.y.long()
        x = model(data.x)
        loss = F.cross_entropy(x[data.train_mask], y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(data.x)

        batch_container.save_results(batch, out)

        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
        times.append(time.time() - start)
        print(f"Median time per epoch: {torch.tensor(times).median():.4f}s")

        evaluator.run_extrinsic_test(epoch, loss, model, data, task=self.task)
        times.append(time.time() - start)
        return batch_container, times

    def step_graph(self, data, model, optimizer, batch_container, batch, epoch, times, evaluator, batches=None, test_batches=None, val_batches=None):
        start = time.time()
        total_loss = 0
        for batch_idx in batches:
            batch = batches[batch_idx]
            data = batch["data"]
            graph_utils = Supervised_utils()
            labels = batch["graph_labels"]
            batch_readout_labels = graph_utils.get_readout_mapping(batch)
            context_features = batch["context_features"]["context_features"]


            out = model(data.x, torch.tensor(batch_readout_labels), context_features)

            loss = F.nll_loss(out, labels.long())
            total_loss = total_loss + loss
            loss.backward()
            optimizer.step()


            batch_container.save_results(batch, out)

        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
        times.append(time.time() - start)
        print(f"Median time per epoch: {torch.tensor(times).median():.4f}s")

        model.eval()
        total_loss = total_loss / len(batches)

        train_acc = evaluator.test_extrinsic_hom(model, batches, task=self.task, test_type="train", loss=total_loss)
        test_acc = evaluator.test_extrinsic_hom(model, val_batches, task=self.task, test_type="val", loss=total_loss)
        test_acc = evaluator.test_extrinsic_hom(model, test_batches, task=self.task, test_type="test", loss=total_loss)
        times.append(time.time() - start)
        return batch_container, times


    def step_reconstruction(self, data, model, optimizer, batch_container, batch, epoch, times, evaluator):
        start = time.time()
        node_embeddings_as_signals = batch["node_embeddings_as_signals"]
        out_reconstruction = model(data.x)
        reconstruction_loss = F.mse_loss(out_reconstruction, node_embeddings_as_signals)
        loss = reconstruction_loss
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(data.x)

        batch_container.save_results(batch, out)

        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
        times.append(time.time() - start)
        print(f"Median time per epoch: {torch.tensor(times).median():.4f}s")

        evaluator.run_extrinsic_test(epoch, loss, model, data, task=self.task, batch=batch)
        times.append(time.time() - start)
        return batch_container, times

    def step_multitask(self, data, model, optimizer, batch_container, batch, epoch, times, evaluator):
        start = time.time()
        node_embeddings_as_signals = batch["node_embeddings_as_signals"]
        y = data.y.long()
        out_classification, out_reconstruction = model(data.x)

        classification_loss = F.cross_entropy(out_classification[data.train_mask], y[data.train_mask])
        reconstruction_loss = F.mse_loss(out_reconstruction, node_embeddings_as_signals)
        loss = reconstruction_loss + classification_loss

        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(data.x)

        batch_container.save_results(batch, out)

        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
        times.append(time.time() - start)
        print(f"Median time per epoch: {torch.tensor(times).median():.4f}s")

        evaluator.run_extrinsic_test(epoch, loss, model, data, task=self.task, batch=batch)
        times.append(time.time() - start)
        return batch_container,
    def step(self, data, model, optimizer, batch_container, batch, epoch, times, evaluator, batches=None, test_batches=None, val_batches=None):
        if self.task == "classification":
            return self.step_classification(data, model, optimizer, batch_container, batch, epoch, times, evaluator)
        if self.task == "graph":
            return self.step_graph(data, model, optimizer, batch_container, batch, epoch, times, evaluator, batches, test_batches, val_batches)
        elif self.task == "regression":
            return self.step_reconstruction(data, model, optimizer, batch_container, batch, epoch, times, evaluator)
        elif self.task == "both":
            return self.step_multitask(data, model, optimizer, batch_container, batch, epoch, times, evaluator)
