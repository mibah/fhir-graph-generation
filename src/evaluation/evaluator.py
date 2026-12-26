import time

import networkx as nx
import torch
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, \
    mean_squared_error, mean_absolute_error, r2_score, accuracy_score, confusion_matrix, roc_curve
from torch_geometric.nn import InnerProductDecoder, global_add_pool
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_curve, auc
import wandb

from src.configurations.training_config import TrainingConfig
from src.nn_models.Probing_Classifier import Probing_Classifier
from src.nn_models.RGCN import RGCN_Trainer
from src.utils.graph_utils import Supervised_utils
device = 'cuda' if torch.cuda.is_available() else 'cpu'
from src.nn_models.MLP import MLP
import seaborn as sns

from grakel.kernels import WeisfeilerLehman
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from grakel.kernels import ShortestPath

class Evaluation:
    def __init__(self, config:TrainingConfig):
        print("init evaluation object")
        self.best_val_acc = self.test_acc = 0
        self.classifier = Probing_Classifier(config.default_feature_size, config.num_class)
        self.classifier.to(device)
        self.optimizer_probing_model = torch.optim.Adam(self.classifier.parameters(), lr=config.lr)
        self.criterion_probing_model = torch.nn.CrossEntropyLoss()
        self.graph_utils = Supervised_utils()
        self.decoder = InnerProductDecoder()

    def report_best_performance(self, test_metrics, test_type = "test"):

        wandb.log({
                f"{test_type}/accuracy": test_metrics[f"test/accuracy"],
                f"{test_type}/precision": test_metrics[f"test/precision"],
                f"{test_type}/recall": test_metrics[f"test/recall"],
                f"{test_type}/f1_score": test_metrics[f"test/f1_score"],
                f"{test_type}/roc_auc": test_metrics[f"test/roc_auc"]
            })

    @torch.no_grad()
    def test_extrinsic_hom(self, model, loader, task=None, rgcn_train=False, test_type = "train", loss=0):
        graph_utils = Supervised_utils()
        model.eval()

        all_preds = []
        all_labels = []
        all_probs = []
        all_class_probs = []

        all_class_probs_multiclass = []

        total_correct = 0
        total_labels = 0
        for batch_idx in loader:

            if task == "test_cls_pl":
                out = model(batch_idx.x, batch_idx.edge_index, batch_idx.batch)
                labels = batch_idx.y
            else:
                batch = loader[batch_idx]
                data = batch["data"]
                labels = batch["graph_labels"].to(device)

                data = data.to(device)
                batch_readout_labels = torch.tensor(graph_utils.get_readout_mapping(batch)).to(device)

                if task == "graph_pool":
                    batch_graph = torch.tensor(graph_utils.get_readout_mapping(batch)).to(device)
                    batch_node = batch["node_labels"]
                    batch_readout_labels = (batch_node, batch_graph)

                if isinstance(model, MLP):
                    context_features = batch["context_features"]["context_features"]
                    out = model(data.x, batch_readout_labels, context_features=context_features)
                elif isinstance(model, RGCN_Trainer):
                    data = loader[batch_idx]["data"]
                    context_features = batch["context_features"]["context_features"]
                    out = model(data.edge_index, data.edge_type, batch_readout_labels, context_features)

                    if rgcn_train == True:
                        labels = batch["graph_labels"][data.train_mask].to(device)
                        out = out[data.train_mask]
                    elif rgcn_train == False:
                        labels = batch["graph_labels"][data.test_mask].to(device)
                        out = out[data.test_mask]
                else:

                    out = model(data.x, data.edge_index, batch_readout_labels, context_features = batch["context_features"]["context_features"])


            pred = out.max(dim=1)[1]

            probs = torch.softmax(out, dim=1)
            all_probs.extend(probs[:, 1].cpu().numpy())
            all_class_probs.append(probs.cpu().numpy())

            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            all_class_probs_multiclass.append(probs.cpu().numpy())

            total_correct += pred.eq(labels).sum().item()
            total_labels += len(labels)

        all_class_probs = np.vstack(all_class_probs)
        all_class_probs_multiclass = np.vstack(all_class_probs_multiclass)

        accuracy = total_correct / total_labels
        precision = self.calculate_precision(all_labels, all_preds)
        recall = self.calculate_recall(all_labels, all_preds)
        f1 = self.calculate_f1_score(all_labels, all_preds)

        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        if len(np.unique(all_labels)) == 2:
            fpr, tpr, _ = roc_curve(all_labels, all_probs)
            roc_auc = auc(fpr, tpr)
        else:
            from sklearn.preprocessing import label_binarize
            binarized_labels = label_binarize(all_labels, classes=np.unique(all_labels))
            roc_auc = roc_auc_score(binarized_labels, np.array(all_class_probs_multiclass), multi_class='ovr')

        cm = confusion_matrix(all_labels, all_preds)

        TP = np.diag(cm)
        FP = np.sum(cm, axis=0) - TP
        FN = np.sum(cm, axis=1) - TP
        TN = np.sum(cm) - (TP + FP + FN)

        evaluation_metrics = {
            f"{test_type}/accuracy": accuracy,
            f"{test_type}/precision": precision,
            f"{test_type}/recall": recall,
            f"{test_type}/f1_score": f1,
            f"{test_type}/confusion_matrix": cm,
            f"{test_type}/TP": TP.tolist(),
            f"{test_type}/FP": FP.tolist(),
            f"{test_type}/FN": FN.tolist(),
            f"{test_type}/TN": TN.tolist(),
            f"{test_type}/all_preds": all_preds,
            f"{test_type}/all_labels": all_labels,
            f"{test_type}/all_probs": all_probs,
            f"{test_type}/roc_auc": roc_auc
        }

        self.wandb_logging(evaluation_metrics, test_type, loss, all_labels, all_class_probs, roc_auc)

        print(f"Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}")
        print("Confusion Matrix:\n", cm)

        def bootstrap_metric_ci(labels, preds, probs, num_bootstrap=5000, alpha=0.05):
            n = len(labels)
            sample_size = int(n * 1.5)

            metrics_acc = []
            metrics_prec = []
            metrics_rec = []
            metrics_f1 = []
            metrics_auc = []

            labels = np.array(labels)
            preds = np.array(preds)
            probs = np.array(probs)

            unique_labels = np.unique(labels)
            multiclass = len(unique_labels) > 2

            for _ in range(num_bootstrap):
                indices = np.random.choice(n, sample_size, replace=True)
                sample_labels = labels[indices]
                sample_preds = preds[indices]
                sample_probs = probs[indices]

                metrics_acc.append(accuracy_score(sample_labels, sample_preds))
                metrics_prec.append(precision_score(sample_labels, sample_preds, average='weighted', zero_division=0))
                metrics_rec.append(recall_score(sample_labels, sample_preds, average='weighted', zero_division=0))
                metrics_f1.append(f1_score(sample_labels, sample_preds, average='weighted', zero_division=0))

                if multiclass:
                    from sklearn.preprocessing import label_binarize
                    binarized_labels = label_binarize(sample_labels, classes=unique_labels)
                    try:
                        auc = roc_auc_score(binarized_labels, sample_probs, multi_class='ovr')
                    except ValueError:
                        auc = np.nan
                    metrics_auc.append(auc)
                else:
                    try:
                        auc = roc_auc_score(sample_labels, sample_probs[:, 1])
                    except ValueError:
                        auc = np.nan
                    metrics_auc.append(auc)

            def ci_bounds(metric_list):
                metric_array = np.array(metric_list)
                metric_array = metric_array[~np.isnan(metric_array)]
                lower = np.percentile(metric_array, 100 * alpha / 2)
                upper = np.percentile(metric_array, 100 * (1 - alpha / 2))
                mean = np.mean(metric_array)
                return mean, lower, upper

            acc_mean, acc_lower, acc_upper = ci_bounds(metrics_acc)
            prec_mean, prec_lower, prec_upper = ci_bounds(metrics_prec)
            rec_mean, rec_lower, rec_upper = ci_bounds(metrics_rec)
            f1_mean, f1_lower, f1_upper = ci_bounds(metrics_f1)
            auc_mean, auc_lower, auc_upper = ci_bounds(metrics_auc)

            return {
                "accuracy": (acc_mean, acc_lower, acc_upper),
                "precision": (prec_mean, prec_lower, prec_upper),
                "recall": (rec_mean, rec_lower, rec_upper),
                "f1_score": (f1_mean, f1_lower, f1_upper),
                "roc_auc": (auc_mean, auc_lower, auc_upper)
            }

        cis = bootstrap_metric_ci(all_labels, all_preds, all_class_probs, num_bootstrap=5000)

        print("\nBootstrapped 95% confidence intervals:")
        for metric, (mean, lower, upper) in cis.items():
            print(f"{metric}: {mean:.4f} (CI {lower:.4f} - {upper:.4f})")

        return evaluation_metrics

    def wandb_logging(self, evaluation_metrics, test_type, loss, all_labels, all_class_probs, roc_auc):
        wandb.log({
                f"{test_type}/accuracy": evaluation_metrics[f"{test_type}/accuracy"],
                f"{test_type}/precision": evaluation_metrics[f"{test_type}/precision"],
                f"{test_type}/recall": evaluation_metrics[f"{test_type}/recall"],
                f"{test_type}/f1_score": evaluation_metrics[f"{test_type}/f1_score"],
                f"{test_type}/loss": loss
            })

        y_true = [int(i) for i in evaluation_metrics[f"{test_type}/all_labels"]]
        pred = evaluation_metrics[f"{test_type}/all_preds"]
        class_names = list(set(evaluation_metrics[f"{test_type}/all_labels"]))

        wandb.log({
            f"{test_type}/confusion_matrix": wandb.plot.confusion_matrix(
                probs=None,
                y_true=y_true,
                preds=pred,
                class_names=class_names
            )
        })


        wandb.log({f"{test_type}/pr": wandb.plot.pr_curve(np.array(all_labels), all_class_probs)})


        wandb.log({f"{test_type}/roc": wandb.plot.roc_curve(all_labels,
                                                             all_class_probs,
                                                             labels=class_names)})

        wandb.log({f"{test_type}/AUC": roc_auc})

    @torch.no_grad()
    def test_hom_prober(self, model, loader, classifier):
        graph_utils = Supervised_utils()
        model.eval()

        total_correct = 0
        total_labels = 0
        for batch_idx in loader:
            batch = loader[batch_idx]
            data = batch["data"]
            labels = batch["graph_labels"]

            data = data.to(device)
            batch_readout_labels = torch.tensor(graph_utils.get_readout_mapping(batch))

            out = model(data.x, data.edge_index)
            predictions = classifier(out, batch_readout_labels)
            pred = predictions.max(dim=1)[1]

            total_correct += pred.eq(labels).sum().item()
            total_labels += len(labels)
        return total_correct / total_labels

    @torch.no_grad()
    def test_homo_prober(self, model, loader, classifier):
        graph_utils = Supervised_utils()
        model.eval()

        all_preds = []
        all_labels = []

        total_correct = 0
        total_labels = 0
        for batch_idx in loader:
            batch = loader[batch_idx]
            data = batch["data"]
            labels = batch["graph_labels"]

            data = data.to(device)
            batch_readout_labels = torch.tensor(graph_utils.get_readout_mapping(batch))

            out = model(data.x, data.edge_index)

            if isinstance(out, tuple):
                out = out[1]

            predictions = classifier(out, batch_readout_labels)
            pred = predictions.max(dim=1)[1]

            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            total_correct += pred.eq(labels).sum().item()
            total_labels += len(labels)

        accuracy = total_correct / total_labels
        precision = self.calculate_precision(all_labels, all_preds)
        recall = self.calculate_recall(all_labels, all_preds)
        f1 = self.calculate_f1_score(all_labels, all_preds)

        evaluation_metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }

        print(f"Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}")
        return accuracy, evaluation_metrics

    @torch.no_grad()
    def test_hetero_prober_depr(self, model, loader, classifier):
        graph_utils = Supervised_utils()
        model.eval()

        total_correct = 0
        total_labels = 0
        for batch_idx in loader:
            batch = loader[batch_idx]
            data = batch["data"]
            labels = batch["graph_labels"]

            data = data.to(device)
            batch_readout_labels = torch.tensor(graph_utils.get_readout_mapping(batch))

            out = model(data.x_dict, data.edge_index_dict, batch_readout_labels, return_embeddings=True)

            if isinstance(out, tuple):
                out = out[1]
            predictions = classifier(out, batch_readout_labels)
            pred = predictions.max(dim=1)[1]

            total_correct += pred.eq(labels).sum().item()
            total_labels += len(labels)
        return total_correct / total_labels

    @torch.no_grad()
    def test_hetero_prober(self, model, loader, classifier):
        graph_utils = Supervised_utils()
        model.eval()

        all_preds = []
        all_labels = []

        total_correct = 0
        total_labels = 0
        for batch_idx in loader:
            batch = loader[batch_idx]
            data = batch["data"]
            labels = batch["graph_labels"]

            data = data.to(device)
            batch_readout_labels = torch.tensor(graph_utils.get_readout_mapping(batch))

            out = model(data.x_dict, data.edge_index_dict, batch_readout_labels, return_embeddings=True)

            if isinstance(out, tuple):
                out = out[1]

            predictions = classifier(out, batch_readout_labels)
            pred = predictions.max(dim=1)[1]

            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            total_correct += pred.eq(labels).sum().item()
            total_labels += len(labels)

        accuracy = total_correct / total_labels
        precision = self.calculate_precision(all_labels, all_preds)
        recall = self.calculate_recall(all_labels, all_preds)
        f1 = self.calculate_f1_score(all_labels, all_preds)

        evaluation_metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }

        print(f"Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}")
        return accuracy, evaluation_metrics

    @torch.no_grad()
    def test_hetero_e2e(self, model, loader, test_type = "train", loss = 0):
        graph_utils = Supervised_utils()
        model.eval()

        all_preds = []
        all_labels = []
        all_probs = []
        all_class_probs = []

        total_correct = 0
        total_labels = 0
        for batch_idx in loader:
            batch = loader[batch_idx]
            data = batch["data"]
            labels = batch["graph_labels"]

            data = data.to(device)
            batch_readout_labels = torch.tensor(graph_utils.get_readout_mapping(batch))
            context_features = batch["context_features"]["context_features"]

            out = model(data.x_dict, data.edge_index_dict, batch_readout_labels, return_embeddings=False, context_features=context_features)
            pred = out.max(dim=1)[1]

            probs = torch.softmax(out, dim=1)
            all_probs.extend(probs[:, 1].cpu().numpy())
            all_class_probs.append(probs.cpu().numpy())

            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())


            total_correct += pred.eq(labels).sum().item()
            total_labels += len(labels)

        all_class_probs = np.vstack(all_class_probs)
        accuracy = total_correct / total_labels
        precision = self.calculate_precision(all_labels, all_preds)
        recall = self.calculate_recall(all_labels, all_preds)
        f1 = self.calculate_f1_score(all_labels, all_preds)

        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)


        if len(np.unique(all_labels)) == 2:
            fpr, tpr, _ = roc_curve(all_labels, all_probs)
            roc_auc = auc(fpr, tpr)
        else:
            from sklearn.preprocessing import label_binarize
            classes = np.unique(all_labels)
            binarized_labels = label_binarize(all_labels, classes=classes)
            roc_auc = roc_auc_score(binarized_labels, all_probs, multi_class='ovr')


        cm = confusion_matrix(all_labels, all_preds)

        TP = np.diag(cm)
        FP = np.sum(cm, axis=0) - TP
        FN = np.sum(cm, axis=1) - TP
        TN = np.sum(cm) - (TP + FP + FN)

        evaluation_metrics = {
            f"{test_type}/accuracy": accuracy,
            f"{test_type}/precision": precision,
            f"{test_type}/recall": recall,
            f"{test_type}/f1_score": f1,
            f"{test_type}/confusion_matrix": cm.tolist(),
            f"{test_type}/TP": TP.tolist(),
            f"{test_type}/FP": FP.tolist(),
            f"{test_type}/FN": FN.tolist(),
            f"{test_type}/TN": TN.tolist(),
            f"{test_type}/all_preds": all_preds,
            f"{test_type}/all_labels": all_labels,
            f"{test_type}/all_probs": all_probs
        }

        self.wandb_logging(evaluation_metrics, test_type, loss, all_labels, all_class_probs, roc_auc)

        print(f"Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}")
        print("Confusion Matrix:\n", cm)

        def bootstrap_metric_ci(labels, preds, probs, num_bootstrap=5000, alpha=0.05):
            n = len(labels)
            sample_size = int(n * 1.5)

            metrics_acc = []
            metrics_prec = []
            metrics_rec = []
            metrics_f1 = []
            metrics_auc = []

            labels = np.array(labels)
            preds = np.array(preds)
            probs = np.array(probs)

            unique_labels = np.unique(labels)
            multiclass = len(unique_labels) > 2

            for _ in range(num_bootstrap):
                indices = np.random.choice(n, sample_size, replace=True)
                sample_labels = labels[indices]
                sample_preds = preds[indices]
                sample_probs = probs[indices]

                metrics_acc.append(accuracy_score(sample_labels, sample_preds))
                metrics_prec.append(precision_score(sample_labels, sample_preds, average='weighted', zero_division=0))
                metrics_rec.append(recall_score(sample_labels, sample_preds, average='weighted', zero_division=0))
                metrics_f1.append(f1_score(sample_labels, sample_preds, average='weighted', zero_division=0))

                if multiclass:
                    from sklearn.preprocessing import label_binarize
                    binarized_labels = label_binarize(sample_labels, classes=unique_labels)
                    try:
                        auc = roc_auc_score(binarized_labels, sample_probs, multi_class='ovr')
                    except ValueError:
                        auc = np.nan
                    metrics_auc.append(auc)
                else:
                    try:
                        auc = roc_auc_score(sample_labels, sample_probs[:, 1])
                    except ValueError:
                        auc = np.nan
                    metrics_auc.append(auc)

            def ci_bounds(metric_list):
                metric_array = np.array(metric_list)
                metric_array = metric_array[~np.isnan(metric_array)]
                lower = np.percentile(metric_array, 100 * alpha / 2)
                upper = np.percentile(metric_array, 100 * (1 - alpha / 2))
                mean = np.mean(metric_array)
                return mean, lower, upper

            acc_mean, acc_lower, acc_upper = ci_bounds(metrics_acc)
            prec_mean, prec_lower, prec_upper = ci_bounds(metrics_prec)
            rec_mean, rec_lower, rec_upper = ci_bounds(metrics_rec)
            f1_mean, f1_lower, f1_upper = ci_bounds(metrics_f1)
            auc_mean, auc_lower, auc_upper = ci_bounds(metrics_auc)

            return {
                "accuracy": (acc_mean, acc_lower, acc_upper),
                "precision": (prec_mean, prec_lower, prec_upper),
                "recall": (rec_mean, rec_lower, rec_upper),
                "f1_score": (f1_mean, f1_lower, f1_upper),
                "roc_auc": (auc_mean, auc_lower, auc_upper)
            }

        cis = bootstrap_metric_ci(all_labels, all_preds, all_class_probs, num_bootstrap=5000)

        print("\nBootstrapped 95% confidence intervals:")
        for metric, (mean, lower, upper) in cis.items():
            print(f"{metric}: {mean:.4f} (CI {lower:.4f} - {upper:.4f})")


        return evaluation_metrics

    def test_hetero_full(self, model, loader):
        graph_utils = Supervised_utils()
        model.eval()

        all_preds = []
        all_labels = []

        total_correct = 0
        total_labels = 0
        for batch_idx in loader:
            batch = loader[batch_idx]
            data = batch["data"]
            labels = batch["graph_labels"]

            data = data.to(device)
            batch_readout_labels = torch.tensor(graph_utils.get_readout_mapping(batch))

            out = model(data.x_dict, data.edge_index_dict, batch_readout_labels, return_embeddings=False)
            out = global_add_pool(out, batch_readout_labels)

            pred = out.max(dim=1)[1]

            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            total_correct += pred.eq(labels).sum().item()
            total_labels += len(labels)

        accuracy = total_correct / total_labels
        precision = self.calculate_precision(all_labels, all_preds)
        recall = self.calculate_recall(all_labels, all_preds)
        f1 = self.calculate_f1_score(all_labels, all_preds)

        evaluation_metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
        }

        print(f"Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}")
        return evaluation_metrics

    @torch.no_grad()
    def test_rgcn_depr(self, model, data, epoch, loss):
        model.eval()
        pred = model(data.edge_index, data.edge_type).argmax(dim=-1)
        y = data.y.long()
        train_y = y[data.train_mask]
        test_y = y[data.test_mask]
        train_acc = float((pred[data.train_mask] == train_y).float().mean())
        test_acc = float((pred[data.test_mask] == test_y).float().mean())
        print(f'Epoch: {epoch:02d}, Loss: {loss:.4f}, Train: {train_acc:.4f} 'f'Test: {test_acc:.4f}')

    @torch.no_grad()
    def test_rgcn(self, model, data):
        model.eval()
        pred = model(data.edge_index, data.edge_type)
        pred = pred[0] if isinstance(pred, tuple) else pred
        pred_max = pred.argmax(dim=-1)
        accs = []
        for mask in [data.train_mask, data.val_mask, data.test_mask]:
            accs.append(int((pred_max[mask] == data.y[mask]).sum()) / int(mask.sum()))
        return accs

    @torch.no_grad()
    def test_hom(self, model, data):
        model.eval()
        pred = model(data.x, data.edge_index)
        pred = pred[0] if isinstance(pred, tuple) else pred
        pred_max = pred.argmax(dim=-1)
        accs = []
        for mask in [data.train_mask, data.val_mask, data.test_mask]:
            eval_label = data.y[mask]
            accs.append(int((pred_max[mask] == eval_label).sum()) / int(mask.sum()))
        return accs

    def test_patient_classification(self, model, data, batch):
        model.eval()
        pred = model(data.x, data.edge_index)
        pred = pred[0] if isinstance(pred, tuple) else pred
        pred_max = pred.argmax(dim=-1)
        accs = []
        for mask in [data.train_mask, data.val_mask, data.test_mask]:
            eval_label_old = data.y[mask]
            eval_label = batch['patient_node_labels'][mask]
            accs.append(int((pred_max[mask] == eval_label).sum()) / int(mask.sum()))
        return accs

    @torch.no_grad()
    def test_het(self, model, data, train_batch, test_batch):
        accs = []
        model.eval()
        train_data_y = train_batch["node_labels"]

        first_key = next(iter(test_batch))
        test_data_y = test_batch[first_key]["node_labels"]
        test_batch = test_batch[first_key]

        pred = model(data.x_dict, data.edge_index_dict, None, return_embeddings=False)
        pred = pred[0] if isinstance(pred, tuple) else pred
        pred_max = pred.argmax(dim=-1)

        correct_predictions = (pred_max == train_data_y).sum().item()
        total_labels = train_data_y.numel()
        accs.append(correct_predictions / total_labels)

        pred = model(test_batch["data"].x_dict, test_batch["data"].edge_index_dict, None, return_embeddings=False)
        pred = pred[0] if isinstance(pred, tuple) else pred
        pred_max = pred.argmax(dim=-1)

        accs.append(-1)

        correct_predictions = (pred_max == test_data_y).sum().item()
        total_labels = test_data_y.numel()
        accs.append(correct_predictions / total_labels)

        return accs

    @torch.no_grad()
    def test_hetero_model(self, model, loader, classifier):
        graph_utils = Supervised_utils()
        model.eval()

        total_correct = 0
        total_labels = 0
        for batch_idx in loader:
            batch = loader[batch_idx]
            data = batch["data"]
            labels = batch["graph_labels"]

            data = data.to(device)
            batch_readout_labels = torch.tensor(graph_utils.get_readout_mapping(batch))

            out = model(data.x_dict, data.edge_index_dict, batch_readout_labels, return_embeddings=True)
            out = global_add_pool(out, batch_readout_labels)
            pred_max = out.argmax(dim=-1)

            total_correct += pred_max.eq(labels).sum().item()
            total_labels += len(labels)
        return total_correct / total_labels

    def test_mlp(self, model, data):
        if model.task == "both":
            pred, _ = model(data.x)
        else:
            pred = model(data.x)
        model.eval()

        pred_max = pred.argmax(dim=-1)
        accs = []
        for mask in [data.train_mask, data.val_mask, data.test_mask]:
            accs.append(int((pred_max[mask] == data.y[mask]).sum()) / int(mask.sum()))
        return accs

    def run_test_depreceated(self, epoch, loss, model, data):
        if isinstance(model, MLP):
            train_acc, val_acc, tmp_test_acc = self.test_mlp(model, data)
        else:
            train_acc, val_acc, tmp_test_acc = self.test(model, data)

        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            test_acc = tmp_test_acc
        else:
            test_acc = tmp_test_acc
        print(f"Epoch={epoch}, Loss={loss}, Train={train_acc}, Val={val_acc}, Test={test_acc}")

    @torch.no_grad()
    def test_hetero_prober(self, model, loader, classifier):
        graph_utils = Supervised_utils()
        model.eval()

        all_preds = []
        all_labels = []

        total_correct = 0
        total_labels = 0
        for batch_idx in loader:
            batch = loader[batch_idx]
            data = batch["data"]
            labels = batch["graph_labels"]

            data = data.to(device)
            batch_readout_labels = torch.tensor(graph_utils.get_readout_mapping(batch))

            out = model(data.x_dict, data.edge_index_dict, batch_readout_labels, return_embeddings=True)

            if isinstance(out, tuple):
                out = out[1]

            predictions = classifier(out, batch_readout_labels)
            pred = predictions.max(dim=1)[1]

            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            total_correct += pred.eq(labels).sum().item()
            total_labels += len(labels)

        accuracy = total_correct / total_labels
        precision = self.calculate_precision(all_labels, all_preds)
        recall = self.calculate_recall(all_labels, all_preds)
        f1 = self.calculate_f1_score(all_labels, all_preds)

        evaluation_metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }

        print(f"Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}")
        return accuracy, evaluation_metrics

    def run(self, config: TrainingConfig, batches, model, device):
        num_epochs = config.num_epoch

        for epoch in range(num_epochs):
            total_loss = 0
            for batch_iterator, batch_idx in enumerate(batches):
                batch = batches[batch_idx]
                patient_node_mapping = batch["node_patient_mapping"]
                data = batch["data"]
                batch_raw = batch["raw"]
                nodes = batch_raw["nodes"]
                node_labels_flat, node_type_to_label, _ = self.graph_utils.get_node_labels(nodes)
                node_embeddings_as_signals = batch["node_embeddings_as_signals"]
                y = batch["graph_labels"]

                self.classifier.train()
                self.optimizer_probing_model.zero_grad()

                batch_readout_labels = torch.tensor(self.graph_utils.get_readout_mapping(batch))

                model.eval()
                with torch.no_grad():
                    out = model(data.x, data.edge_index)

                predictions = self.classifier(out, batch_readout_labels)

                loss_probing_model = self.criterion_probing_model(predictions, y.long())
                loss_probing_model.backward()
                self.optimizer_probing_model.step()
                print(f"Epoch {epoch + 1}, Loss: {loss_probing_model:.4f}")
                total_loss += loss_probing_model

            print(f"Epoch={epoch}, Loss={total_loss / len(batches)}")

    def calculate_precision(self, y_true, y_pred):
        return precision_score(y_true, y_pred, average='macro', zero_division=0)

    def calculate_recall(self, y_true, y_pred):
        return recall_score(y_true, y_pred, average='macro', zero_division=0)

    def calculate_f1_score(self, y_true, y_pred, average='macro'):
        return f1_score(y_true, y_pred, average=average)

    def get_predictions(self, model, data):
        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            logits = logits[0] if isinstance(logits, tuple) else logits
        y_true = data.y.cpu().numpy()
        y_pred = logits.argmax(dim=-1).cpu().numpy()
        return y_true, y_pred

    def get_predictions_het(self, model, data, train_batch):
        model.eval()
        with torch.no_grad():
            y_pred = model(data.x_dict, data.edge_index_dict, None, return_embeddings=False)
            logits = y_pred
            logits = logits[0] if isinstance(logits, tuple) else logits
        y_true = train_batch["node_labels"].cpu().numpy()
        y_pred = logits.argmax(dim=-1).cpu().numpy()
        return y_true, y_pred

    def get_predictions_mlp(self, model, data):
        model.eval()
        with torch.no_grad():
            if model.task == "both":
                logits, _ = model(data.x)
            else:
                logits = model(data.x)
        y_true = data.y.cpu().numpy()
        y_pred = logits.argmax(dim=-1).cpu().numpy()
        return y_true, y_pred

    def get_predictions_rgcn(self, model, data):
        model.eval()
        logits = model(data.edge_index, data.edge_type)
        logits = logits[0] if isinstance(logits, tuple) else logits
        y = data.y.long()
        train_y = y[data.train_mask]
        y_pred = logits[data.train_mask].argmax(dim=-1)
        return train_y, y_pred

    def get_predicted_probs(self, model, data):
        model.eval()
        with torch.no_grad():
            outputs = model(data.x, data.edge_index)
            outputs = outputs[0] if isinstance(outputs, tuple) else outputs
            probabilities = torch.softmax(outputs, dim=-1).cpu().numpy()
        return probabilities

    def get_predicted_probs_het(self, model, data):
        model.eval()
        with torch.no_grad():
            outputs = model(data.x_dict, data.edge_index_dict, None, return_embeddings=False)
            outputs = outputs[0] if isinstance(outputs, tuple) else outputs
            probabilities = torch.softmax(outputs, dim=-1).cpu().numpy()
        return probabilities

    def get_predicted_probs_mlp(self, model, data):
        model.eval()
        with torch.no_grad():
            if model.task == "both":
                outputs, _ = model(data.x)
            else:
                outputs = model(data.x)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
        return probabilities

    def get_predicted_probs_rgcn(self, model, data):
        model.eval()
        with torch.no_grad():
            pred = model(data.edge_index, data.edge_type)
            pred = pred[0] if isinstance(pred, tuple) else pred
            probabilities = torch.softmax(pred[data.train_mask], dim=1).cpu().numpy()
            return probabilities
    def calculate_auc_ap(self, y_true, y_scores):
        auc = roc_auc_score(y_true, y_scores, multi_class='ovr') if len(set(y_true)) > 1 else 0.0
        ap = average_precision_score(y_true, y_scores, average="macro") if len(set(y_true)) > 1 else 0.0
        return auc, ap

    def run_extrinsic_test(self, epoch, loss, model, data, task=None, batch=None, test_batch=None):
        if task == "regression":
            if isinstance(model, MLP):
                y_true = batch["node_embeddings_as_signals"]
                y_pred = model(data.x).detach().cpu().numpy()

                mse = mean_squared_error(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                r2 = r2_score(y_true, y_pred)
                print(f"Epoch={epoch}, Loss={loss:.4f}, MSE={mse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
            elif isinstance(model, RGCN_Trainer):
                y_true = batch["node_embeddings_as_signals"]
                y_pred = model(data.edge_index, data.edge_type).detach().cpu().numpy()

                mse = mean_squared_error(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                r2 = r2_score(y_true, y_pred)
                print(f"Epoch={epoch}, Loss={loss:.4f}, MSE={mse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
            elif getattr(data, 'x_dict', None) is not None:
                y_true = batch["node_embeddings_as_signals"]
                all_emb = torch.cat([y_true[key] for key in y_true], dim=0)
                y_true = all_emb
                y_pred = model(data.x_dict, data.edge_index_dict, None, return_embeddings=False).detach().cpu().numpy()

                mse = mean_squared_error(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                r2 = r2_score(y_true, y_pred)
                print(f"Epoch={epoch}, Loss={loss:.4f}, MSE={mse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
            else:
                y_true = batch["node_embeddings_as_signals"]
                y_pred = model(data.x, data.edge_index).detach().cpu().numpy()

                mse = mean_squared_error(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                r2 = r2_score(y_true, y_pred)
                print(f"Epoch={epoch}, Loss={loss:.4f}, MSE={mse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")

        elif task == "classification":
            if isinstance(model, MLP):
                train_acc, val_acc, tmp_test_acc = self.test_mlp(model, data)
                y_true, y_pred = self.get_predictions_mlp(model, data)
                y_scores = self.get_predicted_probs_mlp(model, data)
            elif isinstance(model, RGCN_Trainer):
                train_acc, val_acc, tmp_test_acc = self.test_rgcn(model, data)
                y_true, y_pred = self.get_predictions_rgcn(model, data)
                y_scores = self.get_predicted_probs_rgcn(model, data)
            elif getattr(data, 'x_dict', None) is not None:
                train_acc, val_acc, tmp_test_acc = self.test_het(model, data, batch, test_batch)
                y_true, y_pred = self.get_predictions_het(model, data, batch)
                y_true_tensor = torch.tensor(y_true)
                y_scores = self.get_predicted_probs_het(model, data)
            else:
                train_acc, val_acc, tmp_test_acc = self.test_hom(model, data)
                y_true, y_pred = self.get_predictions(model, data)
                y_scores = self.get_predicted_probs(model, data)

            precision = self.calculate_precision(y_true, y_pred)
            recall = self.calculate_recall(y_true, y_pred)
            f1 = self.calculate_f1_score(y_true, y_pred)
            auc, ap = self.calculate_auc_ap(y_true, y_scores)

            cm = confusion_matrix(y_true, y_pred)
            import numpy as np
            TP = np.diag(cm)
            FP = np.sum(cm, axis=0) - TP
            FN = np.sum(cm, axis=1) - TP
            TN = np.sum(cm) - (TP + FP + FN)


            if epoch % 20 == 0:
                self.plot_confusion_matrix(cm)


            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                test_acc = tmp_test_acc
            else:
                test_acc = tmp_test_acc

            print(f"Epoch={epoch}, Loss={loss:.4f}, Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}, "
                  f"Test Acc={test_acc:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}, "
                  f"AUC={auc:.4f}, AP={ap:.4f})")

        elif task == "node_classification":
            if isinstance(model, MLP):
                print("not implemented yet")
                exit(-1)
            elif isinstance(model, RGCN_Trainer):
                print("not implemented yet")
                exit(-1)
            elif getattr(data, 'x_dict', None) is not None:
                print("not implemented yet")
                exit(-1)
            else:
                train_acc, val_acc, tmp_test_acc = self.test_patient_classification(model, data, batch)
                y_true, y_pred = self.get_predictions(model, data)
                y_true = batch['patient_node_labels']
                y_scores = self.get_predicted_probs(model, data)

            y_true_test = y_true[data.train_mask]
            y_pred_test = y_pred[data.train_mask]

            precision = self.calculate_precision(y_true_test, y_pred_test)
            recall = self.calculate_recall(y_true_test, y_pred_test)
            f1 = self.calculate_f1_score(y_true_test, y_pred_test)

            y_true_test = y_true[data.train_mask]
            y_scores_test = y_scores[data.train_mask]

            auc, ap = -1, -1

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                test_acc = tmp_test_acc
            else:
                test_acc = tmp_test_acc

            print(f"Epoch={epoch}, Loss={loss:.4f}, Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}, "
                  f"Test Acc={test_acc:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}, "
                  f"AUC={auc:.4f}, AP={ap:.4f})")
        elif task == "test":
            train_acc, val_acc, tmp_test_acc = self.test_hom(model, data)
            y_true, y_pred = self.get_predictions(model, data)
            y_scores = self.get_predicted_probs(model, data)

            y_true_test = y_true[data.test_mask]
            y_pred_test = y_pred[data.test_mask]

            precision = self.calculate_precision(y_true_test, y_pred_test)
            recall = self.calculate_recall(y_true_test, y_pred_test)
            f1 = self.calculate_f1_score(y_true_test, y_pred_test)

            y_true_test = y_true[data.test_mask]
            y_scores_test = y_scores[data.test_mask]

            auc, ap = self.calculate_auc_ap(y_true_test, y_scores_test)

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                test_acc = tmp_test_acc
            else:
                test_acc = tmp_test_acc

            print(f"Epoch={epoch}, Loss={loss:.4f}, Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}, "
                  f"Test Acc={test_acc:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}, "
                  f"AUC={auc:.4f}, AP={ap:.4f})")
        elif task == "both":
            if isinstance(model, MLP):
                y_true = batch["node_embeddings_as_signals"]
                y_cls, y_rgs = model(data.x)

                y_rgs = y_rgs.detach().cpu().numpy()

                mse = mean_squared_error(y_true, y_rgs)
                mae = mean_absolute_error(y_true, y_rgs)
                r2 = r2_score(y_true, y_rgs)
                print(f"Epoch={epoch}, Loss={loss:.4f}, MSE={mse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
            elif isinstance(model, RGCN_Trainer):
                y_true = batch["node_embeddings_as_signals"]
                y_cls, y_rgs = model(data.edge_index, data.edge_type)
                y_rgs = y_rgs.detach().cpu().numpy()

                mse = mean_squared_error(y_true, y_rgs)
                mae = mean_absolute_error(y_true, y_rgs)
                r2 = r2_score(y_true, y_rgs)
                print(f"Epoch={epoch}, Loss={loss:.4f}, MSE={mse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
            elif getattr(data, 'x_dict', None) is not None:
                y_true = batch["node_embeddings_as_signals"]
                all_emb = torch.cat([y_true[key] for key in y_true], dim=0)
                y_true = all_emb
                y_cls, y_rgs = model(data.x_dict, data.edge_index_dict, None, return_embeddings=False)
                y_rgs = y_rgs.detach().cpu().numpy()

                mse = mean_squared_error(y_true, y_rgs)
                mae = mean_absolute_error(y_true, y_rgs)
                r2 = r2_score(y_true, y_rgs)
                print(f"Epoch={epoch}, Loss={loss:.4f}, MSE={mse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
            else:
                y_true = batch["node_embeddings_as_signals"]
                y_cls, y_rgs = model(data.x, data.edge_index)

                y_rgs = y_rgs.detach().cpu().numpy()

                mse = mean_squared_error(y_true, y_rgs)
                mae = mean_absolute_error(y_true, y_rgs)
                r2 = r2_score(y_true, y_rgs)
                print(f"Epoch={epoch}, Loss={loss:.4f}, MSE={mse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")

            if isinstance(model, MLP):
                train_acc, val_acc, tmp_test_acc = self.test_mlp(model, data)
                y_true, y_pred = self.get_predictions_mlp(model, data)
                y_scores = self.get_predicted_probs_mlp(model, data)
            elif isinstance(model, RGCN_Trainer):
                train_acc, val_acc, tmp_test_acc = self.test_rgcn(model, data)
                y_true, y_pred = self.get_predictions_rgcn(model, data)
                y_scores = self.get_predicted_probs_rgcn(model, data)
            elif getattr(data, 'x_dict', None) is not None:
                train_acc, val_acc, tmp_test_acc = self.test_het(model, data, batch, test_batch)
                y_true, y_pred = self.get_predictions_het(model, data, batch)
                y_true_tensor = torch.tensor(y_true)
                y_scores = self.get_predicted_probs_het(model, data)
            else:
                train_acc, val_acc, tmp_test_acc = self.test(model, data)
                y_true, y_pred = self.get_predictions(model, data)
                y_scores = self.get_predicted_probs(model, data)

            precision = self.calculate_precision(y_true, y_pred)
            recall = self.calculate_recall(y_true, y_pred)
            f1 = self.calculate_f1_score(y_true, y_pred)
            auc, ap = self.calculate_auc_ap(y_true, y_scores)

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                test_acc = tmp_test_acc
            else:
                test_acc = tmp_test_acc

            print(f"Epoch={epoch}, Loss={loss:.4f}, Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}, "
                  f"Test Acc={test_acc:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}, "
                  f"AUC={auc:.4f}, AP={ap:.4f})")

    def run_intrinsic_test(self, epoch, loss, model, data, task=None, batch=None):
        if task == "regression":
            if isinstance(model, MLP):
                y_true = batch["node_embeddings_as_signals"]
                y_pred = model(data.x).detach().cpu().numpy()

                def compute_intrinsic_eval(z, data):
                    pos_y = torch.ones(data.pos_edge_label_index.size(1))
                    y = torch.cat([pos_y], dim=0).detach().cpu().numpy()
                    pred = self.decoder(z, data.pos_edge_label_index, sigmoid=True)
                    binary_preds = (pred > 0.5).astype(int)
                    accuracy = accuracy_score(y, binary_preds)
                    precision = precision_score(y, binary_preds, zero_division=0)
                    recall = recall_score(y, binary_preds, zero_division=0)
                    f1 = f1_score(y, binary_preds, zero_division=0)
                    return accuracy, precision, recall, f1

            else:
                y_true = batch["node_embeddings_as_signals"]
                y_pred = model(data.x, data.edge_index).detach().cpu().numpy()


        elif task == "classification":
            if isinstance(model, MLP):
                train_acc, val_acc, tmp_test_acc = self.test_mlp(model, data)
                y_true, y_pred = self.get_predictions_mlp(model, data)
                y_scores = self.get_predicted_probs_mlp(model, data)
            else:
                train_acc, val_acc, tmp_test_acc = self.test(model, data)
                y_true, y_pred = self.get_predictions(model, data)
                y_scores = self.get_predicted_probs(model, data)


            precision = self.calculate_precision(y_true, y_pred)
            recall = self.calculate_recall(y_true, y_pred)
            f1 = self.calculate_f1_score(y_true, y_pred)
            auc, ap = self.calculate_auc_ap(y_true, y_scores)

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                test_acc = tmp_test_acc
            else:
                test_acc = tmp_test_acc

            print(f"Epoch={epoch}, Loss={loss:.4f}, Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}, "
                  f"Test Acc={test_acc:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}, "
                  f"AUC={auc:.4f}, AP={ap:.4f})")
        elif task == "both":
            if isinstance(model, MLP):
                y_true = batch["node_embeddings_as_signals"]
                y_cls, y_rgs = model(data.x)

                y_rgs = y_rgs.detach().cpu().numpy()

            else:
                y_true = batch["node_embeddings_as_signals"]
                y_cls, y_rgs = model(data.x, data.edge_index)

                y_rgs = y_rgs.detach().cpu().numpy()


            if isinstance(model, MLP):
                train_acc, val_acc, tmp_test_acc = self.test_mlp(model, data)
                y_true, y_pred = self.get_predictions_mlp(model, data)
                y_scores = self.get_predicted_probs_mlp(model, data)
            else:
                train_acc, val_acc, tmp_test_acc = self.test(model, data)
                y_true, y_pred = self.get_predictions(model, data)
                y_scores = self.get_predicted_probs(model, data)


            precision = self.calculate_precision(y_true, y_pred)
            recall = self.calculate_recall(y_true, y_pred)
            f1 = self.calculate_f1_score(y_true, y_pred)
            auc, ap = self.calculate_auc_ap(y_true, y_scores)

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                test_acc = tmp_test_acc
            else:
                test_acc = tmp_test_acc

            print(f"Epoch={epoch}, Loss={loss:.4f}, Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}, "
                  f"Test Acc={test_acc:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}, "
                  f"AUC={auc:.4f}, AP={ap:.4f})")


    def plot_confusion_matrix(cm):
        class_names = [f"Class {i}" for i in range(cm.shape[0])]

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names,
                    cbar=True, square=True, linewidths=0.5, linecolor='black')

        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.title("Confusion Matrix")

        plt.show()


    def plot_degree_distributions(self, real_data_list, generated_graphs):
        num_graphs = len(real_data_list)
        fig, axs = plt.subplots(2, num_graphs, figsize=(4 * num_graphs, 8))

        for i in range(num_graphs):
            ax_real = axs[0, i] if num_graphs > 1 else axs[0]
            ax_gen = axs[1, i] if num_graphs > 1 else axs[1]

            data = real_data_list[i]
            G = nx.Graph()
            edges = data.edge_index.t().tolist()
            G.add_edges_from(edges)
            degrees = [deg for _, deg in G.degree()]
            ax_real.hist(degrees, bins=range(min(degrees), max(degrees) + 2), edgecolor='black', align='left')
            ax_real.set_title(f"Real Graph {i + 1} Degree Dist.")
            ax_real.set_xlabel("Degree")
            ax_real.set_ylabel("Frequency")

            edge_index, node_types = generated_graphs[i]
            Gg = nx.Graph()
            edges_g = edge_index.t().tolist()
            Gg.add_edges_from(edges_g)
            degrees_g = [deg for _, deg in Gg.degree()]
            ax_gen.hist(degrees_g, bins=range(min(degrees_g), max(degrees_g) + 2), edgecolor='black', align='left')
            ax_gen.set_title(f"Generated Graph {i + 1} Degree Dist.")
            ax_gen.set_xlabel("Degree")
            ax_gen.set_ylabel("Frequency")

        plt.tight_layout()
        plt.show(block=True)

    import numpy as np
    def plot_degree_distributions_loglog(self, real_data_list, generated_graphs):
        num_graphs = len(real_data_list)
        fig, axs = plt.subplots(2, num_graphs, figsize=(4 * num_graphs, 8))

        for i in range(num_graphs):
            ax_real = axs[0, i] if num_graphs > 1 else axs[0]
            ax_gen = axs[1, i] if num_graphs > 1 else axs[1]

            data = real_data_list[i]
            G = nx.Graph()
            G.add_edges_from(data.edge_index.t().tolist())
            degrees = [deg for _, deg in G.degree()]
            unique_deg, counts = np.unique(degrees, return_counts=True)
            ax_real.scatter(unique_deg, counts, marker='o')

            mask = (unique_deg > 0) & (counts > 0)
            log_deg = np.log10(unique_deg[mask])
            log_counts = np.log10(counts[mask])
            slope, intercept = np.polyfit(log_deg, log_counts, 1)
            fit_x = np.linspace(log_deg.min(), log_deg.max(), 100)
            fit_y = slope * fit_x + intercept
            ax_real.plot(10 ** fit_x, 10 ** fit_y, '--r', label=f"slope={slope:.2f}")

            ax_real.set_xscale('log')
            ax_real.set_yscale('log')
            ax_real.set_title(f"Real Graph {i + 1} Degree Dist (log-log)")
            ax_real.set_xlabel("Degree (log)")
            ax_real.set_ylabel("Count (log)")
            ax_real.legend()

            edge_index, node_types = generated_graphs[i]
            Gg = nx.Graph()
            Gg.add_edges_from(edge_index.t().tolist())
            degrees_g = [deg for _, deg in Gg.degree()]
            unique_deg_g, counts_g = np.unique(degrees_g, return_counts=True)
            ax_gen.scatter(unique_deg_g, counts_g, marker='o')

            mask_g = (unique_deg_g > 0) & (counts_g > 0)
            log_deg_g = np.log10(unique_deg_g[mask_g])
            log_counts_g = np.log10(counts_g[mask_g])
            slope_g, intercept_g = np.polyfit(log_deg_g, log_counts_g, 1)
            fit_x_g = np.linspace(log_deg_g.min(), log_deg_g.max(), 100)
            fit_y_g = slope_g * fit_x_g + intercept_g
            ax_gen.plot(10 ** fit_x_g, 10 ** fit_y_g, '--r', label=f"slope={slope_g:.2f}")

            ax_gen.set_xscale('log')
            ax_gen.set_yscale('log')
            ax_gen.set_title(f"Generated Graph {i + 1} Degree Dist (log-log)")
            ax_gen.set_xlabel("Degree (log)")
            ax_gen.set_ylabel("Count (log)")
            ax_gen.legend()

        plt.tight_layout()
        plt.show(block=True)

    def plot_node_degree_loglog(self, real_data_list, generated_graphs):
        num_graphs = len(real_data_list)
        fig, axs = plt.subplots(2, num_graphs, figsize=(4 * num_graphs, 8))

        for i in range(num_graphs):
            ax_real = axs[0, i] if num_graphs > 1 else axs[0]
            ax_gen = axs[1, i] if num_graphs > 1 else axs[1]

            data = real_data_list[i]
            G = nx.Graph()
            G.add_edges_from(data.edge_index.t().tolist())
            degrees = np.array([deg for _, deg in G.degree()])
            sorted_deg = np.sort(degrees)[::-1]
            ax_real.scatter(np.arange(1, len(sorted_deg) + 1), sorted_deg, marker='o')
            ax_real.set_xscale('log')
            ax_real.set_yscale('log')
            ax_real.set_title(f"Real Graph {i + 1} Node Degrees (log-log)")
            ax_real.set_xlabel("Node Rank (log)")
            ax_real.set_ylabel("Degree (log)")

            edge_index, node_types = generated_graphs[i]
            Gg = nx.Graph()
            Gg.add_edges_from(edge_index.t().tolist())
            degrees_g = np.array([deg for _, deg in Gg.degree()])
            sorted_deg_g = np.sort(degrees_g)[::-1]
            ax_gen.scatter(np.arange(1, len(sorted_deg_g) + 1), sorted_deg_g, marker='o')
            ax_gen.set_xscale('log')
            ax_gen.set_yscale('log')
            ax_gen.set_title(f"Generated Graph {i + 1} Node Degrees (log-log)")
            ax_gen.set_xlabel("Node Rank (log)")
            ax_gen.set_ylabel("Degree (log)")

        plt.tight_layout()
        plt.show(block=True)

    def plot_wl_kernel_similarities(self, real_data_list, generated_graphs, bin_width=0.1, n_iter=7):
        def nx_to_grakel(g):
            edges = list(g.edges())
            labels = nx.get_node_attributes(g, "label")
            return (edges, labels)

        g_list = []
        for real_data, (edge_index, node_types) in zip(real_data_list, generated_graphs):
            G_real = nx.Graph()
            G_real.add_edges_from(real_data.edge_index.t().tolist())
            nx.set_node_attributes(
                G_real, {i: int(real_data.y[i].item()) for i in range(real_data.num_nodes)}, "label"
            )
            g_list.append(nx_to_grakel(G_real))

            G_gen = nx.Graph()
            G_gen.add_edges_from(edge_index.t().tolist())
            nx.set_node_attributes(
                G_gen, {i: int(node_types[i].item()) for i in range(len(node_types))}, "label"
            )
            g_list.append(nx_to_grakel(G_gen))

        wl_kernel = WeisfeilerLehman(n_iter=n_iter, normalize=True)

        K = wl_kernel.fit_transform(g_list)

        similarities = [K[i, i + 1] for i in range(0, len(g_list), 2)]

        bins = np.arange(0, 1 + bin_width, bin_width)
        plt.figure(figsize=(6, 4))
        plt.hist(similarities, bins=bins, edgecolor="black", alpha=0.7)
        plt.xlabel("WL Kernel Similarity")
        plt.ylabel("Frequency")
        plt.title("WL Kernel Similarities between Real and Generated Graphs")
        plt.tight_layout()
        plt.show(block=True)

    def plot_sp_kernel_similarities(self, real_data_list, generated_graphs, bin_width=0.1):
        def nx_to_grakel(g):
            edges = list(g.edges())
            labels = nx.get_node_attributes(g, "label")
            return (edges, labels)

        g_list = []
        for real_data, (edge_index, node_types) in zip(real_data_list, generated_graphs):
            G_real = nx.Graph()
            G_real.add_edges_from(real_data.edge_index.t().tolist())
            nx.set_node_attributes(
                G_real, {i: int(real_data.y[i].item()) for i in range(real_data.num_nodes)}, "label"
            )
            g_list.append(nx_to_grakel(G_real))

            G_gen = nx.Graph()
            G_gen.add_edges_from(edge_index.t().tolist())
            nx.set_node_attributes(
                G_gen, {i: int(node_types[i].item()) for i in range(len(node_types))}, "label"
            )
            g_list.append(nx_to_grakel(G_gen))

        sp_kernel = ShortestPath(normalize=True)

        K = sp_kernel.fit_transform(g_list)

        similarities = [K[i, i + 1] for i in range(0, len(g_list), 2)]

        bins = np.arange(0, 1 + bin_width, bin_width)
        plt.figure(figsize=(6, 4))
        plt.hist(similarities, bins=bins, edgecolor="black", alpha=0.7)
        plt.xlabel("SP Kernel Similarity")
        plt.ylabel("Frequency")
        plt.title("SP Kernel Similarities between Real and Generated Graphs")
        plt.tight_layout()
        plt.show(block=True)

    def compute_wl_mmd(self, real_data_list, generated_graphs, n_iter=5):

        def nx_to_grakel(g):
            edges = list(g.edges())
            labels = nx.get_node_attributes(g, "label")
            return (edges, labels)

        real_gk = []
        gen_gk = []

        for real_data, (edge_index, node_types) in zip(real_data_list, generated_graphs):
            G_real = nx.Graph()
            G_real.add_edges_from(real_data.edge_index.t().tolist())
            nx.set_node_attributes(G_real, {i: int(real_data.y[i].item()) for i in range(real_data.num_nodes)}, "label")
            real_gk.append(nx_to_grakel(G_real))

            G_gen = nx.Graph()
            G_gen.add_edges_from(edge_index.t().tolist())
            nx.set_node_attributes(G_gen, {i: int(node_types[i].item()) for i in range(len(node_types))}, "label")
            gen_gk.append(nx_to_grakel(G_gen))

        all_graphs = real_gk + gen_gk
        wl_kernel = WeisfeilerLehman(n_iter=n_iter, normalize=True)

        K = wl_kernel.fit_transform(all_graphs)

        n = len(real_gk)
        m = len(gen_gk)

        K_xx = K[:n, :n]
        K_yy = K[n:, n:]
        K_xy = K[:n, n:]

        mmd2 = (K_xx.sum() - np.trace(K_xx)) / (n * (n - 1)) \
               + (K_yy.sum() - np.trace(K_yy)) / (m * (m - 1)) \
               - 2 * K_xy.mean()

        return mmd2

    def compute_wl_mmd_with_checks(self, real_data_list,
                                   generated_graphs,
                                   n_iter=10,
                                   filter_sim_threshold=None,
                                   verbose=True):

        def nx_to_grakel(g):
            edges = list(g.edges())
            labels = nx.get_node_attributes(g, "label")
            return (edges, labels)

        real_gk = []
        gen_gk = []
        for real_data, (edge_index, node_types) in zip(real_data_list, generated_graphs):
            G_real = nx.Graph()
            G_real.add_edges_from(real_data.edge_index.t().tolist())
            nx.set_node_attributes(G_real,
                                   {i: int(real_data.y[i].item()) for i in range(real_data.num_nodes)},
                                   "label")
            real_gk.append(nx_to_grakel(G_real))

            G_gen = nx.Graph()
            G_gen.add_edges_from(edge_index.t().tolist())
            nx.set_node_attributes(G_gen,
                                   {i: int(node_types[i].item()) for i in range(len(node_types))},
                                   "label")
            gen_gk.append(nx_to_grakel(G_gen))

        n = len(real_gk)
        m = len(gen_gk)
        if n == 0 or m == 0:
            raise ValueError("Empty real or generated list.")

        all_graphs = real_gk + gen_gk
        wl = WeisfeilerLehman(n_iter=n_iter, normalize=True)
        K = wl.fit_transform(all_graphs)

        diag = np.diag(K)
        if verbose:
            print("Kernel diagonal stats: min={:.4f}, mean={:.4f}, max={:.4f}".format(diag.min(), diag.mean(),
                                                                                      diag.max()))
            print("Overall K matrix: min={:.4f}, max={:.4f}".format(K.min(), K.max()))

        pair_sims = [float(K[i, n + i]) for i in range(min(n, m))]
        if verbose:
            print("Example pair similarities (first 10):", pair_sims[:10])

        if filter_sim_threshold is not None:
            keep_idx = [i for i, s in enumerate(pair_sims) if s <= filter_sim_threshold]
            if verbose:
                print(
                    f"Filtering pairs with sim > {filter_sim_threshold}: kept {len(keep_idx)} / {len(pair_sims)} pairs")
            if len(keep_idx) < 2:
                raise ValueError("Too few pairs left after filtering to compute unbiased MMD.")
            real_idx = keep_idx
            gen_idx = [n + i for i in keep_idx]
            K_xx = K[np.ix_(real_idx, real_idx)]
            K_yy = K[np.ix_(gen_idx, gen_idx)]
            K_xy = K[np.ix_(real_idx, gen_idx)]
        else:
            K_xx = K[:n, :n]
            K_yy = K[n:n + m, n:n + m]
            K_xy = K[:n, n:n + m]

        def off_diag_mean(mat):
            sz = mat.shape[0]
            if sz <= 1:
                return float(mat
                             .mean())
            return (mat.sum() - np.trace(mat)) / (sz * (sz - 1))

        mean_xx = off_diag_mean(K_xx)
        mean_yy = off_diag_mean(K_yy)
        mean_xy = K_xy.mean()

        mmd2 = mean_xx + mean_yy - 2.0 * mean_xy

        if verbose:
            print("mean_xx (off-diag): {:.6f}".format(mean_xx))
            print("mean_yy (off-diag): {:.6f}".format(mean_yy))
            print("mean_xy (cross):    {:.6f}".format(mean_xy))
            print("MMD^2:               {:.6f}".format(mmd2))
            if diag.max() > 1.001:
                print(
                    "WARNING: kernel diagonal > 1 (max {:.3f}). Check whether kernel normalization behaved as expected.".format(
                        diag.max()))
            print("Note: for normalized WL kernel, MMD^2 range is [0, 2].")

        return float(mmd2), pair_sims
