import sys
import os
import torch
import json
from pathlib import Path

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)

from src.configurations.configurator import Configurator
from src.utils.pyg_loader import HeteroJSONDataset
from src.utils.generation_utils import analyze_dataset
from src.nn_models.GVAE_paris_experi import VariationalGCNEncoder, ConditionalVGAE

from src.analysis.code_feature_correlation_analysis import run_code_feature_correlation_interface
from src.analysis.embedding_space_viz_interface import run_embedding_space_viz_interface
from src.analysis.code_embedding_visualization import run_code_embedding_viz_interface
from src.analysis.analyze_bottleneck_FINAL import run_bottleneck_analysis_interface
from src.analysis.mi_zpool_analysis import run_mi_zpool_analysis_interface
from src.analysis.mi_frequency_control_analysis import run_mi_frequency_control_interface
from src.analysis.latent_space_analysis import run_latent_space_analysis_interface
from src.evaluation.evaluate_sequence_generation import evaluate_sequence_generation_interface
from singleEval_test_h_struct_information import run_h_struct_information_test_interface



class AnalysisConfig:

    MODEL_TYPE = "dynamic"
    checkpoint_dir = "checkpoints"

    checkpoint_dir = f"checkpoints/paris_vgae"
    checkpoint_dir = f"loss_experi_retrieval_sup_graph_gat_read"
    checkpoint_dir = f"checkpoints/loss_experi_retrieval_sup_graph_gat_read"
    checkpoint_dir = f"checkpoints/loss_experi_no_edge_clean_end_plainsup_graph_gat_read"

    checkpoint_dir = f"checkpoints/skip_experi_sup_graph_gat_read_small_c77_I_guess"
    checkpoint_dir = f"checkpoints/loss_experi_no_edge_sup_graph_gat_read_some_smaller_data"
    checkpoint_dir = f"checkpoints/skip_retrieval_sup_graph_gat_read"
    checkpoint_dir = f"checkpoints/skip_experi_metastasis_sup_graph_gat_read"
    checkpoint_dir = f"checkpoints/skip_experi_sup_graph_gat_read"
    checkpoint_dir = f"checkpoints/loss_experi_no_edge_dynamic"

    CHECKPOINT_DIR = os.path.join(project_root, checkpoint_dir)
    CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    MODEL_CONFIG_PATH = os.path.join(CHECKPOINT_DIR, "best_model_config.json")
    ROUTER_PATH = os.path.join(CHECKPOINT_DIR, "patient_routing.pt")

    CONFIG_YAML = "/Users/mibahn/PycharmProjects/graph-learning/src/configurations/sup_graph_gat_config.yaml"
    CONFIG_NAME = "sup_graph_gat_config.yaml"

    ANALYSES = {
        'trajectory_embedding': False,
        'bottleneck': False,
        'information_boundary': False,
        'patient_embedding_viz': False,
        'h_struct_information': False,
        'batch_code_test': False,
        'hierarchical_boundary': False,
        'latent_space_analysis': True,
        'code_feature_correlation': False,
        'embedding_space_viz': False,
        'patient_embedding_viz_drg': False,
        'encounter_embedding_viz_drg': False,
        'code_embedding_viz': False,
        'mi_zpool': False,
        'mi_freq_control': False,
        'sequence_generation': False,
    }


    ANALYSES = {
        'trajectory_embedding': True,
        'bottleneck': True,
        'information_boundary': True,
        'patient_embedding_viz': True,
        'h_struct_information': True,
        'batch_code_test': True,
        'hierarchical_boundary': True,
        'latent_space_analysis': True,
        'code_feature_correlation': True,
        'embedding_space_viz': True,
        'patient_embedding_viz_drg': True,
        'encounter_embedding_viz_drg': True,
        'code_embedding_viz': False,
        'mi_zpool': False,
        'mi_freq_control': False,
        'sequence_generation': True,
        'h_struct_auc_comparison': True,

    }


    MAX_PATIENTS = None
    FORCE_FRESH_PROCESSING = True

    H_STRUCT_TEST_CODES = ['C77']

    LATENT_SPACE_PARAMS = {
        'output_dir': 'latent_analysis_results',
        'auc_threshold': 0.65,
        'head_fraction': 0.05,
        'tail_fraction': 0.80,
    }

    CODE_FEATURE_PARAMS = {
        'output_dir': 'feature_correlation_results',
        'results_dir': 'latent_analysis_results',
        'compute_mi': True,
        'mi_clusters': 50,
        'good_threshold': 0.70,
        'bad_threshold': 0.55,
    }

    EMBEDDING_VIZ_PARAMS = {
        'output_dir': 'embedding_visualizations',
        'feature_results_dir': 'feature_correlation_results',
    }

    MI_ZPOOL_PARAMS = {
        'output_dir': 'mi_zpool_results',
        'n_neighbors': 3,
        'min_positive': 10,
    }

    MI_FREQ_CONTROL_PARAMS = {
        'mi_results_path': 'mi_zpool_results/mi_zpool_per_code.json',
        'output_dir': 'mi_freq_control_results',
    }

    SEQUENCE_GENERATION_PARAMS = {
        'output_dir': 'sequence_generation_results',
        'prefix_strategy': '70pct',
        'generation_mode': 'sampling',
        'stop_mode': 'sampling',
        'threshold': 0.5,
        'generation_topk': 10,
        'next_topk_values': (5, 10),
        'random_state': 42,
    }


def build_model(model_type, model_cfg, device, dataset=None):
    print(f"\n{'='*70}")
    print(f"BUILDING MODEL: {model_type}")
    print(f"{'='*70}\n")

    encoder = VariationalGCNEncoder(
        model_cfg['in_channels'],
        model_cfg['latent_dim'],
        model_cfg['context_dim'],
        num_labels=model_cfg['classes']
    ).to(device)

    if model_type == "hard_moe":
        from src.nn_models.patient_routing import PatientRouter
        from src.nn_models.GVAE_moe_hard import build_hard_moe_model

        router = PatientRouter(num_experts=model_cfg.get('num_experts', 5))
        router.load(AnalysisConfig.ROUTER_PATH)
        print(f"✓ Loaded router with {model_cfg.get('num_experts', 5)} experts")

        model = build_hard_moe_model(
            encoder,
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size'],
            router=router
        ).to(device)

    elif model_type == "no_edge_clean_end_plain":
        from src.nn_models.GVAE_paris_experi_loss_no_edge_clean_end import (
            VariationalGCNEncoder as VariationalGCNEncoder_NoEdge,
            ConditionalVGAE as ConditionalVGAE_NoEdge
        )
        encoder = VariationalGCNEncoder_NoEdge(
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['context_dim'],
            num_labels=model_cfg['classes']
        ).to(device)

        model = ConditionalVGAE_NoEdge(
            encoder,
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size']
        ).to(device)

        print(f"✓ Built no_edge_clean_end model (clean END node handling)")

    elif model_type == "no_edge_clean":
        from src.nn_models.GVAE_paris_experi_loss_no_edge_clean import (
            VariationalGCNEncoder as VariationalGCNEncoder_NoEdge,
            ConditionalVGAE as ConditionalVGAE_NoEdge
        )
        encoder = VariationalGCNEncoder_NoEdge(
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['context_dim'],
            num_labels=model_cfg['classes']
        ).to(device)

        model = ConditionalVGAE_NoEdge(
            encoder,
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size']
        ).to(device)

        print(f"✓ Built no_edge_clean_end model (clean END node handling)")

    elif model_type == "dynamic":
        from src.nn_models.GVAE_paris_experi_loss_no_edge_clean_dynamic import (
            VariationalGCNEncoder as VariationalGCNEncoder_NoEdge,
            ConditionalVGAE as ConditionalVGAE_NoEdge
        )
        encoder = VariationalGCNEncoder_NoEdge(
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['context_dim'],
            num_labels=model_cfg['classes']
        ).to(device)

        model = ConditionalVGAE_NoEdge(
            encoder,
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size']
        ).to(device)

        print(f"✓ Built no_edge_clean_end model (clean END node handling)")


    elif model_type == "paris":
        from src.nn_models.GVAE_paris import ConditionalVGAE as ConditionalVGAE_paris
        from src.nn_models.GVAE_paris import VariationalGRUEncoder as VariationalGRUEncoder_paris

        encoder = VariationalGRUEncoder_paris(
            num_node_types=model_cfg['classes'] + 2,
            out_channels=model_cfg['latent_dim'],
            hidden_dim=512
        )

        model = ConditionalVGAE_paris(
            encoder,
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size']
        ).to(device)

        print("✓ PARIS model loaded (paper-faithful VGAE)")

    elif model_type == "soft_moe":
        from src.nn_models.GVAE_moe import build_moe_model

        model = build_moe_model(
            encoder,
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size'],
            num_experts=model_cfg.get('num_experts', 5)
        ).to(device)

    elif model_type == "vanilla":
        model = ConditionalVGAE(
            encoder,
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size']
        ).to(device)

    elif model_type == "skip":
        from src.nn_models.GVAE_paris_experi_loss_skip import ConditionalVGAE as ConditionalVGAE_skip
        from src.nn_models.GVAE_paris_experi_loss_skip import VariationalGCNEncoder as VariationalGCNEncoder_skip

        encoder = VariationalGCNEncoder_skip(
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            context_dim=model_cfg['context_dim'],
            num_labels=model_cfg['classes']
        ).to(device)

        model = ConditionalVGAE_skip(
            encoder,
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size']
        ).to(device)
    elif model_type == "attention":
        from src.nn_models.GVAE_paris_experi_attention_full import ConditionalVGAE as ConditionalVGAE_attention
        from src.nn_models.GVAE_paris_experi_attention_full import VariationalGCNEncoder as VariationalGCNEncoder_attention

        encoder = VariationalGCNEncoder_attention(
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            context_dim=model_cfg['context_dim'],
            num_labels=model_cfg['classes']
        ).to(device)

        model = ConditionalVGAE_attention(
            encoder,
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size']
        ).to(device)

    elif model_type == "augmented_z":
        from src.nn_models.GVAE_paris_experi_loss_z_augmented import ConditionalVGAE as ConditionalVGAE_augmented_z
        from src.nn_models.GVAE_paris_experi_loss_z_augmented import VariationalGCNEncoder as VariationalGCNEncoder_augmented_z

        encoder = VariationalGCNEncoder_augmented_z(
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            context_dim=model_cfg['context_dim'],
            num_labels=model_cfg['classes']
        ).to(device)

        model = ConditionalVGAE_augmented_z(
            encoder,
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size']
        ).to(device)

    elif model_type == "basic":
        from src.nn_models.GVAE_paris_experi_basic_tracked import ConditionalVGAE as ConditionalVGAE_basic
        from src.nn_models.GVAE_paris_experi_basic_tracked import VariationalGCNEncoder as VariationalGCNEncoder_basic

        encoder = VariationalGCNEncoder_basic(
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            num_labels=model_cfg['classes']
        ).to(device)

        model = ConditionalVGAE_basic(
            encoder,
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size']
        ).to(device)

    elif model_type == "tail_expert":
        import numpy as np
        n = len(dataset)
        q = 0.8
        cutoff = int(np.quantile(np.arange(n), q))
        train_indices = list(range(0, cutoff))

        from src.nn_models.GVAE_tail_expert import build_tail_expert_model
        model = build_tail_expert_model(
            encoder, model_cfg['in_channels'], model_cfg['latent_dim'], model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size'],
            id_to_label=dataset.id_to_labels_map,
            train_indices=train_indices,
            dataset=dataset,
            lambda_chapter=1.0,
            lambda_within=0.5,
            lambda_tail=7.0,
        )
        torch.save({
            'head_indices': model.head_indices,
            'tail_indices': model.tail_indices,
        }, 'checkpoints/head_tail_indices.pt')
        print(f"Saved head/tail indices to checkpoints/")

    elif model_type == "aux_head":
        from src.nn_models.GVAE_aux_head import build_model
        model = build_model(encoder, model_cfg['in_channels'],
                            model_cfg['latent_dim'],
                            model_cfg['classes'],
                            largest_encounter_size=model_cfg['largest_encounter_size'],
                            use_aux_head=True, lambda_aux=1.4)
    elif model_type == "hier":
        from src.nn_models.GVAE_hierarchical import build_hierarchical_model
        model = build_hierarchical_model(
            encoder, model_cfg['in_channels'],
                            model_cfg['latent_dim'],
                            model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size'],
            id_to_label=dataset.id_to_labels_map,
            lambda_chapter=1.0,
            lambda_within=0.5,
        )

    elif model_type == "logit":
        from src.nn_models.GVAE_paris_experi_logit_adjusted import VariationalGCNEncoder as VariationalGCNEncoder_logit, ConditionalVGAE as ConditionalVGAE_logit
        encoder = VariationalGCNEncoder_logit(model_cfg['in_channels'], model_cfg['latent_dim'], model_cfg['context_dim'], num_labels=model_cfg['classes']).to(device)
        model = ConditionalVGAE_logit(encoder, model_cfg['in_channels'], model_cfg['latent_dim'], model_cfg['classes'],
                                largest_encounter_size=model_cfg['largest_encounter_size'], dataset=dataset).to(device)

    elif model_type == "retrieval":
        from src.nn_models.GVAE_paris_experi_retrieval import build_retrieval_model

        encoder = VariationalGCNEncoder(
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['context_dim'],
            num_labels=model_cfg['classes']
        ).to(device)

        model = build_retrieval_model(
            encoder=encoder,
            in_channels=model_cfg['in_channels'],
            latent_dim=model_cfg['latent_dim'],
            classes=model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size'],
            id_to_label=dataset.id_to_labels_map,
            embedding_dim=768,
            temperature=0.07,
            retrieval_weight=100.0
        ).to(device)

        print(f"✓ Built retrieval model (embedding_dim=768, temp=0.07)")

    elif model_type == "skip_retrieval":
        from src.nn_models.GVAE_paris_experi_retrieval_skip import (
            VariationalGCNEncoder as VariationalGCNEncoder_SkipRetrieval,
            build_combined_model
        )

        encoder = VariationalGCNEncoder_SkipRetrieval(
            model_cfg['in_channels'],
            model_cfg['latent_dim'],
            model_cfg['context_dim'],
            num_labels=model_cfg['classes']
        ).to(device)

        model = build_combined_model(
            encoder=encoder,
            in_channels=model_cfg['in_channels'],
            latent_dim=model_cfg['latent_dim'],
            classes=model_cfg['classes'],
            largest_encounter_size=model_cfg['largest_encounter_size'],
            embedding_dim=768,
            temperature=0.07,
            retrieval_weight=100.0
        ).to(device)

        print(f"✓ Built combined Skip+Retrieval model")
        print(f"  - Skip connections: interval={model.skip_interval}, weight={model.skip_weight}")
        print(f"  - Retrieval: embedding_dim=768, temp=0.07")

    else:
        raise ValueError(f"Model type '{model_type}' not fully implemented yet. Use 'vanilla', 'hard_moe', or 'soft_moe'.")

    print(f"✓ Built {model_type} model")
    return model



def run_all_analyses():

    print("\n" + "="*70)
    print("MASTER ANALYSIS RUNNER")
    print("="*70)
    print(f"\nModel Type: {AnalysisConfig.MODEL_TYPE}")
    print(f"Max Patients: {AnalysisConfig.MAX_PATIENTS}")
    print(f"\nEnabled Analyses:")
    for name, enabled in AnalysisConfig.ANALYSES.items():
        status = "✓" if enabled else "✗"
        print(f"  {status} {name}")
    print("="*70 + "\n")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    if AnalysisConfig.FORCE_FRESH_PROCESSING:
        import shutil
        processed_dir = "/Users/mibahn/PycharmProjects/gg/data/paris/processed"
        if os.path.exists(processed_dir):
            shutil.rmtree(processed_dir)
            print(f"✓ Deleted processed dir: {processed_dir}\n")

    configurator = Configurator()
    config = configurator.get_config(
        AnalysisConfig.CONFIG_YAML,
        AnalysisConfig.CONFIG_NAME
    )
    main_context = configurator.get_main_context(None)

    data_path = main_context['data_file_path']
    print(f"✓ Data path: {data_path}")

    print("\nAnalyzing dataset metadata...")
    data_meta = analyze_dataset(os.path.join(data_path, "raw"))
    largest_encounter_size = data_meta["largest_encounter_size"]

    print(f"✓ Metadata:")
    print(f"  - Largest encounter size: {largest_encounter_size}")
    print(f"  - Largest trajectory length: {data_meta['largest_trajectory_length']}")

    print("\nLoading dataset...")
    dataset = HeteroJSONDataset(
        root=data_path,
        label_codes=main_context['icd_codes'],
        context_drop=main_context['context_drop'],
        super_node=False,
        embedding_type=main_context['embedding_type'],
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True,
        init_feature_dim=64
    )

    if not getattr(dataset, 'meta', None):
        meta_path = os.path.join(dataset.processed_dir, "meta.pt")
        dataset.meta = torch.load(meta_path)

    print(f"✓ Dataset: {len(dataset)} patients")
    print(f"✓ Meta entries: {len(dataset.meta)}\n")

    print("Loading model configuration...")
    with open(AnalysisConfig.MODEL_CONFIG_PATH) as f:
        model_cfg = json.load(f)
    print("✓ Model config loaded")

    model = build_model(AnalysisConfig.MODEL_TYPE, model_cfg, device, dataset)

    print("\nLoading checkpoint weights...")
    model.load_state_dict(torch.load(AnalysisConfig.CHECKPOINT_PATH, map_location=device))
    model.eval()
    print(f"✓ Trained {AnalysisConfig.MODEL_TYPE} model loaded (latent dim: {model_cfg['latent_dim']})\n")

    results = {}

    if AnalysisConfig.ANALYSES.get('h_struct_auc_comparison'):
        results['h_struct_auc_comparison'] = run_h_struct_information_test_interface(
            model, dataset, device, test_codes=AnalysisConfig.H_STRUCT_TEST_CODES
        )

    if AnalysisConfig.ANALYSES['sequence_generation']:
        print("\n" + "=" * 70)
        print("RUNNING: Sequence Generation Evaluation")
        print("=" * 70 + "\n")
        try:
            results['sequence_generation'] = evaluate_sequence_generation_interface(
                model, dataset, device,
                max_patients=AnalysisConfig.MAX_PATIENTS,
                model_name=AnalysisConfig.MODEL_TYPE,
                **AnalysisConfig.SEQUENCE_GENERATION_PARAMS
            )
            print("✓ Sequence generation evaluation complete\n")
        except Exception as e:
            print(f"✗ Sequence generation evaluation failed: {e}\n")
            import traceback
            traceback.print_exc()
            results['sequence_generation'] = None

    if AnalysisConfig.ANALYSES['mi_zpool']:
        print("\n" + "=" * 70)
        print("RUNNING: I(c; z_pool) — KSG estimator")
        print("=" * 70 + "\n")
        try:
            results['mi_zpool'] = run_mi_zpool_analysis_interface(
                model, dataset, device,
                max_patients=AnalysisConfig.MAX_PATIENTS,
                **AnalysisConfig.MI_ZPOOL_PARAMS,
            )
            print("✓ MI(c; z_pool) analysis complete\n")
        except Exception as e:
            print(f"✗ MI(c; z_pool) analysis failed: {e}\n")
            import traceback;
            traceback.print_exc()
            results['mi_zpool'] = None

    if AnalysisConfig.ANALYSES['mi_freq_control']:
        print("\n" + "=" * 70)
        print("RUNNING: MI frequency-controlled analysis")
        print("=" * 70 + "\n")
        if results.get('mi_zpool') is None:
            print("⚠ requires mi_zpool to have run successfully — skipping")
            results['mi_freq_control'] = None
        else:
            try:
                results['mi_freq_control'] = run_mi_frequency_control_interface(
                    model, dataset, device,
                    max_patients=AnalysisConfig.MAX_PATIENTS,
                    **AnalysisConfig.MI_FREQ_CONTROL_PARAMS,
                )
                print("✓ MI frequency control analysis complete\n")
            except Exception as e:
                print(f"✗ MI frequency control analysis failed: {e}\n")
                import traceback;
                traceback.print_exc()
                results['mi_freq_control'] = None

    if AnalysisConfig.ANALYSES['latent_space_analysis']:
        print("\n" + "=" * 70)
        print("RUNNING: Latent Space Analysis")
        print("=" * 70 + "\n")
        try:
            results['latent_space_analysis'] = run_latent_space_analysis_interface(
                model, dataset, device,
                max_patients=AnalysisConfig.MAX_PATIENTS,
                **AnalysisConfig.LATENT_SPACE_PARAMS
            )
            print("✓ Latent space analysis complete\n")
        except Exception as e:
            print(f"✗ Latent space analysis failed: {e}\n")
            import traceback
            traceback.print_exc()
            results['latent_space_analysis'] = None

    if AnalysisConfig.ANALYSES['code_feature_correlation']:
        print("\n" + "=" * 70)
        print("RUNNING: Code Feature Correlation Analysis")
        print("=" * 70 + "\n")
        try:
            results['code_feature_correlation'] = run_code_feature_correlation_interface(
                model, dataset, device,
                max_patients=AnalysisConfig.MAX_PATIENTS,
                **AnalysisConfig.CODE_FEATURE_PARAMS
            )
            print("✓ Code feature correlation analysis complete\n")
        except Exception as e:
            print(f"✗ Code feature correlation analysis failed: {e}\n")
            import traceback
            traceback.print_exc()
            results['code_feature_correlation'] = None

    if AnalysisConfig.ANALYSES['embedding_space_viz']:
        print("\n" + "=" * 70)
        print("RUNNING: Embedding Space Visualization")
        print("=" * 70 + "\n")

        if (results.get('latent_space_analysis') is None or
                results.get('code_feature_correlation') is None):
            print("⚠ WARNING: embedding_space_viz requires both:")
            print("  - latent_space_analysis (for AUC data)")
            print("  - code_feature_correlation (for feature data & MI)")
            print("  Please enable these analyses first!")
            results['embedding_space_viz'] = None
        else:
            try:
                results['embedding_space_viz'] = run_embedding_space_viz_interface(
                    model, dataset, device,
                    max_patients=AnalysisConfig.MAX_PATIENTS,
                    **AnalysisConfig.EMBEDDING_VIZ_PARAMS
                )
                print("✓ Embedding space visualization complete\n")
            except Exception as e:
                print(f"✗ Embedding space visualization failed: {e}\n")
                import traceback
                traceback.print_exc()
                results['embedding_space_viz'] = None

    if AnalysisConfig.ANALYSES['code_embedding_viz']:
        print("\n" + "=" * 70)
        print("RUNNING: Code Embedding Visualization")
        print("=" * 70 + "\n")
        try:
            results['code_embedding_viz'] = run_code_embedding_viz_interface(
                model, dataset, device,
                max_patients=AnalysisConfig.MAX_PATIENTS,
                output_dir='code_embedding_viz'
            )
            print("✓ Code embedding visualization complete\n")
        except Exception as e:
            print(f"✗ Code embedding visualization failed: {e}\n")
            import traceback
            traceback.print_exc()
            results['code_embedding_viz'] = None

    if AnalysisConfig.ANALYSES['bottleneck']:
        print("\n" + "="*70)
        print("RUNNING: Bottleneck Analysis")
        print("="*70 + "\n")
        try:
            results['bottleneck'] = run_bottleneck_analysis_interface(
                model, dataset, device,
                max_patients=AnalysisConfig.MAX_PATIENTS,
                model_name=AnalysisConfig.MODEL_TYPE,
                retention_bin_edges=(0.5, 0.8, 1.0),
                save_tex=True,
            )
            print("✓ Bottleneck analysis complete\n")
        except Exception as e:
            print(f"✗ Bottleneck analysis failed: {e}\n")
            import traceback
            traceback.print_exc()
            results['bottleneck'] = None
    print("\n" + "="*70)
    print("ANALYSIS SUMMARY")
    print("="*70)

    successful = sum(1 for v in results.values() if v is not None)
    total = len(results)

    print(f"\nCompleted: {successful}/{total} analyses")
    print("\nStatus:")
    for name, result in results.items():
        status = "✓" if result is not None else "✗"
        print(f"  {status} {name}")

    print("\n" + "="*70)
    print("ALL ANALYSES COMPLETE!")
    print("="*70 + "\n")

    return results



if __name__ == "__main__":
    results = run_all_analyses()

