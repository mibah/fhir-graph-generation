import os
import json
import random
import tempfile
from datetime import datetime, timedelta


def generate_time_sequence(n):
    base = datetime(2020, 1, 1)
    return [
        (base + timedelta(days=30 * i)).strftime("%Y-%m-%d")
        for i in range(n)
    ]


def _make_unique_suffix(patient_id, global_counter):
    return f"p{patient_id}_n{global_counter}"


def _atomic_write_json(obj, output_path):
    d = os.path.dirname(output_path)
    os.makedirs(d, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, output_path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def generated_sequence_to_patient_json(
    generated_obj,
    dataset,
    patient_id,
):
    nodes = []
    edges = []

    if isinstance(generated_obj, list) and len(generated_obj) == 1:
        generated_obj = generated_obj[0]

    global_node_counter = 0
    encounter_idx_written = 0

    for _t, (edges_tensor, node_types_tensor) in enumerate(generated_obj):
        active_codes = (node_types_tensor == 1).nonzero(as_tuple=True)[0].tolist()
        active_codes = [idx for idx in active_codes if idx != 0]

        encounter_codes = []
        typed_codes = []

        for code_idx in active_codes:
            code_name = dataset.id_to_labels_map.get(code_idx, f"UNK_{code_idx}")
            code_type = dataset.id_to_labels_map_with_types.get(code_name, "Condition")

            if code_type == "Encounter":
                encounter_codes.append(code_name)
            else:
                typed_codes.append((code_idx, code_name, code_type))

        if len(typed_codes) == 0:
            continue

        encounter_time = generate_time_sequence(encounter_idx_written + 1)[-1]
        encounter_code = encounter_codes[0] if len(encounter_codes) > 0 else "AMB"

        enc_suffix = _make_unique_suffix(patient_id, global_node_counter)
        global_node_counter += 1
        enc_key = f"Encounter:{enc_suffix}"

        nodes.append({
            "key": enc_key,
            "attributes": {
                "label": enc_key,
                "time": encounter_time,
                "code": encounter_code
            }
        })

        local_to_global = {}

        for local_idx, (_code_idx, code_name, code_type) in enumerate(typed_codes, start=1):
            node_suffix = _make_unique_suffix(patient_id, global_node_counter)
            global_node_counter += 1
            node_key = f"{code_type}:{node_suffix}"

            nodes.append({
                "key": node_key,
                "attributes": {
                    "label": node_key,
                    "time": encounter_time,
                    "code": code_name
                }
            })

            edges.append({
                "source": node_key,
                "target": enc_key,
                "key": f"{node_key}-encounter-{enc_key}",
                "undirected": False,
                "attributes": {"label": "encounter"}
            })

            local_to_global[local_idx] = node_key

        if edges_tensor is not None and edges_tensor.numel() > 0:
            for src, tgt in edges_tensor.t().tolist():
                if src == 0 or tgt == 0:
                    continue
                if src in local_to_global and tgt in local_to_global:
                    source_key = local_to_global[src]
                    target_key = local_to_global[tgt]
                    edges.append({
                        "source": source_key,
                        "target": target_key,
                        "key": f"{source_key}-rel-{target_key}",
                        "undirected": False,
                        "attributes": {"label": "co_occurrence"}
                    })

        encounter_idx_written += 1

    all_keys = [n["key"] for n in nodes]
    suffixes = [k.split(":", 1)[1] for k in all_keys]
    assert len(set(all_keys)) == len(all_keys), \
        f"Doppelte volle Node-Keys bei Patient {patient_id}"
    assert len(set(suffixes)) == len(suffixes), \
        f"Doppelte Suffixe (nach ':') bei Patient {patient_id} – Loader würde kollidieren"

    patient_json = {
        "nodes": nodes,
        "edges": edges,
        "attributes": {
            "class": "paris",
            "patient_reference": str(patient_id),
            "mortality": "alive",
            "readmission": "NA",
            "drg": "1fg",
            "demographics": {
                "Age": random.randint(20, 90),
                "Sex": random.choice(["male", "female"]),
                "State": "DE-NW"
            }
        }
    }

    return patient_json


def save_generated_patient_json(
    generated_obj,
    dataset,
    output_path,
    patient_id,
):
    patient_json = generated_sequence_to_patient_json(
        generated_obj, dataset, patient_id
    )

    n_nodes = len(patient_json["nodes"])
    n_encounters = sum(
        1 for n in patient_json["nodes"]
        if n["key"].startswith("Encounter:")
    )
    if n_nodes < 10 or n_encounters < 2:
        return False

    _atomic_write_json(patient_json, output_path)

    return True


def save_generated_batch_as_jsons(
    generated_objects,
    dataset,
    output_dir,
    start_id=0,
):
    synth_dir = os.path.join(output_dir, "synth")
    os.makedirs(synth_dir, exist_ok=True)

    for f in os.listdir(synth_dir):
        if f.startswith(".tmp_"):
            try:
                os.remove(os.path.join(synth_dir, f))
            except OSError:
                pass

    saved = 0
    skipped = 0

    for i, gen_obj in enumerate(generated_objects):
        patient_id = start_id + i
        output_path = os.path.join(
            synth_dir, f"patient_synth_{patient_id}.json"
        )
        if save_generated_patient_json(gen_obj, dataset, output_path, patient_id):
            saved += 1
        else:
            skipped += 1

    print(f"✓ Saved {saved} synthetic patients to {synth_dir} "
          f"({skipped} skipped: too small)")
