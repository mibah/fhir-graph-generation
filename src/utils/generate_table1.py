import json
import os
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Any
from datetime import datetime


def extract_patient_data(json_file: Path) -> Dict[str, Any]:
    with open(json_file, 'r') as f:
        data = json.load(f)

    attributes = data.get('attributes', {})
    patient_info = {
        'patient_id': attributes.get('patient_reference', 'Unknown'),
    }

    demographics = attributes.get('demographics', {})
    patient_info.update({
        'age': demographics.get('Age', None),
        'sex': demographics.get('Sex', 'Unknown'),
        'state': demographics.get('State', 'Unknown'),
    })

    nodes = data.get('nodes', [])
    conditions = []
    encounters = []
    all_times = []

    for node in nodes:
        node_attrs = node.get('attributes', {})
        label = node_attrs.get('label', '')
        time_str = node_attrs.get('time', '')

        if label.startswith('Condition:'):
            code = node_attrs.get('code', 'Unknown')
            conditions.append({
                'code': code,
                'time': time_str
            })
            if time_str:
                all_times.append(time_str)

        elif label.startswith('Encounter:'):
            encounters.append({
                'code': node_attrs.get('code', 'Unknown'),
                'time': time_str
            })
            if time_str:
                all_times.append(time_str)

    patient_info['num_conditions'] = len(conditions)
    patient_info['num_encounters'] = len(encounters)
    patient_info['conditions'] = conditions
    patient_info['encounters'] = encounters

    patient_info['main_diagnosis'] = conditions[0]['code'] if conditions else None

    if all_times:
        all_times_sorted = sorted(all_times)
        patient_info['earliest_date'] = all_times_sorted[0]
        patient_info['latest_date'] = all_times_sorted[-1]
    else:
        patient_info['earliest_date'] = None
        patient_info['latest_date'] = None

    return patient_info


def calculate_statistics(patients: List[Dict[str, Any]]) -> Dict[str, Any]:
    stats = {}

    stats['total_n'] = len(patients)

    ages = [p['age'] for p in patients if p['age'] is not None]
    if ages:
        stats['age_mean'] = sum(ages) / len(ages)
        stats['age_std'] = (sum((x - stats['age_mean']) ** 2 for x in ages) / len(ages)) ** 0.5
        stats['age_median'] = sorted(ages)[len(ages) // 2]
        stats['age_min'] = min(ages)
        stats['age_max'] = max(ages)

    sex_counts = defaultdict(int)
    for p in patients:
        sex_counts[p['sex']] += 1
    stats['sex_distribution'] = dict(sex_counts)

    state_counts = defaultdict(int)
    for p in patients:
        state_counts[p['state']] += 1
    stats['state_distribution'] = dict(state_counts)

    earliest_dates = [p['earliest_date'] for p in patients if p['earliest_date']]
    latest_dates = [p['latest_date'] for p in patients if p['latest_date']]

    if earliest_dates:
        earliest_dates_filtered = [d for d in earliest_dates if not d.startswith('2099') and not d.startswith('1901')]
        latest_dates_filtered = [d for d in latest_dates if not d.startswith('2099') and not d.startswith('1901')]

        if earliest_dates_filtered:
            stats['study_period_start'] = min(earliest_dates_filtered)
            stats['study_period_end'] = max(latest_dates_filtered) if latest_dates_filtered else max(
                earliest_dates_filtered)

        years = []
        for p in patients:
            if p['earliest_date']:
                try:
                    year = p['earliest_date'][:4]
                    if year != '2099' and year != '1901':
                        years.append(year)
                except:
                    pass

        if years:
            year_counts = Counter(years)
            stats['year_distribution'] = dict(sorted(year_counts.items()))

    main_diagnoses = [p['main_diagnosis'] for p in patients if p['main_diagnosis']]
    if main_diagnoses:
        diagnosis_counts = Counter(main_diagnoses)
        stats['top_diagnoses'] = dict(diagnosis_counts.most_common(10))

    all_diagnoses = []
    for p in patients:
        for condition in p['conditions']:
            all_diagnoses.append(condition['code'])

    if all_diagnoses:
        all_diagnosis_counts = Counter(all_diagnoses)
        stats['top_all_diagnoses'] = dict(all_diagnosis_counts.most_common(10))

    encounter_counts = [p['num_encounters'] for p in patients]
    if encounter_counts:
        stats['encounters_mean'] = sum(encounter_counts) / len(encounter_counts)
        stats['encounters_median'] = sorted(encounter_counts)[len(encounter_counts) // 2]
        stats['encounters_min'] = min(encounter_counts)
        stats['encounters_max'] = max(encounter_counts)

    condition_counts = [p['num_conditions'] for p in patients]
    if condition_counts:
        stats['conditions_mean'] = sum(condition_counts) / len(condition_counts)
        stats['conditions_median'] = sorted(condition_counts)[len(condition_counts) // 2]
        stats['conditions_min'] = min(condition_counts)
        stats['conditions_max'] = max(condition_counts)

    return stats


def format_table1(stats: Dict[str, Any]) -> str:
    table = []
    table.append("=" * 80)
    table.append("Table 1. Baseline Characteristics of Study Population")
    table.append("=" * 80)
    table.append(f"{'Characteristic':<50} {'Value':<30}")
    table.append("-" * 80)

    table.append(f"{'Total patients, n':<50} {stats['total_n']:<30}")
    table.append("")

    if 'study_period_start' in stats:
        table.append("STUDY PERIOD")
        table.append("-" * 80)
        table.append(f"{'Data collection period':<50} {stats['study_period_start']} to {stats['study_period_end']}")
        table.append("")

    table.append("DEMOGRAPHICS")
    table.append("-" * 80)

    if 'age_mean' in stats:
        table.append(f"{'Age, years':<50}")
        table.append(f"{'  Mean ± SD':<50} {stats['age_mean']:.1f} ± {stats['age_std']:.1f}")
        table.append(
            f"{'  Median (Range)':<50} {stats['age_median']:.1f} ({stats['age_min']:.1f}-{stats['age_max']:.1f})")
    table.append("")

    table.append(f"{'Sex, n (%)':<50}")
    for sex, count in sorted(stats['sex_distribution'].items()):
        pct = (count / stats['total_n']) * 100
        table.append(f"{'  ' + sex:<50} {count} ({pct:.1f}%)")
    table.append("")

    table.append(f"{'Geographic region, n (%)':<50}")
    sorted_states = sorted(stats['state_distribution'].items(), key=lambda x: x[1], reverse=True)
    for state, count in sorted_states[:5]:
        pct = (count / stats['total_n']) * 100
        table.append(f"{'  ' + state:<50} {count} ({pct:.1f}%)")
    if len(sorted_states) > 5:
        other_count = sum(c for _, c in sorted_states[5:])
        other_pct = (other_count / stats['total_n']) * 100
        table.append(f"{'  Other':<50} {other_count} ({other_pct:.1f}%)")
    table.append("")

    table.append("CLINICAL CHARACTERISTICS")
    table.append("-" * 80)

    if 'top_diagnoses' in stats:
        table.append(f"{'Primary diagnosis, n (%)':<50}")
        top_10_items = list(stats['top_diagnoses'].items())[:10]
        for code, count in top_10_items:
            pct = (count / stats['total_n']) * 100
            table.append(f"{'  ' + code:<50} {count} ({pct:.1f}%)")

        top_10_total = sum(count for _, count in top_10_items)
        coverage_pct = (top_10_total / stats['total_n']) * 100
        table.append(f"{'  Coverage of top 10':<50} {top_10_total}/{stats['total_n']} ({coverage_pct:.1f}%)")
        table.append("")

    if 'encounters_mean' in stats:
        table.append(f"{'Number of encounters per patient':<50}")
        table.append(f"{'  Mean':<50} {stats['encounters_mean']:.1f}")
        table.append(
            f"{'  Median (Range)':<50} {stats['encounters_median']:.0f} ({stats['encounters_min']}-{stats['encounters_max']})")
    table.append("")

    if 'conditions_mean' in stats:
        table.append(f"{'Number of diagnoses per patient':<50}")
        table.append(f"{'  Mean':<50} {stats['conditions_mean']:.1f}")
        table.append(
            f"{'  Median (Range)':<50} {stats['conditions_median']:.0f} ({stats['conditions_min']}-{stats['conditions_max']})")

    table.append("=" * 80)
    table.append("Values are presented as n (%), mean ± SD, or median (range).")
    table.append("SD = standard deviation")
    table.append("=" * 80)

    return "\n".join(table)


def create_html_table(stats: Dict[str, Any]) -> str:
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <style>
            body {{
                font-family: 'Times New Roman', Times, serif;
                max-width: 900px;
                margin: 40px auto;
                padding: 20px;
                background-color: #fff;
            }}
            h2 {{
                text-align: center;
                font-size: 14pt;
                margin-bottom: 20px;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin: 20px 0;
                font-size: 11pt;
            }}
            th {{
                text-align: left;
                padding: 10px;
                border-bottom: 2px solid #000;
                font-weight: bold;
            }}
            td {{
                padding: 8px 10px;
                border: none;
            }}
            .section-header {{
                font-weight: bold;
                padding-top: 15px;
                border-top: 1px solid #ccc;
            }}
            .indent {{
                padding-left: 30px;
            }}
            .footer {{
                font-size: 9pt;
                font-style: italic;
                margin-top: 10px;
                color: #555;
            }}
            .top-border {{
                border-top: 2px solid #000;
            }}
        </style>
    </head>
    <body>
        <h2>Table 1. Baseline Characteristics of Study Population</h2>
        <table>
            <thead>
                <tr>
                    <th>Characteristic</th>
                    <th>Value</th>
                </tr>
            </thead>
            <tbody>
                <tr class="top-border">
                    <td><strong>Total patients, n</strong></td>
                    <td><strong>{stats['total_n']}</strong></td>
                </tr>
    """

    if 'study_period_start' in stats:
        html += f"""
                <tr>
                    <td colspan="2" class="section-header">STUDY PERIOD</td>
                </tr>
                <tr>
                    <td>Data collection period</td>
                    <td>{stats['study_period_start']} to {stats['study_period_end']}</td>
                </tr>
        """

    html += """
                <tr>
                    <td colspan="2" class="section-header">DEMOGRAPHICS</td>
                </tr>
    """

    if 'age_mean' in stats:
        html += f"""
                <tr>
                    <td>Age, years</td>
                    <td></td>
                </tr>
                <tr>
                    <td class="indent">Mean ± SD</td>
                    <td>{stats['age_mean']:.1f} ± {stats['age_std']:.1f}</td>
                </tr>
                <tr>
                    <td class="indent">Median (Range)</td>
                    <td>{stats['age_median']:.1f} ({stats['age_min']:.1f}-{stats['age_max']:.1f})</td>
                </tr>
        """

    html += """
                <tr>
                    <td>Sex, n (%)</td>
                    <td></td>
                </tr>
    """
    for sex, count in sorted(stats['sex_distribution'].items()):
        pct = (count / stats['total_n']) * 100
        html += f"""
                <tr>
                    <td class="indent">{sex}</td>
                    <td>{count} ({pct:.1f}%)</td>
                </tr>
        """

    html += """
                <tr>
                    <td>Geographic region, n (%)</td>
                    <td></td>
                </tr>
    """
    sorted_states = sorted(stats['state_distribution'].items(), key=lambda x: x[1], reverse=True)
    for state, count in sorted_states[:5]:
        pct = (count / stats['total_n']) * 100
        html += f"""
                <tr>
                    <td class="indent">{state}</td>
                    <td>{count} ({pct:.1f}%)</td>
                </tr>
        """
    if len(sorted_states) > 5:
        other_count = sum(c for _, c in sorted_states[5:])
        other_pct = (other_count / stats['total_n']) * 100
        html += f"""
                <tr>
                    <td class="indent">Other</td>
                    <td>{other_count} ({other_pct:.1f}%)</td>
                </tr>
        """

    html += """
                <tr>
                    <td colspan="2" class="section-header">CLINICAL CHARACTERISTICS</td>
                </tr>
    """

    if 'top_diagnoses' in stats:
        html += """
                <tr>
                    <td>Primary diagnosis, n (%)</td>
                    <td></td>
                </tr>
        """
        top_10_items = list(stats['top_diagnoses'].items())[:10]
        for code, count in top_10_items:
            pct = (count / stats['total_n']) * 100
            html += f"""
                <tr>
                    <td class="indent">{code}</td>
                    <td>{count} ({pct:.1f}%)</td>
                </tr>
            """

        top_10_total = sum(count for _, count in top_10_items)
        coverage_pct = (top_10_total / stats['total_n']) * 100
        html += f"""
                <tr>
                    <td class="indent"><em>Coverage of top 10</em></td>
                    <td><em>{top_10_total}/{stats['total_n']} ({coverage_pct:.1f}%)</em></td>
                </tr>
        """

    if 'encounters_mean' in stats:
        html += f"""
                <tr>
                    <td>Number of encounters per patient</td>
                    <td></td>
                </tr>
                <tr>
                    <td class="indent">Mean</td>
                    <td>{stats['encounters_mean']:.1f}</td>
                </tr>
                <tr>
                    <td class="indent">Median (Range)</td>
                    <td>{stats['encounters_median']:.0f} ({stats['encounters_min']}-{stats['encounters_max']})</td>
                </tr>
        """

    if 'conditions_mean' in stats:
        html += f"""
                <tr>
                    <td>Number of diagnoses per patient</td>
                    <td></td>
                </tr>
                <tr>
                    <td class="indent">Mean</td>
                    <td>{stats['conditions_mean']:.1f}</td>
                </tr>
                <tr>
                    <td class="indent">Median (Range)</td>
                    <td>{stats['conditions_median']:.0f} ({stats['conditions_min']}-{stats['conditions_max']})</td>
                </tr>
        """

    html += """
            </tbody>
        </table>
        <div class="footer">
            Values are presented as n (%), mean ± SD, or median (range).<br>
            SD = standard deviation
        </div>
    </body>
    </html>
    """

    return html


def generate_table1(data_folder: str, output_folder: str = None):
    data_path = Path(data_folder)
    if not data_path.exists():
        raise FileNotFoundError(f"Data folder not found: {data_folder}")

    if output_folder is None:
        output_folder = data_folder
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    json_files = list(data_path.glob("*.json"))
    if not json_files:
        raise ValueError(f"No JSON files found in {data_folder}")

    print(f"Found {len(json_files)} JSON files")

    patients = []
    for json_file in json_files:
        try:
            patient_data = extract_patient_data(json_file)
            patients.append(patient_data)
        except Exception as e:
            print(f"Warning: Error processing {json_file.name}: {e}")

    print(f"Successfully processed {len(patients)} patient files")

    stats = calculate_statistics(patients)

    text_table = format_table1(stats)

    text_output = output_path / "Table1.txt"
    with open(text_output, 'w') as f:
        f.write(text_table)
    print(f"\nText table saved to: {text_output}")

    html_table = create_html_table(stats)
    html_output = output_path / "Table1.html"
    with open(html_output, 'w') as f:
        f.write(html_table)
    print(f"HTML table saved to: {html_output}")

    print("\n" + text_table)

    return stats, text_table, html_table


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python generate_table1.py <data_folder> [output_folder]")
        print("\nExample: python generate_table1.py ./patient_data ./output")
        sys.exit(1)

    data_folder = sys.argv[1]
    output_folder = sys.argv[2] if len(sys.argv) > 2 else None

    generate_table1(data_folder, output_folder)
