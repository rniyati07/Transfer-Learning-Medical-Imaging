"""Run Phase 2B from the project root. Intermediate outputs only."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_audit import audit_integrity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / 'config/defaults.json').read_text(encoding='utf-8-sig'))
    dataset = args.dataset_root or ROOT / config['paths']['dataset_root']
    output = ROOT / config['paths']['results'] / 'audit_stage'
    inventory, issues, summary = audit_integrity(dataset, config['dataset']['metadata_filename'])
    output.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(output / 'integrity_inventory.csv', index=False)
    issues.to_csv(output / 'integrity_issues.csv', index=False)
    (output / 'integrity_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('Phase 2B inventory generated:', output)
    print('No files removed. Final audit and known duplicate review pending Phase 2C.')


if __name__ == '__main__':
    main()
