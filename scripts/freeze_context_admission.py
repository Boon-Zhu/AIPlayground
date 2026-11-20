"""冻结一轮 Context 冲突报告与阶段 2 准入清单。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.context_admission import freeze_context_admission


def main() -> None:
    parser = argparse.ArgumentParser(
        description="生成并冻结 Context 冲突报告、阶段 2 准入清单和指纹回执"
    )
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--criteria", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    decision = freeze_context_admission(
        round_id=args.round_id,
        splits_path=args.splits,
        observations_path=args.observations,
        criteria_path=args.criteria,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "status": decision.status,
                "round_id": decision.manifest["round_id"],
                "manifest": str(decision.manifest_path),
                "report": str(decision.report_path),
                "reasons": decision.report["decision"].get("reasons", []),
            },
            ensure_ascii=False,
        )
    )
    if decision.status != "allow":
        sys.exit(2)


if __name__ == "__main__":
    main()
