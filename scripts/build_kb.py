"""Create or refresh the small bilingual knowledge base CSV."""

from pathlib import Path

from src.config import DEFAULT_CONFIG
from src.data.build_knowledge_base import build_from_iterable, save_knowledge_base

SAMPLE_ROWS = [
    {
        "id": 1,
        "title": "US OPT application",
        "language": "en",
        "url": "https://example.com/opt",
        "content": "OPT lets F-1 students work after graduation. Apply via DSO, get I-20, file Form I-765 with USCIS.",
    },
    {
        "id": 1.1,
        "title": "OPT grace period",
        "language": "en",
        "url": "https://example.com/opt-grace",
        "content": "Standard post-completion OPT allows a 60-day grace period after your EAD end date to prepare to depart, transfer, or change status.",
    },
    {
        "id": 2,
        "title": "赴美留学签证流程",
        "language": "zh",
        "url": "https://example.com/visa",
        "content": "申请美国留学签证需要I-20、SEVIS缴费收据、财力证明和面签预约。",
    },
    {
        "id": 3,
        "title": "中英文混合示例",
        "language": "mixed",
        "url": "https://example.com/mixed",
        "content": "OPT申请需要先向学校提交材料，然后向USCIS寄送I-765表，注意grace period。",
    },
]


def main() -> None:
    csv_path: Path = DEFAULT_CONFIG.paths.knowledge_base_csv
    df = build_from_iterable(SAMPLE_ROWS)
    save_knowledge_base(df, csv_path)
    print(f"Knowledge base written to {csv_path}")


if __name__ == "__main__":
    main()
