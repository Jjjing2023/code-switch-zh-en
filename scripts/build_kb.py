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
        "id": 1.2,
        "title": "CPT specifics",
        "language": "en",
        "url": "https://example.com/cpt",
        "content": "CPT (Curricular Practical Training) is authorized by your DSO for work tied to your curriculum while you are still a student; it must be approved before starting work and is limited to your study period.",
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
    {
        "id": 4,
        "title": "Academic paper structure",
        "language": "en",
        "url": "https://example.com/academic",
        "content": "Typical English academic paper structure: title, abstract (~200 words), introduction, literature review, methodology, results, discussion, conclusion, references.",
    },
    {
        "id": 5,
        "title": "Financial aid basics",
        "language": "en",
        "url": "https://example.com/aid",
        "content": "Grants and scholarships generally do not require repayment; loans must be repaid with interest.",
    },
    {
        "id": 6,
        "title": "Campus housing renewal",
        "language": "en",
        "url": "https://example.com/housing",
        "content": "Campus housing renewal deadlines are typically in spring. Missing the deadline often means joining a waitlist or securing off-campus housing; contact the housing office immediately.",
    },
    {
        "id": 7,
        "title": "Insurance waiver policy",
        "language": "en",
        "url": "https://example.com/insurance",
        "content": "Some universities allow waivers if you have comparable health insurance. Check waiver deadlines and required proof with Student Health Services.",
    },
    {
        "id": 7.1,
        "title": "Insurance waiver policy (zh)",
        "language": "zh",
        "url": "https://example.com/insurance-zh",
        "content": "部分大学允许在已有同等保障的健康保险时申请豁免。请查 waiver 截止日期并与学生健康中心确认所需证明。",
    },
    {
        "id": 8,
        "title": "Vaccine requirements",
        "language": "zh",
        "url": "https://example.com/vaccine",
        "content": "入学前通常需要MMR、Tdap等疫苗接种记录，并携带官方证明；部分学校要求体检报告和结核筛查。",
    },
    {
        "id": 8.1,
        "title": "Vaccine requirements (en)",
        "language": "en",
        "url": "https://example.com/vaccine-en",
        "content": "Before enrollment, universities often require proof of MMR and Tdap vaccinations and may require TB screening; bring official records.",
    },
    {
        "id": 9,
        "title": "HK Chinese criminal cases trend",
        "language": "mixed",
        "url": "https://example.com/hk-crime-trend",
        "content": "Recent reports note Chinese-language criminal cases increased in the Hong Kong District Court, while the Court of First Instance did not see a comparable rise; consult official judiciary statistics for current figures.",
    },
    {
        "id": 10,
        "title": "HK DOJ prosecution report download",
        "language": "mixed",
        "url": "https://www.doj.gov.hk",
        "content": "Prosecution reports can be downloaded from Hong Kong DOJ: EN www.doj.gov.hk/eng/public/yrreviewpd2013.html, ZH www.doj.gov.hk/chi/public/yrreviewpd2013.html.",
    },
]


def main() -> None:
    csv_path: Path = DEFAULT_CONFIG.paths.knowledge_base_csv
    df = build_from_iterable(SAMPLE_ROWS)
    save_knowledge_base(df, csv_path)
    print(f"Knowledge base written to {csv_path}")


if __name__ == "__main__":
    main()
