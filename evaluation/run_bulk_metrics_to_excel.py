import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from sentence_transformers import SentenceTransformer, util
except ImportError:
    SentenceTransformer = None
    util = None

try:
    from rouge_score import rouge_scorer
except ImportError:
    rouge_scorer = None

try:
    from openpyxl import Workbook
except ImportError:
    Workbook = None

from tests.run_bulk_50_questions import QUESTIONS as BATCH1_QUESTIONS
from tests.run_bulk_50_questions_batch2 import QUESTIONS as BATCH2_QUESTIONS


API_URL = "http://localhost:8000/v1/chat/completions"
HEALTH_URL = "http://localhost:8000/health"
TIMEOUT_SECONDS = 120
BASE_DIR = Path(__file__).resolve().parent

STOPWORDS = {
    "yang", "dan", "atau", "karena", "dengan", "untuk", "pada", "dari", "agar",
    "jika", "saat", "lebih", "bisa", "umumnya", "dapat", "akan", "jadi", "ini",
    "itu", "the", "and", "for", "with", "from", "into", "than", "saat", "apa",
    "kenapa", "mengapa",
}


def _extract_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[.,][0-9]+)?", text.lower())
    result = set()
    for token in tokens:
        normalized = token.replace(",", ".")
        if normalized in STOPWORDS:
            continue
        if len(normalized) <= 2 and not any(ch.isdigit() for ch in normalized):
            continue
        result.add(normalized)
    return result


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return float(numerator / denominator)


def _clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, float(value)))


def _fallback_similarity(a: str, b: str) -> float:
    a_keywords = _extract_keywords(a)
    b_keywords = _extract_keywords(b)
    if not a_keywords or not b_keywords:
        return 0.0
    overlap = len(a_keywords & b_keywords)
    union = len(a_keywords | b_keywords)
    return _safe_ratio(overlap, union)


_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    if SentenceTransformer is None:
        return None
    _MODEL = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return _MODEL


def semantic_similarity(a: str, b: str) -> float:
    if not a.strip() or not b.strip():
        return 0.0

    model = _get_model()
    if model is None or util is None:
        return _clamp(_fallback_similarity(a, b))

    try:
        embeddings = model.encode([a, b], convert_to_tensor=True)
        return _clamp(util.cos_sim(embeddings[0], embeddings[1]).item())
    except Exception:
        return _clamp(_fallback_similarity(a, b))


def rouge_l_score(reference: str, answer: str) -> float:
    if not reference.strip() or not answer.strip():
        return 0.0
    if rouge_scorer is None:
        return _fallback_similarity(reference, answer)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return float(scorer.score(reference, answer)["rougeL"].fmeasure)


def join_sources(sources: list[dict]) -> str:
    parts = []
    for source in sources or []:
        if isinstance(source, dict):
            content = str(source.get("content", "")).strip()
            if content:
                parts.append(content)
            payload = source.get("payload", {}) or {}
            payload_content = str(payload.get("content", "")).strip()
            if payload_content:
                parts.append(payload_content)
    return "\n".join(parts)


def calculate_faithfulness(answer: str, sources: list[dict]) -> float:
    source_text = join_sources(sources)
    if not source_text.strip():
        return 0.0
    source_similarity = semantic_similarity(source_text, answer)
    answer_keywords = _extract_keywords(answer)
    source_keywords = _extract_keywords(source_text)
    support_ratio = _safe_ratio(len(answer_keywords & source_keywords), len(answer_keywords)) if answer_keywords else 0.0
    return _clamp((0.6 * source_similarity) + (0.4 * support_ratio))


def calculate_answer_relevancy(question: str, answer: str) -> float:
    return semantic_similarity(question, answer)


def calculate_answer_correctness(reference: str, answer: str) -> float:
    sim = semantic_similarity(reference, answer)
    rouge = rouge_l_score(reference, answer)
    ref_keywords = _extract_keywords(reference)
    ans_keywords = _extract_keywords(answer)
    keyword_coverage = _safe_ratio(len(ref_keywords & ans_keywords), len(ref_keywords)) if ref_keywords else 0.0
    return _clamp((0.5 * sim) + (0.25 * rouge) + (0.25 * keyword_coverage))


def calculate_context_precision(question: str, reference: str, sources: list[dict]) -> float:
    if not sources:
        return 0.0

    source_scores = []
    question_keywords = _extract_keywords(question)
    reference_keywords = _extract_keywords(reference)
    target_keywords = question_keywords | reference_keywords

    for source in sources:
        source_text = ""
        if isinstance(source, dict):
            source_text = str(source.get("content", "")).strip()
            if not source_text:
                payload = source.get("payload", {}) or {}
                source_text = str(payload.get("content", "")).strip()

        if not source_text:
            source_scores.append(0.0)
            continue

        similarity_to_question = semantic_similarity(question, source_text)
        similarity_to_reference = semantic_similarity(reference, source_text)
        source_keywords = _extract_keywords(source_text)
        keyword_precision = _safe_ratio(len(source_keywords & target_keywords), len(source_keywords)) if source_keywords else 0.0
        source_score = (0.4 * similarity_to_question) + (0.4 * similarity_to_reference) + (0.2 * keyword_precision)
        source_scores.append(_clamp(source_score))

    return _clamp(mean(source_scores)) if source_scores else 0.0


def calculate_answer_precision_recall_f1(reference: str, answer: str) -> tuple[float, float, float]:
    ref_keywords = _extract_keywords(reference)
    ans_keywords = _extract_keywords(answer)

    if not ref_keywords and not ans_keywords:
        return 0.0, 0.0, 0.0

    overlap = len(ref_keywords & ans_keywords)
    precision = _safe_ratio(overlap, len(ans_keywords)) if ans_keywords else 0.0
    recall = _safe_ratio(overlap, len(ref_keywords)) if ref_keywords else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return _clamp(precision), _clamp(recall), _clamp(f1)


def build_reference(question: str) -> str:
    q = question.lower()

    if "klakson" in q:
        return (
            "Klakson mobil yang lemah atau tidak stabil biasanya disebabkan oleh tegangan aki yang menurun, terminal klakson yang kotor, relay klakson bermasalah, atau unit klakson yang mulai rusak. "
            "Pemeriksaan awal meliputi aki, fuse, relay, dan sambungan terminal klakson."
        )
    if any(k in q for k in ["lampu", "headlight", "headlamp", "bohlam", "ground", "alternator"]) and not "wiper" in q:
        return (
            "Lampu mobil yang redup biasanya disebabkan oleh aki lemah, alternator yang pengisiannya lemah, sambungan ground yang buruk, atau bohlam yang menua. "
            "Pemeriksaan awal meliputi tegangan aki dan alternator, kondisi bohlam, konektor, dan titik grounding."
        )
    if "wiper" in q:
        return (
            "Wiper mobil yang lambat atau seret biasanya disebabkan oleh motor wiper yang melemah, linkage yang kotor atau seret, tegangan aki yang rendah, atau hambatan pada sambungan mekanis. "
            "Pemeriksaan awal meliputi motor wiper, aki, linkage, dan pelumasan sambungan."
        )
    if any(k in q for k in ["bearing", "roda", "humming", "gemuruh", "dengung"]):
        return (
            "Suara dengung atau gemuruh dari roda biasanya mengarah ke wheel bearing yang aus, kurang pelumasan, atau kontaminasi air dan kotoran. "
            "Jika dibiarkan, kestabilan kendaraan menurun dan kerusakan hub roda dapat memburuk. Pemeriksaan awal meliputi kelonggaran roda dan suara saat roda diputar."
        )
    if any(k in q for k in ["kopling", "pressure plate"]):
        return (
            "Kopling manual yang selip biasanya ditandai rpm naik tetapi kecepatan tidak bertambah sebanding. Penyebab umumnya adalah kampas kopling aus, pressure plate melemah, permukaan kopling terkena oli, atau free play kopling tidak sesuai. "
            "Pemeriksaan awal dilakukan pada free play pedal dan gejala selip saat beban tinggi."
        )
    if any(k in q for k in ["setir", "power steering", "steering rack"]):
        return (
            "Setir yang terasa berat biasanya disebabkan oleh tekanan ban rendah, oli power steering berkurang, pompa power steering melemah, atau gangguan pada steering rack dan linkage kemudi. "
            "Pemeriksaan awal meliputi tekanan ban, level oli power steering, kebocoran, dan suara pompa."
        )
    if "fuel pump" in q or "tekanan bahan bakar" in q or "ngempos" in q:
        return (
            "Fuel pump yang lemah biasanya menyebabkan mesin sulit dihidupkan, tersendat saat akselerasi, atau kehilangan tenaga karena tekanan bahan bakar rendah. "
            "Penyebab lain bisa berupa suplai listrik ke pompa yang tidak stabil atau filter bahan bakar yang kotor. Pemeriksaan awal meliputi suara priming, tekanan bahan bakar, dan kondisi filter."
        )
    if "busi" in q or "spark plug" in q or "ignition" in q:
        return (
            "Busi yang cepat kotor, hitam, basah, atau fouling biasanya disebabkan oleh campuran bahan bakar terlalu kaya, pengapian lemah, oli yang masuk ke ruang bakar, atau heat range busi yang tidak sesuai. "
            "Kondisi ini dapat menyebabkan misfire, idle kasar, dan mesin sulit dihidupkan. Pemeriksaan awal meliputi warna busi, sistem pengapian, campuran bahan bakar, dan konsumsi oli."
        )
    if "catalytic converter" in q or "gas buang" in q:
        return (
            "Catalytic converter yang tersumbat dapat membuat tenaga mesin menurun, aliran gas buang terhambat, dan konsumsi bahan bakar memburuk. "
            "Penyebabnya bisa berasal dari misfire berkepanjangan, pembakaran tidak sempurna, atau kerusakan internal material katalis. Pemeriksaan awal meliputi riwayat misfire, gejala hambatan pada knalpot, dan kode kerusakan mesin."
        )
    if "radiator fan" in q or "fan radiator" in q or "kipas radiator" in q:
        return (
            "Radiator fan yang tidak bekerja dapat menyebabkan suhu mesin naik saat macet atau idle lama karena pelepasan panas radiator tidak maksimal. "
            "Penyebabnya bisa berupa motor fan rusak, sekring putus, relay bermasalah, atau sensor suhu tidak memberi sinyal dengan benar. Pemeriksaan awal meliputi putaran kipas, sekring, relay, dan sensor suhu."
        )
    if "check engine" in q:
        return (
            "Lampu check engine yang tetap menyala menandakan ada gangguan yang terdeteksi pada sensor, sistem emisi, pengapian, atau sistem bahan bakar. "
            "Mesin bisa tetap hidup normal, tetapi pemindaian kode kesalahan tetap diperlukan agar penyebabnya diketahui dengan tepat."
        )
    if "refrigerant" in q or "freon" in q or "ac mobil" in q or "ac kurang dingin" in q:
        return (
            "Refrigerant atau freon AC yang berkurang biasanya disebabkan oleh kebocoran pada selang, sambungan, evaporator, kondensor, atau seal kompresor. "
            "Akibatnya AC menjadi kurang dingin dan kompresor bekerja lebih berat. Pemeriksaan awal meliputi tekanan refrigerant, kebocoran, kondisi sambungan, dan kompresor."
        )
    return "Jawaban seharusnya relevan dengan topik otomotif yang ditanyakan dan sesuai dengan pengetahuan pada knowledge base."


def ensure_backend_ready() -> None:
    response = requests.get(HEALTH_URL, timeout=(5, 10))
    response.raise_for_status()


def evaluate_question(question: str) -> dict:
    reference = build_reference(question)
    response = requests.post(
        API_URL,
        json={"query": question, "use_rag": True},
        timeout=(10, TIMEOUT_SECONDS),
    )
    response.raise_for_status()
    data = response.json()

    answer = str((data.get("answer", {}) or {}).get("id", "")).strip()
    sources = data.get("sources", []) or []
    trace = data.get("trace", {}) or {}

    faithfulness = calculate_faithfulness(answer, sources)
    relevancy = calculate_answer_relevancy(question, answer)
    correctness = calculate_answer_correctness(reference, answer)
    context_precision = calculate_context_precision(question, reference, sources)
    precision, recall, f1 = calculate_answer_precision_recall_f1(reference, answer)

    return {
        "question": question,
        "reference_answer": reference,
        "answer": answer,
        "sources_count": len(sources),
        "query_type": trace.get("query_type"),
        "use_rag": trace.get("use_rag"),
        "llm_strategy": trace.get("llm_strategy"),
        "faithfulness": round(faithfulness, 4),
        "answer_relevancy": round(relevancy, 4),
        "answer_correctness": round(correctness, 4),
        "context_precision": round(context_precision, 4),
        "answer_precision": round(precision, 4),
        "answer_recall": round(recall, 4),
        "answer_f1": round(f1, 4),
        "status": "OK" if answer else "EMPTY",
    }


def save_outputs(rows: list[dict]) -> dict:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = BASE_DIR / f"bulk_metrics_{timestamp}.csv"
    json_path = BASE_DIR / f"bulk_metrics_{timestamp}.json"
    xlsx_path = BASE_DIR / f"bulk_metrics_{timestamp}.xlsx"

    fieldnames = [
        "question",
        "reference_answer",
        "answer",
        "sources_count",
        "query_type",
        "use_rag",
        "llm_strategy",
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "context_precision",
        "answer_precision",
        "answer_recall",
        "answer_f1",
        "status",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "avg_faithfulness": round(mean([r["faithfulness"] for r in rows]), 4) if rows else 0.0,
        "avg_answer_relevancy": round(mean([r["answer_relevancy"] for r in rows]), 4) if rows else 0.0,
        "avg_answer_correctness": round(mean([r["answer_correctness"] for r in rows]), 4) if rows else 0.0,
        "avg_context_precision": round(mean([r["context_precision"] for r in rows]), 4) if rows else 0.0,
        "avg_answer_precision": round(mean([r["answer_precision"] for r in rows]), 4) if rows else 0.0,
        "avg_answer_recall": round(mean([r["answer_recall"] for r in rows]), 4) if rows else 0.0,
        "avg_answer_f1": round(mean([r["answer_f1"] for r in rows]), 4) if rows else 0.0,
        "total_questions": len(rows),
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": rows}, f, ensure_ascii=False, indent=2)

    output_files = {
        "csv": str(csv_path),
        "json": str(json_path),
    }

    if Workbook is not None:
        wb = Workbook()
        ws = wb.active
        ws.title = "Bulk Metrics"
        ws.append(fieldnames)
        for row in rows:
            ws.append([row.get(field, "") for field in fieldnames])

        summary_sheet = wb.create_sheet("Summary")
        summary_sheet.append(["metric", "value"])
        for key, value in summary.items():
            summary_sheet.append([key, value])

        wb.save(xlsx_path)
        output_files["xlsx"] = str(xlsx_path)

    return output_files | summary


def main() -> None:
    ensure_backend_ready()
    all_questions = BATCH1_QUESTIONS + BATCH2_QUESTIONS
    rows = []

    print(f"Evaluating {len(all_questions)} questions for Faithfulness, Answer Relevancy, and Answer Correctness...")
    for index, question in enumerate(all_questions, start=1):
        print(f"[{index}/{len(all_questions)}] {question}")
        try:
            rows.append(evaluate_question(question))
        except Exception as exc:
            rows.append(
                {
                    "question": question,
                    "reference_answer": build_reference(question),
                    "answer": f"ERROR: {exc}",
                    "sources_count": 0,
                    "query_type": None,
                    "use_rag": None,
                    "llm_strategy": None,
                    "faithfulness": 0.0,
                    "answer_relevancy": 0.0,
                    "answer_correctness": 0.0,
                    "context_precision": 0.0,
                    "answer_precision": 0.0,
                    "answer_recall": 0.0,
                    "answer_f1": 0.0,
                    "status": "ERROR",
                }
            )

    outputs = save_outputs(rows)
    print(f"Average Faithfulness      : {outputs['avg_faithfulness']}")
    print(f"Average Answer Relevancy  : {outputs['avg_answer_relevancy']}")
    print(f"Average Answer Correctness: {outputs['avg_answer_correctness']}")
    print(f"Average Context Precision : {outputs['avg_context_precision']}")
    print(f"Average Answer Precision  : {outputs['avg_answer_precision']}")
    print(f"Average Answer Recall     : {outputs['avg_answer_recall']}")
    print(f"Average Answer F1         : {outputs['avg_answer_f1']}")
    print(f"CSV saved to  : {outputs['csv']}")
    if "xlsx" in outputs:
        print(f"XLSX saved to : {outputs['xlsx']}")
    else:
        print("XLSX was not created because openpyxl is not installed. CSV is Excel-ready.")


if __name__ == "__main__":
    main()
