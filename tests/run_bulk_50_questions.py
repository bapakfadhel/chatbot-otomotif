import csv
import json
from datetime import datetime
from pathlib import Path

import requests


API_URL = "http://localhost:8000/v1/chat/completions"
HEALTH_URL = "http://localhost:8000/health"
TIMEOUT_SECONDS = 120

QUESTIONS = [
    "Kenapa klakson mobil terdengar lemah?",
    "Apa penyebab klakson mobil bunyinya tidak nyaring?",
    "Apa yang harus dicek jika klakson mobil kadang bunyi kadang tidak?",
    "Apa dampak aki lemah terhadap bunyi klakson?",
    "Apa hubungan relay klakson dengan klakson yang lemah?",
    "Kenapa lampu utama mobil menjadi redup?",
    "Apa penyebab lampu mobil redup saat malam hari?",
    "Apa hubungan alternator lemah dengan lampu depan redup?",
    "Apa yang harus dicek jika headlamp mobil tidak seterang biasanya?",
    "Apa dampak ground kelistrikan yang buruk pada lampu mobil?",
    "Kenapa wiper mobil bergerak lambat?",
    "Apa penyebab motor wiper lemah?",
    "Apa yang perlu dicek jika wiper mobil berat saat hujan?",
    "Apa dampak linkage wiper kotor?",
    "Kenapa visibilitas saat hujan bisa menurun karena wiper lambat?",
    "Kenapa bearing roda mobil berbunyi dengung?",
    "Apa penyebab suara gemuruh dari area roda saat mobil melaju?",
    "Apa ciri wheel bearing mulai rusak?",
    "Apa yang harus dicek jika roda mengeluarkan suara humming saat kecepatan naik?",
    "Apa dampak bearing roda aus pada kestabilan mobil?",
    "Kenapa kopling manual bisa selip?",
    "Apa penyebab rpm naik tapi kecepatan mobil tidak ikut naik pada mobil manual?",
    "Apa dampak kampas kopling aus?",
    "Apa hubungan free play kopling dengan kopling selip?",
    "Apa pemeriksaan awal jika kopling mobil manual terasa selip?",
    "Kenapa setir mobil terasa berat?",
    "Apa penyebab power steering terasa berat saat belok?",
    "Apa hubungan tekanan ban rendah dengan setir berat?",
    "Apa yang harus dicek jika oli power steering berkurang?",
    "Apa dampak steering rack bermasalah pada kemudi?",
    "Kenapa fuel pump yang lemah membuat mobil susah start?",
    "Apa penyebab mobil tersendat saat akselerasi karena fuel pump?",
    "Apa hubungan tekanan bahan bakar rendah dengan performa mesin?",
    "Apa yang harus dicek jika fuel pump terdengar lemah?",
    "Apa dampak filter bensin kotor terhadap fuel pump?",
    "Kenapa busi cepat kotor?",
    "Apa penyebab busi berwarna hitam atau basah?",
    "Apa hubungan campuran bahan bakar terlalu kaya dengan busi kotor?",
    "Apa dampak busi fouling pada idle mesin?",
    "Apa yang harus dicek jika busi cepat menghitam?",
    "Kenapa catalytic converter bisa tersumbat?",
    "Apa dampak catalytic converter yang tersumbat pada tenaga mesin?",
    "Apa hubungan misfire jangka panjang dengan catalytic converter?",
    "Apa tanda aliran gas buang terhambat?",
    "Apa yang harus dicek jika catalytic converter diduga bermasalah?",
    "Kenapa tekanan ban yang terlalu rendah membuat mobil terasa berat?",
    "Apa dampak tekanan ban rendah terhadap konsumsi bahan bakar?",
    "Apa yang harus dicek jika mobil terasa kurang stabil karena ban?",
    "Kenapa radiator fan yang tidak bekerja bisa menyebabkan overheat?",
    "Kenapa check engine light tetap menyala walaupun mesin masih hidup normal?",
]

FALLBACK_PATTERNS = [
    "Maaf, saya tidak dapat memberikan jawaban yang baik saat ini.",
    "Maaf, sistem ini hanya mendukung pertanyaan seputar otomotif.",
    "tidak ada konteks atau informasi yang cukup",
]


def classify_status(answer_text: str, sources: list) -> str:
    if not answer_text.strip():
        return "EMPTY"
    if any(pattern.lower() in answer_text.lower() for pattern in FALLBACK_PATTERNS):
        return "FALLBACK"
    if sources:
        return "OK_WITH_SOURCES"
    return "OK_NO_SOURCES"


def ask_question(question: str) -> dict:
    response = requests.post(
        API_URL,
        json={"query": question, "use_rag": True},
        timeout=(10, TIMEOUT_SECONDS),
    )
    response.raise_for_status()
    data = response.json()

    answer = data.get("answer", {}) or {}
    answer_id = str(answer.get("id", "")).strip()
    sources = data.get("sources", []) or []
    trace = data.get("trace", {}) or {}

    return {
        "question": question,
        "answer": answer_id,
        "sources_count": len(sources),
        "use_rag": trace.get("use_rag"),
        "query_type": trace.get("query_type"),
        "llm_strategy": trace.get("llm_strategy"),
        "status": classify_status(answer_id, sources),
    }


def ensure_backend_ready() -> None:
    response = requests.get(HEALTH_URL, timeout=(5, 10))
    response.raise_for_status()


def save_results(results: list[dict]) -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).resolve().parents[1] / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"bulk_50_results_{timestamp}.json"
    csv_path = output_dir / f"bulk_50_results_{timestamp}.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "question",
                "answer",
                "sources_count",
                "use_rag",
                "query_type",
                "llm_strategy",
                "status",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    return json_path, csv_path


def print_summary(results: list[dict]) -> None:
    total = len(results)
    ok_with_sources = sum(1 for item in results if item["status"] == "OK_WITH_SOURCES")
    ok_no_sources = sum(1 for item in results if item["status"] == "OK_NO_SOURCES")
    fallback = sum(1 for item in results if item["status"] == "FALLBACK")
    empty = sum(1 for item in results if item["status"] == "EMPTY")

    print(f"Total questions : {total}")
    print(f"OK with sources : {ok_with_sources}")
    print(f"OK no sources   : {ok_no_sources}")
    print(f"Fallback        : {fallback}")
    print(f"Empty           : {empty}")


def main() -> None:
    results = []
    print(f"Running {len(QUESTIONS)} questions against {API_URL}")

    try:
        ensure_backend_ready()
    except Exception as exc:
        print(f"Backend is not ready: {exc}")
        print("Pastikan backend Docker sudah hidup dan endpoint /health merespons.")
        return

    for index, question in enumerate(QUESTIONS, start=1):
        print(f"[{index}/{len(QUESTIONS)}] {question}")
        try:
            result = ask_question(question)
        except requests.Timeout:
            result = {
                "question": question,
                "answer": "ERROR: request timed out",
                "sources_count": 0,
                "use_rag": None,
                "query_type": None,
                "llm_strategy": None,
                "status": "TIMEOUT",
            }
        except Exception as exc:
            result = {
                "question": question,
                "answer": f"ERROR: {exc}",
                "sources_count": 0,
                "use_rag": None,
                "query_type": None,
                "llm_strategy": None,
                "status": "ERROR",
            }
        results.append(result)

    json_path, csv_path = save_results(results)
    print_summary(results)
    print(f"JSON saved to: {json_path}")
    print(f"CSV saved to : {csv_path}")


def run_with_partial_save() -> None:
    results = []
    print(f"Running {len(QUESTIONS)} questions against {API_URL}")

    try:
        ensure_backend_ready()
    except Exception as exc:
        print(f"Backend is not ready: {exc}")
        print("Pastikan backend Docker sudah hidup dan endpoint /health merespons.")
        return

    try:
        for index, question in enumerate(QUESTIONS, start=1):
            print(f"[{index}/{len(QUESTIONS)}] {question}")
            try:
                result = ask_question(question)
            except requests.Timeout:
                result = {
                    "question": question,
                    "answer": "ERROR: request timed out",
                    "sources_count": 0,
                    "use_rag": None,
                    "query_type": None,
                    "llm_strategy": None,
                    "status": "TIMEOUT",
                }
            except Exception as exc:
                result = {
                    "question": question,
                    "answer": f"ERROR: {exc}",
                    "sources_count": 0,
                    "use_rag": None,
                    "query_type": None,
                    "llm_strategy": None,
                    "status": "ERROR",
                }
            results.append(result)
    except KeyboardInterrupt:
        print("\nRun interrupted by user. Saving partial results...")

    json_path, csv_path = save_results(results)
    print_summary(results)
    print(f"JSON saved to: {json_path}")
    print(f"CSV saved to : {csv_path}")


if __name__ == "__main__":
    run_with_partial_save()
