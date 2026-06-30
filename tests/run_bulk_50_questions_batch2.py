import csv
import json
from datetime import datetime
from pathlib import Path

import requests


API_URL = "http://localhost:8000/v1/chat/completions"
HEALTH_URL = "http://localhost:8000/health"
TIMEOUT_SECONDS = 120

QUESTIONS = [
    "Apa yang menyebabkan klakson mobil kadang berbunyi pelan?",
    "Kenapa klakson bisa tidak stabil saat digunakan?",
    "Apa dampak terminal klakson yang kotor?",
    "Mengapa aki yang lemah bisa memengaruhi klakson?",
    "Apa pemeriksaan awal jika klakson mobil tidak sekuat biasanya?",
    "Kenapa lampu mobil terlihat makin redup saat mesin idle?",
    "Apa pengaruh alternator yang lemah terhadap lampu utama?",
    "Apa penyebab bohlam lampu depan terasa kurang terang?",
    "Kenapa sambungan ground yang jelek bisa membuat lampu redup?",
    "Apa yang harus dicek jika headlight redup terus?",
    "Apa penyebab wiper mobil terasa seret saat bergerak?",
    "Kenapa wiper menjadi lambat ketika hujan deras?",
    "Apa hubungan aki lemah dengan gerakan wiper yang lambat?",
    "Apa efek sambungan wiper yang kotor pada kinerja wiper?",
    "Apa yang perlu dicek saat wiper bekerja lambat?",
    "Kenapa suara bearing roda makin jelas saat kecepatan naik?",
    "Apa penyebab dengung dari roda saat mobil melaju?",
    "Kenapa wheel bearing yang rusak memengaruhi kestabilan kendaraan?",
    "Apa tanda awal bearing roda mulai aus?",
    "Apa yang harus diperiksa jika ada suara gemuruh dari roda?",
    "Kenapa kampas kopling yang aus bisa membuat mobil selip?",
    "Apa pengaruh pressure plate lemah pada kopling manual?",
    "Kenapa permukaan kopling yang terkena oli bisa menyebabkan selip?",
    "Apa tanda kopling selip saat mobil dibawa menanjak?",
    "Apa yang perlu dicek jika akselerasi mobil manual terasa hilang karena kopling?",
    "Kenapa setir bisa terasa berat walaupun mobil masih bisa jalan normal?",
    "Apa dampak oli power steering yang rendah?",
    "Apa hubungan tekanan ban dengan kemudi yang berat?",
    "Kenapa pompa power steering yang lemah membuat setir sulit diputar?",
    "Apa pemeriksaan awal saat setir terasa lebih berat dari biasanya?",
    "Kenapa mobil bisa tersendat saat fuel pump mulai lemah?",
    "Apa hubungan tekanan bahan bakar rendah dengan mesin yang ngempos?",
    "Kenapa mobil jadi sulit start saat fuel pump bermasalah?",
    "Apa dampak suplai listrik yang tidak stabil ke fuel pump?",
    "Apa yang harus dicek jika dicurigai fuel pump mulai lemah?",
    "Kenapa busi cepat hitam pada mesin bensin?",
    "Apa hubungan pembakaran tidak sempurna dengan busi basah?",
    "Kenapa oli yang masuk ke ruang bakar bisa mengotori busi?",
    "Apa akibat ignition lemah terhadap kondisi busi?",
    "Apa yang perlu dicek jika busi cepat fouling?",
    "Kenapa catalytic converter yang mampet membuat mobil loyo?",
    "Apa pengaruh misfire lama terhadap catalytic converter?",
    "Kenapa aliran gas buang yang terhambat bisa menurunkan tenaga mesin?",
    "Apa tanda catalytic converter mulai tersumbat?",
    "Apa pemeriksaan awal jika catalytic converter diduga rusak?",
    "Kenapa kipas radiator yang mati membuat mobil mudah panas di kemacetan?",
    "Apa penyebab fan radiator tidak berputar saat mesin panas?",
    "Apa hubungan relay kipas radiator dengan overheating?",
    "Apa yang harus dicek jika radiator fan tidak menyala?",
    "Kenapa overheat sering muncul saat idle jika kipas radiator bermasalah?",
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

    json_path = output_dir / f"bulk_50_batch2_results_{timestamp}.json"
    csv_path = output_dir / f"bulk_50_batch2_results_{timestamp}.csv"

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
    timeout = sum(1 for item in results if item["status"] == "TIMEOUT")
    error = sum(1 for item in results if item["status"] == "ERROR")

    print(f"Total questions : {total}")
    print(f"OK with sources : {ok_with_sources}")
    print(f"OK no sources   : {ok_no_sources}")
    print(f"Fallback        : {fallback}")
    print(f"Empty           : {empty}")
    print(f"Timeout         : {timeout}")
    print(f"Error           : {error}")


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
