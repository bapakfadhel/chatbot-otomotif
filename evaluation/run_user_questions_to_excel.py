import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.run_bulk_metrics_to_excel import Workbook
from evaluation.run_bulk_metrics_to_excel import build_reference
from evaluation.run_bulk_metrics_to_excel import ensure_backend_ready
from evaluation.run_bulk_metrics_to_excel import evaluate_question


QUESTIONS = [
    "Kenapa mobil sulit dihidupkan saat pagi hari?",
    "Apa penyebab mobil terasa tersendat saat akselerasi?",
    "Kenapa knalpot mobil mengeluarkan asap hitam?",
    "Apa penyebab mesin mobil cepat panas saat macet?",
    "Kenapa setir mobil terasa berat saat diputar?",
    "Apa fungsi radiator pada mobil?",
    "Kenapa rem mobil berbunyi saat digunakan?",
    "Apa penyebab aki mobil cepat soak?",
    "Apa fungsi oli mesin pada mobil?",
    "Apa perbedaan transmisi manual dan otomatis pada mobil?",
    "Apa fungsi turbo pada mesin mobil?",
    "Kenapa konsumsi bensin mobil terasa lebih boros dari biasanya?",
    "Apa penyebab mobil bergetar saat idle?",
    "Apa arti lampu check engine yang menyala?",
    "Apa perbedaan mobil hybrid dan mobil listrik?",
    "Apa fungsi catalytic converter pada mobil?",
    "Kenapa AC mobil tidak dingin?",
    "Apa penyebab mobil limbung saat menikung?",
    "Kenapa mobil sulit berakselerasi saat menanjak?",
    "Apa fungsi power steering pada mobil?",
    "Kenapa rem motor berbunyi berdecit saat digunakan terutama di kecepatan rendah?",
    "Motor terasa bergetar saat langsam atau idle apa penyebabnya?",
    "Kenapa motor sulit dihidupkan saat pagi hari?",
    "Motor tersendat saat digas kenapa hal ini bisa terjadi?",
    "Kenapa knalpot motor mengeluarkan asap hitam?",
    "Motor terasa kurang bertenaga saat digunakan apa penyebabnya?",
    "Kenapa lampu motor terlihat redup saat dinyalakan?",
    "Motor cepat panas saat digunakan dalam perjalanan jauh kenapa?",
    "Kenapa suara mesin motor terdengar lebih kasar dari biasanya?",
    "Motor terasa berat saat dikendarai apa penyebabnya?",
    "Rantai motor berbunyi kasar saat jalan kenapa?",
    "Motor tidak stabil saat kecepatan tinggi apa penyebabnya?",
    "Motor brebet saat jalan pelan kenapa bisa begitu?",
    "Motor tiba tiba mati saat dikendarai apa penyebabnya?",
    "Starter elektrik motor tidak berfungsi kenapa?",
    "Kenapa motor sulit dinyalakan saat kondisi panas?",
    "Konsumsi bensin motor terasa lebih boros dari biasanya kenapa?",
    "Tercium bau bensin dari motor apa penyebabnya?",
    "Rem motor terasa kurang pakem saat digunakan kenapa?",
    "Motor terasa limbung saat menikung apa penyebabnya?",
    "Apa perbedaan rem cakram dan rem tromol pada kendaraan?",
    "Apa fungsi aki pada mobil dan motor?",
    "Kenapa kendaraan terasa bergetar saat kecepatan tinggi?",
    "Apa penyebab suara mesin menjadi kasar setelah dipakai lama?",
    "Bagaimana cara kerja sistem injeksi bahan bakar?",
    "Apa fungsi suspensi pada mobil dan motor?",
    "Kenapa kendaraan terasa kurang responsif saat gas ditarik?",
    "Apa penyebab kendaraan cepat kehabisan bahan bakar?",
    "Apa fungsi filter udara pada mesin kendaraan?",
    "Kenapa kendaraan sulit dinyalakan setelah terkena hujan?",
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
    "Apa dampak tekanan ban rendah terhadap konsumsi bahan bakar?",
    "Apa yang harus dicek jika mobil terasa kurang stabil karena ban?",
    "Kenapa radiator fan yang tidak bekerja bisa menyebabkan overheat?",
    "Kenapa check engine light tetap menyala walaupun mesin masih hidup normal?",
]


BASE_DIR = Path(__file__).resolve().parent


def save_outputs(rows: list[dict]) -> dict:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = BASE_DIR / f"user_questions_metrics_{timestamp}.csv"
    json_path = BASE_DIR / f"user_questions_metrics_{timestamp}.json"
    xlsx_path = BASE_DIR / f"user_questions_metrics_{timestamp}.xlsx"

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
        ws.title = "User Questions"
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
    rows = []

    print(f"Evaluating {len(QUESTIONS)} user questions...")
    for index, question in enumerate(QUESTIONS, start=1):
        print(f"[{index}/{len(QUESTIONS)}] {question}")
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
