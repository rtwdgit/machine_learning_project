"""根据 SQuAD 原文和已保存的分数生成离线逐题查看器。"""

import argparse
import json
import sys
from importlib.resources import files
from pathlib import Path
from statistics import mean

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gated_attention import MODELS, ROOT
from gated_attention.evidence_data import build_prompt, dataset, read_question
from gated_attention.evidence_scores import SCORES, check, evaluate, load_model, load_spec

INPUT_DIR = ".cache"
QUESTION_DIR = "data/evidence"
RESULT_DIR = "results/evidence"
OUTPUT_FILE = ".cache/evidence-viewer.html"
RUN_MODELS = list(MODELS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-dir", type=Path, default=QUESTION_DIR, help="含题单和候选特征的目录")
    parser.add_argument("--result-dir", type=Path, default=RESULT_DIR, help="含完整原始分数 raw/ 的目录")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=RUN_MODELS, help="要展示的模型")
    parser.add_argument("--output-file", type=Path, default=OUTPUT_FILE, help="本地 HTML 文件")
    args = parser.parse_args()
    source = ROOT / INPUT_DIR
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    articles = dataset(source)
    entries, features = load_spec(ROOT / args.question_dir)
    raw = ROOT / args.result_dir / "raw"
    models = {m: load_model(raw, m, entries, features) for m in args.models}
    for model, groups in models.items():
        check(len(groups) == len(entries), f"{model} 查看器需要完整题单的分数")
    questions = []
    for i, e in enumerate(entries, 1):
        question, answer, texts = read_question(articles, e)
        task = build_prompt(tokenizer, question, texts, e["labels"])
        check(all(task["fingerprint"] == features[i, n]["input_sha256"] for n in texts), e["id"])
        data = {}
        for model, groups in models.items():
            group = groups[i]
            trials, q = evaluate(model, i, e, group, features)
            results = {}
            for score in SCORES:
                values = [{group[r, p]["paragraph"]: group[r, p][score] for p in (1, 2, 3)} for r in range(3)]
                values.append({n: mean(v[n] for v in values) for n in texts})
                selections = [t[score+"_paragraph"] for t in trials] + [q[score+"_avg_paragraph"]]
                results[score] = {"values": values, "picks": selections}
            data[model] = results
        questions.append(dict(number=i, title=e["title"].replace("_", " "), question=question,
                              answer=answer, id=e["id"], gold=e["gold"], labels=e["labels"],
                              texts=texts, orders=task["orders"], scores=data,
                              bm25={n: float(features[i, n]["bm25"]) for n in texts}))
    template = (files("gated_attention") / "templates" / "viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(questions, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    output = ROOT / args.output_file
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(template.replace("/*QUESTIONS*/[]", payload), encoding="utf-8", newline="\n")
    print(f"已生成 {len(questions)} 题的离线核查文件 {output}")


if __name__ == "__main__":
    main()
