# ==================== 可修改区域 ====================
INPUT_DIR = ".cache"  # 只需 SQuAD 和分词器，不读取模型权重。
QUESTION_DIR = "02_code/evidence"
RESULT_DIR = "03_report/证据定位"
OUTPUT_FILE = ".cache/证据定位核查.html"  # 内含抽取的题面与原文，供本地核对。
RUN_MODELS = ["baseline", "gate_headwise", "gate_elementwise"]

# ==================== 说明区域：无需修改 ====================
# 运行后双击生成的 HTML 文件。所有功能均可离线使用。
# 先重建输入并核对指纹。展示的数据来自 raw 中的逐段打分，取舍规则与 2.3 相同。
# ==================== 程序实现：无需修改 ====================
import json
from statistics import mean

from tokenizers import Tokenizer

from evidence_data import ROOT, build_prompt, dataset, read_question
from evidence_scores import SCORES, check, evaluate, load_model, load_spec


def main():
    source = ROOT / INPUT_DIR
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    articles = dataset(source)
    entries, features = load_spec(ROOT / QUESTION_DIR)
    raw = ROOT / RESULT_DIR / "raw"
    models = {m: load_model(raw, m, entries, features) for m in RUN_MODELS}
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
    template = (ROOT / "02_code/evidence/viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(questions, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    output = ROOT / OUTPUT_FILE
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(template.replace("/*QUESTIONS*/[]", payload), encoding="utf-8", newline="\n")
    print(f"已生成 {len(questions)} 题的离线核查文件 {output}")


if __name__ == "__main__":
    main()
