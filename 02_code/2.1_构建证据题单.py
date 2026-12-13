# ==================== 可修改区域 ====================
QUESTION_COUNT = 60  # 题数，正整数。每篇文章最多出 2 题，实际可选上限由筛选结果决定。
SEED = 20251213      # 固定整数可重复得到相同题目和候选顺序，例如 42。
MAX_TOKENS = 128     # 单段最多保留多少词元，建议 100～160。超过上限的整段不参与。
TITLES = []          # 留空使用全部文章，或填写题库的文章名，例如 ["Super_Bowl_50"]。
EXCLUDE = []         # 排除的问题 ID 列表，例如 ["56be4db0acb8001400a502ec"]。
INPUT_DIR = ".cache"  # 含 dev-v1.1.json 和 tokenizer.json 的目录，支持相对或绝对路径。
OUTPUT_DIR = "02_code/evidence"  # 生成题单的目录，改变抽样设置时可指定新目录。

# ==================== 说明区域：无需修改 ====================
# 用 SQuAD 1.1 开发集生成三段证据定位题。每题只问哪一段支持答案。
# 文本原样取自同一篇文章，段号从 1 起，三段均为完整段落。题单按编号从 1 起排列。
# 题单 questions.json 只保存来源、段号和标签，便于核对。问题与答案通过原始 ID 读取。
# 最多每篇选两题，每题三个段落互不复用。同一题三种排列在推理时生成。
# 自定义抽样时跳过原来的歧义题，不把固定题单的替换规则套到新候选上。推理前需复核新题单。

# ==================== 程序实现：无需修改 ====================
import json
import math
import random
from collections import Counter
from itertools import permutations

from tokenizers import Tokenizer

from evidence_data import ROOT, STOP, dataset, words, normalize, read_question, build_prompt, write_csv


# 首次抽样后、推理前的题面复核。按原题 ID 和段号锁定，不影响其余问题的随机抽样。
# 新题 ID、证据段号、替换理由。第 57 题换入同文第 2 段，其余保留原来的三个段落。
REVIEW = {
    "57270676dd62a815002e97f4": ("57270676dd62a815002e97f1", 57, "原文未说明设计师的国籍"),
    "571112ada58dae1900cd6bce": ("571112ada58dae1900cd6bcc", 35, "this theory 指代不清"),
    "57376df3c3c5551400e51ed8": ("57377862c3c5551400e51ef3", 18, "原题未区分静止和滑动"),
    "5726487b5951b619008f6ee1": ("5726487b5951b619008f6ede", 10, "撤离方向与原文不符"),
    "57274712708984140094dbb0": ("57274712708984140094dbae", 2, "教育范围不能直接推断术语用法"),
    "57114667a58dae1900cd6d82": ("57114667a58dae1900cd6d83", 13, "原标注将委托人当成开发者"),
    "56e10d2dcd28a01900c674d9": ("56e10d2dcd28a01900c674d7", 59, "he 缺少明确先行词"),
    "56e1ba41cd28a01900c67ae2": ("56e16839cd28a01900c67889", 2, "原题缺少快排限定，多个段落可答"),
}


def finalize(articles, chosen, tokenizer):
    labels = ["".join(p) for p in permutations("ABC")] * ((len(chosen) + 5) // 6)
    random.Random(SEED + 1).shuffle(labels)
    seen = set()
    for entry, order in zip(chosen, labels):
        entry["labels"] = order
        if entry["id"] in REVIEW:
            new_id, gold, reason = REVIEW[entry["id"]]
            entry["review"] = {"old_id": entry["id"], "old_gold": entry["gold"], "reason": reason}
            if gold not in entry["paragraphs"]:
                entry["paragraphs"][entry["paragraphs"].index(entry["gold"])] = gold
            entry.update(id=new_id, gold=gold)
        question, answer, texts = read_question(articles, entry)
        gold = entry["gold"]
        source = articles[entry["title"]]["paragraphs"][gold - 1]
        qa = next(q for q in source["qas"] if q["id"] == entry["id"])
        if (len(qa["answers"]) < 3 or {normalize(a["text"]) for a in qa["answers"]} != {normalize(answer)}
                or entry["id"] in EXCLUDE or normalize(answer) in normalize(question)):
            raise ValueError(f"题面或答案需核实 {entry['id']}")
        for n, text in texts.items():
            key = (entry["title"], n)
            length = len(tokenizer.encode(text, add_special_tokens=False).ids)
            matches = f" {normalize(answer)} " in f" {normalize(text)} "
            if key in seen or not 25 <= length <= MAX_TOKENS or matches != (n == gold):
                raise ValueError(f"检查重复段、长度和答案匹配 {entry['id']} {key}")
            seen.add(key)


def choose_two(article, tokenizer, rng):
    title = article["title"]
    original_draw = SEED == 20251213 and MAX_TOKENS == 128 and not TITLES and not EXCLUDE
    available = {}
    for number, paragraph in enumerate(article["paragraphs"], 1):
        text = paragraph["context"]
        length = len(tokenizer.encode(text, add_special_tokens=False).ids)
        if 25 <= length <= MAX_TOKENS:
            available[number] = (paragraph, words(text), normalize(text))
    if len(available) < 6:
        return []

    pool = []
    for number, (paragraph, _, _) in available.items():
        for qa in paragraph["qas"]:
            if qa["id"] in EXCLUDE or (qa["id"] in REVIEW and not original_draw):
                continue
            answers = {normalize(a["text"]) for a in qa["answers"]}
            if len(answers) != 1 or len(qa["answers"]) < 3:
                continue
            answer = answers.pop()
            terms = words(qa["question"])
            if len(answer) < 3 or len(terms) < 3 or answer in normalize(qa["question"]):
                continue
            pool.append((number, qa["id"], answer, terms))
    rng.shuffle(pool)
    selected = []
    for gold, question_id, answer, terms in pool:
        if gold not in available:
            continue
        candidates = []
        for number, (_, text_words, normalized) in available.items():
            if number == gold or answer in normalized:
                continue
            overlap = len(terms & text_words)
            if overlap:
                candidates.append((overlap, rng.random(), number))
        if len(candidates) < 2:
            continue
        distractors = [v[2] for v in sorted(candidates, reverse=True)[:2]]
        order = [gold, *distractors]
        rng.shuffle(order)
        selected.append({"title": title, "id": question_id, "paragraphs": order, "gold": gold})
        for number in order:
            del available[number]
        if len(selected) == 2:
            return selected
    return []


def feature_rows(articles, chosen, tokenizer):
    """用整个开发集的段落计算 BM25 文档频率。预测时仅比较同题的三个候选。"""
    docs = {}
    df = Counter()
    for title, article in articles.items():
        for n, para in enumerate(article["paragraphs"], 1):
            tf = Counter(w for w in normalize(para["context"]).split() if w not in STOP)
            docs[title, n] = tf
            df.update(tf.keys())
    count = len(docs)
    avg_len = sum(sum(tf.values()) for tf in docs.values()) / count
    rows = []
    for i, entry in enumerate(chosen, 1):
        question, _, texts = read_question(articles, entry)
        task = build_prompt(tokenizer, question, texts, entry["labels"])
        terms = words(question)
        for n, (a, b) in zip(texts, task["spans"][0]):
            tf = docs[entry["title"], n]
            common = sorted(terms & tf.keys())
            norm = 1.2 * (0.25 + 0.75 * sum(tf.values()) / avg_len)
            score = sum(math.log((count+1) / (df[w]+0.5)) * tf[w] * 2.2 / (tf[w]+norm)
                        for w in common)
            rows.append(dict(sample=i, id=entry["id"], paragraph=n, overlap=len(common), bm25=score,
                             tokens=len(task["inputs"][0]), span_tokens=b-a, input_sha256=task["fingerprint"]))
    return rows


def main():
    source = ROOT / INPUT_DIR
    articles = dataset(source)
    unknown = set(TITLES) - set(articles)
    if unknown:
        raise ValueError(f"TITLES 中有未找到的标题 {unknown}")
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    rng = random.Random(SEED)
    groups = []
    for title, article in articles.items():
        if not TITLES or title in TITLES:
            pair = choose_two(article, tokenizer, rng)
            if pair:
                groups.append(pair)
    rng.shuffle(groups)
    available = [question for pair in groups for question in pair]
    if not 1 <= QUESTION_COUNT <= len(available):
        raise ValueError(f"当前筛选条件下共有 {len(available)} 道题，需调节 QUESTION_COUNT、TITLES 或 MAX_TOKENS。")
    chosen = available[:QUESTION_COUNT]
    finalize(articles, chosen, tokenizer)
    spec = {"source": "SQuAD 1.1 dev", "seed": SEED, "max_tokens": MAX_TOKENS,
            "excluded_ids": EXCLUDE, "questions": chosen}
    output = ROOT / OUTPUT_DIR
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "candidates.csv", feature_rows(articles, chosen, tokenizer))
    (output / "questions.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8", newline="\n")
    print(f"已选 {len(chosen)} 题，来自 {len(set(q['title'] for q in chosen))} 篇文章。")


if __name__ == "__main__":
    main()
