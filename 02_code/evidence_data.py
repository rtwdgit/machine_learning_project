"""SQuAD 多段落证据定位的输入、问题与三个候选段落之间的映射。"""
import json
import re
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("baseline", "gate_headwise", "gate_elementwise")
STOP = set("""a an the of to for in on by at and from or with as be was were is are
has had have would will did do does who whom which what whose when where why how
such their they them that there than it he she his her during after before this
these those into about also most can many much other not been first""".split())


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def words(text):
    return set(normalize(text).split()) - STOP


def dataset(source):
    data = json.loads((source / "dev-v1.1.json").read_text(encoding="utf-8"))
    return {article["title"]: article for article in data["data"]}


def read_question(articles, entry):
    paragraphs = articles[entry["title"]]["paragraphs"]
    order = entry["paragraphs"]
    gold = entry["gold"]
    if len(order) != 3 or len(set(order)) != 3 or gold not in order or not all(1 <= n <= len(paragraphs) for n in order):
        raise ValueError(f"{entry['id']} 需要三个不同的文章内段号（1～{len(paragraphs)}），且包含 gold。")
    qa = next(q for q in paragraphs[gold - 1]["qas"] if q["id"] == entry["id"])
    texts = {n: paragraphs[n - 1]["context"] for n in order}
    return qa["question"], qa["answers"][0]["text"], texts


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def build_prompt(tokenizer, question, texts, labels):
    """生成三个等长输入，只接收题面、候选文本和显示字母。所有区间均左闭右开。"""
    if sorted(labels) != list("ABC") or len(texts) != 3:
        raise ValueError("每题须有三个不同段落和 A、B、C 各一次。")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefix = encode("Which passage contains the answer to the question? Choose A, B, or C.\n\n")
    chunks = {n: encode(text) for n, text in texts.items()}
    orders, spans, inputs = [], [], []
    numbers = list(texts)
    for shift in range(3):
        order = numbers[shift:] + numbers[:shift]
        ids, boundaries = prefix.copy(), []
        for label, number in zip(labels, order):
            ids.extend(encode(f"Passage {label}:\n"))
            start = len(ids)
            ids.extend(chunks[number])
            boundaries.append((start, len(ids)))
            ids.extend(encode("\n\n"))
        ref = len(ids)
        ids.extend(encode("Question:"))
        q0 = len(ids)
        ids.extend(encode(" " + question.strip()))
        q1 = len(ids)
        ids.extend(encode("\nAnswer: Passage"))
        orders.append(order)
        spans.append(boundaries)
        inputs.append(ids)
    if len(set(map(len, inputs))) != 1 or not ref < q0 < q1:
        raise ValueError("输入长度或问题区间异常。")
    return dict(inputs=inputs, orders=orders, spans=spans, ref=ref, q0=q0, q1=q1,
                fingerprint=digest(inputs))
