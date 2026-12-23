"""离线核验候选分数，生成证据定位统计与配对区间。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gated_attention import MODELS, ROOT
from gated_attention.evidence_data import write_csv
from gated_attention.evidence_scores import (
    check, evaluate, lexical_rows, load_model, load_spec, method_rows, model_summary, paired_rows,
    position_effects,
)

RUN_MODELS = list(MODELS)
SAMPLE_NUMBERS = []
QUESTION_DIR = "data/evidence"
RESULT_DIR = "results/evidence"
OUTPUT_DIR = "results/evidence"
BOOTSTRAP = 10000
SEED = 20251213
DRAW = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-dir", type=Path, default=QUESTION_DIR, help="含题单和候选特征的目录")
    parser.add_argument("--result-dir", type=Path, default=RESULT_DIR, help="含原始分数 raw/ 的目录")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=RUN_MODELS, help="纳入统计的模型")
    parser.add_argument("--samples", type=int, nargs="+", default=SAMPLE_NUMBERS, help="从 1 开始的题号")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="汇总表和图表目录，子集请另设路径")
    parser.add_argument("--no-plots", action="store_true", help="仅生成 CSV")
    args = parser.parse_args()
    entries, features = load_spec(ROOT / args.question_dir)
    numbers = sorted(args.samples or range(1, len(entries)+1))
    check(1 <= min(numbers) <= max(numbers) <= len(entries) and len(set(numbers)) == len(numbers), "题号")
    check(args.models and set(args.models) <= set(MODELS) and len(set(args.models)) == len(args.models), "模型名")
    check(isinstance(BOOTSTRAP, int) and BOOTSTRAP > 0, "重采样次数")
    summaries, predictions, questions, methods = [], [], {}, []
    for model in args.models:
        groups = load_model(ROOT / args.result_dir / "raw", model, entries, features)
        if args.samples:
            check(set(numbers) <= set(groups), f"{model} 缺少所选题号")
        else:
            check(sorted(groups) == numbers, f"{model} 未覆盖完整题单")
        trials, qs = [], []
        for i in numbers:
            single, merged = evaluate(model, i, entries[i-1], groups[i], features)
            trials.extend(single)
            qs.append(merged)
        summary = model_summary(model, trials, qs)
        summaries.append(summary)
        predictions.extend(trials)
        questions[model] = qs
        methods.extend(method_rows(model, trials, qs))
        print(f"{model} 直接选段 {summary['hit']}/{summary['trials']}，三次全对 {summary['all_correct']}/{len(qs)}")
    methods.extend(lexical_rows(questions[args.models[0]]))
    paired = paired_rows(questions, BOOTSTRAP, SEED)
    effects = position_effects(predictions, BOOTSTRAP, SEED)
    output = ROOT / args.output_dir
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "by_question.csv", [q for group in questions.values() for q in group])
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "methods.csv", methods)
    write_csv(output / "paired.csv", paired)
    write_csv(output / "position_effects.csv", effects)
    if DRAW and not args.no_plots:
        from gated_attention.plot_evidence import plot_results
        plot_results(output, summaries, methods, paired, effects)


if __name__ == "__main__":
    main()
