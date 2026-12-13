# ==================== 可修改区域 ====================
RUN_MODELS = ["baseline", "gate_headwise", "gate_elementwise"]
SAMPLE_NUMBERS = []  # 默认要求每套分数覆盖整份题单，子集测试改为与 2.2 相同的题号。
QUESTION_DIR = "02_code/evidence"
RESULT_DIR = "03_report/证据定位"  # 读取其中的 raw/*.csv
OUTPUT_DIR = "03_report/证据定位"  # 子集测试另设目录以免覆盖完整统计
BOOTSTRAP = 10000  # 按文章重采样的次数，正整数
SEED = 20251213
DRAW = True

# ==================== 说明区域：无需修改 ====================
# 无需下载模型或 SQuAD。读取已发布的分数和题单，生成逐次预测、逐题记录、配对比较及图表。
# 统计按题号匹配。若输入缺行或与题单不一致，程序会在写文件前停止。
# ==================== 程序实现：无需修改 ====================
from evidence_data import MODELS, ROOT, write_csv
from evidence_scores import (check, load_spec, load_model, evaluate, model_summary,
                             method_rows, lexical_rows, paired_rows)


def main():
    entries, features = load_spec(ROOT / QUESTION_DIR)
    numbers = sorted(SAMPLE_NUMBERS or range(1, len(entries)+1))
    check(1 <= min(numbers) <= max(numbers) <= len(entries) and len(set(numbers)) == len(numbers), "题号")
    check(RUN_MODELS and set(RUN_MODELS) <= set(MODELS) and len(set(RUN_MODELS)) == len(RUN_MODELS), "模型名")
    check(isinstance(BOOTSTRAP, int) and BOOTSTRAP > 0, "重采样次数")
    summaries, predictions, questions, methods = [], [], {}, []
    for model in RUN_MODELS:
        groups = load_model(ROOT / RESULT_DIR / "raw", model, entries, features)
        if SAMPLE_NUMBERS:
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
    methods.extend(lexical_rows(questions[RUN_MODELS[0]]))
    paired = paired_rows(questions, BOOTSTRAP, SEED)
    output = ROOT / OUTPUT_DIR
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "by_question.csv", [q for group in questions.values() for q in group])
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "methods.csv", methods)
    write_csv(output / "paired.csv", paired)
    if DRAW:
        from plot_evidence import plot_results
        plot_results(output, summaries, methods, paired)


if __name__ == "__main__":
    main()
