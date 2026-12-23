# 证据定位结果与字段说明

[直接选段](summary.csv)以字母输出得分最高的段落为预测。[方法对照](methods.csv)另列基于注意力和检索词的评分结果。[配对比较](paired.csv)按文章抽样，保留同一问题在三种排列和三套模型上的对应关系。输入处理和公式见[实验方案](../../docs/protocol.md)。

| 读图目标 | 图表 |
| --- | --- |
| 当正确段位于首、中、尾时，模型分别答对多少？模型更常选哪个字母？ | [位置与字母分布](position.png) |
| 使用问题注意力或提问前后的变化来排序，结果有何不同？ | [评分方法对照](methods.png) |
| 两种门控相对无门控的差异有多大？ | [按文章重采样的配对区间](paired.png) |
| 比值法与差值法分别在哪些位置纠正了错误，又在哪里引入错误？ | [分位置的命中率变化](position_effects.png) |

## 从候选分数到总体结果

| 文件 | 每行的含义 | 核查字段 |
| --- | --- | --- |
| [raw/](raw/) | 一次输入中的一个候选段，每套模型 540 行 | `sample` 为题号，`rotation` 为左移次数，`position` 为展示位置，`label` 为字母，`paragraph` 为原段号，`gold` 为正确原段号。同次输入的三个候选共享首词权重 `sink` |
| [predictions.csv](predictions.csv) | 一次三选一，共 540 行 | `gold_position` 和 `gold_label` 为正确位置和字母。`pred_position` 和 `pred_label` 为直接按字母得分选出的结果。各方法另记所选原段号、命中与并列 |
| [by_question.csv](by_question.csv) | 一套模型回答一道题的三次结果，共 180 行 | `*_hits` 为三次命中次数，`*_changed` 表示是否改选原段，`*_avg_paragraph` 为原段得分取三序均值后选出的段号，`*_avg_hit` 记录其正误。词面基线与模型无关，按题计一次 |
| [summary.csv](summary.csv) | 一套模型直接选段的汇总 | `hit` 的分母为 180。`gold1_hits`、`gold2_hits`、`gold3_hits`、`all_correct`、`changed` 的分母为 60。`chosen_pos*` 和 `chosen_A/B/C` 分别记录选中各位置和各字母的次数 |
| [methods.csv](methods.csv) | 一种方法的一套结果 | `hits / total` 是命中率，`ties` 是最高分并列次数。`forwards` 为每次选择需处理的输入数，三种顺序可合并为同一批。三序平均后只有一次选择，三次全对和改选两项留空 |
| [paired.csv](paired.csv) | 同批题目上两种模型或方法的差 | 左侧 `model` 和 `metric` 对应的值减去右侧 `versus_model` 和 `versus_metric` 对应的值。`delta_pp` 为差值，`low_pp` 与 `high_pp` 为区间端点，单位均为百分点。`higher/equal/lower` 为逐题较高、相等、较低的数量 |
| [position_effects.csv](position_effects.csv) | 在同一条输入上改用一种规则，按正确位置或总体汇总 | `before` 与 `after` 指两种评分方法。`corrected` 和 `lost` 分别是错变对、对变错的次数，`net` 为二者之差。`delta_pp` 及区间端点的单位为百分点 |
| [inference.log](inference.log) | 原始运行环境和逐层耗时记录 | 保留运行当日的脚本名称。现用推理入口为 [run_evidence.py](../../scripts/run_evidence.py) |

## 如何核查一次改选

[第 1 题](../../data/evidence/questions.json)来自 **Super Bowl 50**，正确证据是原文第 42 段。展示字母固定为 A、B、C。根据[无门控模型原始分数](raw/baseline.csv)，取 `sample=1` 的九行，按原段号列出三次输入的字母输出得分。

| 顺序 | 按 A、B、C 展示的段号 | 第 42 段 | 第 4 段 | 第 45 段 | 所选段号 |
| --- | --- | ---: | ---: | ---: | ---: |
| 原顺序 | 42、4、45 | 28.252 | 27.193 | 25.636 | 42 |
| 左移一段 | 4、45、42 | 25.381 | 26.174 | 28.060 | 45 |
| 左移两段 | 45、42、4 | 27.228 | 26.754 | 27.026 | 42 |
| 各原段三序均值 | 按原段号对齐 | 26.954 | 26.707 | 26.907 | 42 |

该题两次直接选择正确，一次错误。对应的 `logit_hits` 为 2，`logit_changed` 为 1，三序平均后 `logit_avg_hit` 为 1。表中分数保留三位小数，排序使用未舍入分数。在[逐题查看器](../../scripts/build_viewer.py)切换三种顺序和“平均”，可核对原文与模型选择。高亮的答案标记仅在查看器中出现。

## 如何比较两种校准方式

`difference` 是问题正文对候选段的平均注意力减去提问前标题对同段的平均注意力。`lift` 对同一组读数取比值的自然对数。在 `predictions.csv` 比较 `difference_hit` 与 `lift_hit`，可找出两种方法正误不同的输入。三序平均的逐题结果见 `by_question.csv` 中的 `difference_avg_paragraph` 和 `lift_avg_paragraph`。

在 `paired.csv` 筛选 `model=model_mean`、`metric=difference`、`versus_metric=lift`。该行先对同一题的各模型命中率等权平均，保留 30 篇文章、60 题的配对关系。差值为 +1.67 个百分点，95% 区间为 [−0.56, 3.89] 个百分点。区间包含零，当前数据不足以确认减法稳定优于比值法。

## 第 4 题的校准得失

在[无门控读数](raw/baseline.csv)中筛选 `sample=4`。问题询问英格兰诺曼式建筑之后的建筑风格，标准证据段为第 39 段。固定三个显示字母为 C、B、A。以下数值都取自同一套权重，分数保留三位小数。

| 换序编号 | 正确位置 | 问题正文得分最高段 | 比值法选择 | 差值法选择 |
| --- | --- | --- | --- | --- |
| 0 | 末段 | 39 | 38 | 39 |
| 1 | 中段 | 38 | 39 | 39 |
| 2 | 首段 | 39 | 39 | 39 |

原顺序中，第 39 段获得了最高的问题正文注意力。除以它较大的标题参照后，对数比值只有 0.670，低于第 38 段的 0.703。左移一段后，对数比值分别为 0.998 和 0.623，正确段重回首位。参见[报告第 6 页](../../report/gated-attention.pdf)。

将 [predictions.csv](predictions.csv) 按 `gold_position` 分组，计算 `lift_hit - density_hit`。值为 1、−1 和 0 时分别表示纠正、新增错误和正误不变。所有模型合计有 45 次纠正、17 次新增错误，净增 28 次。按相同方法比较差值与比值，可得 14 次纠正和 5 次新增错误。
