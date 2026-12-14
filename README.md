# Search-R1 多轮检索 Agent · GRPO 与搜索成本

[项目交互页](https://fdu-zeus.github.io/projects/search-r1/) · [下游实验 · 固定证据回答对齐](https://github.com/Fdu-Zeus/EvidenceAlign-SFT.DPO-Search-R1) · [早期评估明细](results/completed/comparison.csv)

当第一次检索没有找到答案时，Agent 需要决定继续检索、改写查询，还是直接回答。这个项目同时记录**答对了多少题**和**实际调用了几次检索器**，用来区分高效搜索和放弃搜索。

## 7B 主实验 · 2026.08–2026.11

以 Qwen2.5-7B Base 为起点，基于 Search-R1 和 verl 做全参数 GRPO。主实验以终局答案的精确匹配分数（EM）为奖励，共更新 **1,005 次**，采样 **321,600 条轨迹**。加入搜索成本后曾出现零搜索退化，后续结合 DAPO 的动态采样策略与检索方式优化恢复有效搜索。

| 评估 | 训练前 EM | GRPO 后 EM | 变化 |
| --- | ---: | ---: | ---: |
| NQ 搜索问答 · 480 题 | 13.13% | **47.92%** | **+34.79 个百分点** |

以上为项目简历中的 7B 主实验结果。公开代码及汇总表对应下方 1.5B 和 3B 早期实验，未随附 7B 权重、逐题预测和 DAPO 训练记录。下游的 [EvidenceAlign](https://github.com/Fdu-Zeus/EvidenceAlign-SFT.DPO-Search-R1) 从历史轨迹恢复模型实际读到的证据，单独研究回答能力。

## 成本惩罚为什么会让搜索消失

对每条轨迹，`reward = answer_em − λ × executed_search_calls`。只给实际执行的检索计费。生成了搜索标签、输出无效动作、耗尽交互预算三者，均不能直接替代检索器的调用记录。

在第一组对照中，两条训练分支使用相同的 Qwen2.5-1.5B-Instruct、BM25 Top 3 和 200 次更新，每步 6 题、每题 4 条轨迹。对相同的 480 道 NQ 问题进行贪心解码，交互预算为 2，每次最多生成 500 个 token。

| 早期模型与检索器 | λ | 平均调用 / 题 | 答对题数 | EM |
| --- | ---: | ---: | ---: | ---: |
| 1.5B Instruct · BM25 | 0 | 1.000 | 83 / 480 | 17.29% |
| 1.5B Instruct · BM25 | 0.02 | 0.000 | 66 / 480 | 13.75% |
| 1.5B Base · BM25（E3） | 0 | 0.000 | 72 / 480 | 15.00% |
| 3B Base · E5（A1） | 0 | 1.000 | 215 / 480 | 44.79% |

- **成本对照**　λ 从 0 调至 0.02 后，模型完全停止搜索，少答对 17 题，EM 下降 3.54 个百分点。只看调用量会漏掉这部分损失。
- **替代解释**　E3 在 λ 为 0 时也出现零搜索。A1 同时改变了模型、批量、上下文窗口和检索器，单靠这组对比无法拆出每项的贡献。
- **评估边界**　预算由生成循环的 `max_turns` 控制，也会影响无效动作重试和最终回答机会。A1 第 1,005 步的预算 4 评估中断，仅生成 256 条，未计入完整结果。

可进一步核对 [成本对照](results/completed/phase_i_deterministic.json)、[E3](results/completed/e3_deterministic.json) 和 [A1](results/completed/route_a1_deterministic.json)。[原生验证](results/completed/route_a1_native_validation.json) 与 [训练期搜索分布](results/completed/route_a1_training_search_audit.json) 分开保存。

## 本地检查

Python 3.11 即可执行，无需 GPU、联网、权重或第三方包。在仓库根目录运行以下命令。

```bash
python scripts/verify_results.py
python scripts/run_search.py r0 --plan
python scripts/run_search.py cost --plan
python scripts/run_route_a1.py plan --batch 64 --micro-per-gpu 2 --memory 0.45
```

第一条命令逐项核对 CSV、JSON 和搜索次数分布，检查 25 项完整评估与 1 项未完成评估。后三条只打印训练参数，可直接比较奖励系数、批量和训练步数。它们不会重算逐题输出或启动训练。

## 从一次搜索读懂代码

| 要追踪的问题 | 入口 |
| --- | --- |
| NQ 问题如何变成训练输入 | [构造提示词与抽样](scripts/prepare_nq.py) · [固定评估题号](configs/evaluation_ids.json) |
| 哪些动作真正触发了检索 | [多轮生成循环](vendor/Search-R1-route-a1/search_r1/llm_agent/generation.py) · [动作与可见证据记录](scripts/route_a1_agent_audit.py) |
| 检索成本在哪里改变回报 | [RewardManager](vendor/Search-R1-route-a1/verl/trainer/main_ppo.py) · [GRPO 组内优势计算](vendor/Search-R1-route-a1/verl/trainer/ppo/core_algos.py) |
| 如何保持各预算的评估可比 | [贪心解码](scripts/evaluate_route_a1.py) · [实际检索审计](scripts/record_eval_retrieval.py) |
| 输入为空时如何处理 token 类型 | [CPU 回归用例](scripts/test_empty_token_ids_cpu.py) |

训练需另备 Linux CUDA 环境、模型、NQ 数据及匹配的检索服务。详见 [早期实验运行说明](docs/experiments.md)、[上游版本与本地修改](UPSTREAM.md) 和 [第三方许可](THIRD_PARTY_NOTICES.md)。
