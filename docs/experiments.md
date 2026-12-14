# 早期检索实验运行说明

本页对应 1.5B 与 3B。先用 [README 中的离线命令](../README.md) 核对已保存的汇总，不需要准备下列资源。

## 启动配置

| 设置 | Phase I | A1 |
| --- | --- | --- |
| 基座 | Qwen2.5-1.5B-Instruct | Qwen2.5-3B Base |
| 采样 | 6 题 × 4 条 / 步 | 64 题 × 5 条 / 步 |
| 更新 | 200 | 1,005 |
| 训练奖励 | EM 或 EM − 0.02 × 真实调用 | EM |
| 训练检索器 | BM25 Top 3 | E5-base-v2 + Wiki18 HNSW64，Top 3 |
| 训练中每次生成上限 | 256 token | 500 token |
| 评估中每次生成上限 | 500 token | 500 token |

A1 配置使用 8 张每张 20 GiB 的 vGPU、FSDP FULL_SHARD 和参数、梯度、优化器、参考模型卸载。训练器计数包含最终验证，计划中看到的 `total_training_steps=1006` 对应实际更新 1,005 次。原始设置见 [experiments.json](../configs/experiments.json)。

## 资源与数据

实际训练与评估代码针对 Linux、Python 3.11、PyTorch 2.4.0、vLLM 0.6.3、Transformers 4.46.3。训练使用与当前 CUDA 和 PyTorch ABI 匹配的 FlashAttention。主机缓存释放逻辑依赖 PyTorch 2.4.0 的 CUDA 动态库与 Linux cgroup v1。vLLM 适配代码检查每张设备的 20 GiB 配额。使用其他资源环境前，须重新验证兼容性和内存限额。

[核心依赖](../requirements-core.txt) 不含系统 CUDA、驱动和编译工具链。下列命令从仓库根目录执行，`source scripts/env.sh` 将工作目录默认设在仓库内，并设置导入路径与离线日志模式。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
source scripts/env.sh
python -m pip install -r requirements-core.txt
python scripts/test_empty_token_ids_cpu.py
```

这里的 CPU 用例只检查空观察是否维持整数 token 类型。它不验证 GPU 推理或恢复中断的预算 4 评估。

请使用有权使用的数据和模型，自行准备以下文件。训练日志包含逐题文本与绝对路径，应留在本机。

```text
shared/
├── models/
│   ├── Qwen2.5-1.5B-Instruct/
│   ├── Qwen2.5-3B/
│   └── e5-base-v2/
└── datasets/search_r1/
    ├── nq/{train,test}.jsonl
    ├── corpus/wiki-18.jsonl
    ├── corpus/wiki-18.jsonl.offsets.u64
    └── index/e5_hnsw64/e5_HNSW64.index
```

- [prepare_nq.py](../scripts/prepare_nq.py) 读取 FlashRAG NQ 的 `id`、`question`、`golden_answers`，写入 `nq_search/` 下的三份 Parquet。种子 42 抽取 500 题。历史验证按每批 32 题丢弃末尾不完整批次，得到固定的 480 题。
- [build_corpus.py](../scripts/build_corpus.py) 接受首个成员为 Wiki18 JSONL 的 tar.gz，要求 21,015,324 行。`--archive` 指定原归档，`--output` 指定上面的 Wiki18 JSONL 路径，脚本同时生成偏移表。
- [dense_cpu_server.py](../scripts/dense_cpu_server.py) 依赖 E5 模型目录和索引目录各自的 `download_manifest.json`，要求资源核验完成并记录 `status=done`。模型和索引均在本机加载，CPU 服务监听 `127.0.0.1:8001`，要求 cgroup 有可读取的数值内存上限和足够余量。Phase I 另需兼容 Search-R1 的 BM25 服务，监听 `127.0.0.1:8000/retrieve`。
- A1 的 `Qwen2.5-3B/download_manifest.json` 还须包含 `model_type=base`、`revision` 和 `files`。`files` 以文件相对路径为键，每个值包含从可信来源核对过的 `sha256`。启动时会重新计算文件摘要。

## 已准备资产后的检查

在安装了对应 CUDA 依赖的终端运行以下命令。检索服务需单独保留一个进程。

```bash
source .venv/bin/activate
source scripts/env.sh
python scripts/prepare_nq.py
python scripts/evaluate_route_a1.py --phase a1 --preflight
CUDA_VISIBLE_DEVICES="" python scripts/dense_cpu_server.py
```

[run_route_a1.py](../scripts/run_route_a1.py) 提供 `plan`、`smoke`、`formal`。在独占 8 张设备的节点上，先以与正式训练相同的批量、显存、并行度和标签运行短测试。正式入口会核对成功状态、模型文件摘要和参数。`--tag` 用于隔离本机运行，脚本拒绝覆盖已有记录。

公开版只保留一份 A1 工作源码。Phase I 的成本开关和启动参数沿用早期实验，统计时恢复扣费前的 EM。该整理版本没有重新完成多卡训练。相关记录的来源与范围见 [UPSTREAM.md](../UPSTREAM.md)。
