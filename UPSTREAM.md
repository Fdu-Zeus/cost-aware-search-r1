# 上游与实验版本

本项目基于 Jin 等人的 [Search-R1](https://github.com/PeterGriffinJin/Search-R1) 与其内嵌的 [verl](https://github.com/volcengine/verl) 版本。方法背景见 [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516)。

历史记录中的 Search-R1 版本为 `598e61bd1d36895726d28a8d06b3a15bed19f5d3`。原实验使用本地工作快照，A1 没有可独立验证的 Git 引用，因此该版本号仅用于追溯。公开版的 [源码子集](vendor/Search-R1-route-a1) 包含本地修改，已保留 [许可证](vendor/Search-R1-route-a1/LICENSE)、[版权声明](vendor/Search-R1-route-a1/Notice.txt) 以及各文件原有的版权头。

## 代码边界

- 上游提供多轮生成流程、verl 的分布式训练、GRPO 与模型执行框架。本地实验在生成侧记录真实检索次数，在奖励侧加入可选成本项，并补充逐步动作、可见证据和搜索行为审计。
- A1 分支进一步调整 FSDP 卸载、检查点写入、分布式工作进程、vLLM 缓存预算和空 token 整数类型。`scripts/` 包含本地的检索服务、评估和诊断工具。
- 公开版保留 A1 一份源码和 vLLM 0.6.3 兼容层，按依赖裁去旧版适配、媒体、通用示例、其他检索服务及无关训练入口。Phase I 与 A1 共用这份源码。两条分支按各自 λ 计算奖励，统计模块单独还原扣除搜索成本前的 EM。
- 原实验的集群调度、下载缓存和私有归档未纳入发行目录。公开版使用本地设备检查和匹配的短测试记录，不依赖原机器的硬件标识。可核对的模型范围为 1.5B 和 3B。

## 早期外部资源

下列版本来自原实验记录。模型、语料和索引均需遵循各自提供方的使用条件。

| Asset | Recorded revision |
| --- | --- |
| FlashRAG NQ | bcafb8dd07d453be3cbeeeb3f78be1841bddf92c |
| Wiki18 corpus | 69c1c00ffe7c5554c68d8548355cb22e46aabc51 |
| Wiki18 BM25 index | 2c7554f25f425038c4bcb155735a0f831851fd78 |
| Qwen2.5-1.5B-Instruct | 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 |
| Qwen2.5-1.5B Base | 8faed761d45a263340a0528343f099c05c9a4323 |
| Qwen2.5-3B Base | 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b |
| E5-base-v2 | f52bf8ec8c7124536f0efb74aca902b2995e5bcd |
