# Claude Code AGS 代码智能体 RL

这个示例说明如何在 slime 中运行基于 Claude Code 的软件工程 RL，并让每个
rollout trial 都在 AGS sandbox 中执行。它基于通用的
`examples/coding_agent_rl` 代码智能体链路，额外补充 AGS launcher、运行环境
默认值、网络回调约定和 SWE-bench 验证工具。

## 适用场景

当任务不是单轮文本生成，而是需要代码智能体在真实仓库中读文件、编辑代码、
运行命令并产出 patch 时，使用这个路径。每个 trial 会启动一个干净 sandbox，
通过 Claude Code 调用 slime/SGLang 服务的模型，捕获生成的 `git diff`，再在
另一个干净 sandbox 中评测该 diff，并把 token 级轨迹片段返回给 slime 做 RL
训练。

## 主要入口

- `examples/coding_agent_rl/README.md`：通用代码智能体架构、数据格式、
  Anthropic adapter 约定和 sandbox 接口。
- `examples/claudecode-ags/README.md`：AGS 部署说明、启动流程、公共 adapter
  URL、并发/超时调优和 smoke test。
- `examples/claudecode-ags/DATA_REQUIREMENTS.md`：SWE 数据集 metadata 要求。
- `examples/claudecode-ags/CLAUDE_CODE_ENV_VARS.md`：Claude Code 运行环境变量
  默认策略。

## 常见流程

1. 准备标准 slime 训练环境和模型 checkpoint。
2. 准备包含 `prompt`、`label` 和 `metadata` 字段的 SWE-style prompt 数据。
3. 配置 AGS 凭证、sandbox metadata、Claude Code tarball 或 COS package，以及
   sandbox 回调 adapter 的公网 URL。
4. 验证 AGS sandbox 可以访问 slime 上的 Anthropic-compatible adapter。
5. 先运行单样本 rollout 或 gold-patch eval smoke。
6. 再启动 `examples/claudecode-ags` 目录下的训练或评测脚本。

主要多节点训练入口是：

```bash
bash examples/claudecode-ags/run_qwen36_35b_a3b_swe_4nodes_ags.sh
```

SWE-bench evaluation-only 入口可以从这里开始：

```bash
bash examples/claudecode-ags/run_swe484_eval_only_35b_ags.sh
```

## 验证

完整训练前建议先验证数据和 sandbox 路径：

- 使用 `verify_gold_patches_pooled.py` 确认 gold patch 可以通过 rollout reward
  使用的同一套 fresh eval sandbox 路径；
- 按照 `examples/claudecode-ags/README.md` 中的 reachability checks 确认 AGS
  可以访问 slime-hosted adapter；
- 使用 `examples/claudecode-ags/swebench_rollout_metrics.py` 查看 pass@k 和
  per-problem 指标。
