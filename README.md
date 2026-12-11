# AI4S 2026 — Bridge Structural Design (`bridge`) SFT Data & Agent Kit

「从原子到星系」AI4S 后训练挑战赛（`ai4s-2026`）物理桥梁结构设计赛道（`bridge`）的**合规 Agent、静态 Skill、1,135 关高保真去重训练关卡集（含 C++ 物理精优化参考桥）以及跨服务器一键多采样 SFT 轨迹生成接口**（可直接接入 **GLM-5.3**、OpenAI 兼容 API 或本地 vLLM/SGLang）。

> **合规声明**：本仓库**不包含**任何 `test.jsonl` 数据或平台凭证；所有合成关卡均通过本地编译的官方 `rsijudge` C++ 物理仿真器验真，且严格与本地验证集 `val_15.jsonl` 隔离。

---

## 目录结构

```text
AI4S/
├── README.md
├── requirements.txt
├── agent/                                  # 合规 Agent 包（正式提交可直接打包进 materials.zip）
│   ├── config.py                           # 模型/Provider/采样/128K 上下文压缩配置
│   ├── context.py                          # 完整轨迹留痕 + 剥离历史思考 + 软压缩管理器
│   ├── skill_tool.py                       # 静态技能按需加载工具 load_skill（纯静态文本）
│   ├── solver.py                           # 兼容 rsijudge Env 与 GLM/OpenAI/vLLM 的推理闭环
│   ├── prompts/system.md                   # 精简核心系统提示词
│   └── skills/                             # 2 个按需静态工程技能
│       ├── bridge_blueprint.md
│       └── banned_and_heavy.md
├── data/
│   ├── sft_levels.jsonl                    # 1,135 关 SFT 汇总题库（train_135_opt + synth_1000_opt）
│   ├── train_135_opt.jsonl                 # 135 关官方训练集（经 C++ 优化参考桥）
│   ├── synth_1000_opt.jsonl                # 1,000 关合成训练集（0 重复、0 泄露、C++ 精优化）
│   ├── val_15.jsonl                        # 15 关分层验证集（难度 1/2/3 各 5 关，严格隔离）
│   ├── split_meta.json                     # 验证集分层元信息
│   ├── synth_stats.json                    # 合成关卡多样性与去重审计报告
│   └── synth_opt_stats.json                # C++ 参考桥降本优化统计
└── scripts/
    ├── generate_sft_trajectories.py        # GLM-5.3 / OpenAI / vLLM 多采样轨迹生成主入口
    ├── run_glm53_sft_example.sh            # GLM-5.3 一键启动脚本示例
    ├── eval_local.py                       # 本地验证集并行评测脚本（支持多卡粘性 DP）
    ├── run_test_submission.py              # 官方 mode="test" 评测提交入口
    ├── generate_synthetic_levels.py        # 可复现的参数化关卡生成器
    └── optimize_reference_bridges.py       # 离线纯 C++ 参考桥优化器
```

---

## 1. 数据集概览（`data/sft_levels.jsonl`，共 1,135 关）

| 来源文件 | 关卡数 | 组成与特点 | `ref_cost / budget` 均值 |
|---|---:|---|---:|
| `train_135_opt.jsonl` | 135 | 官方训练集切出 `val_15` 后剩余的 135 关（难度 1/2/3 各 45 关），经 C++ 物理优化后难度 3 平均比官方参考再省 `9.59%` | 难度 1: `0.336` / 难度 2: `0.429` / 难度 3: `0.290` |
| `synth_1000_opt.jsonl` | 1,000 | 参数化分层采样 + 完整指纹去重（0 重复、0 与 `train`/`val_15` 重合）+ C++ 引擎精优化（平均降本 `22.8%`） | 难度 1 (200): `0.383` / 难度 2 (400): `0.446` / 难度 3 (400): `0.308` |
| **合计 `sft_levels.jsonl`** | **1,135** | 重点过采样稀缺难关：**88+ 关难度 2 禁 `steel`**、**115+ 关难度 3 禁 `wood`**、左/中/右偏心礁石与非网格跨度 | 与官方 `train.jsonl` (`0.370`) 高度对齐 |
| `val_15.jsonl`（隔离验证） | 15 | 难度 1/2/3 各 5 关（含 1 关禁 `steel`、1 关禁 `wood`），严禁参与训练 | 仅用于本地评测对比 |

每行 JSON 格式与官方 `train.jsonl` 完全一致：
```json
{
  "task_id": "synth_0001",
  "level": { "...": "完整关卡地形、锚点、预算、禁材与车辆场景" },
  "ref_cost": 3716.0,
  "reference": { "nodes": [...], "members": [...] },
  "source": "synthetic_1000_opt"
}
```

---

## 2. 在另一台服务器上接入 GLM-5.3 批量采样轨迹（开箱即用）

### 环境准备（Python >= 3.10 + `g++` 或 `clang++`）
首次运行时，脚本会自动调用 `rsijudge` 编译内置的 C++ 桥梁物理引擎到 `data/bridge_engine/engine/bridge_sim.exe` 并执行官方一致性自检，**无需登录平台或下载官方 `train.jsonl`/`test.jsonl`**。

```bash
git clone https://github.com/neuqrui/AI4S.git
cd AI4S
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 方式 A：接入智谱官方 / GLM-5.3 API（`--provider glm`）

```bash
export LLM_BASE_URL="https://open.bigmodel.cn/api/paas/v4"
export LLM_API_KEY="你的_GLM_API_KEY"
export LLM_MODEL="glm-5.3"

python3 scripts/generate_sft_trajectories.py \
  --levels data/sft_levels.jsonl \
  --out-dir outputs/sft_glm53_k4 \
  --base-url "$LLM_BASE_URL" \
  --api-key "$LLM_API_KEY" \
  --model "$LLM_MODEL" \
  --provider glm \
  --k 4 \
  --workers 16 \
  --max-turns 32 \
  --max-tokens 0 \
  --temperature 0.7
```

### 方式 B：接入自建 vLLM / SGLang / 中转代理上的 GLM-5.3（`--provider openai`）
如果你的 GLM-5.3 是通过标准 OpenAI 兼容接口 / 本地 vLLM / SGLang / OneAPI 暴露的，把 `--provider` 改为 `openai`（不会发送多余字段；如需透传自定义思考参数可用 `--extra-body-json`）：

```bash
python3 scripts/generate_sft_trajectories.py \
  --levels data/sft_levels.jsonl \
  --out-dir outputs/sft_glm53_k4 \
  --base-url "http://127.0.0.1:8000/v1" \
  --api-key "EMPTY" \
  --model "glm-5.3" \
  --provider openai \
  --k 4 \
  --workers 24 \
  --max-tokens 0 \
  --temperature 0.7
```

> **多副本并发**：如果开了多个推理端口，可直接传 `--base-urls "http://127.0.0.1:8001/v1,http://127.0.0.1:8002/v1"` 自动粘性路由。  
> **多机分片**：支持 `--start 0 --limit 500` 与 `--start 500 --limit 700` 分片并行跑，最后合并 `trajectories.jsonl`。  
> **细粒度断点续跑**：中断后直接重跑同一条命令，会自动按 `(task_id, attempt)` 跳过已完成采样。

---

## 3. 参数与输出文件说明

### 核心参数
- `--k 4`（默认 `4`）：每个 query 独立采样 `k` 次；所有 `(task_id, 0..k-1)` 会展平送进并发池打满 `--workers`，**不做采样期筛选，全部保留并记录真实 C++ 得分**，方便后续离线按 reward 灵活筛选。
- `--max-tokens 0`：**不限制单轮输出长度**（请求体省略 `max_tokens`，由服务端按 128K 剩余空间生成，避免思考链被截断导致未发出 `<tool_call>`）。
- `--compress-threshold 96000`（默认 `96K`，硬上限 `116K`）：工作上下文超过 96K 时，执行**一次性有状态压缩**（闭合当前 segment、将早期轮次压缩为摘要 + 保留最近 4 轮作为新前缀，并重置计数），避免每轮重复压缩破坏前缀缓存。
- `--provider`：支持 `glm`（自动带 `extra_body={"thinking": {"type": "enabled"}}`）、`openai`（纯标准字段）、`vllm_qwen`（带 `top_k` 与 `chat_template_kwargs`）。

### 输出目录（`outputs/sft_glm53_k4/`）
- `trajectories.jsonl`：全部 `N × k` 条原始完整轨迹，每条同时保存：
  - `messages`：完整连续的原始时间线对话（兼容 `rsijudge validate` 审查）
  - `segments`：**按上下文压缩边界切分的 SFT 训练段列表**（未触发压缩时仅 1 段；每触发一次压缩自动切出新段，每段包含 `segment_id`、`compressed_before`、`start_turn`、`end_turn`、`trainable_start_idx` 与该段实际上下文对应的 `messages`——SFT 训练时按 `trainable_start_idx` 对延续的上下文前缀置 `loss_mask=0`，只对新生成轮次算 loss，彻底避免压缩导致的上下文错位与重复计算 loss！）
  - `task_id`, `attempt` (`0..k-1`), `difficulty`, `teacher_model`, `score`, `ref_cost`, `tools`, `official_tool_calls`, `submission`, `stats`
- `summary.json`：按难度汇总总采样数、提交率、平均分、`best@k` 均分与 `pass@k` 通过率。

---

## 4. 在本地 15 题验证集上评测任意模型

```bash
python3 scripts/eval_local.py \
  --split data/val_15.jsonl \
  --out-dir outputs/eval_glm53_val15 \
  --base-url "$LLM_BASE_URL" \
  --api-key "$LLM_API_KEY" \
  --model "glm-5.3" \
  --provider glm \
  --attempts 2 \
  --workers 10 \
  --max-tokens 0
```

### 已有基线参考（`val_15.jsonl`，15 题 × 2 次，满分 22.5）
- 未训练 `Qwen3.5-4B`：`0.2283 / 22.5`（折算 30 题 `0.46 / 45.0`）
- `Qwen3.8-27B`（`medium` 思考，`max_tokens=8192`）：`7.3112 / 22.5`（折算 30 题 `14.62 / 45.0`，其中难度 1 题均 `0.863`）
