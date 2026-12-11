# AI4S 2026 — Bridge Structural Design (`bridge`) SFT Data & Agent Kit

「从原子到星系」AI4S 后训练挑战赛（`ai4s-2026`）物理桥梁结构设计赛道（`bridge`）的**合规 Agent、静态 Skill、1,135 关高保真去重训练关卡集（含 C++ 物理精优化参考桥）以及跨服务器一键 SFT 轨迹生成接口**（可直接接入 **GLM-5.3**、OpenAI 兼容 API 或本地 vLLM/SGLang）。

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
    ├── generate_sft_trajectories.py        # GLM-5.3 / OpenAI / vLLM 多轮 SFT 轨迹生成主入口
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

## 2. 在另一台服务器上接入 GLM-5.3 生成 SFT 轨迹（开箱即用）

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
  --out-dir outputs/sft_glm53_hybrid \
  --base-url "$LLM_BASE_URL" \
  --api-key "$LLM_API_KEY" \
  --model "$LLM_MODEL" \
  --provider glm \
  --mode hybrid \
  --min-score 0.85 \
  --attempts 1 \
  --workers 12 \
  --max-turns 32 \
  --max-tokens 0 \
  --temperature 0.6
```

### 方式 B：接入自建 vLLM / SGLang / 中转代理上的 GLM-5.3（`--provider openai`）
如果你的 GLM-5.3 是通过标准 OpenAI 兼容接口/本地 vLLM/SGLang/OneAPI 暴露的，把 `--provider` 改为 `openai`（不会发送多余的 `thinking` / `top_k` 字段；如需自定义思考参数可用 `--extra-body-json` 透传）：

```bash
python3 scripts/generate_sft_trajectories.py \
  --levels data/sft_levels.jsonl \
  --out-dir outputs/sft_glm53_proxy \
  --base-url "http://127.0.0.1:8000/v1" \
  --api-key "EMPTY" \
  --model "glm-5.3" \
  --provider openai \
  --mode hybrid \
  --min-score 0.85 \
  --workers 16 \
  --max-tokens 0
```

> **多副本并发**：如果开了多个本地推理端口，可直接传 `--base-urls "http://127.0.0.1:8001/v1,http://127.0.0.1:8002/v1"` 自动按题粘性路由。  
> **多机分片**：支持 `--start 0 --limit 500` 与 `--start 500 --limit 700` 分片并行跑，最后合并 `sft_accepted.jsonl`。  
> **断点续跑**：中断后直接重跑同一条命令，脚本会自动读取 `outputs/...` 跳过已完成关卡。

---

## 3. 生成模式与输出文件说明

### 三种生成模式（`--mode`）
- **`hybrid`（推荐默认）**：先跑纯自主 `native` 模式；如果得分已达 `--min-score`（默认 `0.85`）直接收录原生轨迹；若未达标（如禁 `steel` 或 29m 重卡难关），自动追加一轮 `guided` 教师示范模式，把高性价比构型方向作为合成期隐藏提示给教师模型，引导其独立走完 `check → run → 修错 → 降本 → submit` 闭环。
- **`native`**：纯自主 rollout + 拒绝采样。
- **`guided`**：全部使用构型方向引导（导出 SFT 时自动替换回标准推理 `system.md`，并做防泄露关键词过滤）。

### 关键参数说明
- `--max-tokens 0`：**不限制单轮输出长度**（请求体省略 `max_tokens`，由服务端按 128K 剩余空间生成，彻底避免思考链被截断导致未输出 `<tool_call>`）。
- `--min-score 0.85`：按 `rsijudge` C++ 物理引擎真实计分过滤，只收录 `submitted=True` 且 `score >= min_score` 的高质量轨迹。
- `--provider`：支持 `glm`（自动带 `extra_body={"thinking": {"type": "enabled"}}`）、`openai`（纯标准字段）、`vllm_qwen`（带 `top_k` 与 `chat_template_kwargs`）。

### 输出目录（`outputs/sft_glm53_hybrid/`）
- `sft_accepted.jsonl`：**可直接用于 SFT 训练的精选数据集**，每条包含：
  - `messages`：与推理期 1:1 对齐的完整多轮对话（含标准 `system`、`user`、带 `reasoning_content` 和 `tool_calls` 的 `assistant`、以及 C++ 引擎原始返回的 `tool` 消息）
  - `tools`：完整 OpenAI function calling 工具 Schema（含 `check`/`run`/`submit`/`load_skill`）
  - `task_id`, `difficulty`, `gen_mode`, `teacher_model`, `score`, `ref_cost`, `stats`
- `raw_trajectories.jsonl`：全部原始尝试（含未通过筛选的记录，便于复盘与断点续跑）。
- `summary.json`：按难度与模式的通过率、均分、最高分统计。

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
