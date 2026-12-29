# ML Parallel Research Template (Orca + Stage-0 Hardware Gate + SwapGuard)

面向本地单机（Windows / WSL2 双端兼容）与 **Orca 多智能体并行编排** 的通用机器学习研究模板。

设计吸收了 Kaggle CASMI 2026 冠军工程体系中最核心、最可复用的三层实践，同时砍掉了 Linux 专属重型守护进程，确保在 **32 GB 内存 + 单卡 12 GB 显存** 这类个人主力机上开箱即用、不爆内存、不刷假高分。

---

## 目录结构

```text
ml-research-template/
├── AGENTS.md                 # 智能体行为铁律（Stage-0 硬件门禁 / 队列 / 反捷径 / 反叙事）
├── REVIEW_CHECKLIST.md       # 独立红队审查清单（合并 main 前必检 P0/P1）
├── project_profile.json      # 当前项目的硬件需求画像（开工前按目标项目填写）
├── tools/
│   ├── preflight.py          # Stage-0 本地硬件可行性评估 + 自动生成安全并发上限
│   ├── gpuq.py               # 跨 worktree 本地 GPU/CPU 排队锁 + 线程限流 + 超时强杀
│   ├── record.py             # 一实验一 JSON 记录器（0 合并冲突 + 强制校验 SwapGuard）
│   └── board.py              # 汇总 experiments/*.json 输出对比榜单
├── eval/
│   └── eval_gate.py          # 受保护的验证门禁模板（成对 Bootstrap CI + SwapGuard）
├── src/
│   └── demo_pipeline.py      # 零依赖演示模型（诚实特征 vs. 流行度作弊，5 秒验证全链路）
├── experiments/              # 每条实验一个 JSON，合并 main 永不冲突
└── tests/
    └── test_harness.py       # 自动化单测（验证队列互斥、超时强杀、SwapGuard 抓作弊）
```

---

## 快速开始：如何用来启动一个新项目

### 第 0 步：先做硬件评估，再决定开不开工（Stage 0）

1. 复制本模板目录为一个新项目仓库（或 `git clone` 后重新 `git init`），在 **Orca** 中将该目录导入为 Git 仓库。
2. 编辑 `project_profile.json`，填入目标论文/竞赛/仓库所需的最低与推荐 `RAM / VRAM / Disk`（也可以直接用命令行参数快速试算，无需先改文件）：

```bash
# 按 project_profile.json 评估本机可行性，并写入 .local/host_limits.json
python tools/preflight.py

# 例：快速评估一个需要 43~60 GB 内存、16 GB 显存、175 GB 磁盘的外部方案（会直接判定 NO_GO）
python tools/preflight.py --min-ram 43 --rec-ram 60 --min-vram 16 --min-disk 175
```

`preflight.py` 会输出三档结论：
- **`GO`**：硬件完全满足推荐配置，按生成的 `.local/host_limits.json` 并发参数开工。
- **`GO_WITH_SCOPING`**：满足最低要求但低于推荐配置（例如 12 GB 显存跑推荐 16 GB 的任务），自动给出降级建议并限制并发（例如强制 `max_gpu_jobs=1`）。
- **`NO_GO`**（退出码 `2`）：硬性不足（例如 32 GB 内存硬跑 60 GB 方案），**立即停止**，改为只复现轻量模块、流式/抽样版本，或切云端 GPU。

> **WSL2 注意事项**：脚本在 WSL2 下除了读取 `/proc/meminfo` 的真实虚拟内存上限外，还会同步检查 `/mnt/c`、`/mnt/d`、`/mnt/e` 等宿主机真实剩余磁盘，避免被 `ext4.vhdx` 的虚拟大容量误导。

### 第 1 步：5 秒跑通内置演示链路（验证本机环境）

```bash
# 1) 查看队列与 worktree 隔离状态
python tools/gpuq.py doctor

# 2) 通过队列运行诚实模型评测（PASS）
python tools/gpuq.py run --cpu --name demo-honest --timeout 60 -- python eval/eval_gate.py --demo honest

# 3) 通过队列运行流行度作弊模型评测（会被 SwapGuard 抓出并返回退出码 3）
python tools/gpuq.py run --cpu --name demo-shortcut --timeout 60 -- python eval/eval_gate.py --demo shortcut

# 4) 记录实验并查看汇总榜
python tools/record.py check
python tools/board.py
```

---

## 与 Orca 配合的推荐并行工作流（32 GB 内存 / 单卡 12 GB 显存）

Orca 负责 **第 1 层（多智能体派发 + 独立 Git worktree + 异构模型混编）**，本模板负责 **第 2 层（`gpuq.py` 防撞卡爆内存）** 和 **第 3 层（`eval_gate.py` + `SwapGuard` + 独立红队审代码）**。

在本机配置下，推荐并发拓扑为 **1 主控 + 2 研究线 + 1 独立审查**（共 3 个活跃 Worker）：

1. **主对话（Coordinator）**：
   - 先运行 `python tools/preflight.py` 确认本机容量与安全并发。
   - 用 Orca 创建 2 个独立 child worktree（例如 `line-model` 与 `line-data`），明确每条线负责解决的**信息瓶颈**，互不改同一模块。
2. **两条并行研究线（Orca Workers）**：
   - 严格遵守 `AGENTS.md`：所有训练/重评测统一走 `tools/gpuq.py` 自动排队（所有 child worktree 通过 `<git-common-dir>/mlq_state/` 共享同一把 GPU 锁！）。
   - 跑完后只新增自己分支的 `experiments/<date>_<branch>_<exp>.json`，不碰公共日志。
3. **独立红队审查线（Reviewer Worker）**：
   - 当某条研究线产出正收益且通过 `SwapGuard`，不要直接合并。
   - 在 Orca 中另起一个**不同模型/独立会话的 Worker**（例如主力用 Gemini、审查派 Codex），让它对照 `REVIEW_CHECKLIST.md` 逐项审计 P0/P1，给出 `SHIP` 后再合并回 `main`。

> **重要提醒（Windows + WSL2 混跑）**：同一项目内，所有正在跑的 `gpuq.py` 任务请统一放在 **WSL2 侧** 或统一放在 **Windows 侧**，不要一边在 PowerShell 跑 GPU 任务、同时另一边在 WSL2 跑 GPU 任务（跨 Windows/WSL 边界的 OS 文件锁不互通）。

---

## 迁移到真实项目只需改 3 处

1. **`project_profile.json`**：填写真实内存、显存、磁盘需求与共享只读数据目录 `data_dir`。
2. **`eval/eval_gate.py`**：把 `demo_pipeline` 替换成你真实项目的冻结切分评测指标 + 对应的 `SwapGuard` 置乱函数（输入特征/谱图/文本与样本 ID 做错位重排）。
3. **`src/`**：放入真实数据流与模型代码；大型只读数据集和虚拟环境放在仓库外固定路径并通过软链/环境变量引用，绝不拷贝进各 worktree。
