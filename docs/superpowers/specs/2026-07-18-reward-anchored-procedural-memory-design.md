# Reward-Anchored Procedural Memory（RAPM）设计

## 目标

在不改变 JitRL 论文配置、反思式逐步信用分配、向量检索和动作价值校正的前提下，增加一个结构化的跨局程序记忆，使 agent 能够复用高分局中按顺序完成的稀疏奖励过程。首轮目标是将 Library 相同 seed 0–9 的 10 局均分从真实基线 19.2 提高到至少 20.2。

## 基线与问题证据

- 真实基线 10 局得分为 `[13, 23, 15, 14, 19, 24, 19, 21, 18, 26]`，均分 19.2。
- 前 5 局均分 16.8，后 5 局均分 21.6，说明现有跨局学习有效。
- 简单、局部的技术员和打印机等奖励几乎每局都能取得，但主要长程目标只在 3/10 局完成。
- 单局动作重复率约为 45%–70%，高分过程没有稳定迁移到下一局。
- 当前 JitRL 检索相似局部轨迹并校正候选动作价值；它没有显式保存奖励里程碑的顺序，也没有记录当前局执行到了高分过程的哪个位置。
- guiding prompt 是无结构的自然语言总结，不能可靠提供“下一个尚未完成的里程碑”。

## 研究假设

Library 的剩余分数主要依赖长程前置链，而不是新的局部动作价值。如果把同一次在线实验中最佳历史局的环境正奖励步骤组织成有序里程碑，并在当前局只提示下一个未完成里程碑及其有限前置动作，那么 agent 将更稳定地复用高分过程，同时不会改变 JitRL 原有强化学习更新。

## 单变量边界

RAPM 是本实验唯一新增的行为组件：

1. 只读取当前实验自身 `episodes.jsonl` 中已经完成的历史局。
2. 只使用环境 `delta_score > 0` 的步骤作为奖励锚点，不使用 LLM 反思分数决定锚点。
3. 选择历史最高分且包含奖励锚点的一局作为 elite procedure；同分时优先步骤更少、随后优先更早出现的局。
4. 将锚点之间最多 8 个动作保存为 bridge actions，并保留锚点的状态线索、动作和环境增量分数。
5. 根据当前局已经取得正环境奖励的动作序列，计算与 elite anchors 的最长有序前缀，只提示下一个未完成锚点。
6. 提示只参与动作 LLM 的上下文，不进入原有向量查询文本，不直接改写候选动作概率，也不绕过 REFERENCE ACTIONS 约束。

以下内容保持不变：

- Qwen3-32B 动作模型和评分模型；
- 60 steps、10 episodes、seed 0–9；
- verbalized confidence、候选动作数 3、温度 0.8；
- gamma 0.5、retrieval top-k 10、threshold 0.95；
- exploration rate 0.65、alpha 5；
- 12000 evaluator tokens 和现有完整失败回退；
- guiding prompt 更新关闭；
- 不增加循环惩罚、评分覆盖修复或其他门控。

## 数据结构与接口

新增 `RewardAnchoredProceduralMemory`，不新增持久化文件，直接从 `CrossEpisodeMemory.load_episodes()` 构建只读缓存。

每个 anchor 包含：

- `step_num: int`：在 elite episode 中的位置；
- `action: str`：获得正环境增量分数的动作；
- `delta_score: float`：该锚点的环境增量分数；
- `state_cue: str`：优先使用 `step_summary`，缺失时使用截断后的 state；
- `bridge_actions: list[str]`：从上一个锚点之后到当前锚点为止，最多保留末尾 8 个非空动作。

公开接口：

- `refresh(episodes) -> None`：每局开始时选择并缓存 elite episode。
- `build_hint(game_history) -> dict | None`：返回诊断字段和可注入提示；没有可用历史或所有锚点已完成时返回 `None`。
- `format_hint(hint) -> str`：生成稳定、长度受控的提示文本。

## 接入流程

1. `JitRLAgent.__init__` 读取 `enable_rapm`，默认关闭，保证所有旧入口行为不变。
2. 启用且 cross-episode memory 可用时创建 RAPM 对象。
3. `start_episode` 清空当前局状态后调用 `refresh(load_episodes())`；因此第 0 局没有程序提示，第 1 局起只使用该实验此前局的数据。
4. `get_prompts` 调用 `build_hint(self.game_history)`，把格式化文本插入两个 confidence 模式共有的用户提示区域。
5. `memory_text` 原样传给 `update_scores`，确保原向量检索和 logit 校正完全不变。
6. 日志打印 `[RAPM] elite_score=... next_anchor=... matched=.../...`，用于测量模块实际覆盖率。

## 提示约束

程序提示必须明确：

- 它是历史高分过程的高层线索，不是必须机械执行的动作脚本；
- 当前状态和 REFERENCE ACTIONS 优先；
- 只能从当前有效动作中选择；
- 不要为了匹配历史而重复已经失败或当前不可用的动作。

状态线索最多 400 个字符，bridge actions 最多 8 个，避免挤占动作决策上下文。

## 测试设计

单元测试覆盖：

1. 仅 `delta_score > 0` 产生锚点，LLM step score 不会产生锚点。
2. 锚点与 bridge actions 保持原始顺序且 bridge 被截断为 8 个。
3. 多个历史局中选择最高分有效局，同分时选择更短局。
4. 当前局正奖励动作按顺序匹配最长前缀，返回正确的下一个锚点。
5. 没有历史、没有正奖励锚点或已经完成全部锚点时不返回提示。
6. `enable_rapm=False` 时 prompt 与基线一致；启用时仅动作 prompt 增加 RAPM 区块。
7. RAPM pilot runner 锁定独立输出目录和全部论文配置。
8. 现有 reflective-credit 测试继续通过。

## Server28 实验设计

- 新 worktree：`/home/userpublic/.config/superpowers/worktrees/JitRL/reward-anchored-procedural-memory`。
- 新 tmux：`jitrl_rapm_10`。
- 新输出目录：`output/exp_rapm_qwen3_library_10`。
- 启动前检查目录不存在或为空，禁止读取真实基线输出和任何旧 memory 文件。
- 使用服务器已有 Conda 环境 `/home/userpublic/.conda/envs/jitrl-fuyanzhuo`。
- 先运行 RAPM 单测和全部现有测试，再启动 10 局实验。

## 评价与决策规则

主要指标：

- 10 局环境均分，与 19.2 真实基线比较；
- 前 5 局与后 5 局均分。

机制指标：

- RAPM 有可用 hint 的步骤比例；
- elite episode 更替次数；
- next-anchor 命中和完成次数；
- 主要长程目标完成局数；
- 重复动作比例。

首轮同时满足以下条件才算 pilot 涨点：

- 10 局均分至少 20.2；
- 主要长程目标完成至少 4/10 局；
- 没有 API、Traceback、输出复用或配置漂移。

若均分未超过 19.2，不叠加第二个模块；先用 RAPM 覆盖率和里程碑日志判断是 elite 选择、前缀匹配还是提示执行失败。若 pilot 达标，再讨论独立重复实验或完整 50 局验证，不能把一次 10 局上涨直接宣称为稳定结论。

## 防泄漏与回滚

- RAPM 实验必须从空输出目录开始，不能加载已完成的 19.2 基线轨迹。
- 代码中不得出现 Library 专有实体、目标名称、固定路线或手工答案。
- 所有过程知识必须来自当前 RAPM run 已经完成的 episodes。
- 模块由 `enable_rapm` 控制，默认关闭；关闭即可恢复真实基线行为。
