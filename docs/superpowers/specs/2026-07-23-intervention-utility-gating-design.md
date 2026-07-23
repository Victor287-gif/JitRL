# M2：记忆干预效用门控设计

## 目标

M2 的唯一优化目标是在当前 Library 评测配置、相同 Qwen3-32B 模型、相同 API 预算和相同 60 步限制下，提高逐 episode 的平均环境得分。

M2 建立在已验证的 M1 上。M1 继续负责根据支持度收缩记忆优势；M2 不重新定义动作价值，而是判断 M1 是否有权覆盖基础模型原本的动作。

核心量为：

`U(c; a_base -> a_memory) = E[G_memory - G_base | c]`

其中 `c` 是当前状态、历史进度和物品栏形成的上下文，`a_base` 是没有跨 episode 记忆修正时的动作，`a_memory` 是 M1 修正后的动作。

## 当前现象与设计动机

M1 seed 10--14 的续跑结果显示：

- seed 10 最终为 6 分；
- seed 11--13 均为 23 分；
- seed 14 在 step 48 时为 23 分；
- 23 分后出现书架、稀有书室之间的移动以及重复 take/put；
- 当前未见 API、401 或 Traceback 错误。

这表明 M1 可能已经学到稳定到达 23 分的子策略，同时形成了无法继续推进的策略吸引子。M2 只在记忆改变基础动作时起作用。因此第一版必须记录基础动作和 M1 动作，以区分：

1. 记忆覆盖 Qwen 导致的无收益循环；
2. Qwen 与记忆一致时共同出现的基础策略瓶颈。

只有第一类问题能够归因于 M2 并由 M2 直接修复。

## 非目标

第一版 M2 不做以下修改：

- 不把确定性 argmax 改成 Softmax 采样；
- 不改变 reflective evaluator；
- 不改变 M1 的 `confidence_advantage=true,kappa=1`；
- 不改变检索 top-k、阈值、gamma、lambda 或 alpha；
- 不增加额外 LLM 调用；
- 不加入精英轨迹回放、循环惩罚或新探索奖励；
- 不把记忆检索次数误作独立证据；
- 不修复与 M2 无关的基础实现差异并把它们算作 M2 贡献。

## 决策流程

### 1. 基础动作

保留当前代码在没有跨 episode 检索结果时会执行的动作，将 LLM JSON 返回的 `best_action` 对应动作记为：

`a_base`

这保证关闭 M2 时与现有 M1 行为保持可比，不在同一实验中额外改变基础策略定义。

### 2. M1 动作

现有 M1 完成检索、支持度收缩和 logit 修正后，取最高 `corrected_logprob` 对应动作：

`a_memory`

### 3. 分歧检测

若 `a_base == a_memory`，直接执行该动作，记录 `memory_intervened=false`。此时记忆没有改变行为，不更新干预效用。

若 `a_base != a_memory`，记录 `memory_intervened=true`，计算该有序动作对在当前上下文中的干预效用。

### 4. 三态门控

设干预效用后验均值为 `utility_mean`，标准误为 `utility_se`，首个 pilot 固定 `utility_z=1.0`：

- `utility_lcb = utility_mean - utility_z * utility_se`
- `utility_ucb = utility_mean + utility_z * utility_se`

决策规则固定为：

1. `utility_lcb > 0`：接受 M1 干预，执行 `a_memory`；
2. `utility_ucb < 0`：拒绝 M1 干预，执行 `a_base`；
3. 区间跨过 0 或历史样本不足：保持现有 M1 行为，执行 `a_memory`。

证据不足时回退到 M1，而不是回退到基础模型。这使 M2 在冷启动阶段不主动破坏当前 17.3 分的 M1 pilot 基线。

## 结果变量

M2 的主要结果变量只使用真实环境分数：

`G_env(e,t) = final_score(e) - score_before_action(e,t)`

理由如下：

- 实验目标是提高环境得分；
- evaluator 分数继续服务 M1，但不应同时充当 M2 的成功标准；
- 使用从当前决策点到局末的剩余环境增量，可保留长程动作的最终影响；
- 在相似上下文中比较可部分控制不同任务阶段的可得分上限。

Evaluator 分数仅作为日志诊断字段，不进入首个 M2 pilot 的干预效用。

## 匹配样本构造

M2 复用当前跨 episode 检索返回的相似历史步骤，不建立第二套向量数据库。

对于当前分歧 `(a_base, a_memory)`：

1. 从检索结果中筛选动作等于 `a_base` 或 `a_memory` 的记录；
2. 使用当前检索的上下文相似度；
3. 按 `episode_number` 去重；
4. 同一 episode、同一动作只保留相似度最高的记录；
5. 分别形成基础动作样本和记忆动作样本；
6. 不允许同一 episode 同时作为动作对的两侧证据；
7. 缺少任一侧样本时判定为证据不足，保持 M1。

当前步骤的动态接纳阈值沿用现有检索公式。设配置阈值为 `r=0.95`，当前 episode 已执行步数为 `step_count`：

`threshold_t = r - 0.1 * min(step_count, 20) / 20`

相似度权重定义为：

`w_i = max(0, (similarity_i - threshold_t) / (1 - threshold_t))`

若数值误差导致全部权重为 0，则对已通过检索阈值的样本使用等权。

## 干预效用估计

对动作 `a` 的加权剩余环境收益为：

`mean_G(a) = sum_i w_i * G_i / sum_i w_i`

原始干预效用为：

`utility_raw = mean_G(a_memory) - mean_G(a_base)`

为避免小样本差值过度控制策略，使用与 M1 一致的零均值收缩思想。首个 pilot 固定 `utility_kappa=1`：

`n_eff(a) = (sum_i w_i)^2 / sum_i w_i^2`

`n_pair = min(n_eff(a_memory), n_eff(a_base))`

`utility_mean = n_pair / (n_pair + utility_kappa) * utility_raw`

不确定性使用带固定先验方差的加权方差。首个 pilot 固定 `utility_prior_variance=25`：

`var_a = sum_i w_i * (G_i - mean_G(a))^2 / sum_i w_i`

`utility_se^2 = (var_memory + 25)/(n_eff_memory + 1) + (var_base + 25)/(n_eff_base + 1)`

这里的区间是在线门控的工程置信区间，不声称是严格频率学 95% 置信区间。`utility_z=1` 是为了在 10--20 episode 小样本中保留响应速度。

## 记忆动作注入诊断

当前实现会把不在 LLM 三个候选中的正均值历史动作加入候选集，并设置 `normalized_prob=0`。paper-faithful 路径随后把非正概率映射为 `base_logit=0`。由于正常候选的 log probability 通常小于 0，这可能使记忆注入动作获得异常高的基础优先级。

第一版 M2 不同时修改该行为，以保持 M1 到 M2 的单变量比较，但必须记录：

- `memory_action_was_injected`
- `memory_action_base_logit`
- `memory_action_normalized_prob`
- `memory_action_won_due_to_zero_logit`

若该现象频繁触发，应先单独建立修正后的 M1 基线，再评估 M2；不得把数值修复带来的提升计入 M2。

## 持久化数据

每个执行步骤新增以下字段：

- `base_action`
- `memory_action`
- `executed_action`
- `memory_intervened`
- `gate_decision`
- `utility_raw`
- `utility_mean`
- `utility_se`
- `utility_lcb`
- `utility_ucb`
- `matched_base_episodes`
- `matched_memory_episodes`
- `base_score`
- `memory_corrected_score`
- `score_before_action`
- `memory_action_was_injected`
- `memory_action_won_due_to_zero_logit`

episode 结束后补写：

- `environment_final_score`
- `environment_future_gain`

已有 episode 文件和向量数据库保持向后兼容；缺少新字段时按 M1 数据处理。

## 23 分平台诊断

为判断 M2 是否覆盖当前主要瓶颈，额外记录但不用于动作决策：

- 自上次环境增分以来的步数；
- 最近 8 个动作序列；
- 最近 8 个状态的稳定哈希；
- 当前动作是否构成长度 2--4 的重复循环；
- 循环步骤中 `a_base == a_memory` 的比例；
- 循环步骤中被 M2 接受或拒绝的干预次数。

若 23 分后绝大多数循环满足 `a_base == a_memory`，则说明干预效用门控不是突破 23 分平台的充分组件。后续必须把“无进展时重新生成策略”作为独立 M3 研究，不得偷偷并入 M2。

## 配置

新增参数均默认关闭或使用固定值：

- `--intervention_utility_gate`：默认 false；
- `--utility_kappa`：默认 1.0；
- `--utility_prior_variance`：默认 25.0；
- `--utility_z`：默认 1.0；

M2 runner 只新增：

- `confidence_advantage=true`
- `confidence_prior_strength=1`
- `intervention_utility_gate=true`

其余模型、evaluator、seed、提示词和 JitRL 参数与 M1 prompt-v2 完全相同。

## 错误处理

- 无检索结果：执行 `a_base`；
- 只有单侧动作样本：保持现有 M1；
- 样本字段缺失或非数值：忽略该样本并记录诊断；
- 效用计算出现非有限值：保持现有 M1；
- evaluator 失败：沿用当前严格失败策略，不写入正常 reflective memory；
- M2 的任何诊断错误不得改变 M1 默认动作。

## 测试

至少覆盖：

1. M2 关闭时动作和日志与现有 M1 保持一致；
2. `a_base == a_memory` 时不触发门控；
3. 正效用下界大于 0 时接受记忆动作；
4. 负效用上界小于 0 时执行基础动作；
5. 区间跨 0 时保持 M1；
6. 单侧无样本时保持 M1；
7. 同一 episode 的重复步骤不会增加独立支持；
8. 相似度权重和有效样本数计算正确；
9. 旧 episode 文件可以正常加载；
10. 注入动作的零 logit 现象被记录但未在 M2 中暗改；
11. 60 步 reflective evaluator 的严格覆盖不受影响；
12. 平台循环诊断不影响动作决策。

## 实验

不停止或修改当前 seed 10--19 的 M1 续跑。待其完成后先分析：

- 20 局总均值和标准差；
- seed 11--19 的 23 分平台持续情况；
- evaluator 完整性；
- 书架循环中基础动作与 M1 动作的分歧率。

M2 首个实验从空记忆开始，使用与 M1 prompt-v2 相同的 seed 0--9、模型和配置。唯一算法变量为 `intervention_utility_gate=true`。

主要判定：

- M2 10 局均分高于 M1 的 17.30；
- 后 5 局均分高于 M1 的 19.40；
- 低于 15 分的 episode 数量减少；
- 被拒绝的记忆干预，其历史效用估计主要为负；
- evaluator 10 局全部满足 `llm_reflective/60/None`。

若均分未提高，则 M2 判定为未通过 pilot，不继续叠加无进展探索组件。

## 贡献边界

M2 的可报告贡献仅为：

> 将跨 episode 记忆视为对基础策略的条件干预，显式估计记忆动作相对基础动作的后续环境收益，并只在历史证据支持时改变 M1 的覆盖决策。

Evaluator 稳定性修复、基础动作规则统一、零概率 logit 修复和平台循环处理均不属于 M2 贡献。
