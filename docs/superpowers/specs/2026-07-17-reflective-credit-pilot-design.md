# Reflective Step-wise Credit Pilot 设计

## 目标

在不改变 JitRL 检索、探索、候选动作、优势归一化和策略更新的前提下，恢复论文定义的 LLM Evaluator 逐步信用分配，并用 10 个与基线相同的 seed 验证其是否改善 Library 的早期学习效率。

## 已有证据

- Qwen3-32B Library 50 局基线均分为 20.22。
- 基线前 10 局均分为 14.3，后 10 局均分为 22.4。
- 后 25 局几乎稳定取得基础 19 分，剩余差异主要来自 Graham/Nelson 书（+5）和红鲱鱼换画（+2）。
- 3000 个已记录步骤全部显示 `No reasoning available`。
- 零环境奖励步骤中，没有任何步骤获得非零 LLM 评分。
- 根因之一是 Evaluator 请求使用 `max_tokens=20000`，而当前 Qwen 接口上限为 16384。
- 当前折扣回报在遇到未来零分时，会重复使用当前步骤的 `llm_step_score`，不符合论文中按未来逐步奖励计算回报的定义。

## 研究假设

长轨迹中的关键准备动作通常没有即时环境奖励。若 Evaluator 能在整局结束后为这些动作分配反思奖励，并按正确的未来奖励序列计算折扣回报，JitRL 将更早学会通向晚期稀疏奖励的动作，从而提高前 10 局均分和关键里程碑覆盖率。

## 单变量边界

本实验只改变“反思式逐步信用分配”这一个逻辑组件。该组件包含两项必要的正确性修复：

1. 将 Evaluator 最大输出 token 数调整为当前接口支持的范围。
2. 使用每个未来步骤自己的反思奖励计算折扣回报。

以下内容保持不变：

- Qwen3-32B 模型和 verbalized confidence；
- 60 steps、10 episodes、seed 0–9；
- 候选动作数 3、温度 0.8；
- gamma 0.5、retrieval top-k 10、threshold 0.95；
- lambda 0.65、alpha 5；
- 状态表示、向量检索和 Jaccard 过滤；
- 动作平均回报、优势归一化和 logit 修正；
- guiding prompt 更新关闭；
- 不启用 conservative advantage；
- 不增加循环惩罚或记忆质量门控。

## 实现设计

### Evaluator token 上限

新增参数 `eval_max_tokens`，论文运行器的 pilot 值固定为 12000。该值低于接口上限 16384，同时足以容纳 60 个步骤的结构化分析。

`CrossEpisodeMemory` 将该参数传递给 `evaluate_step_scores_with_llm`。默认值也设为 12000，避免其他入口继续触发无效的 20000-token 请求。

### 评分来源与回退

Evaluator 成功返回完整结构化结果时：

- 每个步骤保存 `llm_step_score` 和具体 reasoning；
- 评分来源记录为 `llm_reflective`。

Evaluator 请求、JSON 解析或步骤覆盖不完整时：

- 整局统一退回环境奖励；
- 评分来源记录为 `environment_fallback`；
- 不混用部分 LLM 分数和部分环境分数，避免同一轨迹的标尺不一致。

### 折扣回报

存储步骤时，`future_rewards` 继续保存从当前步骤到局末的最终逐步奖励序列。检索时仅计算：

`G_t = sum(gamma^u * future_rewards[u])`

不得再次读取当前步骤的 `llm_step_score` 填充后续零值。零分是合法的反思评分，不代表字段缺失。

### 可观测性

每局持久化：

- `step_score_source`；
- Evaluator 返回的有效步骤数量；
- 回退原因（若有）。

这些字段只用于诊断，不参与动作选择。

## 测试设计

单元测试覆盖：

1. `eval_max_tokens` 被正确传递，且不超过 16384；
2. Evaluator 成功时保存 `llm_reflective`；
3. 请求或解析失败时整局统一回退；
4. 零反思奖励不会被当前步骤分数替换；
5. 折扣回报对示例序列按 gamma 0.5 计算正确；
6. 现有论文配置和 null action 回归测试继续通过。

在真实 pilot 前先用一条短的离线模拟轨迹验证数据结构，不调用模型。

## 实验设计

- 新输出目录：`output/exp_reflective_credit_qwen3_library_10`；
- 使用空的 episodes、FAISS 索引和 metadata；
- 运行 seed 0–9，各 60 步；
- 不读取 50 局基线记忆；
- 保留完整局日志、Evaluator reasoning、评分来源和 API 错误；
- 服务器 tmux 名称与基线任务区分。

## 评价指标

主要指标：

- 10 局平均环境得分；
- 与基线相同 seed 0–9 的均分 14.3 比较。

机制指标：

- `llm_reflective` 覆盖至少 95% 的步骤；
- 零环境奖励但非零反思奖励的步骤比例；
- Graham/Nelson、技术员、打印机、书架和红鲱鱼里程碑覆盖率；
- 前 5 局与后 5 局均分；
- API 调用耗时与费用近似值。

## 决策规则

满足以下条件时进入更长实验：

- 无 token 上限、结构化解析或崩溃错误；
- 至少 95% 步骤使用真实反思评分；
- 10 局均分达到 16.3 或以上。

若均分未达到 16.3，但关键晚期里程碑覆盖明显增加，则只扩展到 20 局确认，不直接跑 50 局。

若评估器噪声导致均分下降或回退率超过 5%，停止该方向并分析错误，不叠加其他组件。

## 数据隔离与回滚

基线 50 局目录只读保留。Pilot 使用全新目录，失败时可直接停止，不会污染基线记忆。代码修改以独立提交保存；若实验失败，可通过后续反向提交恢复，不重写 Git 历史。
