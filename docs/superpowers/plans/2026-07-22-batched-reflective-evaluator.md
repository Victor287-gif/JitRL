# 分批反思评估器实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将单次60步反思评分改为每次读取完整轨迹、每批仅输出15步，并在批次级严格重试和验证。

**Architecture:** 保留 `evaluate_step_scores_with_llm` 的外部接口与诊断字段。在函数内部先构造一次完整轨迹，然后按连续区间调用 evaluator；每批单独解析、验证、重试，成功批次缓存，最后按全局 step 合并。非空轨迹任何批次最终失败都抛错，不写入 environment fallback。

**Tech Stack:** Python 3、unittest、unittest.mock、现有 structured-output chat helper。

---

### Task 1: 用测试锁定15步分批协议

**Files:**
- Modify: `Jericho/tests/test_reflective_credit.py`
- Test: `Jericho/tests/test_reflective_credit.py`

- [ ] **Step 1: 增加测试数据辅助函数**

加入 `make_history(size)` 和 `evaluator_range_response(start, end)`，生成按全局 step 编号的轨迹与结构化响应。

- [ ] **Step 2: 写60步四批、完整轨迹可见测试**

mock依次返回区间 `0:15`、`15:30`、`30:45`、`45:60`；断言调用4次，合并后60个score按step有序，每次prompt都包含 `Step 0`、`Step 59`、终态 `Step: 60`，并分别包含当前目标区间。

- [ ] **Step 3: 写仅重试失败批次测试**

第二批第一次只返回 `15:29`，第二次返回完整 `15:30`。断言总调用5次、第一批只调用一次、重试prompt含失败原因和 `15 through 29`，最终诊断为 `llm_reflective/60/None`。

- [ ] **Step 4: 写越界、重复和连续失败测试**

分别令批次返回越界step、重复step和连续三次缺失step；断言只重试当前批次，三次失败后异常包含批次区间与具体原因，且不返回fallback。

- [ ] **Step 5: 运行新增测试并确认先失败**

Run: `python -m unittest tests.test_reflective_credit.ReflectiveEvaluatorTests -v`

Expected: 新增分批测试失败，因为当前实现仍要求单次覆盖全部60步。

### Task 2: 实现批次级严格评估与合并

**Files:**
- Modify: `Jericho/src/utils.py:241`
- Test: `Jericho/tests/test_reflective_credit.py`

- [ ] **Step 1: 固定批大小并生成连续区间**

```python
batch_size = 15
batch_ranges = [
    (start, min(start + batch_size, len(game_history)))
    for start in range(0, len(game_history), batch_size)
]
```

- [ ] **Step 2: 提取单批请求与严格验证**

内部单批函数接收 `batch_start`、`batch_end`、`attempt`、`previous_reason`。每次prompt包含同一个完整 `trajectory_text`，并要求恰好返回该批所有step。依次验证响应为字典、`step_analysis`为列表、每项为字典、step为整数且在批内、无重复且完整覆盖，action与reasoning为字符串，score为非bool数值且在 `[-10, 10]`。

- [ ] **Step 3: 每批最多重试3次**

当前批失败只重新调用当前批；成功批次不重跑。第三次失败抛出：

```python
RuntimeError(
    f"reflective_evaluator_batch_{batch_start}_{batch_end - 1}"
    f"_failed_after_3_attempts:{reason}"
)
```

- [ ] **Step 4: 合并并做全局终检**

合并后验证key集合恰好为 `range(len(game_history))`，按step生成scores/reasonings，成功诊断固定为 `llm_reflective/len(game_history)/None`。空轨迹保持原行为；非空轨迹不调用fallback。

- [ ] **Step 5: 运行定向测试**

Run: `python -m unittest tests.test_reflective_credit.ReflectiveEvaluatorTests -v`

Expected: 全部PASS。

- [ ] **Step 6: 提交实现**

```bash
git add Jericho/src/utils.py Jericho/tests/test_reflective_credit.py
git commit -m "fix: batch strict reflective evaluation"
```

### Task 3: 回归、真实预检与实验重启

**Files:**
- Verify: `Jericho/tests/`
- Verify: Server28 M1 worktree and新输出目录

- [ ] **Step 1: 运行Server28全量测试**

Run: `python -m unittest discover -s tests -v`

Expected: 全部PASS。

- [ ] **Step 2: 运行真实Qwen 60步分批预检**

构造60步固定轨迹，只调用一次外部评估入口。Expected: 4个批次全部成功，诊断严格等于 `llm_reflective/60/None`。

- [ ] **Step 3: 确认实验隔离条件**

确认M1唯一算法变量仍为 `confidence_advantage=true,kappa=1`，模型Qwen3-32B、seed0、10局、`eval_max_tokens=12000`，新输出目录和记忆均为空。

- [ ] **Step 4: 从空记忆启动新的strict M1 10局实验**

在Server28新tmux中启动，不复用旧的无效episode，监控每局诊断与批次重试日志。

- [ ] **Step 5: 结果验收**

只有10局均满足 `llm_reflective/60/None` 才计算逐局分数、均值、标准差、前后5局以及相对B1 16.10和论文配置基线19.2的变化。
