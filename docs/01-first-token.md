[← 目录](../README.md)

# 01 · 生成 3 个 token，需要几轮计算？

假设提示词已经被切成 `A B C D` 四个 token。我们想让模型再生成 `x y z`。你会猜需要 3 次前向计算，还是 4 次？

先把条件说清楚。只有一个请求，提示词一次处理完，没有可复用的前缀。我们看普通调度循环，不提前遇到结束符 EOS，每一轮只采样一个 token。

## 先看只有一个输出的情况

在手册根目录运行[示例](../examples/01_trace.py)。

```bash
python3 examples/01_trace.py --max-tokens 1
```

你会看到一行 `prefill`。模型一次读入 A 到 D，最后一个位置 D 的输出已经给出了下一个 token 的候选分数。采样得到 x，就完成了任务。**第一个输出来自 Prefill。**

那 x 自己的 K 和 V 呢？刚才模型只读了 A 到 D，所以缓存里只算到了 D。只有继续生成时，才需要把 x 送回模型。

## 把生成数量调回 3

```bash
python3 examples/01_trace.py --prompt-len 4 --max-tokens 3
```

| 轮次 | 阶段 | 本轮新输入 | 本轮可读的历史 KV | 采样结果 | 计算结束时已算出 KV 的位置 |
| --- | --- | --- | --- | --- | --- |
| 1 | Prefill | A B C D | 空 | x | A B C D |
| 2 | Decode | x | A B C D | y | A B C D x |
| 3 | Decode | y | A B C D x | z | A B C D x y |

总共 **1 次 Prefill + 2 次 Decode**。序列已经有 7 个 token，只有前 6 个经过了模型。最后一轮无需再输入 z。表格描述前向计算结束时的逻辑长度，请求结束后物理缓存还可能被回收或复用。

## 去源码里找这一个 token 的差距

先打开 [core.py 第 28–61 行](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/core.py#L28-L61)，找到表示请求的 `Req`。把终端中的数字与这些字段对起来。

| 输出列 | 源码里的量 | 第 1 轮 |
| --- | --- | --- |
| `new_inputs` | 前向之前的 `extend_len = device_len - cached_len` | 4 − 0 = 4 |
| `cached_after` | 完成这轮后的 `cached_len` | 4 |
| `length_after` | 完成这轮后的 `device_len` | 5 |
| `remaining` | 完成这轮后的 `remain_len = max_device_len - device_len` | 7 − 5 = 2 |

关键是 `complete_one()` 的赋值顺序。它先把本轮输入长度记到 `cached_len`，再让 `device_len` 加一，为新输出留出位置。这里的长度推进和实际采样是两个动作。看 [Engine.forward_batch 第 191–202 行](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py#L191-L202)，你会发现长度更新甚至写在采样调用前面。

## 谁决定再跑一轮？

跟读下面四处就够了。第一次读可以先跳过 CUDA stream 和显存分配。

1. [LLM.generate](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/llm/llm.py#L77-L98) 把提示词加入等待队列，进入 `run_forever()`。
2. [Scheduler.normal_loop](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L108-L131) 每轮接收请求、选批次、执行、处理结果。实际默认走重叠调度，设置 `MINISGL_DISABLE_OVERLAP_SCHEDULING=1` 才走这条普通路径。
3. [Scheduler._schedule_next_batch 与 _forward](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L219-L233) 先尝试组成 Prefill 批次，若没有可运行的 Prefill 批次，再尝试 Decode。前向后调用 `filter_reqs`。
4. [DecodeManager.filter_reqs](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/decode.py#L14-L15) 只保留 `can_decode` 为真的请求。还剩 0 个输出名额时，请求自然退出。实际引擎还会在[处理结果时检查 EOS](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L138-L167)。

## 自测

把命令改为 `python3 examples/01_trace.py --prompt-len 8 --max-tokens 2`。先猜最后一行的 `cached_after` 和 `length_after`，再运行。

<details>
<summary>查看答案</summary>

分别是 9 和 10。第一轮处理 8 个输入并生成第 9 个 token。第二轮处理第 9 个并生成第 10 个。Decode 只新增一个输入，仍然需要读取历史 KV。输入少不代表读取历史的成本为零。

</details>

这个实验只模拟长度变化，没有生成真实文本。下一步用同一组输入长度，在单卡上观察实际的 `Req` 和 `Batch`。
