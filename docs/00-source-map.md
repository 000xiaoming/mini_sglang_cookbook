[← 目录](../README.md) · [01 · 跟着一个请求走三轮 →](01-first-token.md)

# 00 · 打开 Mini-SGLang，先看哪几个文件？

假设你给模型输入 `A B C D`，希望它接着写 3 个符号。模型每次选出一个，连续三次得到 `E F G`。**是谁记住现在写到哪里，又是谁决定要不要继续？**

把左侧文件树展开到 `mini-sglang/python/minisgl`。先认得 `core.py`、`scheduler/` 和 `engine/` 就够了。这一课可以只看图和代码，不需要打开终端。

## 先分清工作区里的三个目录

```text
inference-dev/
├── mini_sglang_cookbook/       你正在读的手册
│   ├── docs/                   每课的讲解
│   ├── examples/
│   │   ├── 01_trace.py         给两个数字，跟踪一次请求的进度
│   │   └── 02_qwen.py          给一段文字，让真模型续写并观察进度
│   ├── sg                      启动实验容器的脚本
│   └── docker/                 构建实验环境的配置
├── mini-sglang/                官方推理引擎的代码
│   ├── python/minisgl/         接下来要读的 Python 源码
│   ├── docs/                   官方架构和功能说明
│   ├── tests/                  官方测试
│   └── benchmark/              性能测试脚本
└── models/Qwen3-0.6B/          已下载的模型权重、配置和分词器
```

两个地方都出现了 `models`。工作区的 `models/Qwen3-0.6B/model.safetensors` 存着训练好的数值，官方源码里的 `python/minisgl/models/qwen3.py` 写着怎样用这些数值做计算。

## 一次请求先认识三个角色

用户提交一次输入和生成要求，就构成一个**请求**（request）。本轮一起交给模型计算的请求组成一个**批次**（batch）。只处理一个用户时，批次也可以只含一个请求。

| 想知道什么 | 去哪里看 | 在文件里搜什么 |
| --- | --- | --- |
| 已经处理了几个，还能生成几个？ | [core.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/core.py#L28-L61) | `Req` 保存单个请求的进度。`complete_one()` 每轮更新它。 |
| 这一轮哪些请求一起算？ | [scheduler/scheduler.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L219-L233) | `_schedule_next_batch()` 选出本轮的批次，`_forward()` 交给引擎。 |
| 怎样运行模型并选出下一个符号？ | [engine/engine.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py#L191-L206) | `forward_batch()` 运行模型，更新请求长度，再按分数选出下一个符号。 |

一轮结束时，假设 `A B C D` 已经处理完，刚选出 `E`。`Req` 记录“已经算完 4 个，总长度现在是 5 个”。还需要两个输出时，调度器会让这个请求继续，下一轮读入 E。第一课就专门讲这里的 **4 和 5 为什么不同**。

## 两个示例究竟走哪条路？

[01_trace.py](../examples/01_trace.py) 只用 Python 的整数运算模拟长度。即使电脑上没有安装 Mini-SGLang，依然能读懂并运行它。

```text
输入长度 4、再生成 3 个  →  trace(4, 3)  →  逐轮打印进度
```

[02_qwen.py](../examples/02_qwen.py) 才会把一段文字交给真正的推理引擎。模型使用的文本单位叫 token，分词器把这些单位转换为数字编号。下图只画本书的单卡离线执行过程。

```text
“A B C D”  →  分词器转换为一串编号
                    ↓
llm/llm.py            LLM.generate() 收下输入和生成要求
                    ↓
scheduler/            选择本轮一起计算的请求
                    ↓
engine/engine.py      调用模型，拿到下一个 token 的候选分数
  ├─ models/qwen3.py  组织各层计算
  └─ engine/sample.py 根据分数选出 1 个 token
                    ↓
scheduler/            检查是否结束 ── 还要继续 → 回到选批次
                    ↓ 已结束
llm/llm.py            将输出编号还原为文字，返回结果
```

`core.py` 定义的数据在这些步骤之间传递，所以它没有单独画成一个执行步骤。`LLM` 继承了 `Scheduler`，因此在 [LLM.generate()](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/llm/llm.py#L77-L98) 里看到的 `self.run_forever()`，定义在 [scheduler/scheduler.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L120-L131)。

## 查目录时再回来看这张表

路径均相对于 [mini-sglang/python/minisgl](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl)。表格按功能分组，无需从上到下把文件读完。

| 目录或文件 | 负责什么 | 具体入口 |
| --- | --- | --- |
| `core.py` | 定义生成参数、单个请求、批次和计算上下文 | [SamplingParams、Req、Batch](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/core.py#L15-L97) |
| `llm/` | 提供离线 Python 接口，收集生成结果 | [llm.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/llm/llm.py) |
| `scheduler/` | 选请求、组成批次，管理缓存位置与请求生命周期 | [scheduler.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py)、[prefill.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/prefill.py)、[decode.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/decode.py)、[cache.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/cache.py) |
| `engine/` | 加载模型、执行批次、采样和管理 CUDA Graph | [engine.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py)、[sample.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/sample.py)、[graph.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/graph.py) |
| `models/` | 把各层组合成不同模型，加载权重 | [qwen3.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/models/qwen3.py)、[weight.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/models/weight.py) |
| `layers/` | 实现线性层、归一化、旋转位置编码等基本计算 | [linear.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/layers/linear.py)、[norm.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/layers/norm.py)、[rotary.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/layers/rotary.py) |
| `attention/` | 选择并调用注意力计算后端，准备它需要的索引等数据 | [fi.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/attention/fi.py) 调用 FlashInfer |
| `kvcache/` | 存储历史位置的 K、V，查找可以复用的公共前缀 | [mha_pool.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kvcache/mha_pool.py)、[radix_cache.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kvcache/radix_cache.py) |
| `kernel/` | 实现自定义 GPU 算子及编译、调用接口 | [store.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kernel/store.py)、[index.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kernel/index.py)、`csrc/` |
| `distributed/`、`moe/` | 多卡通信与混合专家模型的专用计算 | [impl.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/distributed/impl.py)、[fused.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/moe/fused.py) |
| `__main__.py`、`server/`、`shell.py` | 启动在线服务、接收 HTTP 请求及提供终端交互 | [launch.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/server/launch.py)、[api_server.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/server/api_server.py)、[shell.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/shell.py) |
| `tokenizer/`、`message/` | 在线服务中负责分词、还原文字及定义进程间消息 | [tokenize.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/tokenizer/tokenize.py)、[backend.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/message/backend.py) |
| `env.py`、`utils/` | 读取环境变量，提供日志、硬件判断和模型配置工具 | [env.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/env.py)、[hf.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/utils/hf.py) |
| `benchmark/` | 向服务发送测试请求，统计性能 | [client.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/benchmark/client.py)、[perf.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/benchmark/perf.py) |

## 在 VS Code 里试一次定位

按 `Ctrl+P`，输入 `minisgl/core.py`。打开文件后按 `Ctrl+F` 搜索 `def complete_one`。你会看到两次赋值。现在先记住位置，下一课就会给这两行填上具体数字。

[下一课 · 4 个输入再生成 3 个，为什么最终只有 6 个位置算过？ →](01-first-token.md)
