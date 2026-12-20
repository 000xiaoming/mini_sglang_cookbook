[← 00 · 认识源码目录](00-source-map.md) · [总目录](../README.md) · [02 · 用真模型验证 →](02-qwen.md)

# 01 · 输入 A B C D，生成 E F G，为什么只算到 F？

把 `A B C D` 交给模型，假设它接着写出了 `E F G`。你能看到 7 个字母。为什么程序最后显示的两个长度却是 **6 和 7**？

先用纸笔跟着走三轮就能回答。读到最后，再决定要不要打开终端。

## 先认清两个文件

| 在左侧文件树里打开 | 里面做了什么 |
| --- | --- |
| [mini_sglang_cookbook/examples/01_trace.py](../examples/01_trace.py) | 教学示例。只给它两个数字，它就能算出每一轮有多少个位置已经处理完、总共有多少个位置。 |
| [mini-sglang/python/minisgl/core.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/core.py#L28-L61) | 官方源码。`Req` 代表一次请求，里面记录了同样的长度。 |

`trace` 是“跟踪”的意思。`01_trace.py` 用加减法模拟一次请求的进度，完全不加载 Qwen，也没有把字母传给模型。下面用字母代替一个个位置，方便看清数字怎么变。想先了解其他目录，可以从[第 00 课](00-source-map.md)开始。

## 从第一轮开始，先分清“读入”和“选出”

**token** 是模型一次处理的文本单位。分词器把文字切成一串 token，并给每个 token 一个编号。这里约定一个字母代表一个 token。实际中文里，一个字和一个 token 不一定一一对应。

把 `A B C D` 当作输入，也叫提示词（prompt）。我们想让模型**接着写 3 个**，所以目标长度为 `4 + 3 = 7`。

模型每轮做两件事。

1. **读入**本轮需要处理的 token，算出下一个 token 各种可能的分数。这一步叫一次前向计算（forward）。
2. **选出**下一个 token，把它接在末尾。这个动作叫采样（sampling）。刚选出的 token 要等下一轮才会作为新输入。

为了接着写，模型会保存已读位置在注意力计算中得到的两组中间结果，分别叫 Key 和 Value，合称 **KV 缓存**。这里说的“已算完”指这个位置已经有了 KV。我们只数位置，不需要知道矩阵是怎么算的。

### 第 1 轮 · 一次读完提示词，选出 E

```text
开始时      A B C D          已有 4 个，尚未计算
本轮读入    A B C D          新读 4 个
选出后      A B C D | E      左边 4 个有 KV，总共 5 个
```

读完 D，模型已经能给下一个 token 打分，假设选出了 E。**第一轮就得到了第一个输出**。这一轮叫 **Prefill（预填充）**。原计划新增 3 个，刚完成 1 个，所以还要生成 2 个。

### 第 2 轮 · 读入 E，选出 F

```text
复用历史    A B C D          这 4 个位置的 KV 已经有了
本轮读入            E        只新读 1 个
选出后      A B C D E | F    左边 5 个有 KV，总共 6 个
```

这轮叫 **Decode（逐个续写）**。虽然新输入只有 E，注意力计算仍然会用到 A 到 D 的历史信息。现在已经新增 E、F，还要生成 1 个。

### 第 3 轮 · 读入 F，选出 G

```text
复用历史    A B C D E
本轮读入              F
选出后      A B C D E F | G  左边 6 个有 KV，总共 7 个
```

E、F、G 已经凑够 3 个，任务结束。只有还想继续预测下一个 token，才需要把 G 再读进去。这就是 **6 和 7** 的来历。

## 现在看懂终端的六列

下面是同一次模拟的紧凑输出。先看第一行数字。

```text
step  phase    new_inputs  cached_after  length_after  remaining
   1  prefill           4             4             5          2
   2  decode            1             5             6          1
   3  decode            1             6             7          0
```

| 屏幕上的列名 | 在问什么 | 第 1 行为什么是这个值 |
| --- | --- | --- |
| `step` | 现在是第几轮？ | `1`，第 1 轮 |
| `phase` | 这轮在做什么？ | `prefill`，把最初的提示词读完 |
| `new_inputs` | **这轮**新读了几个？ | `4`，读了 A、B、C、D |
| `cached_after` | 这轮结束时，**累计**几个位置有了 KV？ | `4`，A 到 D 都算完了 |
| `length_after` | 算上刚选出的那个，现在一共几个？ | `5`，A 到 D 加上 E |
| `remaining` | 还要**新增**几个才能达到目标？ | `2`，计划新增 3 个，已经新增 1 个 |

第一行两个 `4` 恰好相同。**看第二行就能分清它们**。只新读了 E，所以 `new_inputs = 1`。之前的 4 个位置加上 E，累计有 5 个，所以 `cached_after = 5`。

用一句话读完最后一行。第 3 轮是 Decode，新读了 F 这 1 个，累计 6 个位置有 KV。选出 G 后共 7 个，还需生成 0 个。

## 这两个参数从哪来？

打开 [01_trace.py](../examples/01_trace.py)，先看上半段的 `trace(prompt_len, max_tokens)`。给它的两个数字，正好是刚才用纸笔算的起点和目标。

```python
prompt_len = 4    # 提示词里已经有几个 token
max_tokens = 3    # 在提示词后面最多再加几个 token
```

模拟假定一次处理完整提示词、没有历史缓存可复用、每轮只选 1 个、不会提前结束。因此本例一定生成 3 个。真模型还可能先选出结束符 EOS，这时实际输出可以更短。

函数开头先记三个数。

```python
cached_len = 0                            # 已有 KV 的位置数
device_len = prompt_len                   # 当前序列长度，起初为 4
max_device_len = prompt_len + max_tokens  # 目标总长度，4 + 3 = 7
```

循环体里，第一轮的计算可以逐行代入。

```python
extend_len = device_len - cached_len   # 4 - 0 = 4，本轮新读
cached_len = device_len                # 记下刚算完的 4 个位置
device_len += 1                        # 接上 E，总长从 4 变成 5
remaining = max_device_len - device_len  # 7 - 5 = 2，还需生成
```

`yield` 每次把这一轮的结果交给下方的打印代码。下一轮从刚才的 `device_len = 5` 和 `cached_len = 4` 接着算，所以只需新读 `5 - 4 = 1` 个。

## 想亲手验证时再打开终端

如果终端在 `~/projects/inference-dev`，先进入教程所在的目录。`cd` 表示切换目录，已经在 `mini_sglang_cookbook` 里就跳过。

```bash
cd ~/projects/inference-dev/mini_sglang_cookbook
```

先用默认值，脚本会用中文讲解每一轮。

```bash
python3 examples/01_trace.py
```

这行命令相当于下面这行。把命令拆开看，就知道哪些地方可以改。

```bash
python3 examples/01_trace.py --prompt-len 4 --max-tokens 3
```

| 命令片段 | 含义 | 对应到 Python |
| --- | --- | --- |
| `python3` | 启动 Python 解释器 | 负责执行后面的文件 |
| `examples/01_trace.py` | 要运行的教学脚本，路径从当前目录算起 | 从文件底部的 `main()` 进入 |
| `--prompt-len 4` | 告诉脚本“起初有 4 个 token” | `args.prompt_len` 为 4，省略时也为 4 |
| `--max-tokens 3` | 告诉脚本“最多再生成 3 个 token” | `args.max_tokens` 为 3，省略时也为 3 |

两个短横线 `--` 引出选项名，紧随其后的数字是这个选项的值。脚本下半段的 `argparse` 读取这些选项，把名字中的短横线转成下划线，最后把数字传给 `trace(4, 3)`。这两个选项都接受正整数。

**只改一处试试。** 如果只想让它接着写 1 个，输入仍然是 4 个，会有 Decode 吗？

```bash
python3 examples/01_trace.py --max-tokens 1
```

只有一次 Prefill。得到 E 后就够了。想回到上面的英文表格，在命令末尾加 `--table`。它只改变显示方式，不需要在后面填数字。`--help` 可以查看选项说明。

## 对照官方源码，先看两行

在 [core.py 的 Req.complete_one()](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/core.py#L52-L54) 找到下面两行。

```python
self.cached_len = self.device_len
self.device_len += 1
```

这就是刚才的 `4 → 4` 和 `4 → 5`。第一行记下算到哪里，第二行给即将选出的 token 加一个位置。调换顺序就会把还没读入的 E 也计入缓存。

可以在 [Engine.forward_batch](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py#L191-L205) 看到，真实引擎先调用模型，再更新长度，最后调用采样器。这里的加一只负责记录长度，选出具体字母由采样器负责。

**自测**　如果输入有 8 个 token，要求再生成 2 个，最后两个长度各是多少？

<details>
<summary>展开看推导</summary>

第一轮读入 8 个，选出第 9 个。第二轮读入第 9 个，选出第 10 个。最后 `cached_after = 9`，`length_after = 10`，`remaining = 0`。可以用 `python3 examples/01_trace.py --prompt-len 8 --max-tokens 2 --table` 验证。

</details>

[下一课 · 把同一组输入交给 Qwen3，看真实模型的三轮记录 →](02-qwen.md)
