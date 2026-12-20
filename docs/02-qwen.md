[← 目录](../README.md) · [上一课](01-first-token.md)

# 02 · 看 Qwen3 真的跑三轮

上一课的表格是 Python 用加减法算出来的。这一课让 Mini-SGLang 加载 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)，从 GPU 前向计算前后的请求对象读取同样的字段。

先看 [02_qwen.py](../examples/02_qwen.py) 的分工。`main()` 把文字交给分词器，得到真实的输入编号，再调用 `llm.generate()`。`TracedLLM._forward()` 在每轮计算前后读取计数，方便我们跟第一课的数字对比。

**这次不用填 `--prompt-len`。** 第一课只知道你告诉它的长度，这次分词器会自己数。已经搭好环境的读者可以直接跳到[第一次问答](#先让模型回答一个问题)。

## 第一次准备

以下命令在 Linux 或 WSL2 中运行。需要 Python 3.11 及以上、Git、Docker BuildKit、可供 Docker 使用的 NVIDIA GPU。这里使用 Linux x86_64、8 GB 显存的 RTX 3060 Ti。Windows 用户先启动 Docker Desktop，并开启对应发行版的 WSL 集成。

如果目录、镜像和模型已经准备好，直接跳到下一节。

```bash
mkdir -p ~/projects/inference-dev
cd ~/projects/inference-dev
git clone https://github.com/sgl-project/mini-sglang.git
git -C mini-sglang checkout --detach 9a91cfafe754aa85daee49998176275667eb58f2
git clone https://github.com/000xiaoming/mini_sglang_cookbook.git
cd mini_sglang_cookbook
./sg build
./sg fetch
```

- `./sg build` 构建独立镜像，安装 [锁定版本的依赖](../docker/requirements.lock)，并用 NVCC 编译一个 SM86 测试内核。CUDA 12.8 的编译工具来自 NVIDIA 官方分发包，校验通过后才解包。Dockerfile 为 Debian trixie 的 glibc 2.41 补齐了四处数学函数的 `noexcept` 声明。
- `./sg fetch` 把固定版本的模型与分词器下载到 `../models/Qwen3-0.6B`，逐个校验 SHA-256。已存在且内容不符的文件会触发报错，请先检查文件再重试。
- `./sg shell` 进入开发容器。宿主机上的官方源码挂载到 `/work/mini-sglang`，模型挂载到 `/work/models`，两者均只读。可以在宿主机上编辑源码，再重启 Python 进程验证。教程目录可写。

## 先让模型回答一个问题

在手册根目录里，`./sg` 表示执行当前目录下的启动脚本。`run` 让它启动容器，运行 `examples/02_qwen.py`。引号内是一整段输入文字，`--trace` 表示把每轮进度也打印出来。去掉 `--trace` 仍能得到回答。

```bash
./sg run "中国的首都是哪里？请只回答城市名。" --trace
```

首次运行要编译 FlashInfer 和 Mini-SGLang 算子。编译结果保存在 `../.cache/runtime`，关闭容器后仍然可用。每次运行结束后容器自动退出，不监听 HTTP 端口。

这里使用 Qwen 的对话模板，关闭思考模式，按最大分数选择下一个 token。输入长度包含对话模板。模型可能提前输出结束符，后台会执行这一轮，但 [offline_send_result](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/llm/llm.py#L71-L75) 不会把最终的 EOS 放入返回文本。

## 再做一次可数的实验

这次想重现第一课的 4 个输入和 3 个新增。先看下面的选项为什么要这样组合。

| 片段 | 作用 | 去掉它会怎样 |
| --- | --- | --- |
| `"A B C D"` | 要交给模型的实际文字，空格也会参与分词 | 脚本使用默认的中文问题 |
| `--raw` | 直接给分词器原始文本 | 会加上聊天模板，输入长度可能大于 4 |
| `--trace` | 打印每轮的进度 | 少了逐轮数据，仍能看到回答和总数 |
| `--max-tokens 3` | 最多再选出 3 个 token | 这个示例的默认上限为 64 |
| `--ignore-eos` | 本次实验忽略模型给出的结束信号 | 遇到结束符时可能在第 3 轮之前停止 |

这三个无需填数字的开关里，`--raw` 控制输入处理，`--trace` 控制显示，`--ignore-eos` 控制提前停止。

```bash
./sg run "A B C D" --raw --trace --max-tokens 3 --ignore-eos
```

这里只关心每轮新输入的数量。即使续写的文字不同，我们仍能核对长度。

先找到第一行 `prefill`，再找两行 `decode`。如果第一轮有 N 个新输入，最后的 `cached_after` 应当是 N + 2，`length_after` 应当是 N + 3。把第一轮实际观察到的 N 代入第一课的 `--prompt-len`，对比两份输出。

### 单卡实测

在 RTX 3060 Ti 上，用上面的命令得到下面三行。分词器恰好将 `A B C D` 编成 4 个 token，模型续写了 ` E F G`。

```text
prefill  new_inputs=4  cached_after=4  length_after=5  remaining=2
decode   new_inputs=1  cached_after=5  length_after=6  remaining=1
decode   new_inputs=1  cached_after=6  length_after=7  remaining=0
```

第一行表示新读 4 个，累计算完 4 个，刚选出 E 后共 5 个，还需生成 2 个。字段的解释见[第一课的六列表格](01-first-token.md#现在看懂终端的六列)。最后一个 G 已经采样出来，模型却只读到 F，所以缓存里只有 6 个位置。现在把 `--max-tokens 3` 改成 `--max-tokens 1`，猜猜哪两行会消失？

## 观察点在哪里？

打开 [examples/02_qwen.py](../examples/02_qwen.py)，找到 `TracedLLM._forward`。它只在上游前向调用两侧记录状态，仍由 Mini-SGLang 完成计算和采样。

1. 调用之前，读取 `req.extend_len`。这里能看到本轮新输入的数量。
2. [Scheduler._forward](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L227-L233) 从 token 池取出输入，调用引擎。引擎运行 [Qwen3ForCausalLM.forward](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/models/qwen3.py#L66-L80)，经过各层 Attention 和 MLP，得到 logits。
3. [Engine.forward_batch](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py#L191-L206) 推进请求长度，采样下一个 token。回到示例后，记录 `cached_len`、`device_len` 和 `remain_len`。

## 为什么能在 8 GB 显卡上做？

脚本固定使用 BF16、单卡、FlashInfer，限制单个请求的输入加输出为 2048 个 token。关闭 CUDA Graph 和调度重叠，便于逐轮跟踪。只预留 4096 个 KV 位置，避免把空闲显存全部交给缓存。

根据 [Qwen3-0.6B 配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json)，28 层、8 个 KV 头、每头 128 个元素、BF16 每元素 2 字节。每个位置的 K 和 V 合计为

```text
2 × 28 × 8 × 128 × 2 B = 114688 B = 112 KiB
4096 × 112 KiB = 448 MiB
```

这是 KV 数据本身的大小。引擎还会多分配一个占位页，模型权重、算子工作区、CUDA 上下文也需要显存。可以对照 [Engine._determine_num_pages](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py#L146-L168) 和启动日志中的 KV 分配量。

本镜像围绕离线单卡 Qwen3 与 FlashInfer 配置，未安装其他后端专用的 sgl-kernel、ModelScope 或 MoE 扩展。
