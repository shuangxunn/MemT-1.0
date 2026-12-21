# 10 Nano 与 Flash 的实现差异

本篇目标：分清公共存储语义与模型专属计算，并解释低秩、分组和并行布局到底改变了什么。前置知识是第 03—06 篇。

<details>
<summary>本篇导航（展开）</summary>

- [1. 先比较不会改变的部分](#section-1)
- [2. 模型身份与 config 结构](#section-2)
- [3. Nano：密集 QKV 与两类门投影](#section-3)
- [4. Flash：Q 与 KV 的两种瓶颈](#section-4)
- [5. 为什么不能把两段投影随意合并](#section-5)
- [6. 输出融合为什么差别很大](#section-6)
- [7. 读写算子共享数学，不共享全部路径](#section-7)
- [8. 权重加载与动态状态别混在一起](#section-8)
- [9. MoS 应放在什么位置理解](#section-9)
- [10. 将 Flash 投影写成明确的维度变换](#section-10)
- [11. 投影参数量怎样估算，哪些不能混算](#section-11)
- [12. 模型专属函数如何与公共运行时配合](#section-12)
- [13. 两种融合点的计算顺序再核对](#section-13)
- [14. 自测与参考答案](#section-14)

</details>

<a id="section-1"></a>

## 1. 先比较不会改变的部分

两类模型共享同一套 session、lease、事务、候选发布与快照框架。模型适配器向 runtime 提供 `memt_state_shapes`，runtime 按形状分配 FP32 池，而不是根据“Nano 或 Flash”写死所有状态大小。

`packed(hidden, read_states, lengths, commit, write_states)` 是共同的计算边界。query 返回输出和 None；commit 返回输出与候选 final_state。

当前两类配置的单层状态均为 `[1,H,head_dim,head_dim]`。Flash 的低秩投影没有把持久记忆改成 `[rank,rank]`，这是理解其成本最重要的一点。

<a id="section-2"></a>

## 2. 模型身份与 config 结构

| 项目 | Nano | Flash |
|---|---|---|
| 顶层 model_type | `memt_qwen3_5_moe` | `memt_deepseek_v4` |
| 架构类 | `MemTQwen3_5MoeForCausalLM` | `MemTDeepseekV4ForCausalLM` |
| 原始 checkpoint 配置 | backbone_configs 中含骨干配置及 text_config | 扁平配置，不接受原始 backbone_configs |
| 核心实现 | [qwen/layer.py](../../../inference/memt_sglang/models/qwen/layer.py) | [deepseek/layer.py](../../../inference/memt_sglang/models/deepseek/layer.py) |
| 服务 attention 布局 | 无 DP attention，TP 内完整头复制后切片 | DP attention，要求 attention TP1 |

Flash 的 normalize_hf_config 会在内部构造适配后的 backbone_configs。这不矛盾：拒绝的是外部 checkpoint 的不匹配结构，内部转换对象可以有不同组织。

Nano 的产品骨干名称写 Qwen3.6，而实现复用 SGLang 的 Qwen3.5 MoE 类型族。应该以 config 和适配代码判断结构，不要仅按产品名更换原生类。

<a id="section-3"></a>

## 3. Nano：密集 QKV 与两类门投影

Nano 将 hidden 通过密集投影产生每个记忆头的 Q、K、V。擦除和写入也使用密集输出；遗忘和输出门经低维 latent 再扩展。

以报告附录 B 的几何举例：

```text
hidden: 2048
memory heads: 16
head dimension: 256
Q / K / V 展开宽度各为 4096
记忆头连接输出: 4096
原生 o_proj 输出: 2048
```

报告描述训练初始化时从骨干投影复制参数；当前推理构造函数里的初值不是训练复现方案。服务会严格加载 checkpoint 权重，再挂接 memory block。不要把 `torch.zeros` 或随机初始化的构造参数当成最终发布模型的实际值。

<a id="section-4"></a>

## 4. Flash：Q 与 KV 的两种瓶颈

[DeepSeekMemoryBlock._project](../../../inference/memt_sglang/models/deepseek/layer.py) 首先产生 Q、K、V latent 和四种 gate latent。

Q 路径是：

```text
hidden → q_rank latent → latent RMSNorm → q_up → 全部 query heads
```

KV 路径是：

```text
hidden → kv_groups 个 kv_rank latent
       → 每组独立 RMSNorm
       → 每组独立展开权重
       → 全部 memory heads
```

报告示例中 hidden=4096、q_rank=1024、kv_groups=8、kv_rank=512；每组展开到 8 个 512 维头，最终共 64 头，Q/K/V 展开宽度均为 32768。

分组减少或组织投影参数与计算，不表示八个头共享一块最终状态。latent 的共享与输出头的独立状态是两个层次。

<a id="section-5"></a>

## 5. 为什么不能把两段投影随意合并

Flash Q/K/V 的瓶颈之间有依赖输入的 RMSNorm。因此它不是单纯 `W1W2` 的线性分解，不能离线乘成一个固定矩阵再保证等价。

门的低秩因子之间则没有这种 latent norm，但真实数值路径还有 BF16 投影与中间舍入。数学上能合并，也不意味着改变 GEMM/compile 边界后能保持相同浮点结果。

[compiled_tensor_ops.py](../../../inference/memt_sglang/models/deepseek/ops/compiled_tensor_ops.py) 将 grouped QKV expansion、head expansion、稳定 QK 与 gated RMSNorm 分开编译，并在部分链上启用 `emulate_precision_casts`。这些边界用于保留已有数值语义。

`grouped_epsilon` 还把各组 epsilon 保存在独立的 FP32/FP64 缓冲中，避免它们经 BF16 参数舍入。看似不起眼的标量也可能是图捕获需要长期持有的常量。

<a id="section-6"></a>

## 6. 输出融合为什么差别很大

Nano 的记忆输出直接加到原生 `o_proj` 输入；TP rank 先从全头记忆输出中切取本地部分。

Flash 的原生输出投影分为 grouped `wo_a` 和最终 `wo_b`。其 [DeepSeekMemoryHooks](../../../inference/memt_sglang/models/deepseek/integration.py) 会：

1. 从 self_attn 的输入 hidden 计算完整记忆输出。
2. reshape 为原生输出分组。
3. 使用冻结的 grouped `wo_a` 权重投影记忆。
4. 在 `wo_b` 的 pre-hook 中与原生分支相加。

报告示例是 `32768→8192→4096`。如果只看最终 hidden 宽度，就容易把 32768 维记忆输出加错位置。

Flash attention TP1 下不做 Nano 那种头切片；状态属于 DP 本地会话。TP/EP 仍用于骨干的其他部分，不能据此说 Flash 没有任何分布式通信。

<a id="section-7"></a>

## 7. 读写算子共享数学，不共享全部路径

Nano 的 packed writer 调用 vendor GDN-2 intra 变换，然后扫描 FP32 状态。Flash 使用专门的 write_only_intra 与对应的 state kernel。二者都围绕 Stable GDN-2，但布局、编译和读取策略有模型专属安排。

query slot 优化也不同：

- Nano 检查 slot query 条件，支持时用专门 slot reader；否则收集状态走普通 packed。
- Flash 先 `gather_bf16`，把选中状态转换为读用表示，再走共享计算。

Flash 的 BF16 gather 没有把 StatePool 永久改成 BF16。第 05 篇的 FP32 容量公式仍成立；临时读缓冲需另算。

<a id="section-8"></a>

## 8. 权重加载与动态状态别混在一起

[load_hf_weights](../../../inference/memt_sglang/models/common/weights.py) 根据模型专属 key 分类，将骨干权重交给原生 loader，收集并严格校验记忆参数：

- 重复、未知或别名冲突的 key 会被拒绝。
- 记忆权重必须 BF16 且形状匹配。
- 必须消费完整权重流、找到全部预期记忆参数。
- 校验后才加载 memory block 并接入模型。

这些权重与 `memory.<layer>` 快照张量不是同一套键，也不是同一个生命周期。权重决定函数，快照决定某条轨迹经过这个函数后留下的状态。

加载失败可能已经改变原生模型，所以应丢弃失败实例；当前实现也拒绝在线 hot reload，不能在存在会话矩阵时任意替换其解释规则。

<a id="section-9"></a>

## 9. MoS 应放在什么位置理解

技术报告第 2.3 节的 MoS 把一层状态扩展为 `[E,H,K,V]`，每个专家有自己的 Hyper Memory，并通过共享地址上的存储/利用路由控制贡献；报告描述的是对所有专家参与的密集路由，不是普通稀疏 MoE 的 top-k 原样套用。

附录 B 表明主评测的 Nano/Flash 每层均采用一个记忆 block，额外的多专家成本研究另有实验设置。当前公开服务状态形状和配置不能直接视作通用多专家运行时。

因此：骨干 MoE 专家、Flash 的 KV latent groups、MoS 记忆专家、服务会话 slots，是四种不同对象。

<a id="section-10"></a>

## 10. 将 Flash 投影写成明确的维度变换

先定义符号：

| 符号 | 含义 |
|---|---|
| `X∈R^{T×C}` | 当前 T 个 token 的 hidden |
| `r_q` | Q 路径瓶颈宽度，对应 q_rank |
| `G` | KV latent 分组数，对应 kv_groups |
| `r_kv` | 每组 KV latent 宽度，对应 kv_rank |
| `H` | 展开后的完整记忆头数 |
| `d` | 每个头的 head_dim；当前 K=V=d |
| `r_g` | 每种门的 latent 宽度，对应 gate_rank |

用数学右乘记号，Q 路径可写成：

$$
Z_Q=XW_{Q,\mathrm{down}},
\qquad
Q=\operatorname{RMSNorm}(Z_Q)W_{Q,\mathrm{up}},
$$

其中 `W_Q,down` 为 `[C,r_q]`，`Z_Q` 为 `[T,r_q]`，`W_Q,up` 为 `[r_q,Hd]`，输出 reshape 为 `[T,H,d]`。norm 的 gain 和 epsilon 也属于这条计算路径，不能省略后把矩阵直接相乘。

KV 先产生 `[T,G r_kv]`，reshape 为 `[T,G,r_kv]`，每组归一化再扩展。若 H 可以被 G 整除，每组输出宽度为 `(H/G)d`，最后恢复 `[T,H,d]`。

比如 G=8、H=64、d=512，每组输出 `8×512=4096` 特征，8 组拼接为 32768。分组指 latent 与扩展权重的组织方式，不减少最终 64 个独立记忆头。

<a id="section-11"></a>

## 11. 投影参数量怎样估算，哪些不能混算

忽略 norm、bias 和门，只比较一组 K 投影。完整密集投影的主权重元素数是：

$$
P_{\mathrm{dense}}=CHd.
$$

分组低秩路径的主权重元素数是：

$$
P_{\mathrm{grouped}}=CGr_{kv}+H d r_{kv}.
$$

第一项是 hidden 到全部 latent，第二项是各组展开权重总和。`P` 代表参数元素数，不是 bytes；若权重为 BF16，估算其纯参数字节要再乘 2。还需将 K、V 分别计入，不能算一次后当作整个 memory block。

低秩是否真的节省，取决于 C、G、r_kv、H、d 的具体值；不能只看到 low_rank 字样就断言所有矩阵都更小。即使投影参数减少，单会话动态状态仍是 `4L_mHd²` bytes。

这里 d² 来自 K×V，L_m 是记忆层数，4 是 FP32 的字节宽度。投影参数由所有会话共享，动态状态按会话/候选复制，因此它们对并发扩展的影响不同。

<a id="section-12"></a>

## 12. 模型专属函数如何与公共运行时配合

### DeepSeekMemoryBlock._project

接收 `hidden_states:[T,C]`，先投影出低秩 QKV 与四个 gate latent，再调用分组 QKV 展开和门展开函数，返回 q、k、v、output_gate、erase、write、log_decay。

这些输出都是本次 token 的计算结果；_project 不读取 session ID，也不决定状态池 slot。它只定义模型计算，隔离由 runtime 传入的状态与边界保证。

### _prepare_qk 与 _compute_packed

`_prepare_qk(q,k,erase)` 将 q/k 归一化，并把 sqrt erase 折叠入 key。`_compute_packed` 读取这些投影：commit 时调 writer 并返回 next_state；query 时读固定状态并令 next_state=None，最后做输出门归一化。

read_states 允许某些专门路径提供已经准备好的 BF16 读表示；持久池仍为 FP32。因此检查某个函数的局部 dtype 时，需要沿调用者确认它是在读表示还是持久状态层。

### packed_query_slots

输入 hidden、完整某层 state_pool、slots 和 lengths。函数检查形状/设备/类型等条件，选择专门读取或回退路径。slots 选择样本的状态位置，lengths 选择样本的 token 范围；二者配合不能互相替代。

### normalize_hf_config 与 parse_memory_config

前者验证发布格式并转换配置组织，后者构造包含 hidden_size、num_heads、head_dim、layers 等字段的模型配置对象。它们不从权重里“猜头数”，也不执行矩阵前向。

### load_hf_weights 与 load_weights

模型的 load_weights 负责组织原生骨干与 memory blocks；公共 load_hf_weights 接收权重迭代流、原生加载函数、blocks 和分类函数。分类函数决定某个键属于原生模型还是某层记忆参数，公共层不靠模糊字符串猜测。

只有严格加载通过后才挂接 hook；否则一个看似能 forward 的随机记忆模块会造成很难察觉的错误。

<a id="section-13"></a>

## 13. 两种融合点的计算顺序再核对

Nano 的核心顺序是 `native_attn_output + memory_output`，再经过 o_proj。Flash 则先让 memory_output 经过与原生对应的 grouped wo_a，然后在 wo_b 输入处相加。

线性代数允许某些“先相加再投影”与“先分别投影再相加”的实数表达等价，但真实实现还有分组、BF16 和原生模块接口。为了保持已经训练和发布的路径，应按当前 hook 的位置执行。

报告里的初始化复制描述说明这些投影最初如何得到；推理时它们已经是 checkpoint 中训练后的参数。不能每次新建会话就再从骨干复制参数来“初始化记忆”；新会话初始化的是动态矩阵。

<a id="section-14"></a>

## 14. 自测与参考答案

1. Flash kv_rank=512，能否把状态大小公式写成只乘 kv_rank？
2. 为什么 Q 的 latent norm 阻止投影直接线性合并？
3. Nano 用 TP2，是否每个 rank 只保存一半动态头？
4. Flash 的 8 个 latent groups 是否就是 8 个 MoS experts？

参考答案：

1. 不能。持久状态仍按展开后的 H、K、V 计算。
2. norm 依赖输入值，是非线性的输入相关运算。
3. 不是。当前完整头状态在 TP rank 复制，计算后切出本地输出。
4. 不是。前者组织投影，后者增加独立记忆状态与路由。

---

[上一篇：一次请求如何穿过 SGLang](09-一次请求如何穿过SGLang.md) · [返回目录](00-学习路线.md) · [下一篇：部署配置与容量规划](11-部署配置与容量规划.md)
