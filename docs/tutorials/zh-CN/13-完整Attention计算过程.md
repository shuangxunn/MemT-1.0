# 13 MemT 的完整 Attention 计算过程

本篇把第 03、04 篇的数学连接到一个完整的模型层。先逐步展开 Nano 中带记忆的 Full Attention 层，再解释生成、提交及 Flash 的差异。符号采用行向量右乘矩阵；PyTorch Linear 的 weight 存储方向与这里的数学矩阵相反。

依据为本仓库的 Nano/Flash memory block、integration 和 packed 算子，以及项目固定依赖 SGLang v0.5.16 的原生 Qwen3.5 实现。公式描述计算语义，实际 BF16/FP32、分块与通信不等同于逐行执行公式。

<details>
<summary>本篇导航（展开）</summary>

- [1. 先明确整个结构](#section-1)
- [2. 统一变量和维度](#section-2)
- [3. 输入归一化](#section-3)
- [4. 普通 Attention 的投影、归一化和位置编码](#section-4)
- [5. 普通 Attention 的打分、softmax 和输出门](#section-5)
- [6. 记忆分支的投影和矩阵读取](#section-6)
- [7. 记忆分支的归一化和输出门](#section-7)
- [8. 两条分支怎样融合](#section-8)
- [9. 一个完整的数值例子](#section-9)
- [10. 生成时 prefill 与 decode 分别做什么](#section-10)
- [11. 写入时 Stable GDN-2 怎样计算](#section-11)
- [12. 固定读取与候选写入的时序](#section-12)
- [13. Flash 与 Nano 有什么区别](#section-13)
- [14. 函数职责与源码对应](#section-14)
- [15. 自测与参考答案](#section-15)

</details>

<a id="section-1"></a>

## 1. 先明确整个结构

Nano 以 Qwen3.5 MoE 为骨干，骨干包含 Full Attention 层和线性注意力层。`parse_memory_config` 按 `full_attention_interval` 选择 Full Attention 层安装 MemT 分支。下面的结构指其中一个安装了记忆的层，不能直接套到每一层。

```mermaid
flowchart TD
    X[该层输入 hidden] --> N[输入归一化]
    N --> A[原生 Q K V 和 attention gate 投影]
    A --> Q[Q K 归一化与 RoPE]
    Q --> S[因果 softmax attention]
    S --> G[乘原生 sigmoid gate]
    N --> M[独立的记忆投影]
    M --> R[L2 归一化 query 并读取固定状态]
    R --> O[按头 RMSNorm 并乘记忆输出门]
    G --> ADD[在注意力头输出空间相加]
    O --> ADD
    ADD --> P[共享原生 o_proj]
    P --> RES[残差连接与归一化]
    RES --> F[MoE 前馈网络与残差连接]
```

普通分支处理本次可见上下文中的 token；记忆分支使用该层对应的会话矩阵。两个分支接收同一个归一化 hidden，但投影参数、寻址空间和输出门分别独立。

图中表示数据依赖。源码使用 hook 在原生 QKV 投影前计算记忆结果，在 `o_proj` 前注入结果，因此“并行分支”不保证实际由两个 CUDA stream 同时执行。

<a id="section-2"></a>

## 2. 统一变量和维度

先忽略 batch 和张量并行，考虑单个会话的一层。

| 符号 | 含义与形状 |
|---|---|
| `T` | 本次前向处理的新 token 数；prefill 通常大于 1，单会话 decode 通常为 1 |
| `L` | 该 query 可以看到的上下文长度，包含可用的 KV cache 和新 token |
| `C` | 骨干 hidden 宽度 |
| `H` | 本层 query 头数；Nano 记忆头数与其相同 |
| `H_kv` | 普通 Attention 的 KV 头数，可以小于 H |
| `d` | 每头维度；Nano 当前实现中记忆 key/value 维度都等于 d |
| `X, U` | 输入 hidden、归一化 hidden，均为 `[T,C]` |
| `Q^a, K^a, V^a` | 普通 Attention 的 Q/K/V；上标 a 表示原生分支 |
| `Q^m, K^m, V^m` | 记忆分支 Q/K/V；上标 m 表示 memory |
| `S_h` | 第 h 个记忆头的状态，`[d,d]`，持久存储为 FP32 |
| `A_h, M_h` | 普通分支、记忆分支送往融合点的输出，均为 `[T,d]` |
| `W_O` | 原生输出投影的数学矩阵，`[H*d,C]` |
| `ε` | 归一化稳定项；不同算子的配置或默认值不必相同 |
| `σ(z)` | sigmoid，`1/(1+exp(-z))` |
| `⊙` | 对应元素相乘，不是矩阵乘法 |

`K^a` 是一个 key 张量；其他章节中的大写 K 有时表示记忆 key 维度。本篇用 d 表示维度，避免把二者混淆。`V^a` 也不是词表大小。

`H*d` 不必等于 C。技术报告中的 Nano 示例为 `H=16,d=256,C=2048`，因此头拼接宽度是 4096，而 hidden 宽度是 2048。

<a id="section-3"></a>

## 3. 输入归一化

从该层 residual stream 中取得逻辑上的输入 X，先计算：

$$
U=\operatorname{InputNorm}(X).
$$

对一个 token，RMS 类型归一化的基本形式是：

$$
U_{t,j}=\gamma_j\frac{X_{t,j}}
 {\sqrt{C^{-1}\sum_{r=1}^{C}X_{t,r}^2+\epsilon}}.
$$

`t` 是 token 位置，`j,r` 是 hidden 通道，γ 是归一化的有效逐通道缩放。这里写的是数学上的有效缩放，不要求各种 RMSNorm 实现都将参数直接存成 γ；原生 Nano 使用 `GemmaRMSNorm`。

输入归一化沿 hidden 通道进行，每个 token 分别处理。它不把整个请求的 token 混合。随后普通分支和记忆分支都从 U 出发。

SGLang 的 `LayerCommunicator` 还负责残差、并行通信及算子融合；逻辑上的 residual 加法可能与下一次归一化合并执行。

<a id="section-4"></a>

## 4. 普通 Attention 的投影、归一化和位置编码

每个普通 query 头 h 计算：

$$
Q_h^a=UW_{Q,h}^a,\qquad G_h^a=UW_{G,h}^a.
$$

每个普通 KV 头 g 计算：

$$
K_g^a=UW_{K,g}^a,\qquad V_g^a=UW_{V,g}^a.
$$

这里各投影的数学矩阵为 `[C,d]`，各结果为 `[T,d]`。`G_h^a` 是原生输出门的激活前值。

原生 `qkv_proj` 把这些投影合并计算。开启原生 attention gate 时，每个 query 头的投影片段还包含 gate，不应看到 qkv 名称就假定输出只有三段同宽张量。

接着普通 Q/K 做每头的归一化，再应用位置编码：

$$
\widetilde Q_{t,h}^a
=R_{p_t}\operatorname{QNorm}(Q_{t,h}^a),\qquad
\widetilde K_{t,g}^a
=R_{p_t}\operatorname{KNorm}(K_{t,g}^a).
$$

这里 `R_p` 表示在位置 p 应用 RoPE 的操作。公式为操作记号，并不沿用行向量右乘的投影约定。原生配置可采用 partial RoPE，只有指定通道旋转；旋转角度由位置和各通道频率确定。

以一对参与旋转的通道为例，RoPE 将 `[z1,z2]` 变为 `[z1*cosθ-z2*sinθ,z1*sinθ+z2*cosθ]`。位置不同，旋转角度不同，使 Q/K 点积能表达相对位置信息。实际 NeoX 风格有指定的通道配对布局。

V 不经过这组 Q/K 归一化和 RoPE。普通分支的 Q/K norm 是原生 GemmaRMSNorm 路径，不等于下面记忆分支的 L2Norm。

<a id="section-5"></a>

## 5. 普通 Attention 的打分、softmax 和输出门

让 `g(h)` 表示 query 头 h 对应的 KV 头；普通 GQA 允许多个 query 头使用同一个 KV 头。

对于 query 位置 t 和可见 key 位置 j：

$$
E_{t,j,h}=\frac{
 \widetilde Q_{t,h}^a(\widetilde K_{j,g(h)}^a)^\top
}{\sqrt d}+B_{t,j}.
$$

`E` 为打分，`B` 是因果及合法位置 mask：允许的位置为 0，被屏蔽的位置可概念化为负无穷。j 遍历包括可用 cache 在内的上下文，不能读取当前 query 的未来位置或别的会话。

再对允许的 key 位置做 softmax：

$$
P_{t,j,h}=\frac{\exp(E_{t,j,h})}
 {\sum_{j'\ \mathrm{allowed}}\exp(E_{t,j',h})},
\qquad
A_{t,h}^{raw}=\sum_{j\ \mathrm{allowed}}P_{t,j,h}V_{j,g(h)}^a.
$$

P 是非负且和为 1 的位置权重；`A_raw` 为 `[d]`。真实 kernel 通常通过减去最大值等方法稳定计算 softmax，不需要把整个 `[T,L]` 打分矩阵显式写到显存。

Nano 原生分支还有输出门：

$$
A_{t,h}=A_{t,h}^{raw}\odot\sigma(G_{t,h}^a).
$$

sigmoid gate 的结果在 0 到 1 之间，按输出通道调制普通 Attention 结果。它没有直接对 softmax 权重重新归一化。

工程上由原生 `RadixAttention` 及选定后端完成注意力和 KV cache 访问；这是数学展开，不能把它理解为项目使用 Python 显式构造 E/P。

<a id="section-6"></a>

## 6. 记忆分支的投影和矩阵读取

同一 U 另外计算记忆投影：

$$
\overline Q_h^m=UW_{Q,h}^m,\quad
\overline K_h^m=UW_{K,h}^m,\quad
V_h^m=UW_{V,h}^m.
$$

这些 W 与普通 Attention 的 W 独立。上横线表示尚未归一化的 q/k。对每个 token、每个头：

$$
Q_{t,h}^m=\frac{\overline Q_{t,h}^m}
 {\sqrt{\sum_{r=1}^{d}(\overline Q_{t,h,r}^m)^2+\epsilon_{L2}}}.
$$

源码沿特征维度做 L2Norm，其分母使用平方和。它与 RMSNorm 分母使用平方均值不同，且这里没有额外的逐通道可学习缩放。

从该会话传入的固定状态读出：

$$
R_{t,h}=\frac{Q_{t,h}^mS_h^{read}}{\sqrt d},
\qquad
R_{t,h,v}=\frac1{\sqrt d}\sum_{k=1}^{d}
 Q_{t,h,k}^mS_{h,k,v}^{read}.
$$

`k` 是 key 特征索引，`v` 是 value 特征索引。维度是 `[1,d] @ [d,d] -> [1,d]`。矩阵中没有长度为历史 token 数的一根轴，读出也没有对历史 token 做 softmax。

Nano 这条记忆路径没有将普通分支的 RoPE Q/K 拿来复用，也没有在上述记忆 q/k 上应用 RoPE。

query 模式只需 q 来读取；但是发布实现仍执行完整 QKV GEMM，再丢弃本分支不需要的 k/v，以保持既定 BF16 舍入路径。这里“计算了记忆 K/V”不表示 query 更新了持久矩阵。

<a id="section-7"></a>

## 7. 记忆分支的归一化和输出门

先对 R 的每个头独立做 RMSNorm：

$$
\widehat R_{t,h,v}=w_v\frac{R_{t,h,v}}
 {\sqrt{d^{-1}\sum_{r=1}^{d}R_{t,h,r}^2+\epsilon_{rms}}}.
$$

Nano 的 `o_norm.weight` 为 `[d]`，由不同头共享该逐通道缩放，并不是每个头分别持有一个独立 `[d]` weight。

输出门使用一个低维投影再展开。令：

$$
Z_g=UW_{g,latent},\quad G^m=Z_gW_{g,up},
$$

其中 `W_g,latent` 为 `[C,d]`，`Z_g` 为 `[T,d]`，`W_g,up` 为 `[d,H*d]`，`G^m` reshape 后为 `[T,H,d]`。代码中展开层名为 `g_down`，应当根据输入输出维度理解它。

随后：

$$
\operatorname{SiLU}(z)=z\sigma(z),\qquad
g^m(z)=\tau\tanh\left(\frac{\operatorname{SiLU}(z)}{\tau}\right),
$$

$$
M_{t,h}=\widehat R_{t,h}\odot g^m(G_{t,h}^m).
$$

τ 是配置中的正数 softcap 阈值。这个门可为负，绝对值受到 softcap 限制，不能解释成 0 到 1 的概率。它与原生普通分支的 sigmoid gate 是两组不同的参数和非线性。

<a id="section-8"></a>

## 8. 两条分支怎样融合

将头结果按相同顺序拼接，先相加，再投影：

$$
A=\operatorname{Concat}_h(A_h),\quad
M=\operatorname{Concat}_h(M_h),\qquad
Y=(A+M)W_O.
$$

`A,M` 都为 `[T,H*d]`，`Y` 为 `[T,C]`。Nano 的 `_inject` 就是在原生 `o_proj` 执行前，把 M 加到其输入 A。

因此这一层 Attention 子层可以概括为：

$$
Y=\left[
\operatorname{Concat}_h\left(
 \operatorname{Softmax}_{causal}
 (\widetilde Q_h^a(\widetilde K_{g(h)}^a)^\top/\sqrt d)
 V_{g(h)}^a\odot\sigma(G_h^a)
\right)
+\operatorname{Concat}_h\left(
 \operatorname{RMSNorm}(Q_h^mS_h^{read}/\sqrt d)
 \odot g^m(G_h^m)
\right)
\right]W_O.
$$

这里 Q/K/V 的上下文范围包含该次注意力所允许的 cache，Softmax 下标包含 mask 的含义。公式按头省略了 token 下标。

逻辑上的后续计算为：

$$
X'=X+Y,\qquad
X_{next}=X'+\operatorname{MoE}(\operatorname{PostNorm}(X')).
$$

MoE 包含路由、选中的专家以及配置对应的共享专家等计算；此处用于交代 Attention 输出怎样进入下一层，不展开其路由公式。并行实现可将 residual 与 norm、通信融合。

普通 Attention 与记忆在头空间的融合，不是两次独立的 hidden 残差相加。特别是在 `H*d != C` 时，把 M 直接加到 X 会出现维度不匹配。

张量并行时，Nano 每个 rank 持有并计算完整记忆头状态，再选择属于本 rank 的输出头段；共享原生投影及骨干通信路径完成后续计算。不能据此认为将记忆持久状态按 TP 数均分了。

<a id="section-9"></a>

## 9. 一个完整的数值例子

为便于手算，取 `C=d=2,H=1`。下面直接给出投影后的中间值，省略权重数值。所有值都是教学假设，不是模型实测；两条分支的 query 可以不同。

普通分支中，假定当前 query 对两个可见 token 的最终打分为 `[0,ln(3)]`，则 softmax 为 `[0.25,0.75]`。假定对应 value 为 `[2,0]` 和 `[0,2]`：

$$
A^{raw}=0.25[2,0]+0.75[0,2]=[0.5,1.5].
$$

再假定原生 gate 激活前值为 `[0,0]`，sigmoid 后为 `[0.5,0.5]`，所以 `A=[0.25,0.75]`。

记忆分支中，假定归一化 query 和传入状态为：

$$
q^m=[1/\sqrt2,1/\sqrt2],\qquad
S^{read}=\begin{bmatrix}2&0\\0&4\end{bmatrix}.
$$

读出：`R=q^m S^read / sqrt(2)=[1,2]`。为手算令本例 ε=0、norm weight 为 `[1,1]`：

$$
\widehat R=\frac{[1,2]}{\sqrt{(1^2+2^2)/2}}
\approx[0.63246,1.26491].
$$

再假定记忆门经过 SiLU 和 softcap 后恰为 `[0.5,0.5]`，得 `M≈[0.31623,0.63246]`。这里给的是门的最终值，不能把其激活前输入也设为 0，因为 SiLU(0)=0。

融合后 `A+M≈[0.56623,1.38246]`。若教学中令 `W_O` 为单位矩阵，Y 就是该值；若该层输入 X 为 `[0.1,0.2]`，Attention 残差结果为 `X'≈[0.66623,1.58246]`。

从结果可以看到：P 对上下文位置加权，qS 对记忆特征维度求和，两种信息直到头输出空间才汇合。

<a id="section-10"></a>

## 10. 生成时 prefill 与 decode 分别做什么

在纯 query 请求中，整个生成过程读取传入的已发布记忆，不通过每次 decode 自动写入它。

1. **Prefill：** 处理输入的新 token，逐层计算普通注意力及记忆分支；普通分支建立或扩展本次请求的 KV cache。提示词最后一个有效位置的最终 hidden 经 LM head 得到下一 token 的 logits。
2. **采样：** 从 logits 按采样设置选择第一个生成 token y1。logits 是 `[词表大小]` 的分数，采样阶段的词表 softmax 与 Attention 对上下文位置做的 softmax 是不同操作。
3. **Decode：** 将 y1 作为下一个输入 token。普通分支产生它的 K/V 并加入 cache，query 访问允许的前缀；记忆分支用该层 y1 的 hidden 计算新 q，读取相同的持久状态。再得到预测 y2 的 logits。
4. **重复：** 依次输入生成 token，直到停止条件满足。

例如提示词 5 个 token、最终生成 3 个 token，通常是一次 prefill 预测 y1，再两次 decode 预测 y2/y3。最后采样出的 y3 不一定还需要一次前向，因为该请求可能此时已经结束。

状态 S 固定，不表示记忆读出固定：不同 token、不同层的 q 和 gate 都不同，所以 `q_t S` 可以不同。

普通 Attention 的上下文范围依赖本次请求以及引擎实际保留/复用的缓存；不能假定上一次 HTTP 请求的全部 KV 永久存在。被移出当前文本上下文的旧信息，可以通过已提交的 S 继续影响结果。

计算量也要分开：普通 Full Attention 的朴素 prefill 核心为 `O(H*T^2*d)`；decode 为每个新 token `O(H*L*d)`。记忆矩阵读取为 `O(T*H*d^2)`，不随已压缩的历史 token 数增长。整个模型仍保留普通 Attention，不能由记忆分支的性质推断全部推理复杂度都与上下文长度无关。

<a id="section-11"></a>

## 11. 写入时 Stable GDN-2 怎样计算

纯 query 不更新 S。commit 路径将待记忆文本重新经过模型，用各层 hidden 计算记忆 K/V 与门，得到新的候选状态。权重在在线推理中固定，没有反向传播或优化器更新。

以下取一个 token i、一个头，省略头和层下标，q/k/v 按行向量表示。先把记忆 key 进行 L2Norm，得到 `k_i∈R^d`；value `v_i∈R^d` 来自本层记忆 V 投影。

擦除与写入门为：

$$
\beta_i=\sigma(b_i),\quad
\omega_i=\sigma(w_i),\quad
u_i=\sqrt{\beta_i}\odot k_i.
$$

`b_i,w_i` 都为 `[d]`，来自 U 的相应投影；β/ω 为逐通道门。源码为了数值稳定，用 `exp(0.5*logsigmoid(b_i))` 计算 sqrt erase，并将它折叠进 key。

遗忘门先由 hidden 投影出 `[d]` 的 latent z_f，再由 `f_down` 扩展到 `[H*d]`。每头计算：

$$
\lambda_i=-\exp(s_h)\operatorname{Softplus}(f_i+b_f),
\qquad D_i=\operatorname{Diag}(\exp(\lambda_i)).
$$

这里 `f_i` 是展开后该头的 `[d]` 值，`b_f` 是逐通道偏置，`s_h` 是每头对数尺度，均使用离线训练好的参数。Softplus(z)=log(1+exp(z))，让 λ 非正；D 为 `[d,d]` 的对角衰减矩阵。

最终递推为：

$$
S_i=(I-u_i^\top u_i)D_iS_{i-1}
 +u_i^\top(\omega_i\odot v_i).
$$

等价地：

$$
A_i=D_iS_{i-1},\qquad
e_i=(\omega_i\odot v_i)-u_iA_i,\qquad
S_i=A_i+u_i^\top e_i.
$$

`A_i` 是 `[d,d]` 的衰减旧状态；`u_i A_i` 是 `[d]` 的旧预测；`e_i` 是新目标与旧预测之差；`u_i^T e_i` 是 `[d,d]` 的外积修正。这里的 A_i 是写入中间态，和前文普通 Attention 的 A_h 含义不同。

这个形式说明：先遗忘，再沿当前 key 方向修正关联。不是简单将每个新 token 的 KV 原样追加到矩阵。

若暂时忽略遗忘和擦除、从零状态只累加 `k_i^T v_i`，则会有：

$$
qS=\sum_i(qk_i^\top)v_i.
$$

这可以帮助理解矩阵如何压缩关联，但它只是简化教学推导。实际 MemT 使用上面的 Stable GDN-2 更新，不能把实际 S 恒等地写成这组未经调制的外积之和，也没有这里的历史 token softmax。

<a id="section-12"></a>

## 12. 固定读取与候选写入的时序

本实现的关键时序是：**同一次 commit 请求中的所有 token 读取传入的固定 read state，而 writer 另外递推 write state，返回最终候选。**

```text
请求输入 read_states ──> 所有 token 的 q 读取 ──> Attention 融合输出

请求输入 write_states ─> token 写入递推 ───────> final_state
                                                     │
                                           runtime 回写候选槽位
                                                     │
                                           后续 publish 切换可见状态
```

因此不能将本实现的同次 commit 读出写成 `r_i=q_i S_i`。应写为 `r_i=q_i S_read/sqrt(d)`；S_i 描述另外的写入递推。下一次 commit 传入什么 read/write state，由事务运行时选择。

Nano 的 `token_memory_packed` 最后明确调用 `memt_gdn2_read_fwd(q, read_states, ...)`，writer 则从 `write_states` 计算 final state。Flash 的 packed 算子也分开使用 read/write state。

写入公式是顺序递推的数学语义；实际 kernel 通过事件计划、WY 分块和矩阵运算实现，而不是用逐 token Python for 循环。`WY_TILE_TOKENS=64`、模型 `chunk_tokens`、一次 commit 请求和一次事务是不同边界，详见第 04 篇。

使用高层 `chat(enable_memory=True)` 时，客户端在完整回答之后执行重放提交，再发布候选，使其对后续请求可见。该参数与是否读取已有记忆是两个控制维度。详细事务流程见第 06、07 篇。

完整轮次的生成输入与 replay 输入差异、每个记忆层怎样前向和回写、同一事务如何依次处理三轮 Agent 交互，见[第 07 篇第 14—19 节](07-客户端如何管理对话与记忆.md#section-14)。固定读取以一次 commit 为边界，下一次 commit 会读取前一次更新后的候选。

<a id="section-13"></a>

## 13. Flash 与 Nano 有什么区别

前面的普通 Attention 细节是 Nano/Qwen3.5 路径；Flash/DeepSeek 使用其原生骨干 Attention，不能照搬 Nano 的 QKV/gate/RoPE 结构。

二者的记忆计算主线相同：hidden 投影出记忆 q/k/v 与门，L2 处理 q/k，读取固定矩阵，读出归一化并门控；commit 再返回 Stable GDN-2 更新后的候选。

Flash 的记忆投影采用 query latent、分组 KV latent 及展开，减少投影参数和对应开销；展开后仍有 `[T,H,d]` 的 q/k/v，持久状态仍为每头 `[d,d]`。

融合点也不同。Flash 在 attention 输入 hidden 上计算记忆头输出，再按原生分组用 `wo_a` 投影记忆输出，在原生 `wo_b` 前注入。用算子记号表达：

$$
Y=\operatorname{WO_B}\left(
 Z_{native}+\operatorname{WO_A}(M)
\right).
$$

`Z_native` 是原生路径已经形成的、送往 WO_B 的中间表示；WO_A 作用于记忆分支时按原生分组维度执行。数学上的线性分配不能保证修改算子次序仍保持相同 BF16 舍入。

本节给出 MemT 接入差异，没有把 Flash 原生注意力内部展开成 Nano 的公式。投影维度及优化细节参见第 10 篇。

<a id="section-14"></a>

## 14. 函数职责与源码对应

| 函数/模块 | 输入与输出 | 职责与副作用 |
|---|---|---|
| `parse_memory_config` | HF 配置 → 几何参数和记忆层号 | 决定安装到哪些 Full Attention 层，不执行前向 |
| `QwenMemoryHooks._prepare` 返回的 hook | 原生 qkv 投影前的 U → 暂存记忆输出 | 调 runtime；完整头计算后选 TP 头段；更新 pending |
| `QwenMemoryBlock.packed` | `[T,C]` hidden、状态、lengths、commit → output/next_state | 投影、读取、归一化和门控；commit 时调用 writer；不负责 publish |
| `l2norm` | 每头向量 → 同形归一化向量 | 归一化 q/k，不清空状态 |
| `memt_gdn2_read_fwd` | q、固定状态、边界计划、scale → read | 计算每个会话对应的 qS，无持久写入 |
| `MemTRMSNormGated.forward` | read 和 output gate → 门控输出 | 按头 RMSNorm、SiLU softcap、逐元素相乘 |
| `QwenMemoryHooks._inject` 返回的 hook | 原生 o_proj 输入 A → A+M | 弹出 pending；在投影前融合 |
| `_write_gates` / `_log_decay` | hidden 的投影片段 → erase/write/log-decay | 生成递推门，不发布会话状态 |
| `token_memory_packed` | q/k/v、门、read/write states → read/final_state | writer 分块递推、reader 固定读取；runtime 决定后续回写与可见性 |

对应文件：

- [Nano 记忆块](../../../inference/memt_sglang/models/qwen/layer.py)、[Nano 接入 hook](../../../inference/memt_sglang/models/qwen/integration.py)。
- [Nano packed 算子](../../../inference/memt_sglang/models/qwen/ops/packed.py)、[层选择配置](../../../inference/memt_sglang/models/qwen/config.py)。
- [Flash 记忆块](../../../inference/memt_sglang/models/deepseek/layer.py)、[Flash 接入 hook](../../../inference/memt_sglang/models/deepseek/integration.py)。
- [SGLang v0.5.16 原生 Qwen3.5](https://github.com/sgl-project/sglang/blob/v0.5.16/python/sglang/srt/models/qwen3_5.py)：重点看 `Qwen3_5AttentionDecoderLayer.forward_prepare_native`、`_apply_qk_norm`、`self_attention` 和 `forward`。这些属于固定版本的外部依赖，不在本仓库内。

本文对照源码及手算解释，没有运行 GPU 前向或测量性能。

<a id="section-15"></a>

## 15. 自测与参考答案

1. 普通 query 和记忆 query 是否是同一个向量？二者是否都应用 RoPE？
2. 普通 Attention gate 和记忆 gate 的值域是否相同？
3. 若 H=16、d=256、C=2048，记忆输出加到哪里？
4. 为什么 decode 中 S 固定，而记忆输出还能改变？
5. 同一次 commit 中第 i 个 token 是否读取刚写好的 S_i？
6. 记忆读出不随已压缩历史长度增长，是否代表整个模型取消了普通 Attention？

参考答案：

1. 不是。二者有独立投影。Nano 普通 Q/K 经每头 norm 和 RoPE；记忆 q/k 经 L2Norm，本条路径不应用 RoPE。
2. 不同。普通分支 sigmoid gate 在 0 到 1 之间；记忆使用 softcap SiLU，可以为负。
3. 拼接后的 `[T,4096]` 输出加到原生 o_proj 的输入，再投影回 `[T,2048]`。
4. 当前 token 的 hidden、q 和 gate 改变，读取同一状态也会得到不同输出。
5. 不会。它读取本次请求传入的 read state，写入递推另外返回 final state。
6. 不代表。模型仍保留骨干的普通 Full Attention 等层，KV cache 的开销也仍存在。

---

[第 03 篇：记忆读取](03-记忆读取的数学与模型接入.md) · [第 04 篇：记忆写入](04-记忆写入与Stable-GDN-2.md) · [返回目录](00-学习路线.md)
