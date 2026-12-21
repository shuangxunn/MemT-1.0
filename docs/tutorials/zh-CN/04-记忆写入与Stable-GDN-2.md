# 04 记忆写入与 Stable GDN-2

本篇目标：理解记忆矩阵的实际更新式、稳定化处理，以及 token、chunk、请求和事务之间的关系。前置知识是第 03 篇的读取、外积与基本矩阵范数。

<details>
<summary>本篇导航（展开）</summary>

- [1. 从一个 token 的更新开始](#section-1)
- [2. 更新公式里的每一个量](#section-2)
- [3. 四个门各自负责什么](#section-3)
- [4. 遗忘参数与稳定性再展开一层](#section-4)
- [5. 手算一次更新](#section-5)
- [6. Stable 的关键为什么是平方根](#section-6)
- [7. 公式如何落到 Nano 源码](#section-7)
- [8. 三组写入函数的分工](#section-8)
- [9. 为什么 kernel 看不到逐 token 的 Python 循环](#section-9)
- [10. 必须区分的五层边界](#section-10)
- [11. 两个样本的分块账本](#section-11)
- [12. 同一次 commit 读哪个状态](#section-12)
- [13. 自测与参考答案](#section-13)

</details>

<a id="section-1"></a>

## 1. 从一个 token 的更新开始

下面公式来自技术报告第 2.2.2 节及附录 C。省略层、头与轮次下标，只保留当前轮内部的 token 下标 `i`，并把 q/k/v 视作行向量：

$$
u_i=\sqrt{\beta_i}\odot k_i,\qquad
D_i=\operatorname{Diag}(\exp(\lambda_i)),
$$

$$
S_i=(I-u_i^\top u_i)D_iS_{i-1}
     +u_i^\top(\omega_i\odot v_i).
$$

`S` 为 `[K,V]`；`k,u,β,λ` 的最后一维为 `K`；`v,ω` 的最后一维为 `V`。key 经过 L2 归一化，擦除门 `β` 与写入门 `ω` 来自 sigmoid，`λ` 是非正的 log-decay。

将它展开，更容易看出 delta 形式：

$$
A_i=D_iS_{i-1},
\qquad
S_i=A_i+u_i^\top\bigl((\omega_i\odot v_i)-u_iA_i\bigr).
$$

先衰减旧状态，再减去旧状态在当前方向上的预测，最后写入目标值。它会修正已有关联，而不是无限累加一个新的外积。

<a id="section-2"></a>

## 2. 更新公式里的每一个量

| 符号 | 形状或取值 | 含义 |
|---|---|---|
| `i` | 当前轮内部 token 序号 | 不是会话号，也不是模型层号 |
| `S_{i-1}, S_i` | `[K,V]` | 本轮处理前 i−1 个 token 与处理完第 i 个 token 的状态 |
| `k_i` | `[K]`，L2 归一化 | 当前 token 的写入方向 |
| `v_i` | `[V]` | 当前 token 希望写入的 value |
| `β_i` | `[K]`，sigmoid 范围 | 擦除门；与 key 共同形成稳定方向 |
| `ω_i` | `[V]`，sigmoid 范围 | 对 value 每个通道的写入调制 |
| `λ_i` | `[K]`，非正 log-decay | 每个 key 通道的对数遗忘系数 |
| `D_i` | `[K,K]`，对角矩阵 | 对旧状态的每一行分别施加遗忘 |
| `u_i` | `[K]` | 已折叠 sqrt erase 的稳定写入方向 |
| `I` | `[K,K]` | 单位矩阵，对角为 1，其余为 0 |
| `A_i` | `[K,V]` | 已遗忘但尚未修正的中间状态 `D_i S_{i-1}` |
| `⊙` | 逐元素乘 | 需要相同或可广播的对应特征，不是矩阵乘法 |
| `ᵀ` | 转置 | 将行方向变成列方向，以构造外积 |

`u_iᵀu_i` 的结果为 `[K,K]`，不是一个数；`u_iA_i` 才是 `[V]` 的预测。外积 `u_iᵀ(ω_i⊙v_i)` 为 `[K,V]`，刚好可以写回矩阵。做维度检查，能先发现很多公式顺序错误。

初始化关系也要明确：一轮开始时 `S_0` 是传入的会话记忆；本轮最后一个 token 的状态成为下一轮记忆候选。若从零开始新会话，才令其为零，不能在每个 token 前清零。

<a id="section-3"></a>

## 3. 四个门各自负责什么

| 门 | 维度与作用 | 直观问题 |
|---|---|---|
| 擦除 `β` | key 通道，形成 `u=√β⊙k` | 当前方向对旧关联施加多大修正？ |
| 写入 `ω` | value 通道，调制新 value | 新信息写进去多少？ |
| 遗忘 `λ` | key 通道，形成对角衰减 | 旧状态各方向保留多久？ |
| 输出门 | value 通道，调制读出 | 当前计算使用多少记忆贡献？ |

输出门控制利用，不直接出现在持久状态递推式里。擦除与遗忘也不相同：遗忘按 key 轴缩放旧状态，擦除沿当前 token 的 `u` 方向修正。

Nano 的 [QwenMemoryBlock._log_decay](../../../inference/memt_sglang/models/qwen/layer.py) 使用：

$$
\lambda=-\exp(s_h)\cdot
\operatorname{Softplus}(\text{projected latent}+b).
$$

在实数理想运算下，其指数位于 0 与 1 之间。这里的 decay 是 token 递推的缩放，不是按现实时间流逝自动遗忘。

<a id="section-4"></a>

## 4. 遗忘参数与稳定性再展开一层

在 `λ=-exp(s_h)·Softplus(z+b)` 中，`s_h` 是每个头的可训练对数尺度；`z` 来自遗忘 latent 的线性展开；`b` 是每个 key 通道的可训练偏置。Softplus 定义为 `log(1+exp(z))`，输出非负；前面的负号让 λ 不为正。

令 `d_j=exp(λ_j)`，则第 j 行旧状态乘 d_j。若教学值 d_j 恒为 0.5，经过两个 token 是原来的 0.25；若 d_j 接近 1，旧信息衰减较慢。实际 d_j 随 token、头、通道改变，不应将整个矩阵视为只有一个固定半衰期。

稳定性中的 `||u||₂` 是向量欧氏长度；`||A||₂` 是矩阵的算子范数，即它能将输入向量长度放大的最大倍数。二者都写下标 2，但作用对象不同。

`I-uᵀu` 的非扩张性质说明擦除部分不会把输入方向放大；若每步加入的写入项持续存在，总状态还受新输入大小与遗忘率影响。尤其遗忘因子可以非常接近 1，不能从“每步小于 1”直接跳到“存在很强的统一收缩界”。

源码使用 FP32 状态、有限值校验和既定投影/舍入路径，正是因为数学结构和真实数值实现要一起考虑。

<a id="section-5"></a>

## 5. 手算一次更新

教学示例取：

$$
S_0=\begin{bmatrix}2&0\\0&4\end{bmatrix},\quad
k=[1,0],\quad \beta=[0.25,0.25],
$$

$$
u=[0.5,0],\quad D=0.5I,\quad
\omega=[0.5,0.5],\quad v=[6,2].
$$

第一步，遗忘后：

$$
A=DS_0=\begin{bmatrix}1&0\\0&2\end{bmatrix}.
$$

第二步，旧预测 `uA=[0.5,0]`，新目标 `ω⊙v=[3,1]`，两者差值是 `[2.5,1]`。

第三步，将修正外积加回：

$$
u^\top[2.5,1]=
\begin{bmatrix}1.25&0.5\\0&0\end{bmatrix},
\qquad
S_1=\begin{bmatrix}2.25&0.5\\0&2\end{bmatrix}.
$$

只有第一行得到当前方向的写入，第二行仍受到遗忘影响。随后若用 `q=[1,0]` 读取，会得到 `[2.25,0.5]/\sqrt2`，再经过归一化和输出门。

这些数值是手工示例，不是从实际 checkpoint 运行得到的张量。

<a id="section-6"></a>

## 6. Stable 的关键为什么是平方根

普通向量门控形式中，擦除项可能写成 `I-kᵀ(β⊙k)`。两个方向不一定一致，矩阵也不一定对称，单步就可能在某些方向放大范数。

稳定化将擦除门对称分到两侧：

$$
I-(\sqrt\beta\odot k)^\top(\sqrt\beta\odot k)
=I-u^\top u.
$$

在 `||k||₂=1` 且门处于规定范围时，`||u||₂≤1`。`I-uᵀu` 在 u 方向的特征值是 `1-||u||₂²`，正交方向的特征值是 1，因此擦除部分不会放大欧氏范数。

再结合衰减得到稳定递推的基础。但不能由此宣称任意输入、任意浮点误差下状态绝不出现问题：对持续输入的统一有界性，还需要输入项有界、适当的收缩界等条件。有限数值校验与 FP32 状态仍有意义。

<a id="section-7"></a>

## 7. 公式如何落到 Nano 源码

按顺序阅读 [QwenMemoryBlock](../../../inference/memt_sglang/models/qwen/layer.py)：

1. `_write_gates` 计算擦除、写入与 log-decay。
2. 擦除使用 `exp(0.5 * logsigmoid(z))`，这对应稳定计算的 `sqrt(sigmoid(z))`。
3. `_symmetric_inputs` 分别归一化 q/k，再把 sqrt erase 乘进 k。
4. 向后续 GDN-2 算子传入已经缩放的 key，并把剩余 erase 参数设为全 1。

最后一步容易误读：算子看到 erase=1，不表示模型关闭了擦除。擦除已经折叠进 `u`，否则两侧再乘门就会重复应用。

query 路径只做固定状态读取，返回 `next_state=None`；commit 才进入 [token_memory_packed](../../../inference/memt_sglang/models/qwen/ops/packed.py) 计算 final_state。

<a id="section-8"></a>

## 8. 三组写入函数的分工

| 函数 | 关键输入 | 输出与功能 | 不负责什么 |
|---|---|---|---|
| `_log_decay(decay_latent)` | 遗忘的低维投影结果 | 展开为逐头逐 key 的 log-decay | 不修改状态 |
| `_write_gates(gates,batch,seq_len)` | 合并门投影、批次及长度 | 拆分并计算 sqrt erase、write、log-decay | 不决定会话槽位 |
| `_symmetric_inputs(q,k,erase_sqrt)` | 原始 q/k、平方根门 | 归一化 q/k，将门折叠入 key | 不做 publish |
| `packed_plan(lengths,device,chunk_tokens=...)` | 样本长度、设备和事件长度 | 构造样本与事件边界 | 不包含自然语言事实 |
| `writer_plan(factory,lengths,device,...)` | 计划构造函数与几何参数 | 构造或复用只读分块计划 | 不缓存用户候选矩阵 |
| `token_memory_packed(...)` | q/k/v、门、读写状态、边界 | 块内变换、状态扫描与固定快照读取 | 不切换 session 映射 |
| `memt_gdn2_fwd_h(...)` | WY 变换、log-decay、initial_state、plan | 扫描块状态，返回块快照与 final_state | 不自行落盘 |

`device` 决定元数据张量放在哪块设备；`batch` 和 `seq_len` 用于 reshape，不能把它们当成门值本身；`factory` 是创建计划的函数对象，不是一个新的状态池。

扫描公式里的 `W_WY` 为当前 tile 的 `[B,K]` 变换，`U_WY` 为 `[B,V]`，`K_g` 可按 `[B,K]` 理解，B 是此 tile 的有效 token 数。因此 `W_WY S` 是 `[B,V]`，`K_gᵀV_new` 为 `[K,V]`。

`g_last` 为当前 tile 最后有效 token 的累计 log2 衰减，形状 `[K]`；它的指数对 S 的 key 行缩放。kernel 用 BT 大小的 tile 并通过 mask 处理尾部 B<BT 的情况，不需要把补齐行当成真实历史。

相关算子也可以按职责分开：`chunk_local_cumsum` 在事件内组织累计衰减；`chunk_gdn2_fwd_intra` 根据输入和门生成块内 WY 变换；`memt_gdn2_fwd_h` 接续初始状态并扫描；`memt_gdn2_read_fwd` 读取固定快照。函数名中的 fwd 指前向计算，不暗示这里调用了训练反向传播。

<a id="section-9"></a>

## 9. 为什么 kernel 看不到逐 token 的 Python 循环

数学递推按 token 定义，但高效实现把一段递推改写成 WY 形式。先算块内变换，再扫描块状态，避免为每个 token 单独启动 kernel。

在 [state kernel](../../../inference/memt_sglang/models/qwen/ops/_triton/state.py) 中，可核对两条核心关系：

$$
V_{\mathrm{new}}=U_{\mathrm{WY}}-W_{\mathrm{WY}}S,
$$

$$
S\leftarrow\operatorname{Diag}(2^{g_{\mathrm{last}}})S
              +K_g^\top V_{\mathrm{new}}.
$$

这里 `U_WY/W_WY/K_g` 是由一段 token 和门构造的块变换，不是原始单 token 的 u、ω、k。公式作用是批量执行等价递推，不能把变量名看着相似就逐项直接对应。

实现将自然对数衰减乘 `RCP_LN2`，随后使用 `exp2`；这是指数底数转换，不是改变了遗忘率。通用算子 tile 常量 `WY_TILE_TOKENS=64` 位于 [common/constants.py](../../../inference/memt_sglang/models/common/constants.py)。

<a id="section-10"></a>

## 10. 必须区分的五层边界

| 层次 | 作用 | 是否自动使新状态对 query 可见 |
|---|---|---|
| token 更新 | 定义矩阵递推 | 否 |
| kernel tile | GPU 算子的计算组织，当前 WY tile 为 64 | 否 |
| memory event / chunk | 按 `chunk_tokens` 构造写入边界 | 否 |
| commit 请求 | 一次被授权的写入 forward | 否 |
| transaction publish | 发布该事务最终候选 | 是 |

`chunk_tokens` 从模型配置读取，不是所有部署都能随意改的调度参数。不要把常见的 2048 与固定的 64 tile 混为一谈。

还有客户端分块：`NativeClient.commit` 在 atomic 策略下，会把文档 token 分成多个 commit 请求；`commit_turns` 则保持每个完整 QA 轮次为一条请求，超出限制会拒绝，不会在中间任意切开。

服务端允许一条 commit 请求内部跨越多个 memory event，但它仍要求这条请求在一个 forward 中完整执行。这和“一个事务可以包含多次 commit”同时成立。

<a id="section-11"></a>

## 11. 两个样本的分块账本

教学取 lengths=[5,3]、chunk_tokens=4。token 连续放为：

```text
位置       0 1 2 3 4 | 5 6 7
样本       A A A A A | B B B
sample边界 [0,5,8]
event边界  [0,4,5,8]
```

A 的 5 个 token 分成 4+1 两个写入事件，B 为一个 3-token 事件。即使两者进入同一个 packed 调用，A 的状态扫描不能跨入 B。

这里两个样本对应两条独立会话请求；不是将同一会话的两条 commit 并发塞进同一步。若同一事务有两个 commit，它们应按受控请求顺序执行，第二次再使用第一次写好的候选。

WY tile=64 是 kernel 的计算组织。本例每个事件都小于 64，尾部通过掩码处理；这没有把事件长度强制改成 64，更没有让 64 个 token 就自动 publish 一次。

最后对照一次实际结果的去向：token_memory_packed 返回 final_state → runtime 将它回写 candidate → 本步 finish 确认回执 → HTTP 完成 fence → 客户端发 publish。每一个箭头都跨过一个不同的职责边界。

<a id="section-12"></a>

## 12. 同一次 commit 读哪个状态

公开 serving 路径将读出与最终状态计算分开：`token_memory_packed` 的最终 read 使用传入的 `read_states`，而 writer 从 `write_states` 生成 final_state。执行层为 commit 准备当前候选状态的副本，计算后才回写候选槽位。

所以不能假设同一次请求后面的 token 通过记忆分支读到了这次请求前面 token 刚更新的逐 token 状态。原生骨干的因果上下文计算仍然存在；它和读取固定记忆快照是两条路径。

若同一个事务包含两条 commit，第二条可以从第一条已经更新的候选状态继续演化。若把一个大请求改拆为两个请求，固定读取快照与骨干上下文边界会改变，不能只凭递推公式宣称整个模型输出完全等价。

从一轮 token 输入到逐层 Q/K/V、候选回写，再到三轮 Agent 重放的完整时间线，见[第 07 篇第 14—19 节](07-客户端如何管理对话与记忆.md#section-14)。其中包含一个手算例子，分别追踪固定 reader 状态和逐 token writer 状态。

<a id="section-13"></a>

## 13. 自测与参考答案

1. 擦除门和遗忘门是否是同一种“忘记”？
2. 为什么 erase=ones 不代表无擦除？
3. 一条超过 `chunk_tokens` 的完整 QA 能否提交？
4. tile 扫描完成是否等于 publish？

参考答案：

1. 不是。前者做沿输入方向的关联修正，后者按 key 通道衰减旧状态。
2. 稳定化的平方根门已乘进 key；算子剩余门设为 1。
3. 可以，前提是未超过服务的完整 commit/prefill 容量并满足一次 forward 执行约束。
4. 不是。final_state 先回写事务私有槽位，还需回执确认、请求退出和显式发布。

---

[上一篇：记忆读取的数学与模型接入](03-记忆读取的数学与模型接入.md) · [返回目录](00-学习路线.md) · [下一篇：记忆在显存中如何存储](05-记忆在显存中如何存储.md)
