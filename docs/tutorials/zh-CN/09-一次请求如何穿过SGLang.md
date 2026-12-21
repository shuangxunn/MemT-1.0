# 09 一次请求如何穿过 SGLang

本篇目标：连接 HTTP、服务准入、控制通道、调度器与模型执行，理解为何请求结束还需要 worker 确认。前置知识是前几篇的事务与 packed 接口。

如果对部署工程还不熟，建议先读第 11 篇的环境、进程和冷启动解释。本篇前八节从一个具体问题出发，跟到用户收到答案；随后再整理协议、准入约束和源码索引。

<details>
<summary>本篇导航（展开）</summary>

- [1. 先把参与者放到正确的位置](#section-1)
- [2. 请求前有哪些前置状态](#section-2)
- [3. 客户端：从中文到请求 JSON](#section-3)
- [4. 服务接收：中间件为什么要“读一遍，再重放”](#section-4)
- [5. 准备记录怎样抵达 GPU worker](#section-5)
- [6. 排队、合批、prefill 与 decode 到底做什么](#section-6)
- [7. 从模型 hidden 到用户看到的答案](#section-7)
- [8. 开启自动写入后，返回前还多了什么](#section-8)
- [9. 外部接口只有几类，内部有两条通路](#section-9)
- [10. RID 如何表达操作身份](#section-10)
- [11. 第一站：准入时先验证状态](#section-11)
- [12. 为什么还要把 RID 改写一次](#section-12)
- [13. 控制消息如何跨进程](#section-13)
- [14. 第二站：调度器与 StepPlan](#section-14)
- [15. 第三站：逐层执行并回写](#section-15)
- [16. 为什么不能直接透传原生 200](#section-16)
- [17. SSE 和 KV retention 是不同能力](#section-17)
- [18. 根据错误推断下一步](#section-18)
- [19. 请求路径中最重要的函数词典](#section-19)
- [20. 沿链路定位延迟和故障](#section-20)
- [21. 自测与参考答案](#section-21)

</details>

<a id="section-1"></a>

## 1. 先把参与者放到正确的位置

一次调用不是“客户端直接把字符串扔进 GPU”。下面是默认单节点集成的职责图；SGLang 内部管理器和 worker 的确切进程数量随拓扑变化，方框表示职责，不假设一个方框永远只对应一个进程。

```mermaid
flowchart TD
    subgraph Client["客户端进程：你的 Python 程序"]
        A["MemTSession / 模板 / tokenizer / parser"]
        B["NativeClient：JSON 与 HTTP"]
        A --> B
    end
    subgraph Host["服务主机：CPU 管理部分"]
        H["HTTP app 与 MemT middleware"]
        T["tokenizer manager：请求分发与结果协调"]
        D["DP 路由 / 调度器队列"]
        O["反分词与结果消息"]
    end
    subgraph Worker["模型 worker 与 GPU"]
        P["请求记录 / StepPlan"]
        F["骨干前向 / LM head"]
        R["MemoryRuntime 与记忆分支"]
        M["StatePool / 原生 KV"]
    end
    B -->|"HTTP 请求字节"| H
    H --> T
    T --> D
    D --> P
    P --> F
    F <--> R
    R <--> M
    F --> O
    O --> T
    T --> H
    H -->|"HTTP 响应字节"| B
```

tokenizer manager 名字中虽然有 tokenizer，它还承担分发、等待结果、取消和控制消息协调。MemT 客户端已经提供 input_ids 时，服务端不需要再次将原始用户文本重复分词，但仍需要这些管理职责。

反分词器把输出 token ID 转成文本；客户端 parser 则进一步解释文本/标记中的思考与工具调用结构。这两层不能混成“都是 decode，所以同一个函数做完”。

<a id="section-2"></a>

## 2. 请求前有哪些前置状态

本节追踪一个普通非流式 query，假设：

```text
服务：已启动，epoch=E，模型权重和 StatePool 已加载
会话：alice，在 DP rank 0，published slot=2
记忆：之前已 ingest 猫咪介绍并成功 publish
客户端：没有未提交历史，不保留原生 streaming KV
当前问题：我的猫叫什么？
生成：enable_memory=False，最多 3 个新 token
```

E 和 slot=2 是教学标识，不代表真实分配值。为了看懂链路，先关闭自动写入；第 8 节再把写入加回来。

在 `MemTSession.__init__` 中，client.capabilities(refresh=True) 已读取协议和 epoch；构造时也会检查 snapshot identity 与本地编码资源是否匹配，然后创建服务端会话。每次 chat 不能假设一个任意字符串就对应已经存在的槽位。

本次 query 不需要事务 candidate，但需要 lease 和准备记录。published 来自此前的成功写入，不是在此次 HTTP 请求中临时构造。

<a id="section-3"></a>

## 3. 客户端：从中文到请求 JSON

`MemTSession.chat` 接收字符串，构建 `_Turn`；`client.lease` 先通过 control acquire 取得凭证 L。随后 `_generate` 调用 chat_format.query。

模板可能插入角色起止标记、assistant generation prefix、system 或 tools 信息，tokenizer 再将渲染内容编码为 token ID。真正输入长度往往大于你看到的中文字符数，也不应通过“一个字等于一个 token”估计。

`NativeClient.query` 根据是否已有 lease 决定直接发送还是自行获取；`request` 创建 RID，合并 sampling_params 并校验 payload；`_http` 将字典序列化为 JSON 字节，经 urllib 发往 `/generate`。

下面使用人为指定的 ID 仅展示报文形状，不能直接当作“我的猫叫什么”的真实编码：

```json
{
  "rid": "memt|alice|query|q1",
  "input_ids": [1001, 1002, 1003, 1004, 1005],
  "sampling_params": {
    "max_new_tokens": 3,
    "n": 1,
    "ignore_eos": false,
    "skip_special_tokens": false
  },
  "stream": false,
  "memt_lease": "L",
  "memt_transaction": null,
  "memt_epoch": "E"
}
```

input_ids 是完整 prompt 的 token 序列；max_new_tokens 只限制输出；memt_lease 证明访问权；memt_epoch 防止跨服务生命周期误用。query 没有写入事务，所以 memt_transaction 可为 null。

HTTP 请求由方法、路径、headers 和 body 组成。body 中的 JSON 是 CPU 数据，不是 CUDA tensor；真正 GPU 上的 token 张量由服务内部准备。

<a id="section-4"></a>

## 4. 服务接收：中间件为什么要“读一遍，再重放”

`MemoryRequestMiddleware.__call__(scope,receive,send)` 使用 ASGI 接口。scope 描述路径、方法和 headers；receive 取得请求消息块；send 发出响应消息块。它们是 HTTP 框架回调，不是模型输入变量。

中间件读完 body 才能解析 RID 和 MemT 字段。读过的消息不会自动再供原生 app 读取，所以代码保留原消息，并实现 replay；若请求被改写，则用新 body 替换，同时更新 content-length。

`SessionService.prepare(payload)` 在这里承担业务准入。它调用协议校验，再通过 _owned 验证 lease、busy 和 uncertain；生成新的内部 RID，例如 `memt|alice|query|i1`；向 worker 发 prepare，确认后才转交原生 app。

其返回值是四元组 `(request,internal,state,forwarded)`：

| 元素 | 含义 | 后续用途 |
|---|---|---|
| request | 外部 MemoryRequest | 给客户端返回相同外部身份 |
| internal | 本次真正授权的内部请求 | 调度、forward 与 fence |
| state | HTTP 侧 Session 元数据对象 | busy、rank、lease 与 KV 协调 |
| forwarded | 给原生生成接口的 payload | 移除 MemT 专属控制字段并加入路由信息 |

prepare 不会执行一次完整的模型生成，它完成的是“可以把这次请求放进引擎”的授权工作。

<a id="section-5"></a>

## 5. 准备记录怎样抵达 GPU worker

HTTP 侧 `SessionService._call` 调用 `ControlChannel.call(rank,action,...)`。后者创建带关联 ID 的 future，把 envelope 作为 typed control 消息发到 scheduler，然后 await 对应结果。

`install_scheduler_hooks` 中的 control 回调识别版本前缀，确认目标 DP rank，等待 forward stream 同步，再调用 `WorkerControl.dispatch`；dispatch 根据 action 找到 `_prepare`；后者调用 `WorkerSessions.prepare`。

这次操作得到：

```text
requests["memt|alice|query|i1"] =
  request: alice / query
  slot: 2
  complete: False
```

这是 CPU 上的授权元数据，不是复制整份记忆。GPU 矩阵仍在 StatePool 的 slot 2。

回信经 tokenizer manager 的结果 dispatcher 送到 `ControlChannel.receive`，按 RID 和 rank 匹配原 future。HTTP 协程恢复执行。请求 i1 之后才能以原生 generate 形式入队。

<a id="section-6"></a>

## 6. 排队、合批、prefill 与 decode 到底做什么

下面解释原生引擎的概念流程。本仓库提供接入点，SGLang 完整调度、采样和反分词源码来自外部依赖；不把以下阶段名当成仓库内逐行函数调用表。

**排队。** 请求到达不保证立刻上 GPU。scheduler 要检查运行请求数、token/KV 空间和当前阶段。等待时请求仍是元数据和 token 输入，没有理由每个 HTTP 连接独占一套模型权重。

**动态合批。** 不同会话的请求可能进入同一个 forward。假设 A 有 5 个输入 token，B 有 2 个，hidden 行可合为 7 行；StepPlan 依据 RID 和 lengths 保持 A/B 与各自 slot 的对应。HTTP 单请求不能批量提交会话，与内部可以动态合批并不冲突。

**Prefill。** 对没有复用前缀的本例，一次处理全部 5 个输入 token，计算逐层 hidden 及原生 KV。记忆分支对这些 token 从同一 published 读取。最后有效位置的输出用于预测第一个新 token。

**Decode。** 采样出 y1 后，下一步通常只输入 y1 这一个新 token，结合原生已有 KV 预测 y2；再输入 y2 预测 y3。不会每次都重新把 5-token prompt 全算一遍，除非回退或重放路径要求如此。

```text
prefill：输入 x1 x2 x3 x4 x5 → 预测 y1
decode1：输入 y1            → 预测 y2
decode2：输入 y2            → 预测 y3
停止：EOS / 停止条件 / max_new_tokens 等
```

max_new_tokens=3 时最多生成三个 token，通常是一次 prefill 加两次 decode 即可得到这三个 token；停止判断、调度和批次变化会影响具体执行，不把“输出三个 token”机械等同为“三次 decode”。

每次 forward 都重新建立 MemoryRuntime 的 StepPlan。query 始终读 published，不把新输出 token 自动写成新记忆。用于本次生成的原生 KV 会演化，与记忆矩阵保持固定是两件事。

<a id="section-7"></a>

## 7. 从模型 hidden 到用户看到的答案

Nano 的接入点可在 [qwen/model.py](../../../inference/memt_sglang/models/qwen/model.py) 核对：`forward` 调共同 memory hooks，`_native_forward` 调骨干得到 hidden，再调用 logits_processor 与 lm_head。

设最后一个有效 token 的 hidden 为 h，词表大小为 U。数学上，LM head 将 `[C]` 映射为 U 个 logits：

$$
z=hW_{\mathrm{LM}}^\top,\qquad
p_j=\frac{\exp(z_j/\theta)}{\sum_{k=1}^{U}\exp(z_k/\theta)}.
$$

| 符号 | 含义 |
|---|---|
| h | 当前有效位置的 hidden，不是动态记忆矩阵 |
| W_LM | 语言模型输出权重，按 PyTorch 存储记为 `[U,C]` |
| z_j | 第 j 个候选 token 的未归一化分数 |
| U | 词表条目数，与记忆每头 value 维度 V 不同 |
| θ | 教学公式中的正温度参数，控制分布尖锐程度 |
| p_j | 第 j 个 token 的条件概率 |
| k | 求和中的词表索引，不是 key 向量 |

这是理解概率生成的简式，不是所有采样设置的完整实现。真实引擎还可能应用 top-k/top-p、重复惩罚、停止约束或贪心选择；温度为 0 的贪心路径不能直接代入上式除以零。

引擎采样得到 token ID，更新请求的输出序列，并检查停止条件。反分词器把 ID 解码成文本；管理器把 token、文本、finish_reason、请求 ID 等组织成结果消息。

但对 MemT，中间件尚未立即向客户端发最终成功：它检查结果完整且内部 ID 匹配，调用 `SessionService.finish` 执行 fence。query 的准备记录被退休；若启用 retain_kv，还需要等待原生会话不再 inflight，并登记已确认 token 前缀。

确认后，中间件将 meta_info.id 从 i1 恢复为 q1，经 _json 发 HTTP 响应。客户端 _http 将 JSON 解成字典；request 检查返回 ID/结束原因；_generate 使用 output_ids 解析消息，填入 replay_ids 与 responses；_finish 在本例不自动写入，返回正文或结构化结果。

所以字符串最终走过的是：GPU logits → 采样 token → 服务端解码/结果 → HTTP 字节 → 客户端字典 → parser → chat 返回值。

<a id="section-8"></a>

## 8. 开启自动写入后，返回前还多了什么

若本次改为 `enable_memory=True`，且生成完整、无待处理工具调用，前面 query 链路完成后，高层 _finish 还会执行：

```text
同一 lease 范围内
  → begin(t1)，从 published 复制候选
  → replay 当前与此前未保存轮次
  → 每个完整轮次发一条 commit generate
      → 准入、worker prepare、完整 forward
      → final_state 写候选
      → receipt applied、fence
  → publish(t1)
  → 删除对应 _turns
  → 释放 lease
  → chat 返回
```

commit 的 max_new_tokens=0，所以不会走正常回答的逐 token decode 循环，但仍要处理输入、执行骨干和逐层记忆 writer。0 表示不生成新回答，不表示不花 GPU 时间。

publish 是控制消息，检查回执并交换槽位；它不再运行整个语言模型。由此能看出 query、commit、publish 三类动作的资源与语义差异。

| 动作 | 输入主体 | GPU 模型前向 | 记忆变化 | 对用户正文的作用 |
|---|---|---|---|---|
| query | 当前 prompt token | prefill 与必要 decode | 不发布新状态 | 生成正文 |
| commit | 完整轮次或文档 token | 写入前向，不生成新 token | 更新私有候选 | 不再生成一份新正文 |
| publish | 会话与事务标识 | 不做完整语言模型前向 | 切换到新 published | 影响后续请求 |

如果 query 成功、commit 失败，chat 仍可能抛异常并在 error.answer 中携带已有答案。只看到“服务已经生成完文本”，不能推断高层 API 的全部工作已经完成。

<a id="section-9"></a>

## 9. 外部接口只有几类，内部有两条通路

| 接口 | 用途 |
|---|---|
| `GET /memt/identity` | 查询服务使用的模型、配置摘要与运行设置 |
| `GET /memt/capabilities` | 协议、epoch、分块限制、快照、流式与 KV 能力 |
| `POST /memt/control` | 创建会话、租约、事务、读取策略、快照和恢复 |
| `POST /generate` | 通过 MemT RID 表示 query 或 commit |

注册入口在 [runtime/http.py](../../../inference/memt_sglang/runtime/http.py)，请求中间件在 [runtime/admission.py](../../../inference/memt_sglang/runtime/admission.py)。

内部有数据通路和控制通路：生成 token 仍走 SGLang 原生推理；创建、授权、发布等操作通过已有 typed control 消息到达 scheduler。MemT 没有把每次矩阵更新变成单独的 HTTP GPU 算子服务。

<a id="section-10"></a>

## 10. RID 如何表达操作身份

[MemoryRequest](../../../inference/memt_sglang/protocol/requests.py) 解析以下格式：

```text
memt|<session>|query|<nonce>
memt|<session>|commit:<token_count>|<nonce>
```

session 选择会话，operation 决定读取或写入，nonce 区分请求；commit 还携带精确 token 数。

请求使用非空 `input_ids`，不是直接传 `text`；MemT 请求要求单样本、`n=1`、显式的非负整数 `max_new_tokens`。commit 必须设为 0，并携带事务。

一个协议教学示例：

```json
{
  "rid": "memt|alice|commit:3|n1",
  "input_ids": [101, 102, 103],
  "sampling_params": {"max_new_tokens": 0, "n": 1, "ignore_eos": false},
  "memt_lease": "LEASE_FROM_ACQUIRE",
  "memt_transaction": "t1",
  "memt_epoch": "CURRENT_EPOCH",
  "stream": false
}
```

这里 token ID 与凭证均为示意，实际需先完成创建、获取 lease 和 begin。以 memt 开头但格式不合法的 RID 也会进入校验，不会悄悄绕成普通 SGLang 请求。

<a id="section-11"></a>

## 11. 第一站：准入时先验证状态

`MemoryRequestMiddleware` 识别 MemT 请求后，调用 `SessionService.prepare`：

1. 检查 epoch、payload 与服务限制。
2. 检查 session 存在、lease 有效、会话空闲且结果不处于 uncertain。
3. 如需保留 KV，检查输入是否在已确认 token 前缀上追加。
4. 生成内部 RID。
5. 通过控制通道在 worker 登记准备记录。
6. 重写请求并转发原生 `/generate`。

这说明 RID 不是一个“猜对字符串就能读状态”的权限机制。请求必须先经过服务和 worker 的授权记录。

<a id="section-12"></a>

## 12. 为什么还要把 RID 改写一次

外部调用者可能重复使用 nonce，原生调度器也可能有尚未退休的旧请求。`prepare` 为实际转发生成新的内部 nonce，并在完成后将结果 ID 改回外部 RID。

于是“用户可见的请求身份”和“当前 worker 被授权执行的请求身份”分离。迟到的旧 internal RID 不会因新的同名外部请求而重新获得状态访问权。

commit 回执仍以外部 nonce 关联，方便客户端按已知请求确认结果；内部 RID 则保护实际执行授权的生命周期。

<a id="section-13"></a>

## 13. 控制消息如何跨进程

[ControlChannel.call](../../../inference/memt_sglang/runtime/control.py) 把带 ID、rank、action 和 payload 的 JSON envelope 放入带版本前缀的 `GetInternalStateReq.rid`，由 tokenizer manager 分发给 scheduler。

scheduler hook 识别前缀、选择目标 DP rank，并在执行控制动作前后同步该 rank 的 forward stream。需要时在 attention TP 组中汇总错误，再返回关联的结果消息。

`ControlChannel.receive` 用消息 RID 和 rank 对应等待中的 future。超时或传输丢失无法证明 worker 未执行，因此服务会将相关会话标记为 uncertain。

源码复用了已有通信结构；并没有额外建立一个任意 pickle 控制接口。分析这里时主要看消息关联和顺序，而不是仅看 action 字符串。

<a id="section-14"></a>

## 14. 第二站：调度器与 StepPlan

原生生成请求到达 scheduler 时，hook 会检查内部 RID 已存在于 worker 准备记录；未经准备的 MemT 请求会被拒绝。

模型进入前向后，[MemoryRuntime.begin](../../../inference/memt_sglang/runtime/executor.py) 与 [StepPlan.from_batch](../../../inference/memt_sglang/runtime/plan.py) 将 batch 映射为独立样本：

```text
RID → session、operation、token span、prefix length、decode 标记
```

decode 时每个请求对应当前一个 token 行；extend 时依据 CPU lengths 与 prefix 元数据划分范围。普通非 MemT 行仍占据 batch 的位置，但不会自动获得记忆贡献。

一个 step 不能出现同一会话的多个 MemT 样本。commit 不能出现在 decode；它的 prefix 必须为 0，长度必须等于 RID 声明的完整长度。

<a id="section-15"></a>

## 15. 第三站：逐层执行并回写

`prepare_group` 将 query 与 commit 分组，记录每组 token 行、lengths 和 slots；`MemoryRuntime.run_layer` 校验每个记忆层只执行一次。

模型 hook 提取相应 hidden，让 memory block 计算输出，再注入原生注意力投影。对于 query，next_state 是 None；对于 commit，final_state 回写候选槽位。

`MemoryRuntime.finish(success=True)` 确认全部已注册记忆层执行，才将 commit 回执标记为 applied。若模型 forward 抛错，生命周期仍清理本步计划，不能把缺层计算当成完整提交。

```mermaid
sequenceDiagram
    participant C as 客户端
    participant H as HTTP 与 SessionService
    participant W as scheduler / WorkerSessions
    participant M as 模型与 MemoryRuntime
    C->>H: generate + 外部 RID / lease
    H->>W: prepare(内部 RID)
    W-->>H: 槽位授权确认
    H->>W: 原生 generate(内部 RID)
    W->>M: forward batch
    M->>M: plan / 各层读取或候选写入
    M->>W: 完整执行，commit 标记 applied
    H->>W: fence / 核对回执
    W-->>H: 请求退休与状态确认
    H-->>C: 返回结果并恢复外部 RID
```

publish 是之后的独立控制动作，不包含在这条 generate 成功路径里。

<a id="section-16"></a>

## 16. 为什么不能直接透传原生 200

中间件会检查原生响应是否完整、finish_reason 是否合法、返回内部 ID 是否匹配，并在返回成功前调用 service.finish。

对 commit，还要在 fence 返回状态中看到对应回执 applied。否则即使原生响应看起来成功，也不能确认模型的记忆写入完成。

对于保留 KV 的 query，服务还要等待原生会话 inflight 退出，核对 authoritative output_ids，才能更新已确认 token 前缀。连接取消或生成失败时可能需要 reset_kv，避免沿错误前缀继续。

这类确认成本是状态服务与普通无状态生成接口的重要区别。

<a id="section-17"></a>

## 17. SSE 和 KV retention 是不同能力

HTTP query 可以使用 `stream=true`，SSE 对外使用累计内容格式，成功终止带 finish_reason，最后以 `data: [DONE]` 结束。中间件会处理原生增量或累计格式差异，并在最终成功信号前完成退休确认。

Python `MemTSession.chat` 当前调用的 NativeClient 请求是 `stream=False`，不能因为底层 HTTP 支持 SSE 就假定该高层方法会逐 token yield。

KV retention 则要求服务开启 streaming session，并在创建 MemT 会话时选择 retain_kv。当前高层 MemTSession 的构造和 NativeClient.create_session 没有直接暴露 retain_kv 参数；讨论低层能力时不要给它们凭空增加一个参数。

<a id="section-18"></a>

## 18. 根据错误推断下一步

| HTTP 状态 | 常见含义 | 阅读时关注 |
|---|---|---|
| 400 | 请求字段或格式错误 | protocol 与长度限制 |
| 409 | lease、epoch、busy 等生命周期冲突 | inspect 与当前操作状态 |
| 429 | 会话或事务容量耗尽 | StatePool 预算及未关闭对象 |
| 502 | 原生成功响应不完整或无效 | ID、finish_reason、结果格式 |
| 503 | 控制通信失败或超时 | 是否 uncertain，回执是否可确认 |

错误码只是入口，具体消息、stage 和 transaction ID 才能区分“已拒绝”“已执行但确认丢失”等情形。

<a id="section-19"></a>

## 19. 请求路径中最重要的函数词典

| 函数 | 所在侧 | 输入与输出 | 核心职责 |
|---|---|---|---|
| `NativeClient._http` | 客户端 | 路径、字典 → 结果字典 | HTTP 传输及错误包装 |
| `MemoryRequestMiddleware.__call__` | HTTP | ASGI 回调 → 响应消息 | 准入、改写、捕获原生响应、完成确认 |
| `SessionService._owned` | HTTP | 会话、lease → Session | 核对访问权与生命周期 |
| `SessionService.prepare` | HTTP | payload → 四元组 | worker 授权与原生转发数据构造 |
| `ControlChannel.call / receive` | 管理器 | 控制 envelope / 关联回信 | 跨进程请求结果匹配 |
| `WorkerControl.dispatch` | worker | envelope → 控制结果 | 把 action 分派给状态操作 |
| `WorkerSessions.prepare` | worker | RID、事务、receipt | 固定本次请求的合法槽位 |
| `MemoryRuntime.begin` | 模型执行侧 | forward_batch → StepPlan | 本次 forward 的行与样本计划 |
| `prepare_group` | 模型执行侧 | plan、会话、设备 → PreparedGroup | 对应 token 行与 slot |
| `MemoryRuntime.run_layer` | 模型执行侧 | 层、hidden、输出缓冲、block → residual | 执行本层并按需回写候选 |
| `MemoryRuntime.finish` | 模型执行侧 | success → 状态更新 | 检查全层执行并登记 applied |
| `SessionService.finish` | HTTP | 请求及原生结果 → 完成协调 | fence、回执与可选 KV 退休 |
| `MemTSession._finish` | 客户端 | turn、result、lease → 用户结果 | 逻辑轮结束与可选自动提交 |

同一次 query 可能多次调用 MemoryRuntime.begin/finish，因为每个 decode 都是一次执行步；SessionService.prepare/finish 则按外部请求处理。将“执行步次数”和“HTTP 请求次数”分开，才能理解日志为什么不是一一对应。

<a id="section-20"></a>

## 20. 沿链路定位延迟和故障

如果请求发出后没有结果，按边界逐项排查：

1. 客户端编码或网络：是否构造了合法 token，地址是否属于服务主机，HTTP 是否到达。
2. 准入：是否拒绝于 epoch、lease、busy、容量或输入长度；这时未必进过 GPU。
3. 控制 prepare：是否超时，worker 是否已经登记，结果是否 uncertain。
4. 原生排队：是否等待运行名额或 KV；“在等”不必然是计算卡死。
5. prefill/decode：输入长度与生成长度分别多大，首次编译/预热是否影响延迟。
6. fence/返回：GPU 生成已结束，是否仍在等待退休或控制确认。
7. 自动写入：是否 query 结束后又在重放长历史与 publish。

可以用 request ID、internal ID、session、transaction 和 DP rank 建立关联，不应在需要排查路由时只记录“开始生成”“结束生成”两条无标识日志。

非流式模式下，中间件缓存并验证最终结果后才发回成功；流式则可以先发正文片段，但最终成功信号仍需退休确认。一旦 SSE headers 已发出，后续失败通过事件表示，无法再将先前 200 改成另一个 HTTP 状态。

<a id="section-21"></a>

## 21. 自测与参考答案

1. /generate 返回 200 是否自动代表记忆已发布？
2. 为什么需要内部 RID？
3. 为什么 commit 不允许原生缓存前缀或被拆成多次 forward？
4. HTTP 能流式输出是否意味着 MemTSession.chat 返回生成器？
5. 本例输入 5 个 token、最多输出 3 个 token，在没有缓存前缀的常规路径中，prefill 和 decode 各处理什么？
6. 客户端已分词，为何服务仍经过 tokenizer manager？
7. 哪三个 finish 分别结束 forward、HTTP 请求与客户端逻辑轮？
8. 若生成已经完成但 chat 仍未返回，除网络之外还可能在做什么？

参考答案：

1. 不代表。commit 成功先说明候选应用，还要独立 publish。
2. 避免外部 RID 复用让旧请求重新取得 worker 授权。
3. 当前协议要求完整 token 计数与一次 forward 原子提交，StepPlan 会校验这一约束。
4. 不意味着；当前高层客户端使用非流式调用。
5. prefill 处理 5-token prompt 并预测第一个输出；随后通常两次单 token decode 可预测第二、第三个输出，提前停止时次数更少。
6. 它还管理请求分发、结果等待、取消及控制消息，并非只负责分词。
7. MemoryRuntime.finish、SessionService.finish、MemTSession._finish。它们完成不同层次的状态协调，不可互换。
8. 可能在等 fence/原生请求退休；若开启自动写入，还可能重放未保存历史、执行 commit 和 publish。

---

[上一篇：记忆快照与恢复](08-记忆快照与恢复.md) · [返回目录](00-学习路线.md) · [下一篇：Nano 与 Flash 的实现差异](10-Nano与Flash的实现差异.md)
