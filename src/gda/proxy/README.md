# GDA PXN 通信

本目录为 GDA 提供 PXN 的 NIC 候选管理、路由规划，以及集合与单边的数据传输辅助。
集合算法位于 [`../collectives/`](../collectives/)。PXN 由 GPU PE 代为传输数据，
不引入 CPU 代理推进线程。

## 术语

- **PE**：参与 rocSHMEM 通信的进程。
- **IPC domain**：节点内能够通过 IPC 直接互通的一组 PE。一个物理节点可以包含多个 IPC domain。
- **代理 PE**：通过自身选定的 NIC，为同域其他成员传输数据的 PE。
- **WORLD**：包含全部 PE 的 team；部分 team 仅包含其中一部分成员。
- **NIC 组**：路由策略允许相互配对的 NIC 名称集合。

`ipc_domain_first_pe` 是域首成员的 world PE 编号，不是物理节点编号。
PXN 复用 GDA 已建立的 GPU–NIC 映射，不重新选择网卡。

## 配置

| 环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `ROCSHMEM_DISABLE_PXN` | `1` | `0` 启用集合和已接入的单边 PXN 路径；`1` 禁用 PXN。 |
| `ROCSHMEM_NET_PLANE` | 未设置 | 使用 `,` 分隔同一平面的 NIC 名称，使用 `\|` 分隔不同平面。 |
| `ROCSHMEM_PXN_ROUTE_POLICY` | `auto` | `auto` 优先使用合法的实际数据端点；`proxy` 按 NIC 和代理 PE 轮询。 |
| `ROCSHMEM_PXN_ONESIDED_CHUNK_SIZE` | `262144` | 设备单边代理的暂存分块字节数，范围 16384–524288，须为 16 的倍数。Host 和非堆内缓冲区的发起方暂存仍使用 16 KiB。 |
| `ROCSHMEM_PXN_ONESIDED_WORKER_WAVES` | `8` | 每个设备单边代理工作组的协作 wave 数，范围 1–8，且须满足设备工作组上限。控制搬运宽度，不增加独立 worker 数。 |

开启 PXN 后，跨 IPC domain 的 NIC 配对遵循以下规则：

- 未设置通信平面时，按同名 NIC 配对。
- 设置通信平面时，两端 NIC 必须属于同一平面；未列出的 NIC 不参与跨域选路。

一个平面允许组内任意 NIC 名称配对，包含同名配对。例如 `nic0,nic3` 允许
`nic0→nic0`、`nic0→nic3`、`nic3→nic0` 和 `nic3→nic3`。
当前配置不能表达“仅交叉网卡可达、同名网卡不可达”的拓扑。
通信平面声明兼容关系，不探测网络连通性；部署时应保证所有允许的配对实际可达。

所有 PE 的路由策略必须一致，通信平面配置须在规范化后相同。
空字符串、空平面、重复 NIC 名称、无效策略和不一致的配置均报错。
恢复同名配对应取消设置 `ROCSHMEM_NET_PLANE`，不能将其设为空字符串。
关闭 PXN 时忽略通信平面和路由策略配置，非 PXN 路径不执行这些 NIC 兼容限制。

### 数据路由策略

- **`auto`**：优先使用实际输入、输出所有者作为端点，但仍须满足 team 成员范围、NIC 兼容、
  固定端点及已用端点排除约束；无法直接传输时选择兼容代理。
- **`proxy`**：按兼容 NIC 和代理 PE 轮询，不优先实际数据所有者，也不排除它们。
  因此，该策略可能仍选中实际数据端点，不保证增加中转。

两种策略均保留域内 IPC、算法所需的暂存/分发阶段和固定同步代理。

策略在未设置通信平面时同样生效。性能取决于拓扑、消息大小和集合的数据布局，
不能仅凭策略名称判断性能高低。固定同步代理不随数据路由策略改变。

### 配置示例

以下是追加到已有多节点启动命令的 Open MPI 参数片段。
请将示例 NIC 名称替换为部署环境的实际名称，并保持各 rank 配置一致。

```text
# 开启 PXN，按同名 NIC 配对；启动前先 unset ROCSHMEM_NET_PLANE。
-x ROCSHMEM_DISABLE_PXN=0 -x ROCSHMEM_PXN_ROUTE_POLICY=auto

# 配置两个通信平面，优先使用合法的实际数据端点。
-x ROCSHMEM_DISABLE_PXN=0 \
  -x ROCSHMEM_NET_PLANE="nic0,nic3|nic1,nic2" \
  -x ROCSHMEM_PXN_ROUTE_POLICY=auto

# 相同平面下按 NIC 和代理 PE 轮询。
-x ROCSHMEM_DISABLE_PXN=0 \
  -x ROCSHMEM_NET_PLANE="nic0,nic3|nic1,nic2" \
  -x ROCSHMEM_PXN_ROUTE_POLICY=proxy
```

单网卡平面 `ROCSHMEM_NET_PLANE=nic2` 只允许 `nic2` 参与跨域选路，
每个参与域仍须有满足任务约束的 `nic2` 代理。它不会让所有 PE 改用该网卡，
也不要求同步代理是 PE 0。

## 代码组织

| 文件 | 职责 |
| --- | --- |
| [`../context_gda_tmpl_device.hpp`](../context_gda_tmpl_device.hpp) | 设备 API 实现与集合入口接入。 |
| [`../context_gda_tmpl_device_das.hpp`](../context_gda_tmpl_device_das.hpp) | 集合实现头文件的包含入口及共用 QP 辅助。 |
| [`../collectives/`](../collectives/) | 集合入口、路径分派、数据组织、工作区和同步阶段管理。 |
| [`candidate_host.hpp`](candidate_host.hpp) | 构建、交换 NIC 候选及配置元信息。 |
| [`network_plane.hpp`](network_plane.hpp) | 解析、规范化通信平面，判断 Host 侧 NIC 兼容性。 |
| [`layout_host.hpp`](layout_host.hpp) | 构建和校验 WORLD/部分 team 的固定代理布局及路由状态。 |
| [`route_device.hpp`](route_device.hpp) | 检查设备侧路由能力，构建数据路由计划。 |
| [`onesided/device.hpp`](onesided/device.hpp) | 初始化单边路由表，发布和执行代理请求，等待完成。 |
| [`onesided/host_setup.hpp`](onesided/host_setup.hpp) | 管理单边信箱、路由表和独立 HSA 队列的生命周期。 |
| [`onesided/host_submit.hpp`](onesided/host_submit.hpp) | 提交主机端 RMA 和 AMO 请求，管理代理流、暂存缓冲区和完成等待。 |
| [`collectives/plan_device.hpp`](collectives/plan_device.hpp) | 构建集合代理计划，包括 alltoall 批次和归约代理分配。 |
| [`collectives/entry_device.hpp`](collectives/entry_device.hpp) | 统一 PXN 尝试入口和失败后的回退限制。 |
| [`collectives/sync_device.hpp`](collectives/sync_device.hpp) | 域内汇聚、跨域代理同步、域内释放及线程作用域适配。 |
| [`collectives/transfer_device.hpp`](collectives/transfer_device.hpp) | 执行数据传输任务和任务批次同步。 |

集合入口直接定义在对应集合文件中；路由和传输辅助由本目录提供。
`_das` 标识 `USE_DAS` 下的集合入口，`_pxn` 和 `_nopxn` 标识模式专属实现。

## 初始化与选路

1. `GDABackend::select_nics()` 选择各 PE 实际使用的 NIC。
2. `setup_proxy_candidates()` 收集并交换 PE、NIC 和 IPC domain 映射，校验配置一致性。
   元信息搭载 heap-rkey 交换；候选记录和规范化平面内容共用后续一次 all-gather。
   `BuildWorldPeNicMap()` 在每个 PE 恰好有一张优先级为 0 的候选 NIC 时生成 PE → NIC ID 映射，供设备端数据选路使用。
3. `setup_pxn_sync_routes()` 先用 `BuildFixedDomainProxyLayout()` 为各 IPC 域选出兼容的固定代理，
   再用 `BuildWorldProxySyncLayout()` 校验 WORLD PE 覆盖和同步槽容量，生成按域排列的同步表。
4. `setup_team_proxy_routes()` 在部分 team 的参与成员中建立固定代理布局。
5. 集合入口通过 `internal_try_collective_pxn()` 选择支持的 PXN 算法并限制回退范围。
6. 集合算法构建数据任务，执行所需的数据传输与同步阶段。

初始化元信息包含 NIC 候选数量、平面配置长度和解析状态、路由策略。
PXN 启用状态、解析错误和配置长度不一致在元信息阶段统一检查，
规范化配置内容在候选交换时比较。关闭 PXN 时不进行候选与平面内容交换。

`SelectProxyCollectiveLayout()` 描述路由能力，不直接选择具体集合算法：
WORLD 对齐布局可用于相应快路径，部分 team 则须满足成员范围和域内代理约束。

### 同步路由

- **代理选择**：`BuildFixedDomainProxyLayout()` 为每个参与域选择一个稳定代理。
  代理不必是域首 PE；部分 team 的代理必须属于该 team，选出的 NIC 须属于同一兼容组。
- **布局用途**：该布局提供同步端点，并在完整设备映射不可用时作为已校验的数据路由回退。
  它不生成动态数据轮询的候选列表。`GetValidatedDomainProxy()` 读取这些固定端点。
- **同步槽**：同步信号按 world PE 编号寻址。PE 0 不是同步代理时，
  其到达信号的源存储与释放槽 0 分离。

### 数据路由

`PlanProxyTransfer()` 接收实际输入/输出所有者、允许的端点范围和固定端点约束，
根据策略选择 IPC、直接 RDMA 或兼容代理中转。
有完整映射却找不到合法路由时报告不可用，不绕过 NIC 兼容限制。

- **代理选择**：`SelectProxyDataRoute()` 先选择可配对的 NIC，再在对应 NIC 内选择代理 PE。
  `BuildProxyDataRouteLanes()` 构建并行通道，排除已使用端点。
  `BuildProxyDomainLanes()` 为各域选择负责人，要求所有参与域选出的 NIC 属于同一兼容组。
  这些规划器共用成员过滤、兼容判断和端点选择辅助函数。
- **兼容范围**：单路由和并行通道只要求源、目标两端 NIC 可配对；
  各域负责人规划则要求所有参与域均能选出同组 NIC。
- **轮询与排除**：规划时先筛选仍有可用端点的 NIC 对或 NIC 组，再按路由轮询序号选择，
  不让不可用候选占据轮次。端点排除在选择前完成，避免选中冲突端点后重试。
  固定目标会参与轮询偏移计算；固定端点和数据所有权约束优先于负载均衡。
- **数据所有权**：广播优先根 PE 和目标域首个参与成员，其他并行通道可以选择不同端点。
  已打包数据和归约中间结果保留其现有所有者，不能为直连指定未持有数据的 PE。
- **集合接入**：WORLD alltoall 按每个实际源—目标贡献判断是否直连：
  可直连的贡献直接读取原始输入，其余贡献保留代理暂存；所有成员执行一致的批次和同步阶段。
  fcollect 和行传输复用广播规划；归约使用持有中间结果的每域负责人进行交换和分发。
- **状态推进**：Team 的 `proxy_data_route_sequence` 用于计算基础路由轮询序号
  `route_sequence`。规划多条域代理通道时，每条通道在基础序号上加本通道的下标。
  同步 epoch 用于区分协议阶段。参与成员一致推进 `proxy_data_route_sequence` 和同步 epoch。
  并发操作须通过独立 team 隔离工作区、同步槽和路由状态。

### 数据传输阶段

`ProxyTransferTask` 描述实际所有者、网络端点及输入、暂存、接收和输出地址。
`GetProxyTransferStep()` 决定各阶段的执行 PE 和缓冲区：

| 阶段 | 含义 | 批次入口 |
| --- | --- | --- |
| Stage | 按需在发送代理上准备或暂存输入。 | `internal_proxy_stage_phase()` |
| Send | 将原始输入或暂存数据传给接收端。 | `internal_proxy_send_phase()` |
| Distribute | 按需将接收数据分发给最终域内消费者。 | `internal_proxy_distribute_phase()` |

三个批次入口均调用 `internal_proxy_transfer_phase()`，执行任务回调后完成 WORLD/team 同步。

- **单任务执行**：回调通过 `internal_proxy_execute_transfer<Scope, Phase>()` 执行单个任务，
  复用 WG/wave 的本地复制、IPC 和 RDMA 操作。Stage 表示准备/暂存，不专指 GET。
- **搬运与同步**：零长度传输和无需复制的分发任务不会提交数据搬运。
  直连可以省去暂存复制，但所有参与成员仍须执行算法要求的阶段同步。
- **共用范围**：覆盖 broadcast 的 WG/wave 搬运、WORLD alltoall、fcollect 输入捕获、
  归约结果交换和分发，以及 alltoallv 的本域描述符读取。
- **算法职责**：集合算法保留打包、归约、地址计算、批次划分及工作区复用依赖。
  阶段回调可以准备根数据或执行打包等本地工作；阶段封装本身不自动枚举任务，
  也不根据入口名称改变回调中传输任务的阶段类型。
  算法中的纯计算依赖仍由算法安排同步，不要求所有集合使用同一个完整通信协议。

## 集合支持与约束

| 操作 | PXN 执行方式 |
| --- | --- |
| sync / barrier | 域内汇聚、固定代理跨域同步、域内释放。 |
| broadcast | 按需源端暂存、网络传输、目标域分发；WORLD 与部分 team 共用协议。 |
| fcollect | 打包域内输入并广播至最终输出，按工作区容量分批。 |
| alltoall | 完整 WORLD 映射使用目标定向传输；其他支持的布局使用行传输。 |
| alltoallv | 全体确认等长连续布局后复用 alltoall；否则交换计数并传输打包行。 |
| allreduce / reduce-scatter | 域内归约、根域合并和结果返回，按操作确定输出范围。 |

- broadcast、fcollect、alltoall、allreduce、reduce-scatter 和 team sync/barrier
  支持具备合法路由的跨域部分 team，仍须满足具体算法的布局约束。
- PXN alltoallv 和 PXN range sync 接入当前仅支持 WORLD 成员布局。
- 部分 team 的代理必须属于该 team，当前不提供 team 外代理推进机制。
- 通信平面模式当前要求每个 PE 选择一张 NIC。多 NIC 路由需要明确的 NIC→QP 映射，
  不能仅凭 NIC 名称推断 QP 归属。
- 对齐快路径依赖连续 IPC domain 布局和有效同步端点，存在候选不等于算法一定可用。
- PXN 失败后的普通路径仅限支持的域内处理，不回退到不受限制的跨域传输。

## 单边通信 PXN

- **入口与选路** — 设备端 thread、wave、WG 的阻塞和 `_nbi` PUT/GET 共用 GDA 提交入口。域内 IPC 先处理，
  跨域请求以实际目标 PE 为固定网络端点，根据相同的 NIC 平面和策略选择发起 PE
  或同 IPC domain 的发送代理。具有完整单 NIC 映射且至少有一个多 PE IPC domain
  的跨域布局才分配单边代理资源。`proxy` 策略按固定目标轮转候选，保持同一发起 PE
  到目标 PE 的路由稳定。

- **信箱与分块** — 代理在独立 HSA 队列上使用自身 GDA QP 向实际目标发 RDMA。发起 PE 通过 IPC
  访问代理已注册的对称堆信箱。各 PE 按最大 IPC 域的成员数统一分配信箱，代理只轮询本域其他成员的槽位。
  设备端本地操作数位于对称堆时，一次提交完整请求，由代理内部按配置大小分块，避免每块都与发起方握手。
  一个 worker 工作组的多个 wave 协作搬运：PUT 在 RDMA 前从发起 PE 的堆读取到信箱，
  GET 在 RDMA 完成后写回发起 PE 的堆。只有线程 0 轮询信箱和提交 QP；各搬运线程完成系统级
  内存同步后，才提交 RDMA 或发布完成状态。每个信箱槽保留 16 KiB 用于非堆内请求和原子操作返回值。
  每个工作组依次处理不同发起方的堆内请求，复用两块各 512 KiB 的独立暂存区，按配置的分块大小交替使用。
  PUT 在上一块 RDMA 传输期间搬运下一块，GET 在回写当前块前预取下一块。
  每个工作组在同一目标的固定 QP 上提交并等待完成，最后一块完成后才发出信号或发布完成状态。
  本地操作数不在对称堆时，保留发起方填充 PUT 信箱或回拷 GET 结果的路径。
  需要代理时，远端操作数须位于对称堆。代理退出时的 INFO 日志记录完成的信箱请求数：
  堆内操作整条消息计一次，发起方暂存路径每个分块计一次。

- **设备端并发** — 每个发起 PE 与代理 PE 之间有 16 个槽。独立 context 按 `ctx_id % 16` 选槽，
  默认 context 按 `blockIdx.x % 16` 选槽。映射到同一槽的请求串行提交。
  每个代理启动 16 个常驻工作组，各自轮询本域所有发起方的同一编号槽。工作组按编号对每个目标的
  QP 数取模选择 QP，提交和等待使用同一 QP。最大 IPC 域为 8 个 PE 时，每个 PE 预留
  18 MiB 暂存空间（128 个槽共 2 MiB，16 个工作组共 16 MiB），另加槽位元数据。

- **非阻塞与完成** — 默认 context 的 `quiet()` 和 `fence()` 检查所涉及代理的全部槽位，
  以覆盖其他工作组提交的请求。独立 context 只检查自己的槽位。空闲槽跳过加锁，
  活跃槽加锁后再次核对请求状态、context 和指定的目标 PE 或 DP QP。
  堆内请求可将整条消息留在代理执行；
  发起方暂存路径则先完成前面的分块，仅将最后一个分块留在代理执行。阻塞调用等待整条操作完成。
  槽位已占用时，后续提交先处理旧请求的完成和
  GET 数据交付，再复用槽位。发起 context 的 `quiet()` 与按 PE quiet 收尾本 context 的
  代理请求。代理资源启用时，`fence()` 等待相应代理和直连 QP 完成，以处理两条路径的排序。
  worker 仍逐请求处理，长消息会占用该 worker；协作 wave 数不代表在途请求数。

- **独立队列启动** — 原始 HSA 启动在 AQL 中设置工作组大小，并为 Code Object V5 填充对应的隐式
  kernarg 维度。仅设置 AQL 而清零隐式维度，会使依赖 `blockDim` 的搬运或块级归约读取到零维度。

- **PUT+Signal** — 设备端阻塞和 `_nbi` 的 `put_signal` 共用单边请求槽和代理 worker。只有最后一个
  分块携带信号描述符。代理等待该分块的 RDMA Write 完成后执行 SET 或 ADD，再等待
  信号操作完成并通知发起 context。代理路径的数据目的地址和信号地址均位于对称堆。

- **设备端 AMO** — 设备端 64 位 `atomic_add` 和 `atomic_fetch_add` 共用发送侧代理请求。代理在实际目标
  PE 的对称堆地址上执行原子 ADD。`atomic_fetch_add` 等待完成并取回旧值，
  `atomic_add` 可由后续的 context 同步收尾。SET/SWAP、CAS 和 AND/OR/XOR 共用
  同一代理提交及完成槽。交换和位运算需要的 CAS 重试在代理上执行，64 位浮点交换保留
  操作数和旧值的位表示。

- **主机侧接口** — 主机端普通 PUT/GET、标量 p/g 和 64 位 ADD/CAS 复用单边路由与设备代理。合法直连和域内
  路径保留 HostInterface 的 MPI 实现。需要代理时，主机 context 在自己的 HIP 流提交设备
  操作，并通过暂存区支持主机或设备端的本地缓冲区。阻塞调用和有返回值的 AMO 等待流完成。
  `quiet()`、`fence()` 和 barrier 同时收尾该 context 的代理流。已有 stream PUT/GET 和
  PUT+Signal 继续通过原来的设备 kernel 入口执行。

- **DP 接口** — 设备端 DP wave PUT NBI 和 DP atomic ADD 复用同一代理信箱。直连保留调用方指定的 QP。
  代理路径由代理选择自己的 GDA QP，并用调用方的 QP 编号标记待完成的请求。
  `quiet_dp(qp_idx)` 收尾默认 context 中该 QP 的代理请求及原有直连操作。

- **支持范围** — 代理只支持实际目标 PE 对称堆内的远端地址。对称堆外已注册地址和接收侧代理暂未接入。
  需要代理的主机 AMO 沿用设备路径的 64 位限制。

## 规划缓存与容量

同名路由和平面路由共用以下缓存机制，仅兼容规则和合法候选内容不同。
缓存按单次规划、操作或数据块构建，不跨不同成员范围或配置复用旧结果。

- **源—目标通道端点计数**：单次规划开始时统计各 NIC 的可用端点数，
  每分配一对端点即递减对应计数。成员范围、固定端点或排除集合变化后重新统计。
- **合法 NIC 对位图**：全局去重 NIC 名称数不超过 64 时，单次通道规划以位图缓存合法配对；
  超过时使用通用遍历。仅遍历两端仍有可用端点的配对，保持 NIC 顺序和轮询规则。
- **WORLD alltoall 计划**：每 WG 构建一份计划，供能力检查、暂存批次、分块容量及传输复用。
  每个源域到目标 PE 的源代理只选择一次，按该源代理的暂存负载划分批次。
  本域成员数不超过 64 时，用每目标位图缓存直接输入所有者并跨 tile 复用；
  更大域使用公共分类函数。
- **各域负责人计划**：每条通道在每个参与域选择一个负责人，所有负责人的 NIC 须属于同组。
  单次规划内缓存 NIC 分组、域边界和剩余计数，并随通道分配扣减；
  域数 × NIC 名称数超出缓存预算时使用通用查询路径。
  fcollect 请求一个通道，归约请求多个端点互不重复的通道。
- **集合成员区间**：fcollect 在每次操作开始时缓存各域成员区间和广播阶段数；
  归约复用本域成员区间。
- **wave 广播路由**：当前 tile 的路由分布保存在 lane 私有寄存器中，通过 wave shuffle 共享。
  同一 tile 的各阶段复用路由，tile 之间继续按操作轮次重新规划。

容量常量定义在 `src/constants.hpp`：

| 常量 | 默认值 | 用途 |
| --- | --- | --- |
| `ROCSHMEM_PROXY_MAX_PES` | 256 | 按 world PE 编号索引的映射和计划表容量。 |
| `ROCSHMEM_PROXY_MAX_IPC_DOMAINS` | 256 | IPC domain 映射和计划表容量。 |
| `ROCSHMEM_PROXY_MAX_NIC_NAMES` | 256 | 全局去重 NIC 名称及端点计数表容量。 |
| `ROCSHMEM_PROXY_PLAN_CAPACITY` | 256 | 每 WG 各域负责人计划的条目容量。 |
| `ROCSHMEM_PROXY_DOMAIN_CACHE_CAPACITY` | 256 | 域数 × NIC 名称数的缓存预算。 |
| `ROCSHMEM_PROXY_NIC_MASK_BITS` | 64 | 单字位图可覆盖的 NIC 名称数。 |

缓存预算不足时使用通用查询路径；映射和计划表容量是数据结构的实际边界，不能视为可选缓存。
同步槽分配和寻址另有约束，仅调大上述常量不代表支持更大 PE 规模。

## 日志说明

初始化日志区分固定同步路由与已发现的数据候选，不记录每次操作实际使用的数据路由。

- **固定路由**：WORLD 和 TEAM 使用相同日志格式，分别报告实际代理 PE、所属 IPC domain
  及所选 NIC。
- **候选过滤**：保留已发现的 NIC，并单独标明当前策略是否允许其参与选路。
  `policy allows=no` 表示该候选不满足当前 NIC 策略；配置平面时，未列出的 NIC 标为 `no`。
- **跨域兼容**：`compatible NIC in all IPC domains` 表示各参与域均有同组 NIC，
  不代表已探测连通性，也不代表满足某次任务的全部约束。
