# Workbench 服务 API 接入交接

Workbench 继续运行在 ComfyUI 插件内。受管服务的启动、推理、卸载与原生图任务共用 ComfyUI 队列和 GPU 执行门。原来的 `/requests`、`/count_tokens`、取消和 `/reconcile` 接口、请求日志与请求 ID 语义继续适用。推理请求体与返回字段见 [队列 API](queue-api.md)。

## 路由与鉴权

| 方法与路径 | 用途 | 权限 |
| --- | --- | --- |
| `GET /lwb/v1/status` | 调度器、目录和本机 GPU 状态 | 现有 API 权限 |
| `GET /lwb/v1/profiles` | `{ "profiles": [...] }` | 现有 API 权限或管理令牌 |
| `GET /lwb/v1/profiles/{profile_id}` | 单个档案，未知 ID 返回 `404` | 现有 API 权限或管理令牌 |
| `POST /lwb/v1/profiles/{profile_id}/load` | 预加载受管档案 | 管理令牌 |
| `POST /lwb/v1/profiles/{profile_id}/unload` | 释放受管实例 | 管理令牌 |
| `GET /lwb/v1/operations/{operation_id}` | 查询生命周期操作进度与结果 | 管理令牌 |

现有 API 权限来自 `LWB_API_TOKEN` 或 `LWB_API_TOKENS_JSON`。两者均未配置时使用现有的回环连接规则。生命周期 API 另需在 Workbench 服务端配置 `LWB_ADMIN_TOKEN`，请求使用 `Authorization: Bearer <管理令牌>`，无令牌和带 `Origin` 的请求返回 `403`。在 POSIX 上也可将令牌保存为 `${XDG_CONFIG_HOME:-$HOME/.config}/comfyui-llama-workbench/admin-token`。文件须由 ComfyUI 运行用户持有、权限为 `0600` 或更严格，并包含单行 ASCII 令牌。环境变量优先。管理令牌不授予推理权限。旧有 ComfyUI 生命周期节点继续遵循 `LWB_RESTRICT_LIFECYCLE`。

## 目录、运行状态与能力

`/status` 保留 `profiles`（ID 列表）、`profile_details`（按 ID 索引）、`model`、`gpu` 和 `policy`，新增 `api_version: "1"` 和 `runtime`。`model_scope: "last_successful_preflight"` 表示 `model` 是经过过滤的最近成功预检记录，可用于诊断模型和上下文。判断当前驻留使用 `runtime.resident_profile` 或档案的 `resident`。

`/status.version` 在 ComfyUI 注册插件时采集 `api_version`、`plugin_version`、完整的 `git_revision`、`build`（`local` 或 `exported`）和 `working_tree_dirty`。`working_tree_dirty` 检查 Git 跟踪文件。导出部署可以用 `LWB_BUILD_REVISION` 提供完整 Git 修订号。无法确认的版本、修订或工作树状态返回 `null`。部署后用该快照核对当前运行进程加载的版本。

目录来自管理员安装的 `LWB_PROFILES_FILE`，包含 `id`、`display_name`、`engine`、`protocol`、`model_alias`、`logical_context` 和 `config_fingerprint`。应用应按 `id` 保存用户选择。`configured` 表示已读取配置，`registered` 表示该配置通过注册校验。`schedulable` 表示调度器当前可接收该档案，实际启动和推理还需通过资源、端口、模型身份等运行检查。应用可以缓存 `config_fingerprint` 作为能力描述的版本，并在指纹变化时重新读取档案。`/count_tokens` 可传入同名字段拒绝配置漂移，并可用 `wait: false` 获取异步请求记录。

| 状态字段 | 含义 |
| --- | --- |
| `runtime.state`、`runtime.active_profile` | 调度器当前活动、等待资源或空闲状态，以及关联档案 |
| `runtime.resident_profile`、`runtime.instance_id` | 当前已核实驻留的档案和本次实例的标识。无法确认驻留时为 `null` |
| `runtime.active_requests`、`runtime.queued_requests` | 正在处理的推理或计数请求数，以及尚未运行的请求和生命周期操作数 |
| `runtime.idle_timeout_seconds`、`runtime.idle_remaining_seconds` | 当前档案或默认空闲超时及估算剩余时间。禁用自动释放、实例未确认、正在执行本地图任务时，剩余时间为 `null` |
| `gpu.blocked`、`gpu.block_reason`、`gpu.waiting` | 本机 GPU 租约隔离与等待摘要。持有旧租约且未能核实死亡时隔离本机调度 |
| `runtime_state` / `runtime.profile_states` | 按档案报告 `stopped`、`waiting`、`starting`、`loading`、`resident`、`busy`、`unloading`、`error` 或 `unknown` |

状态查询使用已记录的进程代际和后台运行观测，不启动模型、不续期，也不在 HTTP 线程上等待 GPU 锁或推理服务网络请求。已知退出的实例会取消驻留标记。未核实的旧租约、陈旧的管理器观测和独立外部服务可返回 `unknown`。Strata 的纯文本惰性计数可以启动服务并完成计数，此时模型仍可处于 `stopped`。外部服务可通过目录发现并提交验证性推理，目录不探测外部端点的实时健康。

`capabilities` 的值为 `true`、`false` 或 `null`（未知，视能力而定）。现有的扁平 `vision`、`token_counting` 和 `structured_output` 字段继续提供兼容视图；新接入使用嵌套的能力定义。

| 能力 | 合约 |
| --- | --- |
| `chat_completions` | 通过 Workbench 排队调用 OpenAI Chat Completions |
| `exact_token_count` | 可用时通过引擎接口精确计数。媒体的计数能力还取决于引擎与请求内容 |
| `vision` | 由可信配置或现有适配器声明。个别后端在执行时还需确认媒体能力 |
| `structured_output.constrained_decoding`、`post_validate` | 分别表示生成时约束和生成后严格校验。Strata 继续要求 `structured_output_mode: "post_validate"`；通用服务当前仅支持普通对话格式 |
| `streaming`、`request_cancellation` | Workbench HTTP 请求接口为非流式。取消可取消排队请求，已经提交给后端的推理按现有规则排空 |
| `lifecycle` | 独立声明 `managed`、`load`、`unload`、`auto_start`、`auto_unload` 和 `restart`。本版没有独立的重启接口 |

## 加载、卸载与重试

加载请求示例为 `{"request_id":"preload-session-1","wait":false}`。已经驻留的同一档案会复用当前实例，等待或正在执行的无 ID 重复加载可共用操作。对要求显式加载的档案，自动推理只在已加载的实例上运行。加载不会为调用方保留之后的独占使用权，后续队列任务或空闲超时仍可释放实例。

卸载请求示例为 `{"request_id":"release-session-1","mode":"when_idle"}`。`if_idle` 在目标实例正被使用或切换时返回 `409`。两种模式均经原生队列执行，`when_idle` 等待前序任务完成。卸载在接受时记录目标实例的代际，执行时再次核对。未驻留、已释放或已换代时以 `completed` 和 `result.released: false` 返回。外部服务的生命周期变更返回 `409`。

省略 `wait` 时立即返回操作记录。`wait: true` 最多等待约 30 秒，继续运行的操作返回 `202`，客户端可以轮询 `Location` 或通过 `operation_id` 查询。终态记录返回 `200`，结果通过 `state` 和 `error` 判断。

| `state` | 解释 |
| --- | --- |
| `queued`、`waiting_resource` | 已排队或在等待本机资源。资源等待时间由现有 `LWB_GPU_WAIT_SECONDS` 策略决定 |
| `starting`、`loading`、`unloading` | 启动服务、检查目标模型就绪或释放实例中 |
| `ready` | 加载成功，`result.instance_id` 可与当前运行快照比较 |
| `completed` | 卸载执行完毕，读取 `result.released` |
| `failed`、`result_unknown` | 读取 `error.kind` 和可用的诊断信息。若 `lease_retained` 为真，先检查 GPU 隔离和实例状态 |

对于网络重试，保持原 `request_id`、档案和模式。同一个管理 ID 不能改作其他操作。`request_id` 最长 128 个字符，可用字母、数字、`_`、`-`、`.` 和 `:`。重试相同 ID 返回原操作，包括失败与已卸载的历史结果。需要重新执行时分配新 ID。Workbench 重启后保留操作记录，未完成操作转为 `result_unknown`。遗留的实例需要正向证据证实已退出，Workbench 不接管未知进程，也不会自动重试启动。`/reconcile` 仍用于核实并解除已退出实例的隔离。

## 注册通用脚本与外部服务

旧 JSON 仍可按 `{"profile-id": {…}}` 平铺。需要服务注册表时，改为 `services` 与 `profiles` 容器，原 llama.cpp、NInfer、Strata 的档案值可以原样放进 `profiles`。示例中的路径、端口与令牌变量名需要由部署管理员设置。

可从 [服务配置模板](../examples/api/service-profiles.json) 开始，运行 `python scripts/check_profiles.py <profiles.json>` 离线校验。`--check-build --check-bind` 额外检查脚本权限、工作目录、pidfd 和监听地址。`--probe-service <profile_id>` 可重复指定，用于检查已运行端点的模型别名、上下文和已配置的计数能力。

```json
{
  "services": {
    "custom-llm": {
      "runtime": "script",
      "protocol": "openai",
      "base_url": "http://127.0.0.1:19001/v1",
      "start_script": "/opt/llm/start.sh",
      "stop_script": "/opt/llm/stop.sh",
      "working_directory": "/opt/llm",
      "switch_lock": "/opt/llm/gpu-switch.lock",
      "startup_timeout": 300,
      "shutdown_timeout": 30,
      "idle_timeout": 45,
      "auto_start": true,
      "auto_unload": true
    },
    "remote-llm": {
      "runtime": "external",
      "protocol": "openai",
      "base_url": "https://models.example.invalid/v1",
      "resource_group": "remote",
      "api_key_env": "REMOTE_LLM_KEY"
    }
  },
  "profiles": {
    "custom-q4": {
      "service": "custom-llm",
      "model_alias": "custom-q4",
      "context_size": 8192,
      "start_args": ["--variant", "q4"]
    },
    "remote-chat": {
      "service": "remote-llm",
      "model_alias": "remote-chat",
      "context_size": 32768
    }
  }
}
```

### 启动脚本约定

- `start_script` 和 `working_directory` 需要绝对路径。Workbench 直接执行已注册脚本与该档案的 `start_args`。脚本和参数来自管理员配置，生命周期 API 与工作流没有脚本、命令或环境变量参数。
- 启动脚本应使用 `exec` 进入前台 HTTP 服务，由同一进程代际持有 TCP 监听。可读取 `LWB_PROFILE_ID`、`LWB_MODEL_ALIAS`、`LWB_CONTEXT_SIZE`、`LWB_BASE_URL`、`LWB_BIND_HOST` 和 `LWB_PORT`。配置共享 GPU 锁时会传入 `LWB_GPU_LOCK_FD`，服务应保留该描述符以保护意外退出后的交接。脚本服务需要 Linux 内核的 PID 文件描述符支持。
- `base_url` 使用可连接的数字 IP，可通过 `bind_host` 指定同族通配监听地址。端口必须可以在预期地址绑定。Workbench 核实持有监听套接字的进程代际，等待可选 `health_path` 返回 `200`，再检查 `/v1/models` 含预期 `model_alias`。如果模型条目提供 `context_length` 或 `max_model_len`，须与档案一致。
- `stop_script` 可选。若设置，脚本从 `LWB_PIDFD` 得到指定代际的进程句柄，通过 `LWB_INSTANCE_ID` 可关联适配器实例。Workbench 会等待退出并确认资源交接。缺省或钩子完成后服务仍在运行时，Workbench 通过同一进程句柄处理停止。无法确认进程会话终止时保留隔离。脚本的标准输出和标准错误不进入公开状态，Workbench 日志记录适配器诊断。
- 使用本机 GPU 时，将 `switch_lock` 与其他受管引擎配置为同一路径，以启用现有跨进程排他和显存检查。受管实例退出后仍需通过 GPU 可用性检查才能启动下一个任务。

### 推理协议与外部资源组

基础服务提供 `/v1/models` 和 `/v1/chat/completions` 即可处理普通对话。缺少上下文探测接口时，只能根据配置检查输出上限，由后端决定是否接收实际输入。设置 `token_count_method: "apply_template"` 可启用 `/apply-template` 与 `/tokenize` 的精确文本计数路径，且服务需要通过模型元数据或 `/props` 报告实际上下文。没有精确计数的服务拒绝 `/count_tokens` 和 `input_tokens` 断言。多模态需在档案显式设置 `vision: true`，输入沿用 Workbench 的内联图片校验。通用服务拒绝要求 JSON 输出格式或约束解码的任务。

外部档案通过相同协议访问管理员指定的服务。设置 `resource_group: "remote"` 可让 HTTP 推理绕过本机 GPU 锁和 GPU 隔离，仍按 ComfyUI 原生队列顺序处理。外部服务默认为 `local`，本机请求在 GPU 执行门内串行，调用前释放已持有的受管服务。外部档案不会启动、卸载或接管进程，失败不会隔离本地 GPU。`api_key_env` 指向 Workbench 进程的环境变量，凭据不会进入目录。通用适配器使用直接连接并禁止跳转。

## ComfyUI 与现有部署

`Llama Workbench Managed Profile` 继续保存稳定的档案 ID，既有工作流可直接加载。选择器提示来自注册目录，显示引擎、配置上下文和 ComfyUI 获取节点定义时的状态快照。工作流连接对象也受同一个调度器管理。纯客户端图可复用匹配的预加载实例，包含其他节点的图遵循现有资源交接规则。

## 重复运行验收

在空闲的 ComfyUI 测试窗口设置独立的 `LWB_API_TOKEN` 和 `LWB_ADMIN_TOKEN` 后运行下列命令。参数中的档案 ID、API 图与报告路径由部署方提供。

```sh
python scripts/verify_workbench_runtime.py \
  --strata-short SHORT_PROFILE --ninfer NINFER_PROFILE \
  --llama LLAMA_PROFILE --strata-long LONG_PROFILE \
  --image-prompt IMAGE_API_GRAPH.json --long-input-tokens 262144 \
  --sample-local-gpu --output PRIVATE_REPORT.json
```

`--lifecycle-only` 只运行短档案的生命周期与推理检查，`--external-profile` 验证外部档案的卸载被拒绝。`--sample-local-gpu` 适用于 ComfyUI 所在主机。私有报告记录请求 ID、状态、操作耗时和采样显存，可用于确认中断或超时的实际结果。

## 本轮实现与验证记录

原实现的 `status.model` 来自持久化的预检记录，无法单独说明模型驻留。原生队列、请求日志和引擎各自的进程管理已经可复用，缺少按档案查询的统一目录，以及经过同一调度器的显式加载和卸载。

| 文件 | 改动 |
| --- | --- |
| `lwb/scheduler.py`、`lwb/catalog.py` | 原生队列里的生命周期操作、独立鉴权、模型目录、能力与状态 |
| `lwb/engines.py`、`lwb/process.py`、`lwb/strata.py`、`lwb/services.py` | 旧引擎实例和端口身份验证、通用脚本与外部端点适配 |
| `lwb/backend.py`、`lwb/nodes.py` | 保留 Managed Profile 工作流格式并接入注册目录 |
| `tests/test_catalog.py`、`tests/test_engines.py`、`tests/test_process.py`、`tests/test_scheduler.py`、`tests/test_services.py` | 目录、生命周期、归属保护和真实回环服务的回归 |
| `README.md`、`README.zh-CN.md`、本页 | 接入说明和交接 |

静态检查 `ruff check lwb tests` 与 `git diff --check` 通过。自动化回归覆盖真实回环 HTTP 脚本实例的加载、推理和卸载，以及受管进程退出、同端口不同本机地址、生命周期鉴权和旧实例 ID 保护。现有 llama.cpp、NInfer 和 Strata 档案通过只读注册验证。

在真实 GPU 上验证了外部实例退出后的显存释放，以及已有 ComfyUI 进程占用 GPU 时的调度拒绝。三引擎真实模型轮换、Docker 与 systemd 的加载路径、真实 GPU Token 计数与结构化输出、ComfyUI 生图交接留待可独占 GPU 的测试窗口。
