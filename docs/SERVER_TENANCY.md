# 服务器版：租户隔离、API Key、配额限流、明文缓存清理（step 1，2026-11-16）

## 配置（`.env`）

所有机器相关路径都从环境变量读，仓库根目录的 `.env`（已 git 忽略）会先被读取，
真实环境变量优先。模板见 `.env.example`。新机器：`copy .env.example .env` 再填路径。
不填时默认值都相对仓库（`../Valhalla-main`、`./models/...`），密钥默认在
`~/.valhalla/valhalla-key.bin`，不会落在仓库里。

## 会话隔离

- 会话键 =（租户, session_id, 模型）。租户来自 API Key；session_id 来自请求头
  `X-Session-Id` 或请求体 `session_id`，缺省 `default`。格式：字母数字开头，
  可含 `_ . : -`，最长 128，否则 400。
- 两个租户即使用同一个 session_id 也互相看不到。媒体登记（`/v1/media/ingest`）同样按会话键隔离。
- 存储：SQLite（`VALHALLA_SESSION_DB`，默认 `data/sessions.db`，WAL），重启不丢。
  同一会话的并发请求按会话加锁串行，不同会话并行。
- `GET /v1/sessions`：列出本租户的会话；`POST /v1/sessions/delete {"session_id": "..."}`：删除本租户的某个会话。

## API Key / 租户 / 配额 / 限流

```
python -m valhalla_server keys add --tenant acme --label "Acme pilot" --quota-requests 1000 --quota-tokens 200000 --rate-per-min 30 --burst 5
python -m valhalla_server keys list
python -m valhalla_server keys limits <hash前缀> --quota-requests none --rate-per-min 120
python -m valhalla_server keys revoke <hash前缀>
```

- Key 只存 sha256（`VALHALLA_TENANCY_DB`，默认 `data/tenancy.db`），明文只在 `add` 时打印一次。
- 请求带 `Authorization: Bearer <key>` 或 `X-API-Key: <key>`。
- 鉴权模式：
  - 有任意有效租户 Key → 必须带 Key，否则 401；
  - `VALHALLA_SERVER_KEY`（旧的单 Key）始终可用，映射到租户 `default`，视为运营方（admin），不受配额/限流；
  - 既没有租户 Key 也没有旧 Key → 开放模式（租户 `default`，仅限本机开发）。
- 配额：每把 Key 的请求数（只计 POST）和 token 数（估算：字符数/4 向上取整，不加载分词器），用完返回 429。
- 限流：每把 Key 一个令牌桶（默认 `VALHALLA_RATE_PER_MIN=60`、`VALHALLA_RATE_BURST=10`，可按 Key 覆盖；
  设为 0 表示不限），超出返回 429 并带 `Retry-After`。桶在内存里，重启清零。
- `GET /v1/usage`：本 Key 的用量和配额。
- 运营方专用（租户 Key 返回 403）：`POST /v1/infer`（原始引擎直通，可绕过会话隔离）、
  `/v1/pipeline`、`/v1/modelops`、`/v1/decode-heads/*`、`GET /v1/runtime`、`/v1/decode-heads`、`/v1/jobs/*`。
- `/v1/chat/completions` 响应新增 OpenAI 格式的 `usage`（估算值），`valhalla` 里新增 `tenant`、`session_id`。

## 明文缓存清理

- 引擎 exe 每次解密到 `runtime/.cache/<名字>_<PID>_<随机>.exe`（唯一临时文件），
  权重解密到 `runtime/.cache/<模型>/`，目录里写 `.owner`（PID）。
- 正常退出、Ctrl+C、SIGTERM、Ctrl+Break：先停引擎子进程（Windows 上运行中的 exe 删不掉），再删 exe 和权重目录。
- 被强杀（`taskkill /F`、断电）时清理没法执行；下次启动时 `purge_stale_cache()`
  会删掉所有属主进程已不在的明文文件。也可以手动：`python -m valhalla_server purge-cache`。
- 为什么权重还要落盘：ValhallaBase 引擎通过 `VALHALLA_LM_MODEL` 读一个目录路径，
  transformers 也只认目录，所以没法只放内存。exe 也必须是磁盘上的文件才能启动，
  所以用不了“关闭即删除”，改为属主 PID + 启动清理。
- 注意：`data/builds/` 下的流水线产物是明文 HF 目录，不在这次清理范围内。
