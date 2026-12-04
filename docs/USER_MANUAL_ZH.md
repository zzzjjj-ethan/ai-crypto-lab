# AI Crypto Lab 中文使用说明 (User Manual)

> 零第三方依赖（纯 Python 3.12+ 标准库）的币安现货 + U 本位永续合约多策略量化实盘系统。集成 **T3g 三池策略**、**Gemini AI 宏观投委会**、**本地 Web 实时看板**、**链上/宏观舆情监听** 与 **交易所保护单自动审计修复**。

---

## 1. 安全红线与 GitHub 上传检查（必读）

在运行实盘或把代码推送到 GitHub 前，务必确认以下事项：

1. **绝不提交敏感文件**：`.env`（含币安 Key/Secret、Gemini Key、邮箱授权码）、`state/`、`logs/`、`data/` 和 `reports/live_dashboard.md` 已在 `.gitignore` 中严格屏蔽。推送前建议运行一次确认：
   ```bash
   git status --short
   ```
   确保输出中**绝对没有** `.env`、`state/`、`logs/` 或个人实盘快照文件。
2. **币安 API 权限最小化**：
   - 在币安官网创建 API 时：**仅勾选“允许现货及杠杆交易”和“允许合约交易”**，**严禁勾选“允许提现”**；
   - 强烈建议绑定固定 IP 白名单，或使用独立子账户隔离实验资金；
   - 合约账户必须设为 **单向持仓模式（One-Way Mode）**（不支持双向同时持仓对冲模式）。
3. **双确认实盘安全锁**：只有当 `.env` 中 **同时满足** `RUN_MODE=live`、`LIVE_CONFIRM=YES_I_ACCEPT_LIVE_RISK` 且填写了有效 `BINANCE_API_KEY` / `BINANCE_API_SECRET` 时，才会真正向币安发单；否则系统全程运行在纸盘模式。

---

## 2. 环境配置与 `.env` 参数详解

系统完全基于 Python `3.12+` 标准库构建，无需 `pip install` 任何第三方包。

将模板复制为本地配置：
```powershell
Copy-Item .env.example .env
```

重点配置项说明：

| 参数 | 默认值 / 示例 | 说明 |
|---|---|---|
| `RUN_MODE` | `paper` / `live` | 运行模式，首次测试请先用 `paper` |
| `LIVE_CONFIRM` | `NO` / `YES_I_ACCEPT_LIVE_RISK` | 实盘双确认口令 |
| `BOT_CAPITAL_CAP_USDT` | `250.0` | 账户本金硬顶/参考额度（USDT） |
| `BINANCE_API_KEY` / `SECRET` | 留空 | 币安 API 密钥（仅 `live` 模式需要） |
| `GEMINI_API_KEY` | 留空 | Gemini AI Key（不填则自动回退至纯代码基准权重） |
| `GEMINI_MODEL` | `gemini-3.8-flash` | 主研判模型（支持自动备援降级） |
| `SMTP_HOST` / `SMTP_PORT` | `smtp.qq.com` / `465` | 邮箱通知 SMTP 服务器（QQ 邮箱填 16 位授权码） |
| `SMTP_USER` / `SMTP_PASSWORD` / `ALERT_EMAIL_TO` | — | 发件邮箱、授权码与收件邮箱 |
| `EMAIL_NOTIFY_ENABLED` | `true` | 邮件通知总开关 |
| `FUT_ENTRY_MODE` | `atr_pullback` | 方案 A：4H 信号后按 `±1.0×ATR` 挂限价回踩单 |
| `FUT_PULLBACK_ATR_MULT` | `1.0` | 回踩限价距离（ATR 倍数） |
| `FUT_PULLBACK_TTL_SEC` | `86400` | 限价单过期撤单时长（默认 24 小时） |

---

## 3. 策略体系与核心风控逻辑

### 3.1 14 币种与三资金池（`T3g`：10% / 75% / 15%）
监控标的（`config.py`）：`BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK, SUI, ZEC, PAXG, XLM, FIL`。

1. **`DEFENSE_POOL` (10%)**：现货慢均线趋势跟踪（`EMA300 + 5×ATR` 移动止损）及高年化正费率期现套利机会。
2. **`FUTURES_TREND` (75%)**：4H 双向趋势主引擎（最多 `3` 槽位先到先得、`2.0×` 桶内敞口上限）：
   - 触发后不市价追单，而是挂出 `±1.0×ATR` Maker 回踩限价单（24h 超时自动撤单）；
   - 入场立即向币安挂出 `STOP_MARKET` 初始保护止损；
   - 浮盈达到 `6.0×ATR` 触发 `TP1` 平仓 `50%` 锁定利润并将止损提至保本附近；
   - 持仓满 `36` 根 4H K 线（6 天）仍未走出 `1.2×ATR` 推进时自动时间止损释放槽位。
3. **`RANGE_GRID` (15%)**：ADX 震荡识别 + 趋势保护过滤逆势网格（最多 `2` 槽位，Maker 限价进场，`12h` 超时撤单）。

### 3.2 AI 投委会与硬风控（Risk Guardian）
- **方向性新闻研判**：AI 在决定是否避险前会先比对突发消息的多空方向与当前持仓方向（例如：持有空单时遇到利空快讯属于顺势共振，**不会**盲目 `RISK_OFF` 强平空单）。
- **调仓自动缩容与剩余时间继承**：当调降合约权重或进入 `DEFENSIVE` 时，系统会**先自动撤销超出新预算的未成交挂单**释放保证金再划转资金；后续若对同币种同方向按新额度重挂，**会严格继承原挂单的剩余到期时间**，不会重新算 24 小时。
- **交易所保护单 5 分钟自动审计**：定期核对币安上的真实持仓是否都有有效 `STOP_MARKET` / `LIMIT` 保护单，缺失时自动补挂并写入审计状态。

---

## 4. 常用启动与运行方式

### 4.1 运行全套离线单元测试（72 项）
```powershell
python -m unittest test_engine test_step2 test_notify_recovery test_wallet_totals -v
```

### 4.2 启动本地 Web 监控看板（推荐）
```powershell
# 默认开启 Paper（如果 .env 正确配置也可直接在网页开启 Live）
python dashboard_server.py --port 8765 --interval 30

# 若需启动即自动武装实盘（配合看门狗脚本使用）：
python dashboard_server.py --host 0.0.0.0 --port 8765 --interval 30 --auto-live
```
打开浏览器访问：`http://127.0.0.1:8765/`

### 4.3 使用 Windows 看门狗脚本 + 开机自启动
项目自带单实例互斥锁的看门狗脚本 [run_watchdog.ps1](../run_watchdog.ps1)（默认 `30s` 巡检、`dashboard_server.py` 崩溃 5 秒后自动拉起）：
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\run_watchdog.ps1" -AutoLive
```
若希望 Windows 开机后台静默自启，可在系统启动目录（按 `Win + R` 输入 `shell:startup`）新建一个 `.vbs` 文件：
```vbscript
CreateObject("WScript.Shell").Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""你的项目路径\run_watchdog.ps1"" -AutoLive", 0, False
```

### 4.4 命令行单次调度 / 检查
```powershell
# 实盘前非破坏性连通性与余额自检
python live_runner.py --check-live

# 查看当前各组净值与持仓摘要
python live_runner.py --status

# 无网络离线烟雾测试看板
python dashboard_server.py --offline-smoke --port 8765
```

---

## 5. 邮件提醒与省流量机制

- **邮件只发两类最重要信息**（不发币圈新闻快讯/链上大额转账骚扰邮件）：
  1. **服务健康状态**：异常告警（带冷却节流）、异常恢复通知、每晚北京时间 `21:00` 服务正常运行与当日盈亏日报；
  2. **真钱主账户（Group-C）实际开仓与平仓通知**：仅在实盘真实成交开仓或平仓时发送详细成交报告（未成交挂单和模拟盘不发）。
- **低 VPN 流量优化**：默认 `30s` 巡检、关闭浏览器 `1s` 极速刷新、全接口启用 `gzip/deflate` 压缩、现货查询带精准 `symbols` 过滤、`24hr` 行情每 `120s` 刷新一次、多笔挂单合并单次 `openOrders` 查单、情报监视器 `180s` 轮询并跳过完整 EVM 区块体下载。

---

## 6. 历史回测与研究验证

```powershell
# 下载 3 年历史 K 线与资金费率数据（约 1100 天）
python data_fetcher.py --days 1100 --dir data/3yr

# 运行 V2.1 540 天主回测（输出 reports/backtest_report_v2.md）
python run_backtest.py

# 运行 3 年牛熊完整 + 样本外 OOS + 盲测币种校验（输出 reports/strategy_validation_3yr.md）
python validate_v2.py
```

---

## 7. 紧急停机与日常排查

- **一键全平 / 紧急停机**：
  - 在网页看板点击 **「紧急全平停机」**；或运行 `python live_runner.py --flatten`；或直接新建空文件 `state/KILL_SWITCH`（需手动删除该文件才能恢复开新仓）。
- **邮箱提示 535/认证失败**：QQ 邮箱 `SMTP_PASSWORD` 必须填写设置里的 **16 位 SMTP 授权码**，不是 QQ 登录密码。
- **币安报错 `-1021 Timestamp`**：客户端已内置自动重同步交易所服务器时间机制，但本机系统时间偏差过大时建议开启 Windows 自动同步时间。
- **实盘报错拒绝下单**：确认币安合约处于 **单向持仓模式**，且 `.env` 中未开启提现权限但已开启合约/现货交易权限；若使用了代理/VPN，确保节点允许访问 `fapi.binance.com` 与 `api.binance.com`。
