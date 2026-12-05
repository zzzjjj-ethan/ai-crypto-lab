"""Gemini Investment Committee & optional pure-AI trader with Token cost accounting."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable

from env_loader import RuntimeConfig
from risk_guardian import CommitteeDecision, DEFAULT_WEIGHTS_V21

GEMINI_URL_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
FNG_URL = "https://api.alternative.me/fng/?limit=3"
DEFAULT_GEMINI_FALLBACK_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)

# Per-model 429 rate-limit backoff registry (seconds epoch until retry allowed)
_MODEL_429_COOLDOWN_UNTIL: dict[str, float] = {}
MODEL_429_COOLDOWN_SEC = 600.0


def reset_model_rate_limit_cache() -> None:
    """Clear per-model 429 backoff state (used in tests or manual resets)."""
    _MODEL_429_COOLDOWN_UNTIL.clear()


def get_model_rate_limit_status(now_ts: float | None = None) -> dict[str, int]:
    """Return remaining cooldown seconds for rate-limited Gemini models."""
    now = time.time() if now_ts is None else float(now_ts)
    return {m: int(until - now) for m, until in _MODEL_429_COOLDOWN_UNTIL.items() if until > now}


def fetch_fear_and_greed() -> dict[str, Any] | None:
    """Fetch public crypto Fear & Greed index; return None cleanly on failure."""
    try:
        req = urllib.request.Request(FNG_URL, headers={"User-Agent": "ai-crypto-lab/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        latest = (data.get("data") or [])[0]
        return {
            "value": int(latest["value"]),
            "classification": str(latest["value_classification"]),
        }
    except Exception:
        return None


def summarize_intel_events(
    events: list[dict[str, Any]],
    window_hours: float = 2.0,
) -> dict[str, Any]:
    """Aggregate recent intel events into CEX net flows, repeated routing noise & breaking news."""
    now_ts = time.time()
    cutoff = now_ts - max(float(window_hours), 0.1) * 3600.0
    in_win: list[dict[str, Any]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        ts_raw = str(ev.get("ts") or "")
        ev_ts = 0.0
        if ts_raw:
            try:
                ev_ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp()
            except Exception:
                ev_ts = 0.0
        if ev_ts == 0.0 or ev_ts >= cutoff:
            in_win.append(ev)

    in_win.sort(key=lambda x: str(x.get("ts") or ""), reverse=True)
    inflow_usd: dict[str, float] = {}
    inflow_cnt: dict[str, int] = {}
    outflow_usd: dict[str, float] = {}
    outflow_cnt: dict[str, int] = {}
    pair_stats: dict[str, dict[str, Any]] = {}
    breaking_news: list[dict[str, Any]] = []
    recent_top15: list[dict[str, Any]] = []

    for idx, ev in enumerate(in_win):
        cat = str(ev.get("category") or "")
        sym = str(ev.get("symbol") or "MARKET")
        amt = float(ev.get("amount_usd") or 0.0)
        detail = str(ev.get("detail") or "")
        title = str(ev.get("title") or "")

        if cat == "WHALE_INFLOW":
            inflow_usd[sym] = round(inflow_usd.get(sym, 0.0) + amt, 0)
            inflow_cnt[sym] = inflow_cnt.get(sym, 0) + 1
        elif cat == "WHALE_OUTFLOW":
            outflow_usd[sym] = round(outflow_usd.get(sym, 0.0) + amt, 0)
            outflow_cnt[sym] = outflow_cnt.get(sym, 0) + 1
        elif cat == "BREAKING_NEWS":
            breaking_news.append({
                "ts": ev.get("ts"),
                "symbol": sym,
                "severity": ev.get("severity"),
                "bias": ev.get("bias"),
                "title": title[:140],
            })

        m_pair = re.search(r"([A-Za-z0-9]{6,}\s*->\s*[A-Za-z0-9]{6,})", detail)
        if m_pair:
            pk = re.sub(r"\s+", " ", m_pair.group(1)).strip()
            st = pair_stats.setdefault(pk, {"pair": pk, "count": 0, "total_usd": 0.0, "sample_title": title[:80]})
            st["count"] += 1
            st["total_usd"] = round(float(st["total_usd"]) + amt, 0)

        if len(recent_top15) < 8 and (cat != "ONCHAIN_WHALE" or len(recent_top15) < 3):
            recent_top15.append({
                "ts": ev.get("ts"),
                "category": cat,
                "severity": ev.get("severity"),
                "symbol": sym,
                "bias": ev.get("bias"),
                "amount_usd": round(amt, 0),
                "title": title[:90],
                "detail": detail[:90],
            })

    repeated_noise = sorted(
        (v for v in pair_stats.values() if v["count"] >= 2),
        key=lambda x: (x["count"], x["total_usd"]),
        reverse=True,
    )[:5]

    return {
        "window_hours": window_hours,
        "total_events": len(in_win),
        "cex_inflow_usd_by_sym": inflow_usd,
        "cex_inflow_cnt_by_sym": inflow_cnt,
        "cex_outflow_usd_by_sym": outflow_usd,
        "cex_outflow_cnt_by_sym": outflow_cnt,
        "repeated_routing_noise": repeated_noise,
        "breaking_news": breaking_news[:6],
        "recent_top15": recent_top15,
    }


def build_market_digest(
    snapshots: dict[str, dict[str, Any]],
    portfolio_summary: dict[str, Any],
    fng: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compress universe technicals + funding + market breadth + portfolio state."""
    coins_compact: dict[str, dict[str, Any]] = {}
    below_e60 = 0
    below_e300 = 0
    strong_adx = 0
    rsis: list[float] = []
    r24s: list[float] = []
    r7s: list[float] = []
    r14s: list[float] = []

    for sym, snap in snapshots.items():
        vs60 = round(snap["vs_ema60"] * 100, 2)
        vs300 = round(snap["vs_ema300"] * 100, 2)
        adx_v = round(snap["adx"], 1)
        rsi_v = round(snap["rsi"], 1)
        r24_v = round(snap["ret_24h"] * 100, 2)
        r7_v = round(snap["ret_7d"] * 100, 2)
        r14_v = round(snap["ret_14d"] * 100, 2)
        if vs60 < 0:
            below_e60 += 1
        if vs300 < 0:
            below_e300 += 1
        if adx_v >= 20.0:
            strong_adx += 1
        rsis.append(rsi_v)
        r24s.append(r24_v)
        r7s.append(r7_v)
        r14s.append(r14_v)
        coin_entry: dict[str, Any] = {
            "px": round(snap["close"], 4),
            "ema60": round(snap.get("ema60", snap["close"]), 4),
            "r24h": r24_v,
            "r7d": r7_v,
            "r14d": r14_v,
            "vs_e60": vs60,
            "vs_e300": vs300,
            "adx": adx_v,
            "rsi": rsi_v,
            "atr_pct": round(snap["atr_pct"] * 100, 2),
            "fund7d_ann": round(snap["funding_7d_ann"] * 100, 1),
        }
        df = snap.get("deriv_factor")
        if isinstance(df, dict):
            coin_entry["oi_chg"] = df.get("oi_chg_pct", 0.0)
            coin_entry["taker_bs"] = df.get("taker_bs_ratio", 1.0)
            if df.get("global_ls_ratio") is not None:
                coin_entry["global_ls"] = df.get("global_ls_ratio")
            if df.get("top_pos_ls_ratio") is not None:
                coin_entry["top_pos_ls"] = df.get("top_pos_ls_ratio")
            if df.get("oi_flush"):
                coin_entry["oi_flush"] = True
            sq_r = str(df.get("squeeze_risk", "NONE") or "NONE")
            if sq_r != "NONE":
                coin_entry["squeeze_risk"] = sq_r
        coins_compact[sym] = coin_entry

    n_coins = max(len(coins_compact), 1)
    market_breadth = {
        "coins_total": len(coins_compact),
        "below_ema60": below_e60,
        "below_ema300": below_e300,
        "strong_trend_adx20": strong_adx,
        "avg_rsi": round(sum(rsis) / n_coins, 1),
        "avg_r24h": round(sum(r24s) / n_coins, 2),
        "avg_r7d": round(sum(r7s) / n_coins, 2),
        "avg_r14d": round(sum(r14s) / n_coins, 2),
    }
    return {
        "portfolio": portfolio_summary,
        "fear_greed": fng,
        "market_breadth": market_breadth,
        "coins": coins_compact,
    }


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    return json.loads(cleaned)


def parse_committee_json(text: str) -> CommitteeDecision:
    """Parse strict JSON output from Gemini Investment Committee."""
    obj = _extract_json_block(text)
    tw = obj.get("target_weights") or {}
    return CommitteeDecision(
        regime_assessment=str(obj.get("regime_assessment", "CHOPPY")),
        macro_override=str(obj.get("macro_override", "NONE")),
        target_weights={
            "DEFENSE_POOL": float(tw.get("DEFENSE_POOL", DEFAULT_WEIGHTS_V21["DEFENSE_POOL"])),
            "FUTURES_TREND": float(tw.get("FUTURES_TREND", DEFAULT_WEIGHTS_V21["FUTURES_TREND"])),
            "RANGE_GRID": float(tw.get("RANGE_GRID", DEFAULT_WEIGHTS_V21["RANGE_GRID"])),
        },
        blacklist=list(obj.get("blacklist") or []),
        confidence=float(obj.get("confidence", 0.5)),
        reasoning_summary=str(obj.get("reasoning_summary", "")),
    )


def compute_gemini_cost_usd(prompt_tokens: int, output_tokens: int, cfg: RuntimeConfig) -> float:
    return (
        (prompt_tokens / 1_000_000.0) * cfg.gemini_input_price_per_1m
        + (output_tokens / 1_000_000.0) * cfg.gemini_output_price_per_1m
    )


def _call_gemini_raw(
    prompt: str,
    cfg: RuntimeConfig,
    transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    model_override: str | None = None,
) -> tuple[str, int, int]:
    model = (model_override or cfg.gemini_model or "gemini-3.8-flash").strip()
    url = GEMINI_URL_TMPL.format(model=model, key=cfg.gemini_api_key)
    gen_cfg: dict[str, Any] = {
        "temperature": 0.2,
        "maxOutputTokens": 3072,
        "responseMimeType": "application/json",
    }
    if model.startswith("gemini-3") and "lite" not in model.lower():
        gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": gen_cfg,
    }
    if transport is not None:
        resp_obj = transport(url, payload)
    else:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=35) as resp:
            resp_obj = json.loads(resp.read().decode("utf-8"))

    candidates = resp_obj.get("candidates") or []
    parts = (((candidates[0] if candidates else {}).get("content") or {}).get("parts")) or []
    answer_texts = [str(p.get("text", "")) for p in parts if not p.get("thought")]
    text = "".join(answer_texts) if answer_texts else "".join(str(p.get("text", "")) for p in parts)
    usage = resp_obj.get("usageMetadata") or {}
    in_tok = int(usage.get("promptTokenCount", 0))
    out_tok = int(usage.get("candidatesTokenCount", 0))
    return text, in_tok, out_tok


def consult_gemini_committee(
    digest: dict[str, Any],
    cfg: RuntimeConfig,
    transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    intel_context: dict[str, Any] | None = None,
    trigger_reason: str = "",
) -> tuple[CommitteeDecision, dict[str, Any]]:
    """Run adversarial Bull-vs-Bear Gemini Investment Committee with fast model failover."""
    if not cfg.gemini_api_key and transport is None:
        return (
            CommitteeDecision(reasoning_summary="未配置 GEMINI_API_KEY，已安全回退至 V2.1 默认基准权重。"),
            {"status": "FALLBACK", "reason": "NO_API_KEY", "prompt_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
        )

    prompt = (
        "You are an institutional crypto Investment Committee (Bull Researcher vs Bear Researcher vs Portfolio Chair) "
        f"managing a {cfg.bot_capital_cap_usdt:.0f} USDT 3-sleeve portfolio aiming toward ~3%/month with strict drawdown control.\n"
        "Portfolio Sleeves & Hard Bounds (sum must equal 1.0; V2.3 Baseline: DEFENSE=0.15, FUTURES_TREND=0.65, RANGE_GRID=0.20):\n"
        "- DEFENSE_POOL (0.10-0.85): Spot Core (BNB/BTC/ETH/SOL slow E60>E300 trend + 5.0xATR trail) + Funding Arb (>14% APY) + USDT cash buffer.\n"
        "- FUTURES_TREND (0.00-0.80): Bidirectional Perp Trend (max 3 slots, 1.65x vol-parity sizing, 0.70xATR pullback + Donchian-20 waterfall immediate breakout + 2.0xATR drift-cancel, TP1 50%@6.0ATR + BE, Stag36, C1_EMA60_Floor & 3.2xATR trail).\n"
        "- RANGE_GRID (0.00-0.35): V2.3 Market-Neutral Vol-Parity Cross-Sectional L/S Pair (7d/14d blended relative strength, 18-bar hold, 3.0xATR stop).\n\n"
        "Critical Operational Rules (Analyze Direction Before Any Close/Risk-Off!):\n"
        "1. macro_override semantics & Exact Conditions to Flatten vs Hold:\n"
        "   ALWAYS determine whether `intel_summary.breaking_news` is BEARISH, BULLISH, or EXCHANGE_OUTAGE, and compare its direction against `open_positions_detail` (`LONG` vs `SHORT`):\n"
        "   - 'NONE' (normal even in a RISK_OFF bear trend OR bearish headlines): lets FUTURES_TREND hold/trade bear shorts cleanly with exchange stops.\n"
        "     * CRITICAL RULE: If news is BEARISH (selloff FUD, rate hike fear, regulatory shock, non-insolvency hack headlines) and we hold SHORT positions (or hold cash ready to short), bearish news is TREND-ALIGNED (利空共振) and HELPS shorts! NEVER trigger 'RISK_OFF' to flatten SHORT positions just because news is bearish/scary — keep 'NONE' and let exchange STOP_MARKET + TP1(6.0ATR) + trailing stops protect and ride the move.\n"
        "   - 'DEFENSIVE': slashes new FUTURES_TREND (<=0.25) & RANGE_GRID (<=0.20) budget WITHOUT force-closing existing positions; use for choppy whipsaws, conflicting signals, imminent high-impact macro releases inside danger window, or moderate uncertainty. Do NOT trigger 'DEFENSIVE' solely because Fear & Greed is low when existing shorts are aligned with the bear trend and safely stopped.\n"
        "   - 'RISK_OFF': EMERGENCY FLATTEN all futures/grid positions immediately; STRICTLY reserve ONLY for genuine flatten-necessary scenarios:\n"
        "     (a) COUNTER-TREND VIOLENT SHOCK: major BULLISH shock (e.g., surprise Fed rate cut / ETF / massive short-squeeze breakout) while holding SHORT positions; OR major BEARISH crash shock while holding LONG positions;\n"
        "     (b) ACTUAL ORDERBOOK/DEPEG FAILURE: verified stablecoin depeg, futures orderbook illiquidity/wick-dislocation, or confirmed Binance withdrawal/trading halt. Remember: closing a Binance short into spot/futures USDT keeps equity on the same exchange anyway — unless liquidity/peg itself breaks, closing trend-aligned shorts on bearish news only locks in unnecessary slippage and misses downside alpha.\n"
        "     * Recovery rule: once positions are flat or orderbook/price action stabilizes without actual market failure, do NOT stay stuck in 'RISK_OFF'; return to 'NONE' (or 'DEFENSIVE' if uncertain).\n"
        "2. Anti-churn rule: inspect `previous_decision` in context. If market structure, technicals, and net flows have not materially reversed since the last decision, keep current target weights unchanged (unless recovering out of stale 'RISK_OFF').\n"
        "3. On-chain noise filtering: inspect `intel_summary.repeated_routing_noise` and `cex_inflow_usd_by_sym` vs `cex_outflow_usd_by_sym`. Repeated same-pair non-exchange transfers (e.g. periodic $150M USDC custodian sweeps) are institutional routing noise, NOT trading signals.\n"
        "4. Position & news alignment evaluation: explicitly evaluate `open_positions_detail` (side LONG/SHORT, entry/mark, `gross_leverage`, `stop_price`, `dist_to_stop_pct`, `ema60_ref`) vs each breaking news item's bullish/bearish direction before choosing NONE vs DEFENSIVE vs RISK_OFF.\n\n"
        "Debate Bull vs Bear thoroughly internally, then output ONLY valid JSON with exact keys:\n"
        '{"regime_assessment":"RISK_ON|CHOPPY|RISK_OFF",'
        '"macro_override":"NONE|DEFENSIVE|RISK_OFF",'
        '"target_weights":{"DEFENSE_POOL":0.15,"FUTURES_TREND":0.65,"RANGE_GRID":0.20},'
        '"blacklist":[],'
        '"confidence":0.0,'
        '"reasoning_summary":"使用简体中文撰写200-350字深度研判纪要，必须按以下四段结构化给出并引用真实数字：【盘面结构】...【链上与宏观】说明突发消息属于利空/利多/流动性风险...【多空对抗】明确对比消息方向与当前多空持仓方向是否顺势，阐明何时应平仓 vs 继续持仓...【持仓与权重】..."}\n\n'
        f"Market Digest JSON:\n{json.dumps(digest, separators=(',', ':'), ensure_ascii=False)}"
    )
    if trigger_reason or intel_context:
        ctx_obj = {"trigger": trigger_reason, **(intel_context or {})}
        prompt += f"\n\nTrigger & Recent Intel Context JSON:\n{json.dumps(ctx_obj, separators=(',', ':'), ensure_ascii=False)}"

    primary = (cfg.gemini_model or "gemini-3.8-flash").strip()
    if transport is not None:
        candidates = [primary]
    else:
        raw_candidates: list[str] = []
        for m in (primary, *DEFAULT_GEMINI_FALLBACK_MODELS):
            if m and m not in raw_candidates:
                raw_candidates.append(m)
        now_ts = time.time()
        ready = [m for m in raw_candidates if _MODEL_429_COOLDOWN_UNTIL.get(m, 0.0) <= now_ts]
        # If every model is cooling down, still try primary once rather than hard-skipping
        candidates = ready if ready else [raw_candidates[0]]

    errors: list[str] = []
    for model_id in candidates:
        try:
            raw_text, in_tok, out_tok = _call_gemini_raw(prompt, cfg, transport=transport, model_override=model_id)
            decision = parse_committee_json(raw_text)
            cost = compute_gemini_cost_usd(in_tok, out_tok, cfg)
            _MODEL_429_COOLDOWN_UNTIL.pop(model_id, None)
            return decision, {
                "status": "OK",
                "reason": (f"模型: {model_id}" if model_id == primary else f"备援模型: {model_id}"),
                "model_used": model_id,
                "prompt_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": cost,
            }
        except (urllib.error.URLError, urllib.error.HTTPError, ValueError, KeyError, json.JSONDecodeError, Exception) as exc:
            err_str = str(exc)
            if isinstance(exc, urllib.error.HTTPError) and getattr(exc, "code", None) == 429:
                _MODEL_429_COOLDOWN_UNTIL[model_id] = time.time() + MODEL_429_COOLDOWN_SEC
            elif "429" in err_str or "Too Many Requests" in err_str:
                _MODEL_429_COOLDOWN_UNTIL[model_id] = time.time() + MODEL_429_COOLDOWN_SEC
            errors.append(f"{model_id}:{type(exc).__name__}:{err_str[:60]}")
            continue

    return (
        CommitteeDecision(reasoning_summary=f"AI 投委会接口暂时异常（{errors[0] if errors else 'UNKNOWN'}），已自动回退至 V2.1 规则权重。"),
        {"status": "FALLBACK", "reason": "; ".join(errors)[:220], "prompt_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
    )


def consult_pure_ai_trader(
    digest: dict[str, Any],
    open_positions: dict[str, Any],
    cash_usdt: float,
    cfg: RuntimeConfig,
    transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Optional Shadow Group D: pure Gemini free-trading actions with basic 1.5x cap."""
    if not cfg.gemini_api_key and transport is None:
        return [], {"status": "SKIPPED", "reason": "NO_API_KEY", "prompt_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}

    prompt = (
        "You are an autonomous crypto perp trader managing 140 USDT (max 1.5x total notional, max 2 open positions).\n"
        "Output ONLY JSON: {\"actions\":[{\"symbol\":\"ETHUSDT\",\"action\":\"OPEN_LONG|OPEN_SHORT|CLOSE\",\"notional_usdt\":40,\"stop_pct\":0.05,\"tp_pct\":0.08}]}\n"
        f"Cash={cash_usdt:.2f}, OpenPositions={json.dumps(open_positions)}\n"
        f"Market={json.dumps(digest['coins'], separators=(',', ':'))}"
    )
    try:
        raw_text, in_tok, out_tok = _call_gemini_raw(prompt, cfg, transport=transport)
        obj = _extract_json_block(raw_text)
        actions = list(obj.get("actions") or [])[:2]
        cost = compute_gemini_cost_usd(in_tok, out_tok, cfg)
        return actions, {
            "status": "OK",
            "reason": "",
            "prompt_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": cost,
        }
    except Exception as exc:
        return [], {"status": "FALLBACK", "reason": str(exc)[:180], "prompt_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
