/* Frontend for the Rust backtest replay engine.
   Listens to "bar" events emitted by the Tauri backend and streams them
   into lightweight-charts, like a live trading feed. */

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;

const GREEN = "#26a69a";
const RED = "#ef5350";
const YELLOW = "#f5c542";
const BLUE = "#42a5f5";
const GRID = "#2a2e39";
const TEXT = "#d1d4dc";
const DIM = "#787b86";

const chartOpts = (el) => ({
  width: el.clientWidth,
  height: el.clientHeight,
  layout: { background: { color: "transparent" }, textColor: DIM, fontSize: 10 },
  grid: { vertLines: { color: GRID }, horzLines: { color: GRID } },
  rightPriceScale: { borderColor: GRID },
  timeScale: { borderColor: GRID, timeVisible: false },
  crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
});

const priceEl = document.getElementById("price-chart");
const zEl = document.getElementById("zscore-chart");
const eqEl = document.getElementById("equity-chart");

const priceChart = LightweightCharts.createChart(priceEl, chartOpts(priceEl));
const zChart = LightweightCharts.createChart(zEl, chartOpts(zEl));
const eqChart = LightweightCharts.createChart(eqEl, chartOpts(eqEl));

const candles = priceChart.addCandlestickSeries({
  upColor: GREEN, downColor: RED, wickUpColor: GREEN, wickDownColor: RED,
  borderUpColor: GREEN, borderDownColor: RED,
});
const volume = priceChart.addHistogramSeries({
  priceScaleId: "vol", priceFormat: { type: "volume" },
});
priceChart.priceScale("vol").applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });

const zLine = zChart.addLineSeries({ color: BLUE, lineWidth: 1, priceLineVisible: false });
let zUpper = null, zLower = null, zZero = null;

const eqLine = eqChart.addBaselineSeries({
  baseValue: { type: "price", price: 0 },
  topLineColor: GREEN, topFillColor1: "rgba(38,166,154,0.25)", topFillColor2: "rgba(38,166,154,0.02)",
  bottomLineColor: RED, bottomFillColor1: "rgba(239,83,80,0.02)", bottomFillColor2: "rgba(239,83,80,0.25)",
  lineWidth: 2, priceLineVisible: false,
});
const bhLine = eqChart.addLineSeries({
  color: YELLOW, lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted,
  priceLineVisible: false, lastValueVisible: true,
});

// keep the three time scales in sync
const allCharts = [priceChart, zChart, eqChart];
let syncing = false;
allCharts.forEach((c) => {
  c.timeScale().subscribeVisibleLogicalRangeChange((range) => {
    if (syncing || !range) return;
    syncing = true;
    allCharts.forEach((o) => { if (o !== c) o.timeScale().setVisibleLogicalRange(range); });
    syncing = false;
  });
});

new ResizeObserver(() => {
  [[priceChart, priceEl], [zChart, zEl], [eqChart, eqEl]].forEach(([c, el]) =>
    c.applyOptions({ width: el.clientWidth, height: el.clientHeight }));
}).observe(document.getElementById("charts"));

// ---------------------------------------------------------------- helpers
const $ = (id) => document.getElementById(id);
const fmtPct = (x) => (x * 100).toFixed(2) + "%";
const fmtMoney = (x) => x.toLocaleString("en-US", { maximumFractionDigits: 2, minimumFractionDigits: 2 });
const colorize = (el, v) => { el.classList.toggle("pos", v >= 0); el.classList.toggle("neg", v < 0); };
const setVal = (id, text, v) => { const el = $(id); el.textContent = text; if (v !== undefined) colorize(el, v); };

let markers = [];
let running = false, paused = false;
let allTrades = [];
const timeToIndex = new Map(); // timestamp -> logical bar index on the charts

function resetCharts() {
  candles.setData([]); volume.setData([]); zLine.setData([]);
  eqLine.setData([]); bhLine.setData([]);
  markers = []; candles.setMarkers([]);
  allTrades = [];
  timeToIndex.clear();
  document.querySelector("#trade-table tbody").innerHTML = "";
  updateTradeStats();
  $("progress").style.width = "0%";
}

// ------------------------------------------------------- per-trade history
const fmt2 = (x) => x.toFixed(2);

function appendTradeRow(t) {
  const row = document.createElement("tr");
  const pnlCls = t.pnl_net >= 0 ? "pos" : "neg";
  const sideCls = t.side === "LONG" ? "pos" : "neg";
  const sideLabel = t.side === "LONG" ? "多" : "空";
  row.innerHTML =
    `<td>${allTrades.length}</td>` +
    `<td class="${sideCls}">${sideLabel}</td>` +
    `<td><span class="tlink" data-time="${t.entry_timestamp}">${t.entry_timestamp}</span></td>` +
    `<td><span class="tlink" data-time="${t.exit_timestamp}">${t.exit_timestamp}</span></td>` +
    `<td>${fmt2(t.qty)}</td><td>${fmt2(t.entry_price)}</td><td>${fmt2(t.exit_price)}</td>` +
    `<td>${t.holding_bars}</td>` +
    `<td class="${pnlCls}">${fmtMoney(t.pnl_net)}</td>` +
    `<td class="${pnlCls}">${fmt2(t.return_pct)}%</td>` +
    `<td class="neg">${fmt2(t.mae_pct)}%</td>` +
    `<td class="pos">+${fmt2(t.mfe_pct)}%</td>` +
    `<td>${fmt2(t.commission)}</td>`;
  document.querySelector("#trade-table tbody").prepend(row);
}

function updateTradeStats() {
  const n = allTrades.length;
  $("ts-count").textContent = n;
  if (n === 0) {
    ["ts-winrate","ts-avgwin","ts-avgloss","ts-long","ts-short","ts-hold","ts-mae","ts-mfe"]
      .forEach((id) => { $(id).textContent = "--"; $(id).className = ""; });
    return;
  }
  const wins = allTrades.filter((t) => t.pnl_net > 0);
  const losses = allTrades.filter((t) => t.pnl_net <= 0);
  const sum = (a, f) => a.reduce((s, t) => s + f(t), 0);
  const longPnl = sum(allTrades.filter((t) => t.side === "LONG"), (t) => t.pnl_net);
  const shortPnl = sum(allTrades.filter((t) => t.side === "SHORT"), (t) => t.pnl_net);
  setVal("ts-winrate", ((wins.length / n) * 100).toFixed(1) + "%");
  setVal("ts-avgwin", wins.length ? fmtMoney(sum(wins, (t) => t.pnl_net) / wins.length) : "--", 1);
  setVal("ts-avgloss", losses.length ? fmtMoney(sum(losses, (t) => t.pnl_net) / losses.length) : "--", -1);
  setVal("ts-long", fmtMoney(longPnl), longPnl);
  setVal("ts-short", fmtMoney(shortPnl), shortPnl);
  setVal("ts-hold", (sum(allTrades, (t) => t.holding_bars) / n).toFixed(1) + " bars");
  setVal("ts-mae", (sum(allTrades, (t) => t.mae_pct) / n).toFixed(2) + "%", -1);
  setVal("ts-mfe", "+" + (sum(allTrades, (t) => t.mfe_pct) / n).toFixed(2) + "%", 1);
}

// click a timestamp in the history table -> jump all charts to that date
document.querySelector("#trade-table").addEventListener("click", (e) => {
  const link = e.target.closest(".tlink");
  if (!link) return;
  const idx = timeToIndex.get(link.dataset.time);
  if (idx === undefined) return;
  const HALF = 40;
  priceChart.timeScale().setVisibleLogicalRange({ from: idx - HALF, to: idx + HALF });
});

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
    const showEquity = btn.dataset.tab === "equity";
    $("tab-equity").hidden = !showEquity;
    $("tab-history").hidden = showEquity;
    $("tab-hint").textContent = showEquity ? "策略收益 vs 買入持有" : "逐筆交易 (FIFO 配對)";
  });
});

function applyThresholdLines(threshold) {
  [zUpper, zLower, zZero].forEach((l) => l && zLine.removePriceLine(l));
  const mk = (price, color) => zLine.createPriceLine({
    price, color, lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: false,
  });
  zUpper = mk(threshold, GREEN); zLower = mk(-threshold, RED); zZero = mk(0, DIM);
}

function updateUI(u) {
  const m = u.metrics;
  setVal("kpi-return", fmtPct(m.total_return), m.total_return);
  setVal("kpi-pnl", fmtMoney(u.pnl), u.pnl);
  setVal("kpi-cagr", fmtPct(m.cagr), m.cagr);
  setVal("kpi-mdd", fmtPct(m.max_drawdown));
  setVal("kpi-vol", fmtPct(m.annual_volatility));
  setVal("kpi-sharpe", m.sharpe.toFixed(3), m.sharpe);

  setVal("s-equity", fmtMoney(u.equity));
  setVal("s-pnl", fmtMoney(u.pnl), u.pnl);
  setVal("s-return", fmtPct(m.total_return), m.total_return);
  setVal("s-cagr", fmtPct(m.cagr), m.cagr);
  setVal("s-commission", fmtMoney(m.total_commission));
  setVal("s-mdd", fmtPct(m.max_drawdown));
  setVal("s-vol", fmtPct(m.annual_volatility));
  setVal("s-sharpe", m.sharpe.toFixed(3), m.sharpe);
  setVal("s-sortino", m.sortino.toFixed(3), m.sortino);
  setVal("s-calmar", m.calmar.toFixed(3), m.calmar);
  setVal("s-turnover", m.annual_turnover.toFixed(2) + "x");
  setVal("s-winrate", fmtPct(m.win_rate_daily));
  setVal("s-pf", Number.isFinite(m.profit_factor) ? m.profit_factor.toFixed(3) : "∞");
  setVal("s-trades", String(m.n_trades));
  const pos = u.position > 0 ? "多頭 +1" : u.position < 0 ? "空頭 -1" : "空倉 0";
  setVal("s-position", pos, u.position);

  $("bar-info").textContent = `${u.timestamp}  ·  ${u.i + 1}/${u.n}`;
  $("progress").style.width = (((u.i + 1) / u.n) * 100).toFixed(1) + "%";
}

// ------------------------------------------------------------ event feed
listen("bar", (e) => {
  const u = e.payload;
  const t = u.timestamp;
  timeToIndex.set(t, u.i);
  candles.update({ time: t, open: u.open, high: u.high, low: u.low, close: u.close });
  volume.update({
    time: t, value: u.volume,
    color: u.close >= u.open ? "rgba(38,166,154,0.45)" : "rgba(239,83,80,0.45)",
  });
  zLine.update({ time: t, value: u.zscore });
  eqLine.update({ time: t, value: u.return_pct });
  bhLine.update({ time: t, value: u.buy_hold_pct });

  if (u.closed_trades && u.closed_trades.length) {
    for (const t of u.closed_trades) {
      allTrades.push(t);
      appendTradeRow(t);
    }
    updateTradeStats();
  }
  if (u.fill) {
    const buy = u.fill.side === "BUY";
    markers.push({
      time: t,
      position: buy ? "belowBar" : "aboveBar",
      color: buy ? GREEN : RED,
      shape: buy ? "arrowUp" : "arrowDown",
      text: buy ? "B" : "S",
    });
    candles.setMarkers(markers);
  }
  updateUI(u);
});

listen("replay_done", () => {
  running = false; paused = false;
  $("btn-replay").disabled = false;
  $("btn-pause").disabled = true;
  $("btn-stop").disabled = true;
  $("btn-pause").textContent = "⏸ 暫停";
  $("status").textContent = "回放完成";
  allCharts.forEach((c) => c.timeScale().fitContent());
});

// -------------------------------------------------------------- controls
$("btn-replay").addEventListener("click", async () => {
  if (running) return;
  resetCharts();
  const threshold = parseFloat($("p-threshold").value);
  applyThresholdLines(threshold);
  const params = {
    path: $("p-path").value,
    window: parseInt($("p-window").value, 10),
    threshold,
    initial_capital: parseFloat($("p-capital").value),
    commission_rate: parseFloat($("p-commission").value),
    slippage_bps: parseFloat($("p-slippage").value),
    speed_ms: parseInt($("speed").value, 10),
  };
  try {
    const info = await invoke("start_replay", { params });
    running = true;
    $("btn-replay").disabled = true;
    $("btn-pause").disabled = false;
    $("btn-stop").disabled = false;
    $("status").textContent = `回放中 · ${info.start} → ${info.end} (${info.n_bars} bars)`;
  } catch (err) {
    $("status").textContent = "錯誤: " + err;
  }
});

$("btn-pause").addEventListener("click", async () => {
  if (!running) return;
  paused = !paused;
  await invoke(paused ? "pause_replay" : "resume_replay");
  $("btn-pause").textContent = paused ? "▶ 繼續" : "⏸ 暫停";
  $("status").textContent = paused ? "已暫停" : "回放中";
});

$("btn-stop").addEventListener("click", async () => {
  await invoke("stop_replay");
  $("status").textContent = "已停止";
});

$("speed").addEventListener("input", async (e) => {
  const v = parseInt(e.target.value, 10);
  $("speed-label").textContent = v === 0 ? "最快" : `${v}ms/bar`;
  if (running) await invoke("set_speed", { speedMs: v });
});
