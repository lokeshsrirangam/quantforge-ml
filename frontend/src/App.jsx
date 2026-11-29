import { useEffect, useMemo, useState } from "react";
import "./App.css";

const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const views = ["Overview", "Signal lab", "Execution research"];

const initialFeatures = {
  z_score: -2.1,
  absolute_z_score: 2.1,
  z_score_change_1d: -0.2,
  spread_volatility: 0.04,
  spread_change_1d: -0.01,
  asset_a_return_1d: -0.003,
  asset_b_return_1d: 0.002,
  asset_a_return_5d: -0.01,
  asset_b_return_5d: 0.005,
  pair_return_5d: -0.007,
  position: 0,
};

const sampleQuotes = [
  { timestamp_ns: 1_000_000, bid_price: 99.99, ask_price: 100.01, bid_size: 20, ask_size: 12 },
  { timestamp_ns: 2_000_000, bid_price: 100.0, ask_price: 100.02, bid_size: 18, ask_size: 9 },
];

function displayNumber(value, digits = 2) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "—";
}

function MetricCard({ label, value, detail, tone = "neutral" }) {
  return (
    <article className={`metric-card ${tone}`}>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      {detail && <div className="metric-detail">{detail}</div>}
    </article>
  );
}

function EquityChart({ values }) {
  const points = useMemo(() => {
    if (!values?.length) return "";
    const width = 760;
    const height = 230;
    const inset = { top: 16, right: 12, bottom: 18, left: 12 };
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min || 1;
    return values.map((value, index) => {
      const x = inset.left + (index / Math.max(values.length - 1, 1)) * (width - inset.left - inset.right);
      const y = inset.top + (1 - (value - min) / span) * (height - inset.top - inset.bottom);
      return `${x},${y}`;
    }).join(" ");
  }, [values]);

  if (!values?.length) {
    return <div className="chart-empty"><span className="empty-mark">↗</span><span>Run the walk-forward study to render its out-of-sample equity curve.</span></div>;
  }

  return (
    <div className="chart-wrap">
      <svg className="equity-chart" viewBox="0 0 760 230" role="img" aria-label="Out-of-sample equity curve">
        <defs>
          <linearGradient id="equity-fill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#65e6c2" stopOpacity="0.25" />
            <stop offset="100%" stopColor="#65e6c2" stopOpacity="0" />
          </linearGradient>
        </defs>
        {[52, 106, 160, 214].map((y) => <line key={y} x1="0" x2="760" y1={y} y2={y} className="chart-grid" />)}
        <polygon points={`12,214 ${points} 748,214`} fill="url(#equity-fill)" />
        <polyline points={points} className="chart-line" />
      </svg>
      <div className="chart-axis"><span>OOS start</span><span>OOS end</span></div>
    </div>
  );
}

function App() {
  const [view, setView] = useState("Overview");
  const [apiState, setApiState] = useState("checking");
  const [modelLoaded, setModelLoaded] = useState(false);
  const [features, setFeatures] = useState(initialFeatures);
  const [prediction, setPrediction] = useState(null);
  const [backtest, setBacktest] = useState(null);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [backtestLoading, setBacktestLoading] = useState(false);
  const [order, setOrder] = useState({ side: "buy", quantity: 5, latency_ns: 400_000, fee_bps: 1 });
  const [fill, setFill] = useState(null);
  const [executionLoading, setExecutionLoading] = useState(false);
  const [executionError, setExecutionError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API_URL}/health`, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error("API unavailable");
        return response.json();
      })
      .then((health) => {
        setApiState("online");
        setModelLoaded(Boolean(health.model_loaded));
      })
      .catch((error) => {
        if (error.name !== "AbortError") setApiState("offline");
      });
    return () => controller.abort();
  }, []);

  const runBacktest = async () => {
    setBacktestLoading(true);
    setBacktest(null);
    try {
      const response = await fetch(`${API_URL}/multi-pair-backtest`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({}) });
      const data = await response.json();
      if (!response.ok || data.status !== "success") throw new Error(data.detail || data.message || "Backtest failed");
      setBacktest(data);
    } catch (error) {
      setBacktest({ error: error.message });
    } finally {
      setBacktestLoading(false);
    }
  };

  const runPrediction = async () => {
    setPredictionLoading(true);
    setPrediction(null);
    try {
      const response = await fetch(`${API_URL}/predict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(features) });
      const data = await response.json();
      if (!response.ok || data.status !== "success") throw new Error(data.detail || data.message || "Prediction failed");
      setPrediction(data);
    } catch (error) {
      setPrediction({ error: error.message });
    } finally {
      setPredictionLoading(false);
    }
  };

  const runExecution = async () => {
    setExecutionLoading(true);
    setExecutionError("");
    setFill(null);
    try {
      const response = await fetch(`${API_URL}/execution/simulate-market-order`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          symbol: "XYZ",
          side: order.side,
          quantity: Number(order.quantity),
          submitted_ns: 1_500_000,
          latency_ns: Number(order.latency_ns),
          fee_bps: Number(order.fee_bps),
          max_quote_age_ns: 1_000_000,
          quotes: sampleQuotes,
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Execution replay failed");
      setFill(data);
    } catch (error) {
      setExecutionError(error.message);
    } finally {
      setExecutionLoading(false);
    }
  };

  const metrics = backtest?.metrics;
  const selectedPairs = [...(backtest?.oos_2023?.selected_pairs || []), ...(backtest?.oos_2024?.selected_pairs || [])];

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark">Q<span>F</span></div>
          <div><strong>QuantForge</strong><small>RESEARCH TERMINAL</small></div>
        </div>
        <div className="nav-caption">WORKSPACE</div>
        <nav className="main-nav" aria-label="Research sections">
          {views.map((item, index) => (
            <button className={`nav-item ${view === item ? "active" : ""}`} key={item} onClick={() => setView(item)}>
              <span className="nav-index">0{index + 1}</span><span>{item}</span>
              {view === item && <span className="nav-caret">›</span>}
            </button>
          ))}
        </nav>
        <div className="sidebar-spacer" />
        <div className="sidebar-note">
          <div className="note-dot" />
          <div><strong>Research mode</strong><span>Local sandbox · no orders sent</span></div>
        </div>
        <div className="sidebar-footer">QUANTFORGE <span>v0.2</span></div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">Research <span>/</span> {view}</div>
          <div className="topbar-right">
            <span className={`connection-pill ${apiState}`}><i />{apiState === "checking" ? "Connecting" : apiState === "online" ? "API connected" : "API offline"}</span>
            <div className="avatar">Q</div>
          </div>
        </header>

        {view === "Overview" && (
          <div className="page-content">
            <section className="page-heading">
              <div><div className="eyebrow">SYSTEMATIC STRATEGY RESEARCH</div><h1>Research overview</h1><p>Evaluate market-neutral ideas with costs, risk, and chronological out-of-sample windows.</p></div>
              <div className="heading-tag"><span className="tag-dot" />DAILY-BAR STUDY</div>
            </section>

            <section className="hero-panel">
              <div className="hero-copy"><div className="hero-kicker">WALK-FORWARD WORKFLOW <span>01 — 02</span></div><h2>Test the signal.<br /><em>Respect the data.</em></h2><p>Pair selection uses earlier training data. Performance is reported on the following 2023 and 2024 windows.</p><button className="primary-button" onClick={runBacktest} disabled={backtestLoading}>{backtestLoading ? "Running study…" : "Run walk-forward study"}<span>↗</span></button></div>
              <div className="hero-graphic" aria-hidden="true"><div className="orbit orbit-one" /><div className="orbit orbit-two" /><div className="orbit orbit-three" /><div className="orbit-center">QF</div><div className="graphic-label label-a">TRAIN <b>2020—23</b></div><div className="graphic-label label-b">TEST <b>2023—24</b></div></div>
            </section>

            <section className="section-heading"><div><div className="eyebrow">PORTFOLIO SNAPSHOT</div><h2>Out-of-sample performance</h2></div><span className="section-meta">Costs included · 8 bps assumption</span></section>
            {backtest?.error && <div className="error-banner">Study failed: {backtest.error}</div>}
            <div className="metrics-grid">
              <MetricCard label="Total return" value={metrics ? `${displayNumber(metrics.total_return_percent)}%` : "—"} detail="Combined OOS windows" tone="mint" />
              <MetricCard label="Annualized Sharpe" value={metrics ? displayNumber(metrics.sharpe_ratio) : "—"} detail="252 bars / year" />
              <MetricCard label="Maximum drawdown" value={metrics ? `${displayNumber(metrics.maximum_drawdown_percent)}%` : "—"} detail="Peak-to-trough" tone="rose" />
              <MetricCard label="Trades" value={metrics ? metrics.number_of_trades : "—"} detail={metrics ? `${metrics.positive_oos_years}/${metrics.oos_years} positive OOS years` : "No run loaded"} />
            </div>

            <section className="content-grid">
              <article className="panel chart-panel"><div className="panel-heading"><div><div className="eyebrow">CUMULATIVE PERFORMANCE</div><h3>Out-of-sample equity</h3></div><span className="small-badge">NET OF COSTS</span></div><EquityChart values={backtest?.equity_curve} /></article>
              <article className="panel methodology-panel"><div className="eyebrow">RESEARCH CONTROLS</div><h3>What this run means</h3><ul className="control-list"><li><span className="check">✓</span><div><b>Chronological selection</b><small>Pairs ranked on training windows</small></div></li><li><span className="check">✓</span><div><b>Delayed positions</b><small>Signal timing shifted before returns</small></div></li><li><span className="check">✓</span><div><b>Trading costs</b><small>Turnover charged at configured basis points</small></div></li></ul><div className="method-foot">Daily market data · Research simulation only</div></article>
            </section>

            <section className="panel windows-panel"><div className="panel-heading"><div><div className="eyebrow">VALIDATION WINDOWS</div><h3>Training and holdout results</h3></div><span className="section-meta">Selection period precedes each test</span></div><div className="window-table"><div className="window-row table-head"><span>Window</span><span>Training data</span><span>Selected pairs</span><span>Return</span><span>Sharpe</span></div>{["2023", "2024"].map((year) => { const result = backtest?.[`oos_${year}`]; return <div className="window-row" key={year}><span className="year-cell">OOS {year}</span><span>{year === "2023" ? "2020 — 2022" : "2020 — 2023"}</span><span className="pair-list">{result?.selected_pairs?.join(", ") || (backtest ? "—" : "Run study")}</span><span className="return-cell">{result ? `${displayNumber(result.return)}%` : "—"}</span><span>{result ? displayNumber(result.sharpe) : "—"}</span></div>; })}</div><div className="window-foot">{selectedPairs.length ? `${new Set(selectedPairs).size} distinct pairs selected across both windows` : "Results appear here after the walk-forward study completes."}</div></section>

            <div className="research-disclaimer"><span>i</span><p><b>Research disclaimer.</b> The included prices are daily bars. These results are not HFT results and do not establish live trading performance.</p></div>
          </div>
        )}

        {view === "Signal lab" && (
          <div className="page-content">
            <section className="page-heading"><div><div className="eyebrow">MODEL INTERROGATION</div><h1>Signal lab</h1><p>Inspect the stored classifier response against a manually supplied feature snapshot.</p></div><div className={`heading-tag ${modelLoaded ? "" : "muted"}`}><span className="tag-dot" />{modelLoaded ? "MODEL LOADED" : "MODEL UNAVAILABLE"}</div></section>
            <div className="content-grid signal-layout">
              <section className="panel"><div className="panel-heading"><div><div className="eyebrow">FEATURE SNAPSHOT</div><h3>Market inputs</h3></div><span className="section-meta">11 model features</span></div><div className="feature-grid">{Object.entries(features).map(([name, value]) => <label className="field" key={name}><span>{name.replaceAll("_", " ")}</span><input type="number" step="any" value={value} onChange={(event) => { const numeric = Number(event.target.value); setFeatures((previous) => ({ ...previous, [name]: numeric, ...(name === "z_score" ? { absolute_z_score: Math.abs(numeric) } : {}) })); }} /></label>)}</div><button className="primary-button" onClick={runPrediction} disabled={predictionLoading || apiState !== "online"}>{predictionLoading ? "Scoring…" : "Score feature snapshot"}<span>↗</span></button></section>
              <aside className="panel signal-result"><div className="eyebrow">MODEL OUTPUT</div><h3>{prediction?.error ? "Request failed" : prediction ? "Prediction received" : "Waiting for input"}</h3>{prediction?.error ? <p className="error-text">{prediction.error}</p> : prediction ? <><div className="confidence-value">{displayNumber(Number(prediction.confidence) * 100)}<small>%</small></div><div className="confidence-track"><span style={{ width: `${Math.max(0, Math.min(100, Number(prediction.confidence) * 100))}%` }} /></div><div className="decision-line"><span>Classifier output</span><b>{prediction.trade_signal || "—"}</b></div><div className="decision-line"><span>Configured threshold</span><b>{displayNumber(Number(prediction.confidence_threshold) * 100)}%</b></div></> : <p>Submit the feature values to query the local model.</p>}<div className="research-disclaimer compact"><span>!</span><p>The model is a research artifact. A classifier response is not a validated trading recommendation.</p></div></aside>
            </div>
          </div>
        )}

        {view === "Execution research" && (
          <div className="page-content">
            <section className="page-heading"><div><div className="eyebrow">MICROSTRUCTURE SANDBOX</div><h1>Execution research</h1><p>Replay a marketable order against synthetic Level-1 quotes and inspect basic fill constraints.</p></div><div className="heading-tag"><span className="tag-dot" />NO LIVE ORDERS</div></section>
            <div className="content-grid execution-layout">
              <section className="panel"><div className="panel-heading"><div><div className="eyebrow">ORDER PARAMETERS</div><h3>Marketable order replay</h3></div><span className="small-badge">SYNTHETIC BOOK</span></div><div className="order-form"><label className="field"><span>Side</span><select value={order.side} onChange={(event) => setOrder({ ...order, side: event.target.value })}><option value="buy">Buy</option><option value="sell">Sell</option></select></label><label className="field"><span>Quantity</span><input type="number" min="0.001" step="0.1" value={order.quantity} onChange={(event) => setOrder({ ...order, quantity: event.target.value })} /></label><label className="field"><span>Decision-to-exchange latency (ns)</span><input type="number" min="0" step="100000" value={order.latency_ns} onChange={(event) => setOrder({ ...order, latency_ns: event.target.value })} /></label><label className="field"><span>Fee (bps)</span><input type="number" min="0" step="0.1" value={order.fee_bps} onChange={(event) => setOrder({ ...order, fee_bps: event.target.value })} /></label></div><button className="primary-button" onClick={runExecution} disabled={executionLoading || apiState !== "online"}>{executionLoading ? "Replaying…" : "Simulate order"}<span>↗</span></button>{executionError && <p className="error-text">{executionError}</p>}</section>
              <section className="panel fill-panel"><div className="eyebrow">SIMULATED FILL</div><h3>{fill ? fill.status.replace("_", " ") : "No replay yet"}</h3>{fill ? <><div className="fill-price">{fill.fill_price == null ? "—" : `$${displayNumber(fill.fill_price, 4)}`}</div><div className="decision-line"><span>Filled / requested</span><b>{displayNumber(fill.filled_quantity, 3)} / {displayNumber(fill.requested_quantity, 3)}</b></div><div className="decision-line"><span>Fee</span><b>${displayNumber(fill.fee, 4)}</b></div><div className="decision-line"><span>Quote age at arrival</span><b>{fill.quote_timestamp_ns == null ? "—" : `${(fill.arrival_ns - fill.quote_timestamp_ns).toLocaleString()} ns`}</b></div></> : <p>Run the example to see top-of-book price, displayed-size cap, quote age, and fee.</p>}</section>
            </div>
            <section className="panel assumptions-panel"><div className="eyebrow">SIMULATOR ASSUMPTIONS</div><div className="assumption-grid"><div><b>What is included</b><p>Best bid/ask crossing, configured fixed latency, quote-age rejection, displayed top-level size, and explicit fees.</p></div><div><b>What is not included</b><p>Queue position, depth sweeping, hidden liquidity, market impact, cancellations, jitter, and venue-specific matching rules.</p></div><div><b>Data status</b><p>This screen uses a synthetic quote fixture. Replace it with licensed sequenced event data before drawing market conclusions.</p></div></div></section>
          </div>
        )}

        <footer className="page-footer"><span>QUANTFORGE RESEARCH</span><span>Historical simulation · No brokerage connection</span></footer>
      </main>
    </div>
  );
}

export default App;
