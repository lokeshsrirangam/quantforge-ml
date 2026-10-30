import { useState } from "react";
import "./App.css";

const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

const initialValues = {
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

function App() {
  const [values, setValues] = useState(initialValues);

  const [result, setResult] = useState(null);

  const [backtest, setBacktest] = useState(null);

  const [loading, setLoading] = useState(false);

  const [backtestLoading, setBacktestLoading] =
    useState(false);


  // ==========================================================
  // CHANGE INPUT
  // ==========================================================

  const changeValue = (event) => {
    const { name, value } = event.target;

    const numericValue = Number(value);

    setValues((previous) => {
      const updated = {
        ...previous,
        [name]: numericValue,
      };

      if (name === "z_score") {
        updated.absolute_z_score =
          Math.abs(numericValue);
      }

      return updated;
    });
  };


  // ==========================================================
  // ASK ML MODEL
  // ==========================================================

  const checkTrade = async () => {
    setLoading(true);

    setResult(null);

    try {
      console.log(
        "Sending prediction values:",
        values
      );

      const response = await fetch(
        `${API_URL}/predict`,
        {
          method: "POST",

          headers: {
            "Content-Type": "application/json",
          },

          body: JSON.stringify(values),
        }
      );

      const data = await response.json();

      console.log(
        "Prediction API response:",
        data
      );

      if (!response.ok) {
        throw new Error(
          data.detail
            ? JSON.stringify(data.detail)
            : "Prediction request failed"
        );
      }

      setResult(data);

    } catch (error) {
      console.error(
        "Prediction error:",
        error
      );

      setResult({
        error: error.message,
      });

    } finally {
      setLoading(false);
    }
  };


  // ==========================================================
  // CREATE DEMO BACKTEST DATA
  // ==========================================================

  const createBacktestData = () => {

    /*
      IMPORTANT:

      This is only a temporary demo dataset.

      Later we will replace this with real
      historical Asset A / Asset B prices.
    */

    const periods = 30;

    const assetA = [];

    const assetB = [];

    const signals = [];


    for (let i = 0; i < periods; i++) {

      /*
        Small variation around the current
        input values.
      */

      const variation =
        Math.sin(i * 0.7) * 0.001;


      const aReturn =
        values.asset_a_return_1d
        + variation;


      const bReturn =
        values.asset_b_return_1d
        - variation;


      assetA.push(aReturn);

      assetB.push(bReturn);


      /*
        Use current position as the base signal.

        -1 = short pair
         0 = no position
         1 = long pair
      */

      let signal = values.position;


      /*
        Create a few position changes so
        turnover and trading costs can be tested.
      */

      if (i === 5) {
        signal = 1;
      }

      if (i === 12) {
        signal = 0;
      }

      if (i === 18) {
        signal = -1;
      }

      if (i === 25) {
        signal = 0;
      }


      signals.push(signal);
    }


    return {
      asset_a_returns: assetA,

      asset_b_returns: assetB,

      signals: signals,

      fee_bps: 5,

      slippage_bps: 1,

      half_spread_bps: 1,
    };
  };


  // ==========================================================
  // RUN BACKTEST
  // ==========================================================

  const runBacktest = async () => {

    setBacktestLoading(true);

    setBacktest(null);


    try {

      const backtestData =
        createBacktestData();


      console.log(
        "Sending backtest data:",
        backtestData
      );


      const response = await fetch(
        `${API_URL}/backtest`,
        {
          method: "POST",

          headers: {
            "Content-Type": "application/json",
          },

          body: JSON.stringify(
            backtestData
          ),
        }
      );


      const data =
        await response.json();


      console.log(
        "Backtest API response:",
        data
      );


      if (!response.ok) {

        throw new Error(
          data.detail
            ? JSON.stringify(data.detail)
            : "Backtest request failed"
        );
      }


      if (data.status !== "success") {

        throw new Error(
          data.message ||
          "Backtest failed"
        );
      }


      setBacktest(data);


    } catch (error) {

      console.error(
        "Backtest error:",
        error
      );


      setBacktest({
        error: error.message,
      });


    } finally {

      setBacktestLoading(false);
    }
  };


  // ==========================================================
  // CONFIDENCE
  // ==========================================================

  const confidence =
    result &&
    result.confidence !== undefined
      ? Number(result.confidence)
      : null;


  // ==========================================================
  // THRESHOLD
  // ==========================================================

  const threshold =
    result &&
    result.confidence_threshold !== undefined
      ? Number(result.confidence_threshold)
      : null;


  // ==========================================================
  // BACKTEST METRICS
  // ==========================================================

  const metrics =
    backtest &&
    backtest.metrics
      ? backtest.metrics
      : null;


  return (
    <main className="app">

      {/* =====================================================
          HEADER
      ====================================================== */}

      <header className="hero">

        <h1>
          QuantForge ML
        </h1>

        <p>
          ML-Powered Pairs Trading Signal Engine
        </p>

      </header>


      {/* =====================================================
          MARKET INPUTS
      ====================================================== */}

      <section className="card">

        <h2>
          Market Inputs
        </h2>


        <div className="grid">

          {Object.entries(values).map(
            ([name, value]) => (

              <label key={name}>

                {name
                  .replaceAll("_", " ")
                  .replace(/\b\w/g, (letter) =>
                    letter.toUpperCase()
                  )}


                <input
                  type="number"
                  name={name}
                  value={value}
                  step="0.001"
                  onChange={changeValue}
                />

              </label>
            )
          )}

        </div>


        {/* ML BUTTON */}

        <button
          onClick={checkTrade}
          disabled={loading}
        >

          {loading
            ? "Analyzing..."
            : "Ask ML Model"}

        </button>


        {/* BACKTEST BUTTON */}

        <button
          onClick={runBacktest}
          disabled={backtestLoading}
          style={{
            marginLeft: "10px",
          }}
        >

          {backtestLoading
            ? "Running Backtest..."
            : "Run Backtest"}

        </button>

      </section>


      {/* =====================================================
          ML RESULT
      ====================================================== */}

      {result && (

        <section className="card result">

          {result.error ? (

            <div>

              <h2>
                Prediction Error
              </h2>

              <p className="error">
                {result.error}
              </p>

            </div>

          ) : (

            <div>

              <h2>
                ML Decision
              </h2>


              {/* CONFIDENCE */}

              <p>

                <strong>
                  Probability of good trade:
                </strong>{" "}

                {confidence !== null &&
                Number.isFinite(confidence)

                  ? `${(
                      confidence * 100
                    ).toFixed(2)}%`

                  : "N/A"}

              </p>


              {/* DECISION */}

              <p>

                <strong>
                  Decision:
                </strong>{" "}

                {result.trade_signal
                  ? result.trade_signal

                  : confidence !== null &&
                    threshold !== null &&
                    confidence >= threshold

                  ? "TRADE"

                  : "SKIP THIS TRADE"}

              </p>


              {/* PREDICTION */}

              <p>

                <strong>
                  Prediction:
                </strong>{" "}

                {result.prediction !==
                undefined

                  ? result.prediction

                  : "N/A"}

              </p>


              {/* THRESHOLD */}

              <p>

                <strong>
                  Required threshold:
                </strong>{" "}

                {threshold !== null &&
                Number.isFinite(threshold)

                  ? `${(
                      threshold * 100
                    ).toFixed(2)}%`

                  : "N/A"}

              </p>


              {/* STATUS */}

              <p>

                <strong>
                  Model status:
                </strong>{" "}

                {result.status ||
                  "unknown"}

              </p>


              {/* EXPLANATION */}

              <p className="message">

                {result.trade_signal ===
                "TRADE"

                  ? "The ML model indicates that this setup meets the confidence threshold."

                  : "The ML model indicates that this setup does not meet the confidence threshold."}

              </p>

            </div>
          )}

        </section>
      )}


      {/* =====================================================
          BACKTEST RESULT
      ====================================================== */}

      <section className="card">

        <h2>
          Backtest Performance
        </h2>


        {backtest?.error && (

          <p className="error">
            {backtest.error}
          </p>

        )}


        {!backtest && (

          <p>
            Click "Run Backtest" to calculate
            performance using the backend.
          </p>

        )}


        {metrics && (

          <div className="metrics">


            {/* TOTAL RETURN */}

            <div>

              <h3>
                Total Return
              </h3>

              <p>

                {Number(
                  metrics.total_return_percent
                ).toFixed(2)}
                %

              </p>

            </div>


            {/* SHARPE */}

            <div>

              <h3>
                Sharpe Ratio
              </h3>

              <p>

                {Number(
                  metrics.sharpe_ratio
                ).toFixed(2)}

              </p>

            </div>


            {/* DRAWDOWN */}

            <div>

              <h3>
                Maximum Drawdown
              </h3>

              <p>

                {Number(
                  metrics.maximum_drawdown_percent
                ).toFixed(2)}
                %

              </p>

            </div>


            {/* TURNOVER */}

            <div>

              <h3>
                Turnover
              </h3>

              <p>

                {Number(
                  metrics.turnover
                ).toFixed(2)}

              </p>

            </div>


            {/* NUMBER OF TRADES */}

            <div>

              <h3>
                Number of Trades
              </h3>

              <p>

                {metrics.number_of_trades}

              </p>

            </div>


            {/* FEES */}

            <div>

              <h3>
                Trading Fee
              </h3>

              <p>

                {metrics.fee_bps} bps

              </p>

            </div>


          </div>

        )}

      </section>


      {/* =====================================================
          EQUITY CURVE
      ====================================================== */}

      <section className="card">

        <h2>
          QuantForge Strategy Equity Curve
        </h2>


        <img
          src="/equity_curve.png"
          alt="QuantForge strategy equity curve"
          style={{
            width: "100%",
            maxWidth: "900px",
            display: "block",
            margin: "20px auto",
            borderRadius: "12px",
          }}
        />

      </section>


      {/* =====================================================
          PROJECT STATUS
      ====================================================== */}

      <section className="card">

        <h2>
          System Status
        </h2>

        <p>
          API:{" "}
          <strong>
            {API_URL}
          </strong>
        </p>

        <p>
          ML Prediction:{" "}
          <strong>
            {result
              ? "Connected"
              : "Waiting"}
          </strong>
        </p>

        <p>
          Backtest Engine:{" "}
          <strong>
            {backtest
              ? "Connected"
              : "Waiting"}
          </strong>
        </p>

      </section>

    </main>
  );
}

export default App;
