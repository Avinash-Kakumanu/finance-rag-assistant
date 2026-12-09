# Agent #5 — Market Analysis Agent Design Sheet *(Built with `L2` Framework)*

## One-Glance Visual Blueprint

### Diagram 1 — Stage 1: Market Analysis Blueprint *(Contract First)*
```text
+--------------------------------------------------------------------------------------+
|  i/p from (User Chat or Market Tab + Other Agents + Sidebar Profile)                 |
|  i/p formats: Plain Text / Ticker Lookup                 o/p format: Plain Summary   |
|  i/p types  : 1–2 Tickers / Index Q ──▶ ( Market ) ───▶              + 0–1 Chart     |
|               + Read-Only Goal Compass       │                       + Timestamp     |
|               + Opt. Portfolio Tickers       │           o/p to: Tab / User / Agents |
|                                              ▼                                       |
|                        [Tool 2: External Market Snapshot + TTL Cache]                |
|                        (Price · 1d vs 1y · Size · 52w · Simple P/E)                  |
|                                                                                      |
|  State management ──▶ what goes to which state (Isolated Subgraph).                  |
|    1. 1-Run  : Raw API price data (wiped on exit — NO stale price carry-over)        |
|    2. Thread : Only ticker/index names for last 3 turns (re-calls tool fresh)        |
|    3. Shared : Read-only (Goal Compass + optional Portfolio tickers)                 |
|                                                                                      |
|  Target audience: Indian beginners (₹500–₹2L, scared by red apps & raw ratios)       |
|  ┌───────────┐  Pain points: ₹50-stock cheap myth, 52w-low discount trap, 1-day drop |
|  │ Scope Fix │               panic, raw P/E confusion, stale/down API failures       |
|  └───────────┘  Solutions  : Live/cached Nifty, Sensex & stocks + calm 1-yr context; |
|                              Market Overview tab; NO predictions, buy/sell, or news  |
+--------------------------------------------------------------------------------------+
```

### Diagram 2 — Stage 2: Market Analysis Runtime *(How It Runs)*
```text
                  [CONTRACT · GUARDRAILS · EVALS · BUDGET | DEV & PROD]
    (App PII/Advice Walls) ◀── [No Predictions · <ctx> · 5 Evals · <=3 Calls] ──▶ (Verified + Timestamp)

  Mode 2: Multi-Turn ◀──▶  User i/p + Everyday-Tone Prompt      ──▶ Normally 1 Loop (Max 3)
                              │                                 ──▶ Code Gate (Exact API Prices/Charts)
                              ▼                                 ──▶ [Final Market o/p ★]
  [Other Agents] ◀┄┄▶ (  LLM MODEL  ) ══════▶ o/p                   (Summary + 0–1 Chart + Time)
   (Router/Merger)            ▲
                              │ Memory (Prices wiped · Names only 3 turns · Read-Only)
                              ▼
                  [Tool 2: External API + Cache]
                  (HTTP Quote/AV · 5-15m TTL Cache
                   · Stale/Unavailable Fallback)
```

### Quick 6-Point Summary
1. **Scope:** Live/cached Indian indices (`Nifty 50`, `Sensex` default in Overview tab) & listed stocks + calm context; zero price predictions, buy/sell, or news scraping.
2. **I/O:** `1–2` tickers + read-only `Goal Compass` / optional portfolio tickers → Plain summary + `0–1` chart + `"Updated at [time]"`.
3. **Tools:** **`1` Coarse Market Snapshot + Cache Tool** (`0` RAG, `0` agent chaining).
4. **State & Flow:** Isolated subgraph; `1-Run` prices wiped *(never carry stale prices)*; chat keeps ticker names only *(3 turns)*; `<= 3` calls.
5. **Safety & Backup:** `<ctx>` shield + Code Gate forces `100%` exact API numbers; retries once → stale cache w/ timestamp → `"unavailable"` *(never guess)*.
6. **Testing & Live Rules:** Mocked offline tests + `5` live E2E cases *(lookup, ₹50 vs ₹3k, 1d vs Goal Compass, API outage, prediction refusal)*; track API/cache metrics in Prod.

---

## Stage 1 — Lock Contract First

### 1. Product Scope *(Locked)*
- **Capstone Role & Boundary:** *"Provides real-time market insights"* — fetches live/recent Indian market prices (`Nifty 50`, `Sensex`, NSE/BSE listed stocks), 1-day vs 1-year trends, and simple valuation context via API + cache with graceful error handling. Never predicts price targets, never gives buy/sell advice, never guesses prices if the API fails, and leaves news headlines/stories to **Agent #6 (`News`)**.
- **Target Audience & Starting Ways:**  
  Beginner Indian retail investors seeing red/green numbers in apps and feeling confused or anxious:
  1. **Live Lookup:** *"How is Nifty 50 or TCS doing today?"*
  2. **Number Confusion:** *"Why does a ₹50 stock look cheaper than a ₹3,000 stock?"* or *"TCS fell today — should I worry?"*
- **In Scope (`MVP1`) + Locked V1 Refinements:**
  - **1 External Market Snapshot Tool (`HTTP Quote API / Alpha Vantage + Cache`):** Returns live/cached quote, 1-day vs 1-year trend, total company size *(Market Cap)*, 1-year high/low, simple P/E *(what it roughly means + higher isn't always bad; no heavy sector benchmarking in V1)*, and exact `"Updated at [time]"` timestamp or safe fallback.
  - **Capstone `Market Overview` Tab:** Defaults to **Nifty 50 & Sensex indices first** so beginners see the overall market before looking up individual stocks, and uses the **exact same Python cache + fallback helper** as the chat agent.
  - **Light Portfolio Quote Check *(if uploaded & asked)*:** Shows today's quotes for stock names held, without doing portfolio risk/allocation analysis.
- **Shared Profile Link:** Reads **`Goal Compass`** *(calmly contrasts a 1-day drop against a long-term goal timeline)*. Zero chaining to other specialized agents.
- **Out of Scope (`MVP1`):** Future price predictions/targets, buy/sell tips, heavy sector-by-sector P/E benchmarking, news scraping *(Agent #6)*, crypto, `F&O` options/futures, or intraday trading indicators (`RSI/MACD`).

#### Locked 5-Column Scope & Translation Map
| Pain *(Beginner)* | Other App Issue | Our Solution | How It Translates *(Design Mechanism)* | Outcome Served? |
| :--- | :--- | :--- | :--- | :--- |
| **1. Thinking a ₹50 stock is cheaper than ₹3,000** | Bold `1`-share price hides total company size. | Fetches share price alongside total company size *(Market Cap)*. | Shows **Price per share vs Total company value** side-by-side in plain everyday comparison. | **Yes** — stops cheap-share traps. |
| **2. Buying "1-year low" thinking it's a sale** | Tags lows like a discount without context. | Compares `1-year` range alongside recent trend direction. | Contrasts **"1-Year High vs Low"** visually with a plain caution explaining why falling prices aren't always bargains. | **Yes** — prevents catching falling businesses. |
| **3. Panic-selling on 1 red day** | Bright red `1-day %` triggers urgency without zooming out. | Fetches `1-day` vs `1-year` history + reads `Goal Compass` timeline. | Shows **Today's drop vs 1-Year curve** on a simple chart + compares against the user's goal years. | **Yes** — calms panic decisions. |
| **4. Misreading valuation numbers *(`P/E`)*** | Dumps raw ratios with no beginner explanation. | Translates price-to-profit simply *(what it roughly means; no heavy sector math in V1)*. | Explains **what the number roughly means in everyday words** and why high/low alone isn't good/bad. | **Yes** — turns intimidating numbers clear. |
| **5. API downtime / stale quotes** | Apps crash or show old numbers silently. | Cache + timeout/rate-limit shield + timestamp check. | Shows exact **"Updated at [time]"** tag — or shows last cached snapshot marked old, never guessing live prices. | **Yes** — satisfies Capstone API reliability rule. |

---

### 2. Input & Output *(Locked)*
- **What comes IN *(Who → Format)*:**
  1. **User *(Chat Text or Market Tab Lookup)*:** `1` or `2` stock/index tickers or price-comparison questions *(pure zero-ticker textbook terms route to Q&A)*.
  2. **Sidebar *(Optional Profile Box)*:** Read-only **`Goal Compass`** *(zooms out a 1-day drop against long-term goal years)* + optional stock names from uploaded portfolio *(light quote check only)*.
  3. **Router *(Internal)*:** User question + short task note.
- **What goes OUT *(Format → To Whom)*:**
  1. **To User / Merger *(Text + `0–1` Chart + Timestamp)*:** Calm everyday explanation *(live/cached quote, 1-day vs 1-year trend, company size / simple P/E note, exact `"Updated at [time]"` tag, + disclaimer)* + optional `1`-year trend or size-vs-price chart.
  2. **To `Market Overview` UI Tab:** Defaults to **Nifty 50 & Sensex** first + single-stock lookup card.
  3. **To Shared Profile:** Nothing written *(read-only agent)*.

### 3. Tools *(Locked — `1` Tool)*
- **1 Coarse Market Snapshot + Cache Tool *(External API via `requests`/`httpx` + Short TTL Cache)*:**
  Accepts `1` or `2` Indian indices/stocks in **1 call** and returns live/cached price, 1-day vs 1-year history, total company size *(Market Cap)*, 1-year high/low, simple P/E, `"Updated at [time]"` timestamp, and stale-cache or clean `"unavailable"` fallback *(never guesses prices)*.

### 4. Memory, Subgraph & Flow *(Locked)*
- **Isolated Subgraph:** Keeps API responses and price series isolated from Q&A, Portfolio, Goal, and Tax.
- **`1-Run` *(Temporary)*:** Holds fetched price/trend numbers only while building the reply — **wiped cleanly on exit so old prices NEVER leak into future turns**.
- **`This Chat` *(Follow-ups + Trim)*:** Remembers **only which stock/index name** was discussed *(last 3 turns)* — every follow-up re-calls the Market Tool fresh *(hitting the short TTL cache if recent)*.
- **`Shared Profile`:** Read-only (`Goal Compass` + optional stock names from portfolio).
- **Loop Limit:** Normally `1` call; hard Python cap of **`3` calls max**.

## Stage 2 — Safety & Testing *(Locked)*

### 5. Safety & Backup Plan
- **Main App Walls Reused:** Global PII/prompt-trick blocks + zero buy/sell/price-target check + mandatory educational disclaimer at exit.
- **External Data & Code Check *(Code Gate)*:** Isolate external text from APIs against prompt injection (`<untrusted_context>`), hide API keys from prompts, and verify in Python that every price, `%`, company size, and chart value matches the Market Snapshot Tool *(zero AI-guessed prices)*.
- **Safe Backups *(API Error Handling — Capstone Core Rule)*:** Retry once on timeout/rate-limit → serve last cached snapshot clearly labeled `"Cached from [time]"` → if no cache exists, say `"Live market data is temporarily unavailable"` *(never guess prices)*. Refuse price targets, crypto, F&O, or news politely.

### 6. Testing & Speed Limits *(Dev vs Live)*
- **Free Offline Python Tests *(Mocked APIs — `$0`)*:** Test `1` and `2`-ticker snapshots, fresh cache hit, timeout/429 fallback, Code Gate rejecting invented prices, and `3`-call Python cap.
- **`5` Live E2E Cases:** Live Nifty/TCS lookup; Share-price vs company-size comparison; 1-day drop zoomed out against `Goal Compass`; Simulated API failure recovery; Refusal on future price target / trade advice.
- **Speed & Live Rules:** Short TTL cache *(5–15 min)* + `3`-call cap *(normally 1 call)*; track API error & cache hit rate in Prod logs *(no PII)* and export failures back to Dev tests.
