# Agent #6 — News Synthesizer Agent Design Sheet *(Built with `L2` Framework)*

## One-Glance Visual Blueprint

### Diagram 1 — Stage 1: News Synthesizer Blueprint *(Contract First)*
```text
+--------------------------------------------------------------------------------------+
|  i/p from (User Chat/Headline Paste + Other Agents + Sidebar Profile)                |
|  i/p formats: Plain Text / Headline Snippet              o/p format: Calm Summary    |
|  i/p types  : Topic Q or Pasted Headline ──▶ ( News ) ──▶            + Signal/Noise  |
|               + Read-Only Goal Compass          │                    + Source/Date   |
|               + Opt. Portfolio Tickers          │        o/p to: User / Other Agents |
|                                                 ▼                (No Profile Write)  |
|                      [Tool 2: External News Feed + TTL Cache]                        |
|                      (Whitelisted Sources · <ctx> Shield · Date)                     |
|                                                                                      |
|  State management ──▶ what goes to which state (Isolated Subgraph).                  |
|    1. 1-Run  : Raw news snippets (wiped on exit — NO stale headlines kept)           |
|    2. Thread : Only topic/company name for last 3 turns (re-fetches if new)          |
|    3. Shared : Read-only (Goal Compass + optional Portfolio tickers/sectors)         |
|                                                                                      |
|  Target audience: Indian beginners (₹500–₹2L, scared by clickbait & banker jargon)   |
|  ┌───────────┐  Pain points: Panic crash headlines, hot-stock hype, RBI/FII jargon,  |
|  │ Scope Fix │               rumors mixed with facts                                 |
|  └───────────┘  Solutions  : Facts vs Hype split + Noise vs Signal + plain jargon;   |
|                              NO live prices (Market #5), NO rumors, NO buy/sell      |
+--------------------------------------------------------------------------------------+
```

### Diagram 2 — Stage 2: News Synthesizer Runtime *(How It Runs)*
```text
                  [CONTRACT · GUARDRAILS · EVALS · BUDGET | DEV & PROD]
    (App PII/Advice Walls) ◀── [Whitelist · <ctx> · 5 Evals · <=3 Calls] ──▶ (Verified + Source/Date)

  Mode 2: Multi-Turn ◀──▶  User i/p + Everyday-Tone Prompt      ──▶ Normally 0–1 Loop (Max 3)
                              │                                 ──▶ Code Gate (Real Source/Date Only)
                              ▼                                 ──▶ [Final News o/p ★]
  [Other Agents] ◀┄┄▶ (  LLM MODEL  ) ══════▶ o/p                   (Facts · Noise/Signal · Sources)
   (Router/Merger)            ▲
                              │ Memory (News wiped · Topic only 3 turns · Read-Only)
                              ▼
                  [Tool 2: News API + Cache]
                  (Whitelisted RSS/API · 15-30m TTL
                   · <ctx> · Stale/Unavailable Fallback)
```

### Quick 6-Point Summary
1. **Scope:** Summarizes credible Indian financial news, separates facts vs clickbait/hype (`Noise vs Signal`), and decodes news jargon; zero live prices, rumors, or buy/sell tips.
2. **I/O:** News topic or pasted headline + read-only `Goal Compass` → Calm text summary + source & date + disclaimer *(no profile writes)*.
3. **Tools:** **`1` Coarse News Feed + Cache Tool** (`0` RAG, `0` live price math, `0` agent chaining).
4. **State & Flow:** Isolated subgraph; raw articles wiped after reply; chat keeps topic name only (`3` turns); `<= 3` calls.
5. **Safety & Backup:** `<ctx>` prompt-injection shield + whitelisted sources only + Python verifies real source/date citations *(or `"Based only on the headline you shared"` when `0` tools ran)*; `"unavailable"` fallback *(never invent news)*.
6. **Testing & Live Rules:** Mocked offline tests + `5` live E2E cases *(calm summary, clickbait + Goal Compass, injection defense, outage recovery, advice refusal)*; track feed/cache in Prod.

---

## Stage 1 — Lock Contract First

### 1. Product Scope *(Locked)*
- **Capstone Role & Boundary:** *"Summarizes and contextualizes financial news"* — fetches and summarizes current financial headlines/articles *(Indian markets, RBI/economy, sectors, listed companies)*, translates news jargon into plain everyday English, and separates **scary/hyped clickbait noise** from **real underlying facts**. Never fetches or computes live stock prices *(Agent #5 Market handles prices)*, never gives buy/sell tips, never treats social-media rumors as facts, and never fabricates headlines if the feed is offline.
- **Target Audience & Starting Ways:**  
  Beginner Indian retail investors who see dramatic or jargon-heavy headlines and don't know if their savings are in trouble:
  1. **Topic Summary:** *"What is happening in the Indian market or IT sector this week?"*
  2. **Headline Sanity Check:** *"I saw a headline saying Sensex dropped 1,000 points / foreign investors pulled money out — should I worry?"*
- **In Scope (`MVP1`):**
  - **1 News & Cache Tool:** Fetches recent headlines/summaries from whitelisted credible sources *(with source name, published date/time, `<untrusted_context>` injection shield, and safe `"live news unavailable"` fallback)*.
  - Separates **Confirmed Facts vs Media Opinion/Hype**, tags **Short-Term Noise vs Long-Term Signal**, and translates macro/market jargon *(e.g. RBI repo rate, FII outflows)* into plain everyday impact.
  - Evaluates a **headline/snippet pasted by the user** for calm context.
- **UI & Shared Profile Link:**
  - **UI:** Main Chat + quick beginner news starters *(e.g., "Today's Indian market calm summary", "Decode this headline")*.
  - **Shared Profile Link:** Reads **`Goal Compass`** *(anchors scary short-term headlines against the user's real goal timeline)* + optionally filters news for sectors/stocks in their uploaded portfolio *(light read only)*. Zero chaining to other specialized agents.
- **Out of Scope (`MVP1`):**
  - Buy, sell, or hold recommendations based on news.
  - Scraping WhatsApp/Telegram tip groups or anonymous message boards.
  - Live price/P/E math *(Market Agent #5)* or portfolio risk calculations *(Portfolio Agent #2)*.

#### Locked 5-Column Scope & Translation Map
| Pain *(Beginner)* | Other News App Issue | Our Solution | How It Translates *(Design Mechanism)* | Outcome Served? |
| :--- | :--- | :--- | :--- | :--- |
| **1. Panic over dramatic "Crash!" headlines** | Uses fear words for clicks without timeline perspective. | Flags **Short-Term Noise vs Long-Term Signal** + checks `Goal Compass`. | Separates **What actually happened (1–2 calm facts)** from **Hype**, then contrasts against user's long-term goal years. | **Yes** — reduces panic selling. |
| **2. Chasing "Hot Stock!" hype headlines** | Amplifies past winners without explaining risk or opinion bias. | Separates official facts from analyst/media opinion. | Clearly labels **"Confirmed Event vs Opinion/Speculation"** + reminds educational boundary *(never endorses buying)*. | **Yes** — cools impulsive buying. |
| **3. Not understanding news jargon *("RBI rate", "FIIs")*** | Written for finance pros, never explains impact on normal people. | Translates common macro/market terms in everyday words. | Maps each news term cleanly to **"What it means in plain life"** *(e.g. FD/EMI impact vs temporary stock flow)*. | **Yes** — true beginner financial literacy. |
| **4. Trusting unverified rumors or stale feeds** | Mixes message boards with real news or drops dates. | Whitelisted credible sources + exact timestamp + cache fallback. | Every news summary prints **Source Name + Published Date** — or politely says `"live news unavailable"` if feed fails. | **Yes** — high user trust & safety. |

---

### 2. Input & Output *(Locked)*
- **What comes IN *(Who → Format)*:**
  1. **User *(Chat Text)*:** Topic/company news question OR a pasted scary headline/snippet.
  2. **Sidebar *(Optional Profile Box)*:** Read-only **`Goal Compass`** *(anchors panic headlines against long-term goal years)* + optional sector/stock names from uploaded portfolio *(light filter only)*.
  3. **Router *(Internal)*:** User question + short task note.
- **What goes OUT *(Format → To Whom)*:**
  1. **To User / Merger *(Plain Text Only — no charts in V1)*:** Calm summary split into **Confirmed Facts**, **Noise vs Real Signal** tag, **plain meaning of news terms**, **Source Name + Published Date**, and educational disclaimer.
  2. **To Shared Profile:** Nothing written *(read-only)*.

### 3. Tools *(Locked — `1` Tool)*
- **1 Coarse External News Feed + Cache Tool *(Whitelisted RSS/API via `requests` + `xml.etree.ElementTree`, No New Pip Deps)*:**
  Fetches up to `5` recent items with a **15–30 min TTL cache**, exact source name + publication date, `<untrusted_context>` wrapper against prompt injection, and clean stale-cache or `"unavailable"` fallback *(no extra tool needed if decoding user-pasted headline directly)*.

### 4. Memory, Subgraph & Flow *(Locked)*
- **Isolated Subgraph:** Keeps fetched article snippets strictly inside News subgraph.
- **`1-Run` *(Temporary)*:** Raw news text is **wiped on exit** *(never carry stale headlines across turns)*.
- **`This Chat` *(Follow-ups + Trim)*:** Remembers **only the topic/company name** *(last 3 turns)* — re-fetches fresh/cached news when needed.
- **`Shared Profile`:** Read-only (`Goal Compass` + optional portfolio stock/sector names).
- **Loop Limit:** Normally `1` call *(or `0` on user-pasted headline)*; hard Python cap of **`3` calls max**.

---

## Stage 2 — Safety & Testing *(Locked)*

### 5. Safety & Backup Plan
- **Main App Walls Reused:** Global PII/prompt-trick blocks + zero buy/sell/hold check + mandatory educational disclaimer at exit.
- **News Shield & Code Check *(Code Gate)*:** Wrap all fetched snippets and pasted headlines inside `<untrusted_context>` tags; allow **whitelisted credible sources only** *(no WhatsApp/Telegram rumors)*; Python **Code Gate** verifies quoted headlines, source names, and dates came directly from News Tool outputs *(or explicitly states `"Based only on the headline you shared"` without inventing a site/date when `0` tools ran)*.
- **Safe Backups *(Never Guess News)*:** Feed down/empty → serve recent cache clearly marked old or say `"Live news is temporarily unavailable"` *(never fabricate news)*; refuse buy/sell advice politely.

### 6. Testing & Speed Limits *(Dev vs Live)*
- **Free Offline Python Tests *(Mocked Feed — `$0`)*:** Test source whitelist, `<untrusted_context>` shield, cache hit, timeout/empty fallback, Code Gate rejecting fake sources/dates, and `3`-call cap.
- **`5` Live E2E Cases:** Calm market summary; Scary clickbait decoded + anchored to `Goal Compass`; Simulated prompt-injection inside article blocked; Simulated feed outage recovery; Trade-advice refusal on news.
- **Speed & Live Rules:** `15–30` min cache + `max 5` items + `3`-call cap keeps latency & tokens low; track API/cache vitals in Prod *(0 PII)* and copy failures back to Dev tests.
