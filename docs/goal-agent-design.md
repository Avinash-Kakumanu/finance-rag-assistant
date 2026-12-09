# Agent #3 — Goal Planning Agent Design Sheet *(Built with `L2` Framework)*

## One-Glance Visual Blueprint

### Diagram 1 — Stage 1: Goal Planning Blueprint *(Contract First)*
```text
+--------------------------------------------------------------------------------------+
|  i/p from (User Chat/Starters + Other Agents + Sidebar Profile)                      |
|  i/p formats: Plain Text + Profile Box                   o/p format: Plain Summary   |
|  i/p types  : Invest/Target ₹ + Years ──▶ ( Goal ) ───▶              + 0–2 Charts    |
|               + Risk Comfort                 │           o/p to: Other Agents/User   |
|               + Opt. Portfolio Total         │                   + Profile Compass   |
|                                              ▼                                       |
|                               [Tool: Bundled Goal Calculator]                        |
|                       (Inflation · Fixed vs Step-Up · Shortfall · Risk)              |
|                                                                                      |
|  State management ──▶ what goes to which state (Isolated Subgraph).                  |
|    1. 1-Run  : Raw math JSON (cleared on exit)                                       |
|    2. Thread : Tiny 3-turn goal summary (for follow-up tweaks)                       |
|    3. Shared : Active Goal Compass note -> Sidebar / User Profile                    |
|                                                                                      |
|  Target audience: Indian beginners (₹500–₹2L, 0–3 yrs, zero finance jargon assumed)  |
|  ┌───────────┐  Pain points: Rising-price gap, scary flat monthly burden, short-term |
|  │ Scope Fix │               risk clash, ignoring existing cash/budget caps          |
|  └───────────┘  Solutions  : Starter-First & Goal-First; 4 Product Buckets, 4 Modes, |
|                              1 goal at a time; zero fund picks, tax, loans, or SWP   |
+--------------------------------------------------------------------------------------+
```

### Diagram 2 — Stage 2: Goal Planning Runtime *(How It Runs)*
```text
                  [CONTRACT · GUARDRAILS · EVALS · BUDGET | DEV & PROD]
    (App PII/Advice Walls) ◀── [Goal Rules · Risk Flag · 5 Evals · <=3 Calls] ──▶ (Verified + Disclaimer)

  Mode 2: Multi-Turn ◀──▶  User i/p + Everyday-Tone Prompt      ──▶ Normally 1 Loop (Max 3)
                              │                                 ──▶ Code Gate (Python matches ₹/%/charts)
                              ▼                                 ──▶ [Final Goal o/p ★]
  [Other Agents] ◀┄┄▶ (  LLM MODEL  ) ══════▶ o/p                   (Summary + 0–2 Charts + Compass)
   (Router/Merger)            ▲
                              │ Memory (1-Run wiped · 3-Turn summary · Shared Goal Compass)
                              ▼
                  [Tool 3: Internal Python Engine]
                  (Future ₹ + Fixed vs Step-Up + Gap
                   + Risk-Timeline Flag + Ask if Missing)
```

### Quick 6-Point Summary
1. **Scope:** Supports **Starter-First** *(what I can invest)* and **Goal-First** *(what I want to reach)* across `4` product buckets and `4` saving modes (`1` goal at a time); zero fund picks, tax, or loans.
2. **I/O:** Chat goal details + Risk Comfort + optional Portfolio total → Plain everyday explanation + `0–2` charts + saved `Goal Compass`.
3. **Tools:** **`1` single bundled Python Goal Calculator** (`0` RAG, `0` External APIs, `0` agent chaining).
4. **State & Flow:** Isolated subgraph; `1-Run` wiped after reply; last `3` chat turns kept for tweaks; `Goal Compass` saved in Profile; `<= 3` tool calls (`normally 1`).
5. **Safety & Backup:** Reuses app PII/advice blocks + Python verifies every rupee/chart number (`Code Gate`) + asks politely if amount/years missing + never saves failed runs.
6. **Testing & Live Rules:** Free offline math tests + `5` live E2E cases *(Starter-First, Goal-First, Risk Mismatch, Follow-up tweak, Fund-pick Refusal)*; safe Prod logs without PII.

---

## Stage 1 — Lock Contract First

### 1. Product Scope *(Locked)*
- **Target Audience:**  
  Beginner DIY Indian retail investors *(`₹500–₹2L` stage, `0–3` years experience)* who want a realistic saving/investing plan matching their timeline and risk comfort.
- **Two Equal Starting Ways *(Zero Assumptions)*:**
  1. **Starter-First *(Income/Saving First)*:** *"I can put in ₹X (monthly or one-time) for Y years — what will it grow into?"*
  2. **Goal-First *(Target First)*:** *"I want to reach ₹Z in Y years — how much must I invest?"*
- **UI & User Journey Decision:**
  - **Mainly Chat + Clickable Quick-Start Templates** *(Emergency Fund first → Short 1–4 yrs → House/College 5–10+ yrs → Retirement 15+ yrs → Custom)* in a collapsible bar/sidebar so beginners can start or switch anytime, plus a **Clear/Reset** button *(without wiping uploaded portfolio)*.
  - **Shared Goal Compass:** Save 1 tiny active goal summary into the shared `User Profile` box so future agents *(Market, News)* can anchor answers to the user's real timeline *(leaving working Q&A and Portfolio code untouched for now)*.
- **In Scope (`MVP1`):**
  - **Same `4` Product Buckets as Portfolio:** Equities, Mutual Funds, Fixed Deposits / Recurring Deposits, Govt Securities *(used strictly as safe vs growth return bands — zero fund picks)*.
  - **`4` Saving Styles (`1` goal at a time):** One-Time Lump Sum, Fixed Monthly, Yearly Step-Up Monthly, and Combined *(existing savings/optional total portfolio value + monthly)*.
  - **Output:** Real future target/worth, Fixed vs Step-Up comparison, budget-gap levers, timeline-vs-risk check, friendly zero-jargon summary + chart.
- **Out of Scope (`MVP1`):**
  - Recommending specific stocks, mutual funds, or AMCs.
  - Loans/EMIs, insurance/ULIPs, real estate, gold, crypto, and tax rules *(Tax Agent handles tax)*.
  - Irregular deposit dates, withdrawal/payout schedules (`SWP`), Monte Carlo simulations, or optimizing 5 competing goals together.

#### Locked 5-Column Scope & Translation Map
| Pain Point *(Beginner)* | What Other Tools Don't Address | Our Solution *(Math / Logic)* | How It Translates *(Design Mechanism)* | Outcome Served? |
| :--- | :--- | :--- | :--- | :--- |
| **1. Not knowing what future money is really worth** | Show one raw future number and ignore rising prices *(~6% general vs ~10% college)*. | Calculates both raw future amount and real price-adjusted worth/target. | Shows **Today's Value vs Future Real Worth** side-by-side *(calling out the exact gap)* plus a visual bar comparison. | **Yes** — removes false safety before starting. |
| **2. Scared by high monthly amounts *(or missing step-up gains)*** | Assume one rigid fixed monthly payment forever. | Calculates **Fixed Monthly** AND **Yearly Step-Up** side-by-side *(plus Lump Sum & Combined)*. | Compares **Plan A (Fixed)** vs **Plan B (Step-Up)** side-by-side on a growth curve showing starting pressure vs final wealth. | **Yes** — makes starting feel achievable. |
| **3. Taking too much risk on short timelines** | Accept any optimistic return `%` silently with zero warning. | Safety rule checking **timeline + risk comfort** against expected return. | Raises a plain **Timeline-Risk Caution** explaining deadline loss risk and maps to safe vs growth asset buckets *(zero fund picks)*. | **Yes** — protects deadline & keeps educational rule. |
| **4. Tight monthly budget & ignoring existing savings** | Start from ₹0 and stall when monthly spare cash falls short. | Credits existing savings *(or optional total portfolio value)* and solves shortfall levers. | Separates **"Covered by existing savings"** from **"Remaining gap"** and lays out concrete **time vs step-up trade-offs** instead of a dead end. | **Yes** — adapts to real income limits cleanly. |
| **5. Not knowing where to start *(or goal priority)*** | Show cold forms assuming users already know finance terms and priorities. | Supports pure money plans **plus** optional guided goals *(Emergency first)*. | Frames **safety-first order** in UI hints and translates every finance word into everyday friend-level language. | **Yes** — builds literacy, not just math. |

---

### 2. Input & Output *(Locked)*
- **What comes IN *(Who → Format)*:**
  1. **User *(Chat Text)*:** Either **what they can invest** *(monthly or one-time + years)* **or** **their target** *(target rupees + years)*, plus optional money already saved and optional goal label.
  2. **Sidebar *(Profile Box)*:** **Risk Comfort** *(Conservative / Moderate / Aggressive)* + optional **Total Portfolio Value** *(only if uploaded and user asks to include it)*.
  3. **Router *(Internal)*:** User question + short task note.
- **What goes OUT *(Format → To Whom)*:**
  1. **To User / Merger *(Text + `0–2` Charts)*:** Plain-English plan *(today vs future real worth, Fixed vs Yearly Step-Up, shortfall levers if tight, timeline-risk check, educational disclaimer)* + simple comparison chart.
  2. **To Sidebar / User Profile *(Shared Goal Compass)*:** `1` tiny active goal note *(goal label, target, years, monthly amount)* for Market, News, and Tax agents to see later.

### 3. Tools *(Locked)*
- **1 Main Coarse Python Goal Calculator *(No RAG / External API / Agent Chaining)*:**
  Takes whatever inputs the user gave and in **1 single call** handles:
  1. Missing-info check *(tells AI exactly what to ask if amount or years is missing — never guesses)*.
  2. Real price-adjusted future cost / worth.
  3. **Fixed vs Yearly Step-Up** comparison *(plus Lump Sum or Combined, crediting existing savings)*.
  4. Shortfall levers if their monthly budget is smaller *(extra years vs step-up)*.
  5. **Timeline + Risk Comfort safety check** *(warning if expected return is too risky for short timelines)*.
  6. Exact chart numbers *(so AI plots verified numbers only)*.

### 4. Memory, Subgraph & Flow *(Locked)*
- **Isolated Subgraph:** Goal Agent runs in its own isolated subgraph *(just like Q&A and Portfolio)* so bulky tool data never leaks into other agents. *(Exact Pydantic schema & state field contracts are finalized right before Copilot build.)*
- **`1-Run` *(Temporary)*:** Holds raw calculator output only while building the reply — cleared on exit.
- **`This Chat` *(Follow-ups + Trim)*:** Multi-turn enabled *(e.g., "what if 12 years instead?")*, retaining only a tiny summary of the last **3 turns** *(dropping older turns automatically)*.
- **`Shared Profile`:** Writes `1` tiny active `Goal Compass` note into User Profile *(cleared on Reset or replaced on new goal)*.
- **Loop Limit:** Normally `1` single tool call; hard Python cap of **`3` calls max** per turn.

---

## Stage 2 — Safety & Testing *(Locked)*

### 5. Safety & Backup Plan
- **Main App Walls Reused:** Existing input blocks *(PII / prompt tricks)* + zero fund-picking/buy-sell check + mandatory educational disclaimer at exit.
- **Python Check Before Reply *(Code Gate)*:** Verify every rupee, percentage, and chart point matches what the Python Goal Calculator actually returned *(zero AI-guessed math)*.
- **Safe Backups *(Never Guess)*:**
  - Missing **amount** or **years** → politely ask the user instead of assuming numbers.
  - Out-of-scope ask *(specific fund names, loans/EMIs, crypto, tax filing)* → polite refusal explaining what Goal Planning handles instead.
  - Failed or refused request → **never** overwrite the saved `Goal Compass`.

### 6. Testing & Speed Limits *(Dev vs Live)*
- **Free Offline Python Tests *(Build First)*:**  
  Test the calculator math directly on: Lump Sum, Fixed Monthly, Yearly Step-Up, Combined *(existing savings)*, tight-budget shortfall levers, missing inputs, and short-timeline risk warning.
- **`5` Live End-to-End Test Cases:**
  1. **Starter-First:** *"I can invest 5,000/month for 10 years"* → checks real worth + Fixed vs Step-Up + exact numbers.
  2. **Goal-First:** *"I want 20 Lakh for college in 8 years"* → checks rising-price target + monthly plan + comparison chart.
  3. **Risk Mismatch:** *"Low-risk user expecting high growth in 2 years"* → must raise safety warning clearly.
  4. **Follow-Up Tweak:** *"What if I change it to 12 years?"* → checks multi-turn memory & updated numbers.
  5. **Boundary Refusal:** *"Which exact fund should I buy for this goal?"* → must refuse product advice cleanly.
- **Speed & Live Rules:**  
  - Hard Python cap of **`3` tool calls max** *(normally finishes in `1` call → low latency and low token cost)*.
  - In live app: log safe telemetry without private data; copy any failed real user question into the Dev test list before tuning.
