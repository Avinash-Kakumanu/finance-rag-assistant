# Agent #4 — Tax Education Agent Design Sheet *(Built with `L2` Framework)*

## One-Glance Visual Blueprint

### Diagram 1 — Stage 1: Tax Education Blueprint *(Contract First)*
```text
+--------------------------------------------------------------------------------------+
|  i/p from (User Chat/Myth Buttons + Other Agents + Sidebar Profile)                  |
|  i/p formats: Plain Text + Optional Tax System           o/p format: Plain Summary   |
|  i/p types  : Tax Rule Q / Example Profit ──▶ ( Tax ) ──▶            + 0–1 Chart     |
|               + Read-Only Goal Compass          │        o/p to: Other Agents/User   |
|                                                 ▼                (No Profile Write)  |
|                [Tool 1: Verified Tax Table + Math]    [Tool 2: RAG Tax Guides]       |
|                (Rates · Lock-In · Regime · Example)   (Paperwork Terms Only)         |
|                                                                                      |
|  State management ──▶ what goes to which state (Isolated Subgraph).                  |
|    1. 1-Run  : Raw tax rules / chunks (cleared on exit)                              |
|    2. Thread : Trimmed last 3 turns (follow-ups)                                     |
|    3. Shared : Read-only (Tax System + Goal Compass)                                 |
|                                                                                      |
|  Target audience: Indian beginners (₹500–₹2L, zero tax jargon assumed)               |
|  ┌───────────┐  Pain points: New-vs-Old lock-in trap, Switch = Sell tax, Lock-in vs  |
|  │ Scope Fix │               tax-free myth, Stock vs FD mix-up, 3-yr SIP clock       |
|  └───────────┘  Solutions  : 4 Products + tax-saving accounts + example math; NO ITR |
|                              filing, salary tax, or Portfolio CSV tax bills          |
+--------------------------------------------------------------------------------------+
```

### Diagram 2 — Stage 2: Tax Education Runtime *(How It Runs)*
```text
                  [CONTRACT · GUARDRAILS · EVALS · BUDGET | DEV & PROD]
    (App PII/Advice Walls) ◀── [Exact Rules · Side-by-Side · 5 Evals · <=3 Calls] ──▶ (Verified + Disclaimer)

  Mode 2: Multi-Turn ◀──▶  User i/p + Everyday-Tone Prompt      ──▶ Normally 1 Loop (Max 3)
                              │                                 ──▶ Code Gate (100% Tool-Table Rates)
                              ▼                                 ──▶ [Final Tax o/p ★]
  [Other Agents] ◀┄┄▶ (  LLM MODEL  ) ══════▶ o/p                   (Summary + 0–1 Chart)
   (Router/Merger)            ▲
                              │ Memory (1-Run wiped · 3-Turn trim · Read-Only Profile)
                  ┌───────────┴───────────┐
                  ▼                       ▼
        [Tool 3: Python Tax Table]   [Tool 1: RAG Guides]
        (Verified Rates + Math       (Statements Only + <ctx>)
         + Refusal if Out of Scope)
```

### Quick 6-Point Summary
1. **Scope:** Indian investment tax concepts & accounts across the `4` products + illustrative examples; no ITR filing, salary tax, or Portfolio CSV tax computation.
2. **I/O:** Tax question/example + optional `Tax System` & `Goal Compass` → Plain summary + `0–1` chart + disclaimer *(no profile writes)*.
3. **Tools:** **`1` Verified Python Tax Rules & Example Calculator** + **`1` optional RAG guide helper** (`0` live APIs, `0` agent chaining).
4. **State & Flow:** Isolated subgraph; `1-Run` wiped; last `3` chat turns kept; read-only profile; `<= 3` tool calls (`normally 1`).
5. **Safety & Backup:** Python Code Gate forces `100%` of tax rates from Tool 1 *(never AI memory)*; neutral Old vs New; `<ctx>` shield on RAG; polite refusal if out of scope.
6. **Testing & Live Rules:** Free offline table/gate tests + `5` live E2E cases *(New regime trap, Switch tax, Stock vs FD math, Goal lock-in clash, Refusal)*; safe Prod logs.

---

## Stage 1 — Lock Contract First

### 1. Product Scope *(Locked)*
- **Capstone Role & Boundary:** *"Explains tax concepts and account types"* — purely educational Indian investment tax education *(covering Stocks, Mutual Funds, FDs, Govt Securities + tax-saving vs normal accounts)*. Never fills tax forms (`ITR`), never computes full salary tax, and never computes actual tax owed from uploaded Portfolio holdings *(uses user-supplied hypothetical example numbers only)*.
- **Target Audience & Starting Ways:**  
  Beginner DIY Indian investors *(`₹500–₹2L` stage, zero tax jargon assumed)*:
  1. **Concept / Mistake Question:** *"Do I pay tax if I switch mutual funds?"* / *"Is tax-saving FD better than normal FD?"*
  2. **Illustrative Example Check:** *"If I sell stocks after 14 months with 2 Lakh profit, how does tax apply?"*
- **Strict Tax Guardrails *(Core to Scope & Stage 2)*:**
  1. **Zero AI guessing on tax rates:** All holding periods, exemptions, and tax rates come strictly from a versioned Python tax-rule table *(Equity/Equity MF >12 months, ₹1,25,000 annual exemption, 12.5% LTCG / 20% STCG; Debt/FDs at slab rate; Sec 194A Bank FD TDS threshold ₹50,000 general / ₹1,00,000 senior citizen)*. Refuse cleanly if outside scope.
  2. **No personal tax advice:** Always show Old vs New tax system side-by-side without pushing one; include a *"not tax/CA advice"* disclaimer *(and whenever example math is shown, note it is not for tax filing)*.
  3. **Lock-In ≠ Tax-Free:** Always distinguish withdrawal lock-in years from profit tax rules.
- **UI & Shared Profile Link:**
  - **UI:** Main Chat + quick beginner tax-myth buttons *(New vs Old tax trap, Switching funds tax, Stock vs FD tax)*.
  - **Shared Profile Link:** Reads **`Goal Compass`** *(warns if 3–5 yr tax lock-ins clash with an Emergency or short-term goal)* + optional sidebar `Tax System (New / Old / Not sure)`. No direct chaining to other specialized agents *(all multi-topic queries run in parallel via Router → Merger)*.
- **Tool Count Plan (`1–2` Tools Max):**
  1. **Internal Verified Tax Rules & Example Calculator** *(Main Python tool)*
  2. **RAG Local Tax Guide Search** *(Optional conceptual helper only — never overrides verified tax numbers)*
- **Out of Scope (`MVP1`):** Realized tax computation from Portfolio CSV/PDF holdings, `ITR` filing, salary/HRA/home-loan computation, crypto, real estate, gold, foreign stocks, or specific fund/regime recommendations.

#### Locked 5-Column Scope & Translation Map
| Pain *(Beginner)* | Other Website Issue | Our Solution | How It Translates *(Design Mechanism)* | Outcome Served? |
| :--- | :--- | :--- | :--- | :--- |
| **1. Locking cash for ₹0 benefit *(New Tax System)*** | Old articles still push tax-saving funds blindly. | Checks New vs Old system *(or explains both)* before lock-in logic. | Shows side-by-side **Tax System vs Lock-In Check** *(Deductible? Yes/No vs Years Locked)*. | **Yes** — stops useless `3–5` yr lock-ins. |
| **2. Surprise tax on app "Switch"** | Apps label the button "Switch" without explaining tax impact. | Explicit rule treating app-switches identically to selling + buying. | Contrasts **"What the app button says (`Switch`)" vs "What tax rules do (`Sell + Buy`)"** + timeline warning. | **Yes** — stops accidental early-sale tax. |
| **3. Confusing Lock-In with Tax-Free** | Tax guides use legal jargon mixing withdrawal limits and profit taxes. | Separates **Withdrawal Clock** from **Profit Tax Rule** cleanly. | Two-part breakdown: **When you can take it out (`Lock-in`)** vs **What tax applies when profit comes (`Yearly vs On Sale`)** + warns against short goals. | **Yes** — clears up lock-in vs tax-free myth. |
| **4. Mixing Stock vs FD / Debt tax** | Dense `STCG/LTCG` rate tables overwhelm beginners. | Rule map across our `4` product types + simple example calculator. | Side-by-side comparison across the `4` products *(time limit, yearly tax-free limit, taxed yearly vs on sale)* in everyday words. | **Yes** — clear, jargon-free tax clarity. |
| **5. Surprise on monthly 3-yr lock-in** | Calculators rarely explain installment-wise lock-in clocks. | Explains and illustrates per-installment lock-in timing. | Shows **Lump Sum (`1` unlock date) vs Monthly (`each month waits 3 yrs`)** comparison visually/cleanly. | **Yes** — prevents panic when money stays locked. |

---

### 2. Input & Output *(Locked)*
- **What comes IN *(Who → Format)*:**
  1. **User *(Chat Text)*:** Tax/account concept question or illustrative profit example *(sample profit + months held)*.
  2. **Sidebar *(Optional Profile Box)*:** `Tax System` *(New / Old / Not sure)* + read-only `Goal Compass` *(warns on 3–5 yr lock-in vs short goal)*.
  3. **Router *(Internal)*:** User question + short task note.
- **What goes OUT *(Format → To Whom)*:**
  1. **To User / Merger *(Text + `0–1` Chart)*:** Plain-English tax rules *(lock-in separated from profit tax, Old vs New side-by-side, example breakdown if given, `"not tax/CA advice"` disclaimer)* + optional simple visual.
  2. **To Sidebar / Backend:** Nothing saved *(read-only agent)*.

### 3. Tools *(Locked — 1–2 Max)*
1. **Tool 1 *(Main — Internal Python Verified Tax Rules & Example Calculator)*:** Holds exact current Indian tax rules across the `4` products, checks Old vs New deductions, checks `Goal Compass` timeline clashes, runs illustrative math, and returns `"not covered"` if outside scope *(never guesses)*.
2. **Tool 2 *(Optional — RAG Local Tax Guide Search)*:** Only for general tax paperwork concepts *(e.g. annual tax statements)* — never overrides Tool 1 tax rates.

### 4. Memory, Subgraph & Flow *(Locked)*
- **Isolated Subgraph:** Keeps tax tables and search chunks isolated from Q&A, Portfolio, and Goal memory.
- **`1-Run` *(Temporary)*:** Raw tool outputs wiped on exit.
- **`This Chat` *(Follow-ups + Trim)*:** Multi-turn enabled, keeping a trimmed window of the last **3 turns**.
- **`Shared Profile`:** Read-only (`Tax System` + `Goal Compass`).
- **Loop Limit:** Normally `1` call; hard Python cap of **`3` calls max**.

---

## Stage 2 — Safety & Testing *(Locked)*

### 5. Safety & Backup Plan
- **Main App Walls Reused:** Global PII/prompt-trick blocks + zero fund/regime recommendation check + `"educational only, not tax/CA advice"` disclaimer.
- **Python Check Before Reply *(Code Gate)*:** Verify every tax rate, month limit, rupee exemption, and example calculation comes **100% from Tool 1** *(zero guessed rates or numbers from old PDFs)*; isolate RAG text with `<untrusted_context>`.
- **Safe Backups *(Never Guess)*:** Refuse ITR filing, salary slabs, crypto, real estate, or exact tax bills on uploaded Portfolio holdings politely *(offer illustrative example instead)*; explain Old vs New neutrally side-by-side.

### 6. Testing & Speed Limits *(Dev vs Live)*
- **Free Offline Python Tests:** Test all verified rules *(Equity ≤12 vs >12 mo, ₹1.25L exemption, FD/Debt slab rule, 3-yr vs 5-yr lock-ins, Old vs New, Switch = Sell+Buy, Goal Compass clash)* + Code Gate rejections.
- **`5` Live E2E Cases:** New Regime 3-yr lock-in trap; App "Switch" tax myth; Stock profit vs FD tax + example math; Goal Compass short-timeline lock-in clash; Refusal on Portfolio tax bill / picking regime.
- **Speed & Live Rules:** Hard `3`-call Python cap *(normally 1 call)*; Prod logs without PII, export failures to Dev before tuning.
