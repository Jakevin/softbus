(function () {
  "use strict";

  const S = window.SoftBusSolver;
  const REL_COLORS = {
    conflicting: "#D55E00",
    equivalent: "#009E73",
    including: "#0072B2",
  };
  const CQA_COLORS = {
    YES: "#009E73",
    NO: "#D55E00",
    COND: "#0072B2",
    NA: "#CC79A7",
  };

  const I18N = {
    zh: {
      pageTitle: "SoftBus 互動展示頁 — 可插拔知識卡匣與軟能量驗證",
      eyebrow: "純靜態互動展示 · 零伺服器瀏覽器端即時求解",
      heroTitle: "SoftBus：解耦語意翻譯、可插拔相容性卡匣與軟能量驗證",
      heroSub:
        "即時重播真實 <strong>MDCR</strong>（20 張獎學金卡匣、517 組情境）、<strong>Gate 4A</strong> 反事實散文改寫、<strong>Gate 5 INTACT</strong> 等參數共享消融，以及 <strong>ConditionalQA</strong>（59 個零重疊 URL），並於瀏覽器內建精確分支定界軟能量求解器。",
      affiliation: "國立臺北科技大學 工業工程與管理系（台北，台灣）",
      venueBadge: "互動預印本 Demo",
      kpi1Lbl: "FP16 卡匣權重頭 · PyTorch + MLX",
      kpi2Lbl: "對比 27B-8bit Direct n=60 · 17.0× 快於 1.7B Think",
      kpi3Lbl: "MDCR n=517 嵌套 CV q1 / q2 · 0.500 F1",
      kpi4Lbl: "CQA 59 未見網址 · +0.202 vs. LoRA",
      btnColab: "Open in Colab（免費 T4 · 上傳規格書／PDF）",
      btnGithub: "GitHub（程式碼 + 7.76 MB FP16 權重）",
      btnPaper: "Zenodo 預印本 (DOI)",
      tab1: "1. MDCR 可插拔卡匣實驗室",
      tab2: "2. ConditionalQA 未見網址驗證",
      tab3: "3. 基準數據、INTACT 消融與卡匣清單",
      loading:
        "正在載入 <code>data/demo_bundle.json</code>（20 張 MDCR 文件、20 組真實情境、10 筆散文改寫、24 題 ConditionalQA、6 個已匯出 FP16 卡匣）…",
      loadErr: (msg) =>
        `無法載入 <code>data/demo_bundle.json</code>（${msg}）。請在 <code>demo/</code> 目錄執行 <code>python3 -m http.server 8765</code>。`,
      filterAll: "全部 (20)",
      filterN10: "27B Think n=10 (10)",
      filterGpa: "GPA 數值比較",
      filterConflict: "衝突／救援",
      scenarioLbl: "情境：",
      profileLbl: "使用者原始描述",
      rackTitle: "熱插拔卡匣槽（Organ 2 · 零權重修改）",
      rackDesc: "點擊任一張獎學金卡匣即可即時插拔，並於瀏覽器內重跑精確分支定界軟能量求解。",
      hotPlugBtn: "+ 熱插新文件",
      resetBtn: "重置情境",
      verdictTitle: "即時決策對比（瀏覽器精確求解 vs. 實測基線）",
      verdictDesc: "並排比較 SoftBus 軟能量核心、脆弱硬式 SAT（Logic-LM 風格）、無關係基線（SQLite 代理），以及實測 27B-8bit 模型結果。",
      organ3Title: "Organ 3：軟能量核心與跨文件關係圖",
      organ3Desc: "調整關係懲罰係數 &lambda;<sub>r</sub>、可行能量門檻 &tau;<sub>E</sub>、關係卡匣來源與 GPA 數值比較工具。",
      calibLbl: "Organ 1 Soft-IR 校準",
      cal1Opt: "Cal1（均等權重，4-fold OOF）",
      cal2Opt: "Cal2（False 加權 2.5×，OOF）",
      relSrcLbl: "Organ 2 關係來源",
      relEnsNum: "Ens 3-Way + 數值工具（OOF）",
      relEns: "Ens 3-Way（不含數值工具，OOF）",
      relOracle: "Oracle 標準答案關係",
      relNone: "無關係（SQLite 消融）",
      lamLbl: "關係懲罰 &lambda;<sub>r</sub>",
      tauLbl: "能量門檻 &tau;<sub>E</sub>",
      legConflict: "conflicting（衝突）",
      legEquiv: "equivalent（等價）",
      legIncl: "including（蘊含 b ⇒ a）",
      legNum: "GPA 數值工具覆寫",
      legViol: "紅色虛線＝最小能量解中違規邊",
      subsetTitle: "子集最小能量明細（E*(S) vs. &tau;<sub>E</sub>）",
      subsetDesc: "列出已插卡匣之每個非空子集 S 的精確分支定界最小能量。",
      thSubset: "子集 S",
      thStatus: "狀態",
      thViol: "違規／翻轉",
      organ1Title: "Organ 1：校準 Soft-IR 匯流排與極性翻轉模擬",
      organ1Desc: "來自凍結 Qwen3-1.7B 單次前向的真實校準 <code>P(F, T, U)</code> 機率。點擊 <strong>翻轉 T&harr;F</strong> 可即時注入翻譯錯誤。",
      clearFlipsBtn: "清除翻轉",
      mutTitle: "Gate 4A 反事實散文改寫熱插拔測試（10 筆未見句型）",
      mutDesc: "僅重編碼單句改寫（<strong>15.2 ms/句</strong>，零權重修改）。誠實結果：<strong>6/10 精確命中、9/10 觸發翻轉</strong>（GPA 3.0&rarr;3.8 由數值工具修正；其餘 4 筆失誤完整揭露）。",
      cqaAll: "全部 (24)",
      antiShortcutLbl: "僅顯示防捷徑子集（n=153）",
      cqaCtxOn: "Plane A：階層上下文 ON",
      cqaCtxOff: "Plane A：僅原始條款",
      cqaSelectLbl: "未見驗證題：",
      cqaClauseTitle: "Plane A + Plane B Top-10 條款（1.03 MB AtomicClauseHead）",
      cqaClauseDesc: "為條款補上 <code>[title &gt; h1 &gt; h2 &gt; h3] prev_p &mdash; raw</code> 階層上下文後，Hybrid-Ctx top-24 但書召回率提升 <strong>+21.0 pp</strong>（43.8%&rarr;64.8%）；Plane B 池內 Top-10 但書召回達 <strong>80.6%</strong>。",
      cqaVerdictTitle: "四分類決策對比（59 個零重疊網址）",
      cqaVerdictDesc: "與 436 個訓練網頁完全無 URL 重疊。機率來自已匯出之 <code>CqaSharedHead</code> 實測集成。",
      cqaCallout:
        "<strong>防捷徑與原始準確率誠實揭露：</strong>在全部 157 題決策題上，<strong>CQA-Shared (no_meta bal)</strong> 將 Macro-F1 由 <code>0.382</code>（Direct）提升至 <code>0.486</code>，且延遲快 <strong>3.5&times;</strong>（286 ms vs. 989 ms）；原始準確率在統計上打平（49.0% vs. 51.6%，<em>p</em> = 0.678），原因是 Direct 偏向多數類 <code>YES</code>（<code>COND</code> 召回為 0.00）。排除 4 題句首疑問詞 <code>NA</code> 後剩餘 <strong>n=153</strong>（尚餘 10 題 <code>NA</code>，含 3 題非句首 wh 子句 <code>NA</code>），Macro-F1 領先仍維持 +0.104 至 +0.122；但若訓練時也排除句首 wh-<code>NA</code>，<code>NA</code> 召回將從 0.50 降至 0.20。",
      paretoTitle: "Pareto 前緣：準確率 vs. 延遲（MDCR）",
      paretoDesc: "滑鼠移過資料點可檢視記憶體、延遲與 Macro-F1（對數時間軸）。",
      paretoN60: "n=60 分層子集",
      paretoN10: "n=10 對比 27B Think",
      intactTitle: "Gate 5 INTACT 等參數共享消融（僅用 0.6B，84 次訓練）",
      intactDesc: "嚴格 4-fold 文件隔離 × 3 隨機種子，查詢期零 1.7B 呼叫。凍結嵌入下 stop-gradient 反而傷效能；雙頭共享克服先驗落差。",
      table1Title: "完整 MDCR 基準表（n=517 情境，1,551 題）",
      table1Desc: "括號內為 Macro-F1，方括號為 Bootstrap 95% 信賴區間（R = 10,000）。所有 SoftBus 頭皆嚴格 4-fold 文件隔離 OOF。",
      thMethod: "方法",
      manifestTitle: "已匯出 FP16 卡匣權重清單（<code>cartridges/manifest.json</code>）",
      manifestDesc: "直接由訓練完成之 MLX 模組匯出為 <code>.safetensors</code>，全數通過 SHA-256 校驗與重載驗證。",
      thFile: "檔案",
      thRole: "功能與基準",
      thParams: "參數量",
      thSize: "FP16 大小",
      thBackbone: "凍結骨幹",
      limTitle: "研究限制與負面結果（誠實揭露）",
      footer:
        "SoftBus 純靜態互動展示頁 · 零伺服器純前端架構 · 數據全數對齊凍結之 <code>paper/exact_stats.json</code> · 支援 Cloudflare Pages / GitHub Pages 永久託管",
      // Dynamic tokens
      scenMeta: (idx, nDocs) => `(情境 #${idx} · 原始 ${nDocs} 份文件)`,
      hotPlugged: "熱插新增",
      plugged: "已插入",
      unplugged: "已拔除",
      clickToggleDoc: (di) => `點擊插拔 doc${di}`,
      flipBadge: (n) => `已注入 ${n} 次極性翻轉`,
      hotSwapMod: "已進行熱插拔變更",
      goldTitle: "標準答案（未修改）",
      goldOrig: "原情境",
      goldTarget: "目標",
      origDocsMeta: (n) => `${n} 份原始文件`,
      softBusTitle: "SoftBus（瀏覽器即時）",
      hardSatTitle: "硬式 SAT（Logic-LM）",
      hardSatBadge: "二元",
      hardSatMeta: "Argmax T/F + 硬傳播",
      noRelsTitle: "無關係（SQLite 代理）",
      noRelsBadge: "0 條邊",
      noRelsMeta: "忽略語意衝突",
      d27Meta: "非思考模式，27 GB 記憶體",
      t27Trunc: "截斷",
      t27TokCap: (t) => `觸及 ${t} tok 上限`,
      t27Tok: (t) => `${t} tok`,
      feasible: "可行",
      infeasible: "不可行",
      relViol: (n) => `${n} 條關係違規`,
      unaryFlip: (n) => `${n} 個一元翻轉`,
      clean: "無違規",
      goldLbl: (v) => `答案: ${v}`,
      errVsGold: "與答案不符",
      flippedTag: "已翻轉",
      flipBtn: "翻轉 T↔F",
      undoFlipBtn: "復原翻轉",
      noEdges: "目前設定下無跨文件關係邊。",
      mutExact: "精確命中",
      mutMiss: "未命中（誠實揭露）",
      mutFlipped: "關係已翻轉",
      mutNoFlip: "未翻轉",
      mutGpaTool: "GPA 數值工具觸發",
      mutExpected: "預期關係：",
      mutOrig: "原始條款",
      mutMutated: "改寫條款（15.2 ms 重編碼）",
      mutAnchor: "對照條件（另一份文件）",
      mutBiEnc: "僅 Bi-Enc（Gate 3C）：",
      mutDual: "Dual-View + 數值工具（Gate 4A）：",
      cqaNoItems: "無符合篩選條件的題目。",
      cqaIn153: "納入防捷徑 n=153",
      cqaExcl153: "句首 wh-NA（n=153 已排除）",
      cqaScen: "情境：",
      cqaQues: "問題：",
      cqaCtxBadge: "階層上下文",
      cqaRawBadge: "僅原文",
      cqaGoldLabel: "標準答案",
      cqaDirectSub: "989 ms/題 · 驗證集 COND 召回 = 0.00",
      totalCartFmt: (n, mb) => `${n} 個檔案 · 合計 ${mb} MB FP16`,
      xAxisLat: "每組情境平均延遲（對數尺度）",
      yAxisN10: "三題全對數 (/10)",
      yAxisN60: "MDCR q2 精確命中率 (%)",
      faster326: "快 326×",
      ttLat: "延遲",
      ttMem: "記憶體",
      intactLeg1: "q1 精確（Shared 2H）",
      intactLeg2: "q2 精確（Shared 2H）",
      cartRoles: {
        "mdcr_bienc_fp16.safetensors": ["Plane B 跨文件關係驗證器（0.6B 雙編碼）", "MDCR（20 份文件、517 組情境）"],
        "mdcr_dualview_fp16.safetensors": ["Plane B 雙視角關係驗證器（凍結 Cross-1.7B + Bi-0.6B）", "MDCR（20 份文件、517 組情境）"],
        "mdcr_intact_shared2h_fp16.safetensors": ["同構雙頭共享算子（local + goal，零 1.7B 呼叫）", "MDCR（20 份文件、517 組情境，僅 0.6B）"],
        "cqa_atomic_clause_head_fp16.safetensors": ["Plane B 原子條款驗證器（p_ev, p_cond 重排）", "ConditionalQA（436 訓練 URL → 59 未見 URL）"],
        "cqa_shared_head_unwt_fp16.safetensors": ["共享骨幹四分類頭（均等權重 + Plane B 特徵）", "ConditionalQA（59 未見 URL，n=157／防捷徑 n=153）"],
        "cqa_shared_head_nometa_bal_fp16.safetensors": ["共享骨幹四分類頭（類別平衡，無 meta 特徵）", "ConditionalQA（59 未見 URL，n=157／防捷徑 n=153）"],
      },
      limitations: [
        { title: "q0 Macro-F1 權衡", text: "嵌套 4-fold CV 將 n=60 的 q0 Macro-F1 從 0.434 拉升至 0.607（n=517 為 0.591），仍因否定句 F→T 誤讀落後 27B Direct（0.744）。" },
        { title: "Cross-1.7B 離線編譯成本", text: "線上查詢僅 962 ms（n=60 快 27B Direct 13.8×），離線 h_cross 萃取需 83.62 ms/有向對（20 份文件一次 702.4 s；單張新 6 條款文件 123.4 s；Bi-Enc 僅 15.2 ms/句）。" },
        { title: "散文改寫失誤（4/10）", text: "6/10 精確命中（9/10 觸發翻轉）。數值比較器僅涵蓋 GPA 下限門檻；CS→Fine Arts 在 Bi-Enc 答對但 Dual-View 未命中。" },
        { title: "ConditionalQA 獨立條款邊界", text: "Organ 1 改用問句結果 Y/N/U 後 COND 召回達 0.588（融合 0.647，M-F1 0.437），但需多條款例外互動的 NO 仍須聯合交叉注意力（0.14 vs. 0.50）。" },
        { title: "ConditionalQA 原始準確率與 NA 線索", text: "CQA-Shared 勝過同監督 LoRA（+0.202 F1，p=0.040）且拉升對 Direct 的 F1（0.382→0.486），原始準確率統計打平（p=0.550）；n=153 仍含 3 題非句首 wh 子句 NA。" },
        { title: "零樣本失效與 n=10 案例", text: "零樣本 Cross-1.7B（Conflict-F1=0.014）與零樣本四分類 Soft-IR（COND 0.00）無法運作；n=10 27B Think（3/10 截斷）僅作為有界預算案例研究。" },
      ],
    },
    en: {
      pageTitle: "SoftBus Interactive Demo — Pluggable Cartridges & Soft-Energy Verification",
      eyebrow: "Static Interactive Artifact · Zero-Server Client-Side Solver",
      heroTitle: "SoftBus: Decoupling Semantic Translation, Pluggable Compatibility Cartridges, and Soft-Energy Verification",
      heroSub:
        "Live browser replay of real <strong>MDCR</strong> (20 scholarship cartridges, 517 scenarios), <strong>Gate 4A</strong> counterfactual prose mutations, <strong>Gate 5 INTACT</strong> sharing controls, and <strong>ConditionalQA</strong> (59 unseen URLs) — with client-side branch-and-bound Soft Energy solving.",
      affiliation: "Department of Industrial Engineering and Management, National Taipei University of Technology, Taipei, Taiwan",
      venueBadge: "Interactive Preprint Demo",
      kpi1Lbl: "FP16 Cartridge Heads · PyTorch + MLX",
      kpi2Lbl: "vs. 27B-8bit Direct n=60 · 17.0× vs. 1.7B Think",
      kpi3Lbl: "MDCR n=517 Nested CV q1 / q2 · 0.500 F1",
      kpi4Lbl: "CQA 59 Unseen URLs · +0.202 vs. LoRA",
      btnColab: "Open in Colab (Free T4 · Upload Spec/PDF)",
      btnGithub: "GitHub (Code + 7.76 MB FP16 Weights)",
      btnPaper: "Zenodo Preprint (DOI)",
      tab1: "1. MDCR Pluggable Cartridge Lab",
      tab2: "2. ConditionalQA Unseen-URL Verifier",
      tab3: "3. Benchmarks, INTACT Control & Cartridges",
      loading:
        "Loading <code>data/demo_bundle.json</code> (20 MDCR docs, 20 real scenarios, 10 prose mutations, 24 ConditionalQA items, 6 exported FP16 cartridges)…",
      loadErr: (msg) =>
        `Failed to load <code>data/demo_bundle.json</code> (${msg}). Run <code>python3 -m http.server 8765</code> inside <code>demo/</code>.`,
      filterAll: "All (20)",
      filterN10: "27B Think n=10 (10)",
      filterGpa: "GPA Numeric",
      filterConflict: "Conflict / Rescue",
      scenarioLbl: "Scenario:",
      profileLbl: "User Prose Profile",
      rackTitle: "Hot-Swap Cartridge Rack (Organ 2 · Zero Weight Edits)",
      rackDesc: "Click any scholarship cartridge to plug/unplug it live and re-run exact branch-and-bound Soft Energy solving in your browser.",
      hotPlugBtn: "+ Hot-Plug Doc",
      resetBtn: "Reset Scenario",
      verdictTitle: "Live Decision Comparison (Client-Side Exact Solver vs. Real Baselines)",
      verdictDesc: "Compare SoftBus Soft-Energy against brittle Hard SAT (Logic-LM style), No-Rels (SQLite proxy), and measured 27B-8bit model outputs when available.",
      organ3Title: "Organ 3: Soft-Energy Core & Relation Graph",
      organ3Desc: "Adjust relation penalty &lambda;<sub>r</sub>, feasibility threshold &tau;<sub>E</sub>, relation cartridge source, and numeric GPA comparator.",
      calibLbl: "Organ 1 Soft-IR Calibration",
      cal1Opt: "Cal1 (uniform, 4-fold OOF)",
      cal2Opt: "Cal2 (false-weighted 2.5×, OOF)",
      relSrcLbl: "Organ 2 Relation Source",
      relEnsNum: "Ens 3-Way + Num Tool (OOF)",
      relEns: "Ens 3-Way (no Num Tool, OOF)",
      relOracle: "Oracle Gold Relations",
      relNone: "No Relations (SQLite ablation)",
      lamLbl: "Relation Penalty &lambda;<sub>r</sub>",
      tauLbl: "Energy Threshold &tau;<sub>E</sub>",
      legConflict: "conflicting",
      legEquiv: "equivalent",
      legIncl: "including (b ⇒ a)",
      legNum: "GPA numeric override",
      legViol: "Dashed red = violated in min-E assignment",
      subsetTitle: "Subset Minimum-Energy Breakdown (E*(S) vs. &tau;<sub>E</sub>)",
      subsetDesc: "Every non-empty subset S of plugged scholarship cartridges solved exactly via branch-and-bound.",
      thSubset: "Subset S",
      thStatus: "Status",
      thViol: "Violated / Flipped",
      organ1Title: "Organ 1: Calibrated Soft-IR Bus & Flip Simulator",
      organ1Desc: "Real calibrated single-forward <code>P(F, T, U)</code> probabilities from frozen Qwen3-1.7B. Click <strong>Flip T&harr;F</strong> to inject a translator error live.",
      clearFlipsBtn: "Clear Flips",
      mutTitle: "Gate 4A Counterfactual Prose-Mutation Plug-Test (10 Real Unseen Edits)",
      mutDesc: "Single-sentence prose edits re-encoded in <strong>15.2 ms/clause</strong> with zero weight changes. Honest result: <strong>6/10 exact match, 9/10 flipped</strong> (GPA 3.0&rarr;3.8 fixed by deterministic numeric tool; 4 misses disclosed).",
      cqaAll: "All (24)",
      antiShortcutLbl: "Anti-Shortcut only (n=153 slice)",
      cqaCtxOn: "Plane A: Contextualized ON",
      cqaCtxOff: "Plane A: Raw Clause ONLY",
      cqaSelectLbl: "Unseen Dev Item:",
      cqaClauseTitle: "Plane A + Plane B Top-10 Clauses (1.03 MB AtomicClauseHead)",
      cqaClauseDesc: "Contextualizing clauses with <code>[title &gt; h1 &gt; h2 &gt; h3] prev_p &mdash; raw</code> lifts Hybrid-Ctx top-24 condition recall by <strong>+21.0 pp</strong> (43.8%&rarr;64.8%); Plane B reranks Top-10 conditions to <strong>80.6%</strong> within pool.",
      cqaVerdictTitle: "4-Way Decision Comparison (59 Unseen URLs)",
      cqaVerdictDesc: "Zero URL overlap with the 436 training pages. Real probabilities from exported FP16-class <code>CqaSharedHead</code> ensembles.",
      cqaCallout:
        "<strong>Honest Anti-Shortcut &amp; Accuracy Disclosure:</strong> On all 157 decision items, <strong>CQA-Shared (no_meta bal)</strong> lifts Macro-F1 from <code>0.382</code> (Direct) to <code>0.486</code> at <strong>3.5&times; lower latency</strong> (286 ms vs. 989 ms), while raw accuracy ties statistically (49.0% vs. 51.6%, <em>p</em> = 0.678) because Direct over-predicts majority <code>YES</code> (<code>COND</code> recall = 0.00). Excluding the 4 leading wh-word <code>NA</code> items leaves <strong>n=153</strong> (10 <code>NA</code> remaining, including 3 non-leading wh-clause <code>NA</code> items); Macro-F1 lead holds (+0.104 to +0.122), while training without leading wh-word <code>NA</code> drops <code>NA</code> recall from 0.50 to 0.20.",
      paretoTitle: "Pareto Frontier: Accuracy vs. Latency (MDCR)",
      paretoDesc: "Hover points for exact memory, latency, and Macro-F1. Log-scale latency axis.",
      paretoN60: "n=60 Stratified",
      paretoN10: "n=10 vs. 27B Think",
      intactTitle: "Gate 5 INTACT Sharing Control (0.6B Only, 84 Runs)",
      intactDesc: "Strict 4-fold doc-OOF × 3 seeds. Zero 1.7B calls at query time. Stop-gradient hurts frozen embeddings; 2 heads solve prior mismatch.",
      table1Title: "Full MDCR Benchmark (n=517 Scenarios, 1,551 Questions)",
      table1Desc: "Bootstrap 95% CIs (R = 10,000) and Macro-F1 in parentheses. All SoftBus heads strictly 4-fold document-disjoint out-of-fold.",
      thMethod: "Method",
      manifestTitle: "Exported FP16 Cartridge Artifacts (<code>cartridges/manifest.json</code>)",
      manifestDesc: "Real <code>.safetensors</code> checkpoints exported directly from trained MLX heads, SHA-256 verified and reload-tested.",
      thFile: "File",
      thRole: "Role & Benchmark",
      thParams: "Params",
      thSize: "FP16 Size",
      thBackbone: "Frozen Backbone",
      limTitle: "Honest Limitations & Negative Results",
      footer:
        "SoftBus Interactive Static Artifact · Pure HTML/CSS/JS (Zero Server Required) · All numbers match frozen <code>paper/exact_stats.json</code> · Ready for Cloudflare Pages / GitHub Pages",
      scenMeta: (idx, nDocs) => `(Scenario #${idx} · ${nDocs} original docs)`,
      hotPlugged: "HOT-PLUGGED",
      plugged: "PLUGGED",
      unplugged: "UNPLUGGED",
      clickToggleDoc: (di) => `Click to toggle doc${di}`,
      flipBadge: (n) => `${n} polarity flip${n > 1 ? "s" : ""} injected`,
      hotSwapMod: "Hot-swap modified",
      goldTitle: "Gold (Unmodified)",
      goldOrig: "orig",
      goldTarget: "target",
      origDocsMeta: (n) => `${n} original docs`,
      softBusTitle: "SoftBus (Live JS)",
      hardSatTitle: "Hard SAT (Logic-LM)",
      hardSatBadge: "binary",
      hardSatMeta: "Argmax T/F + hard prop.",
      noRelsTitle: "No-Rels (SQLite)",
      noRelsBadge: "0 edges",
      noRelsMeta: "Drops semantic conflicts",
      d27Meta: "Non-think, 27 GB RAM",
      t27Trunc: "TRUNC",
      t27TokCap: (t) => `${t} tok cap hit`,
      t27Tok: (t) => `${t} tok`,
      feasible: "FEASIBLE",
      infeasible: "INFEASIBLE",
      relViol: (n) => `${n} rel viol.`,
      unaryFlip: (n) => `${n} unary flip`,
      clean: "clean",
      goldLbl: (v) => `Gold: ${v}`,
      errVsGold: "err vs gold",
      flippedTag: "FLIPPED",
      flipBtn: "Flip T↔F",
      undoFlipBtn: "Undo Flip",
      noEdges: "No active cross-document edges at current source setting.",
      mutExact: "EXACT MATCH",
      mutMiss: "MISS (disclosed)",
      mutFlipped: "Relation Flipped",
      mutNoFlip: "No Flip",
      mutGpaTool: "Numeric GPA Tool Fired",
      mutExpected: "Expected:",
      mutOrig: "Original Clause",
      mutMutated: "Mutated Clause (15.2 ms re-encode)",
      mutAnchor: "Anchor Requirement (Other Doc)",
      mutBiEnc: "Bi-Enc only (Gate 3C):",
      mutDual: "Dual-View + Numeric Tool (Gate 4A):",
      cqaNoItems: "No items match this filter.",
      cqaIn153: "in anti-shortcut n=153",
      cqaExcl153: "leading wh-NA (excluded in n=153)",
      cqaScen: "Scenario:",
      cqaQues: "Question:",
      cqaCtxBadge: "Contextualized",
      cqaRawBadge: "Raw Only",
      cqaGoldLabel: "Gold Label",
      cqaDirectSub: "989 ms/item · COND recall = 0.00 across dev",
      totalCartFmt: (n, mb) => `${n} files · ${mb} MB FP16 total`,
      xAxisLat: "Mean Latency per Scenario (log scale)",
      yAxisN10: "All-3 Exact Match (/10)",
      yAxisN60: "MDCR q2 Exact Match (%)",
      faster326: "326× faster",
      ttLat: "Latency",
      ttMem: "Mem",
      intactLeg1: "q1 exact (Shared 2H)",
      intactLeg2: "q2 exact (Shared 2H)",
      cartRoles: {},
      limitations: null,
    },
  };

  let BUNDLE = null;
  let DOCS_BY_ID = {};
  let SCEN_BY_IDX = {};

  function resolveInitialLang() {
    try {
      const q = new URLSearchParams(window.location.search).get("lang");
      if (q === "en" || q === "zh") return q;
      const saved = window.localStorage.getItem("softbus_lang");
      if (saved === "en" || saved === "zh") return saved;
    } catch (_e) {}
    return "en";
  }

  const state = {
    lang: resolveInitialLang(),
    activeTab: "tab-mdcr",
    mdcrFilter: "all",
    scenIdx: 0,
    activeDocs: [],
    origDocs: [],
    flips: {},
    calib: "cal1",
    relSource: "ens3_num",
    lam: 1.0,
    tau: 0.45,
    mutId: 8,
    cqaFilter: "all",
    cqaAntiShortcut: false,
    cqaContextualized: true,
    cqaPos: 0,
    paretoMode: "n60",
  };

  function t() {
    return I18N[state.lang] || I18N.en;
  }

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function $(id) {
    return document.getElementById(id);
  }

  function applyStaticI18n() {
    const L = t();
    document.documentElement.lang = state.lang === "zh" ? "zh-Hant" : "en";
    document.title = L.pageTitle;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.dataset.i18n;
      if (key in L && typeof L[key] === "string") el.textContent = L[key];
    });
    document.querySelectorAll("[data-i18n-html]").forEach((el) => {
      const key = el.dataset.i18nHtml;
      if (key in L && typeof L[key] === "string") el.innerHTML = L[key];
    });
    document.querySelectorAll(".lang-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.lang === state.lang);
    });
    const ctxBtn = $("cqaCtxToggleBtn");
    if (ctxBtn) {
      ctxBtn.textContent = state.cqaContextualized ? L.cqaCtxOn : L.cqaCtxOff;
      ctxBtn.classList.toggle("primary", state.cqaContextualized);
    }
  }

  function setLang(lang) {
    if (lang !== "zh" && lang !== "en") return;
    state.lang = lang;
    try {
      window.localStorage.setItem("softbus_lang", lang);
    } catch (_e) {}
    applyStaticI18n();
    if (BUNDLE) {
      populateScenarioSelect(false);
      populateMutations();
      populateCqaSelect(false);
      renderAll();
    }
  }

  function showTooltip(evt, html) {
    const tt = $("chartTooltip");
    tt.innerHTML = html;
    tt.style.display = "block";
    const x = Math.min(window.innerWidth - 280, evt.clientX + 12);
    const y = Math.max(8, evt.clientY - 12);
    tt.style.left = x + "px";
    tt.style.top = y + "px";
  }

  function hideTooltip() {
    $("chartTooltip").style.display = "none";
  }

  function shortTitle(docIdx) {
    const d = DOCS_BY_ID[docIdx];
    if (!d) return "Doc " + docIdx;
    const s = d.title.replace(/Scholarship/gi, "Schol.");
    return s.length > 28 ? s.slice(0, 27) + "…" : s;
  }

  function fmtTF(v) {
    return v === null || v === undefined ? "—" : v ? "T" : "F";
  }

  function eqBadge(pred, gold) {
    if (pred === null || pred === undefined) return '<span class="err-mark">✗</span>';
    return pred === gold ? '<span class="ok-mark">✓</span>' : '<span class="err-mark">✗</span>';
  }

  // ---- Load Bundle ----
  async function init() {
    applyStaticI18n();
    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => setLang(btn.dataset.lang));
    });

    try {
      const resp = await fetch("data/demo_bundle.json");
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      BUNDLE = await resp.json();
    } catch (err) {
      $("loadingBanner").innerHTML = t().loadErr(esc(err.message));
      return;
    }

    $("loadingBanner").style.display = "none";
    DOCS_BY_ID = {};
    BUNDLE.mdcr_docs.forEach((d) => { DOCS_BY_ID[d.doc_idx] = d; });
    SCEN_BY_IDX = {};
    BUNDLE.mdcr_scenarios.forEach((s) => { SCEN_BY_IDX[s.idx] = s; });

    state.scenIdx = BUNDLE.mdcr_scenarios[0].idx;
    loadScenario(state.scenIdx, false);

    bindEvents();
    populateHotPlugCatalog();
    populateScenarioSelect(false);
    populateMutations();
    populateCqaSelect(false);
    renderAll();
  }

  function bindEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeTab = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === state.activeTab);
        });
        if (state.activeTab === "tab-bench") renderBenchTab();
      });
    });

    document.querySelectorAll("#mdcrFilterRow .filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.mdcrFilter = pill.dataset.filter;
        document.querySelectorAll("#mdcrFilterRow .filter-pill").forEach((p) => p.classList.toggle("active", p === pill));
        populateScenarioSelect(true);
      });
    });

    $("scenarioSelect").addEventListener("change", (e) => {
      loadScenario(parseInt(e.target.value, 10), true);
    });

    $("hotPlugAddBtn").addEventListener("click", () => {
      const di = parseInt($("hotPlugCatalog").value, 10);
      if (!state.activeDocs.includes(di)) {
        state.activeDocs.push(di);
        renderMdcrTab();
      }
    });

    $("resetScenarioBtn").addEventListener("click", () => {
      loadScenario(state.scenIdx, true);
    });

    $("clearFlipsBtn").addEventListener("click", () => {
      state.flips = {};
      renderMdcrTab();
    });

    $("calibSelect").addEventListener("change", (e) => {
      state.calib = e.target.value;
      renderMdcrTab();
    });

    $("relSourceSelect").addEventListener("change", (e) => {
      state.relSource = e.target.value;
      renderMdcrTab();
    });

    $("lamSlider").addEventListener("input", (e) => {
      state.lam = parseFloat(e.target.value);
      $("lamVal").textContent = state.lam.toFixed(2);
      renderMdcrTab();
    });

    $("tauSlider").addEventListener("input", (e) => {
      state.tau = parseFloat(e.target.value);
      $("tauVal").textContent = state.tau.toFixed(2);
      renderMdcrTab();
    });

    $("mutationSelect").addEventListener("change", (e) => {
      state.mutId = parseInt(e.target.value, 10);
      renderMutationDetail();
    });

    document.querySelectorAll("#cqaFilterRow .filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.cqaFilter = pill.dataset.cqaFilter;
        document.querySelectorAll("#cqaFilterRow .filter-pill").forEach((p) => p.classList.toggle("active", p === pill));
        populateCqaSelect(true);
      });
    });

    $("cqaAntiShortcutToggle").addEventListener("change", (e) => {
      state.cqaAntiShortcut = e.target.checked;
      populateCqaSelect(true);
    });

    $("cqaCtxToggleBtn").addEventListener("click", () => {
      state.cqaContextualized = !state.cqaContextualized;
      const btn = $("cqaCtxToggleBtn");
      btn.textContent = state.cqaContextualized ? t().cqaCtxOn : t().cqaCtxOff;
      btn.classList.toggle("primary", state.cqaContextualized);
      renderCqaTab();
    });

    $("cqaItemSelect").addEventListener("change", (e) => {
      state.cqaPos = parseInt(e.target.value, 10);
      renderCqaTab();
    });

    document.querySelectorAll("[data-pareto]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.paretoMode = btn.dataset.pareto;
        document.querySelectorAll("[data-pareto]").forEach((b) => b.classList.toggle("active", b === btn));
        renderParetoChart();
      });
    });
  }

  function loadScenario(idx, shouldRender) {
    state.scenIdx = idx;
    const sc = SCEN_BY_IDX[idx];
    state.origDocs = sc.doc_idxs.slice();
    state.activeDocs = sc.doc_idxs.slice();
    state.flips = {};
    if (shouldRender) renderMdcrTab();
  }

  function populateHotPlugCatalog() {
    const sel = $("hotPlugCatalog");
    sel.innerHTML = BUNDLE.mdcr_docs
      .map((d) => `<option value="${d.doc_idx}">doc${d.doc_idx}: ${esc(d.title.slice(0, 38))}</option>`)
      .join("");
  }

  function filteredScenarios() {
    return BUNDLE.mdcr_scenarios.filter((s) => state.mdcrFilter === "all" || s.tags.includes(state.mdcrFilter));
  }

  function populateScenarioSelect(keepOrReset) {
    const list = filteredScenarios();
    const sel = $("scenarioSelect");
    sel.innerHTML = list
      .map((s) => {
        const tagStr = s.tags.includes("n10") ? " [n=10]" : s.tags.includes("gpa") ? " [GPA]" : "";
        return `<option value="${s.idx}">${esc(s.label + tagStr)}</option>`;
      })
      .join("");
    if (keepOrReset && !list.some((s) => s.idx === state.scenIdx) && list.length) {
      loadScenario(list[0].idx, true);
    }
    sel.value = String(state.scenIdx);
  }

  function getActiveSoftGiven(sc) {
    const base = state.calib === "cal2" ? sc.soft_cal2 : sc.soft_cal1;
    const out = {};
    state.activeDocs.forEach((di) => {
      const d = DOCS_BY_ID[di];
      if (!d) return;
      Object.keys(d.conditions).forEach((cid) => {
        let p = base[cid] ? base[cid].slice() : [0.10, 0.10, 0.80];
        if (state.flips[cid]) p = [p[1], p[0], p[2]];
        out[cid] = p;
      });
    });
    return out;
  }

  function getActiveRels() {
    if (state.relSource === "none") return [];
    return BUNDLE.mdcr_rels[state.relSource] || [];
  }

  function renderAll() {
    renderMdcrTab();
    renderMutationDetail();
    renderCqaTab();
    renderBenchTab();
  }

  // ---- TAB 1: MDCR ----
  function renderMdcrTab() {
    const L = t();
    const sc = SCEN_BY_IDX[state.scenIdx];
    const tagsHtml = sc.tags.map((tg) => `<span class="badge badge-blue">${esc(tg)}</span>`).join(" ");
    $("scenarioMetaTag").innerHTML = L.scenMeta(sc.idx, sc.doc_idxs.length) + (tagsHtml ? ` ${tagsHtml}` : "");
    $("scenarioProfileText").textContent = sc.scenario;

    const rackDocs = Array.from(new Set([...state.origDocs, ...state.activeDocs]));
    $("cartridgeRack").innerHTML = rackDocs.map((di) => {
      const d = DOCS_BY_ID[di];
      const isActive = state.activeDocs.includes(di);
      const isHotAdded = !state.origDocs.includes(di);
      const nConds = Object.keys(d.conditions).length;
      const cls = isActive ? (isHotAdded ? "cart-card hot-added" : "cart-card plugged") : "cart-card unplugged";
      const statusTxt = isActive ? (isHotAdded ? L.hotPlugged : L.plugged) : L.unplugged;
      const statusCls = isActive ? (isHotAdded ? "badge-magenta" : "badge-green") : "badge-gray";
      return `
        <button type="button" class="${cls}" data-doc="${di}" title="${esc(L.clickToggleDoc(di))}">
          <div class="cart-card-top">
            <span class="mono">doc${di} &middot; ${nConds}c</span>
            <span class="badge ${statusCls}">${esc(statusTxt)}</span>
          </div>
          <div class="cart-card-name">${esc(d.title)}</div>
        </button>`;
    }).join("");

    document.querySelectorAll("#cartridgeRack .cart-card").forEach((card) => {
      card.addEventListener("click", () => {
        const di = parseInt(card.dataset.doc, 10);
        if (state.activeDocs.includes(di)) {
          if (state.activeDocs.length <= 1) return;
          state.activeDocs = state.activeDocs.filter((x) => x !== di);
        } else {
          state.activeDocs.push(di);
        }
        renderMdcrTab();
      });
    });

    const softGiven = getActiveSoftGiven(sc);
    const activeRels = getActiveRels();
    const softRes = S.softSolveQuestion(DOCS_BY_ID, state.activeDocs, softGiven, activeRels, state.lam, state.tau);
    const hardGiven = S.softToHardGiven(softGiven);
    const hardRes = S.hardSatSolveQuestion(DOCS_BY_ID, state.activeDocs, hardGiven, activeRels);
    const noRelRes = S.hardSatSolveQuestion(DOCS_BY_ID, state.activeDocs, hardGiven, []);

    const nFlips = Object.keys(state.flips).length;
    const isModified = state.activeDocs.length !== state.origDocs.length ||
      state.activeDocs.some((d) => !state.origDocs.includes(d)) ||
      nFlips > 0;
    $("flipWarningBadge").innerHTML = nFlips > 0
      ? `<span class="badge badge-vermilion">${esc(L.flipBadge(nFlips))}</span>`
      : (isModified ? `<span class="badge badge-magenta">${esc(L.hotSwapMod)}</span>` : "");

    const g = sc.gold;
    const cards = [
      {
        cls: "verdict-box gold",
        title: L.goldTitle,
        badge: isModified ? L.goldOrig : L.goldTarget,
        q0: g.q0, q1: g.q1, q2: g.q2,
        meta: L.origDocsMeta(sc.doc_idxs.length),
        compare: false,
      },
      {
        cls: "verdict-box ours",
        title: L.softBusTitle,
        badge: state.calib.toUpperCase(),
        q0: softRes.q0, q1: softRes.q1, q2: softRes.q2,
        meta: `λ=${state.lam.toFixed(2)}, τ=${state.tau.toFixed(2)}`,
        compare: !isModified,
      },
      {
        cls: "verdict-box hardsat",
        title: L.hardSatTitle,
        badge: L.hardSatBadge,
        q0: hardRes.q0, q1: hardRes.q1, q2: hardRes.q2,
        meta: L.hardSatMeta,
        compare: !isModified,
      },
      {
        cls: "verdict-box",
        title: L.noRelsTitle,
        badge: L.noRelsBadge,
        q0: noRelRes.q0, q1: noRelRes.q1, q2: noRelRes.q2,
        meta: L.noRelsMeta,
        compare: !isModified,
      },
    ];
    if (sc.baseline_27b_direct) {
      const p = sc.baseline_27b_direct.pred;
      cards.push({
        cls: "verdict-box",
        title: "27B-8bit Direct",
        badge: `${sc.baseline_27b_direct.dt_s}s`,
        q0: p[0], q1: p[1], q2: p[2],
        meta: L.d27Meta,
        compare: !isModified,
      });
    }
    if (sc.baseline_27b_think) {
      const r = sc.baseline_27b_think;
      const trunc = r.tokens >= 4096;
      cards.push({
        cls: "verdict-box",
        title: "27B-8bit Think",
        badge: trunc ? L.t27Trunc : `${r.dt.toFixed(0)}s`,
        q0: r.pred[0], q1: r.pred[1], q2: r.pred[2],
        meta: trunc ? L.t27TokCap(r.tokens) : L.t27Tok(r.tokens),
        compare: !isModified,
      });
    }

    $("verdictGrid").innerHTML = cards.map((c) => `
      <div class="${c.cls}">
        <div class="verdict-name"><span>${esc(c.title)}</span><span class="badge badge-gray">${esc(c.badge)}</span></div>
        <div class="verdict-scores">
          <span><small>q0</small>${fmtTF(c.q0)} ${c.compare ? eqBadge(c.q0, g.q0) : ""}</span>
          <span><small>q1</small>${fmtTF(c.q1)} ${c.compare ? eqBadge(c.q1, g.q1) : ""}</span>
          <span><small>q2</small>${c.q2 === null ? "—" : c.q2} ${c.compare ? eqBadge(c.q2, g.q2) : ""}</span>
        </div>
        <div class="verdict-meta">${esc(c.meta)}</div>
      </div>`).join("");

    const fullDet = softRes.subsetDetails.find((d) => d.docs.length === state.activeDocs.length) || softRes.subsetDetails[0];
    $("subsetEnergyTable").querySelector("tbody").innerHTML = softRes.subsetDetails.map((d) => {
      const label = d.docs.map((di) => `doc${di}`).join(" ∩ ");
      const st = d.feasible
        ? `<span class="badge badge-green">${esc(L.feasible)}</span>`
        : `<span class="badge badge-vermilion">${esc(L.infeasible)}</span>`;
      const notes = [];
      if (d.violatedRels.length) notes.push(L.relViol(d.violatedRels.length));
      if (d.flippedVars.length) notes.push(L.unaryFlip(d.flippedVars.length));
      const isFull = d.docs.length === state.activeDocs.length;
      return `<tr class="${isFull ? "highlight" : ""}">
        <td class="mono">${esc(label)}</td>
        <td>${st}</td>
        <td class="mono"><strong>${d.energy === null ? "∞" : d.energy.toFixed(3)}</strong></td>
        <td class="mono">${d.unaryEnergy === null ? "—" : d.unaryEnergy.toFixed(3)}</td>
        <td class="mono">${d.relEnergy === null ? "—" : d.relEnergy.toFixed(3)}</td>
        <td style="font-size:11px;color:var(--text-muted);">${notes.length ? esc(notes.join(", ")) : esc(L.clean)}</td>
      </tr>`;
    }).join("");

    renderRelGraphSvg(activeRels, softGiven, fullDet ? fullDet.violatedRels : []);

    const clauseHtml = [];
    state.activeDocs.forEach((di) => {
      const d = DOCS_BY_ID[di];
      Object.keys(d.conditions).forEach((cid) => {
        const [pf, pt, pu] = softGiven[cid];
        const isFlipped = !!state.flips[cid];
        const gVal = cid in sc.gold_conds ? (sc.gold_conds[cid] ? "T" : "F") : "U";
        const argmax = pt >= pf && pt >= pu ? "T" : (pf > pt && pf >= pu ? "F" : "U");
        const gCls = gVal === "T" ? "badge-green" : (gVal === "F" ? "badge-vermilion" : "badge-gray");
        const isWrong = argmax !== gVal && state.origDocs.includes(di);
        clauseHtml.push(`
          <div class="clause-row ${isFlipped ? "flipped" : ""}">
            <div class="clause-row-head">
              <div>
                <strong class="mono">${esc(cid)}</strong>
                <span class="badge ${gCls}">${esc(L.goldLbl(gVal))}</span>
                ${isWrong ? `<span class="badge badge-amber">${esc(L.errVsGold)}</span>` : ""}
                ${isFlipped ? `<span class="badge badge-vermilion">${esc(L.flippedTag)}</span>` : ""}
              </div>
              <button type="button" class="btn btn-sm btn-warn ${isFlipped ? "active" : ""}" data-flip="${esc(cid)}">
                ${esc(isFlipped ? L.undoFlipBtn : L.flipBtn)}
              </button>
            </div>
            <div class="clause-text">${esc(d.conditions[cid])}</div>
            <div class="prob-bar">
              <div class="prob-seg-f" style="width:${(100 * pf).toFixed(1)}%"></div>
              <div class="prob-seg-t" style="width:${(100 * pt).toFixed(1)}%"></div>
              <div class="prob-seg-u" style="width:${(100 * pu).toFixed(1)}%"></div>
            </div>
            <div class="prob-legend">
              <span>F ${(100 * pf).toFixed(0)}%</span>
              <span>T ${(100 * pt).toFixed(0)}%</span>
              <span>U ${(100 * pu).toFixed(0)}%</span>
            </div>
          </div>`);
      });
    });
    $("clauseList").innerHTML = clauseHtml.join("");
    document.querySelectorAll("[data-flip]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cid = btn.dataset.flip;
        if (state.flips[cid]) delete state.flips[cid];
        else state.flips[cid] = true;
        renderMdcrTab();
      });
    });
  }

  function renderRelGraphSvg(allRels, softGiven, violatedRels) {
    const L = t();
    const svg = $("relGraphSvg");
    const W = 640, H = 310;
    const activeSet = new Set();
    state.activeDocs.forEach((di) => {
      Object.keys(DOCS_BY_ID[di].conditions).forEach((c) => activeSet.add(c));
    });
    const rels = allRels.filter((r) => activeSet.has(r.a) && activeSet.has(r.b));
    const violKey = new Set(violatedRels.map((v) => `${v.a}|${v.b}|${v.r}`));

    const nd = state.activeDocs.length;
    const pos = {};
    const padX = 56, padY = 44;
    const parts = [];

    state.activeDocs.forEach((di, colIdx) => {
      const cx = nd === 1 ? W / 2 : padX + (colIdx * (W - 2 * padX)) / (nd - 1);
      const cids = Object.keys(DOCS_BY_ID[di].conditions);
      parts.push(`<rect x="${cx - 48}" y="12" width="96" height="22" rx="6" fill="#F4F2ED" stroke="#CBD5E1"/>`);
      parts.push(`<text x="${cx}" y="27" text-anchor="middle" font-size="11" font-weight="700" fill="#111827">doc${di}</text>`);
      parts.push(`<text x="${cx}" y="${H - 10}" text-anchor="middle" font-size="9.5" fill="#6B7280">${esc(shortTitle(di).slice(0, 18))}</text>`);

      cids.forEach((cid, rIdx) => {
        const cy = cids.length === 1 ? H / 2 : padY + 12 + (rIdx * (H - 86)) / (cids.length - 1);
        pos[cid] = { x: cx, y: cy };
      });
    });

    rels.forEach((rel) => {
      const pa = pos[rel.a], pb = pos[rel.b];
      if (!pa || !pb) return;
      const isViol = violKey.has(`${rel.a}|${rel.b}|${rel.r}`);
      const color = rel.num_tool ? "#CC79A7" : (REL_COLORS[rel.r] || "#6B7280");
      const mx = (pa.x + pb.x) / 2;
      const my = (pa.y + pb.y) / 2 - (pa.y === pb.y ? 20 : 0);
      const dash = isViol ? 'stroke-dasharray="5,3"' : "";
      const sw = isViol ? 2.8 : (rel.num_tool ? 2.4 : 1.5);
      const op = isViol ? 1.0 : 0.72;
      parts.push(`<path d="M${pa.x},${pa.y} Q${mx},${my} ${pb.x},${pb.y}" fill="none" stroke="${isViol ? "#B91C1C" : color}" stroke-width="${sw}" stroke-opacity="${op}" ${dash}/>`);
    });

    if (rels.length === 0) {
      parts.push(`<text x="${W / 2}" y="${H / 2}" text-anchor="middle" font-size="12" fill="#9CA3AF">${esc(L.noEdges)}</text>`);
    }

    Object.keys(pos).forEach((cid) => {
      const p = pos[cid];
      const [pf, pt, pu] = softGiven[cid];
      const fill = pt >= pf && pt >= pu ? "#009E73" : (pf > pt && pf >= pu ? "#D55E00" : "#9CA3AF");
      const shortC = cid.split("-")[1];
      parts.push(`<g class="graph-node" data-cid="${esc(cid)}" style="cursor:pointer;">
        <circle cx="${p.x}" cy="${p.y}" r="11" fill="${fill}" stroke="#FFFFFF" stroke-width="2"/>
        <text x="${p.x}" y="${p.y + 3.5}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#FFFFFF">${esc(shortC)}</text>
      </g>`);
    });

    svg.innerHTML = parts.join("");
    svg.querySelectorAll(".graph-node").forEach((g) => {
      g.addEventListener("mousemove", (e) => {
        const cid = g.dataset.cid;
        const di = parseInt(cid.replace("doc", ""), 10);
        const txt = DOCS_BY_ID[di].conditions[cid];
        const [pf, pt, pu] = softGiven[cid];
        showTooltip(e, `<strong>${esc(cid)}</strong><br/>${esc(txt.slice(0, 140))}${txt.length > 140 ? "…" : ""}<br/><span class="mono">F=${(100*pf).toFixed(0)}% T=${(100*pt).toFixed(0)}% U=${(100*pu).toFixed(0)}%</span>`);
      });
      g.addEventListener("mouseleave", hideTooltip);
    });
  }

  // ---- Gate 4A Prose Mutations ----
  function populateMutations() {
    const suffix = state.lang === "zh" ? " [GPA 工具]" : " [GPA Tool]";
    $("mutationSelect").innerHTML = BUNDLE.prose_mutations.map((m) => {
      const mark = m.dualview_num_ok ? "✓" : "✗";
      const tool = m.num_tool ? suffix : "";
      return `<option value="${m.id}">${mark} #${m.id + 1}: ${esc(m.name)}${tool}</option>`;
    }).join("");
    $("mutationSelect").value = String(state.mutId);
  }

  function renderMutationDetail() {
    const L = t();
    const m = BUNDLE.prose_mutations[state.mutId];
    const okBadge = m.dualview_num_ok
      ? `<span class="badge badge-green">${esc(L.mutExact)}</span>`
      : `<span class="badge badge-vermilion">${esc(L.mutMiss)}</span>`;
    const flipBadge = m.flipped
      ? `<span class="badge badge-blue">${esc(L.mutFlipped)}</span>`
      : `<span class="badge badge-gray">${esc(L.mutNoFlip)}</span>`;
    const numBadge = m.num_tool ? `<span class="badge badge-magenta">${esc(L.mutGpaTool)}</span>` : "";
    $("mutationDetail").innerHTML = `
      <div class="pill-row" style="margin-bottom:8px;">
        <strong>${esc(m.name)}</strong> ${okBadge} ${flipBadge} ${numBadge}
        <span class="badge badge-gray">${esc(L.mutExpected)} <code>${esc(m.expected)}</code></span>
      </div>
      <div class="mut-compare">
        <div class="mut-box">
          <div class="profile-label" style="color:var(--text-muted);">${esc(L.mutOrig)}</div>
          <div>${esc(m.orig_text)}</div>
        </div>
        <div class="mut-box mutated">
          <div class="profile-label" style="color:#9A3412;">${esc(L.mutMutated)}</div>
          <div>${esc(m.mut_text)}</div>
        </div>
        <div class="mut-box anchor">
          <div class="profile-label">${esc(L.mutAnchor)}</div>
          <div>${esc(m.anchor_text)}</div>
        </div>
      </div>
      <div style="margin-top:10px;display:flex;flex-wrap:wrap;gap:14px;font-size:12.5px;">
        <span><strong>${esc(L.mutBiEnc)}</strong> <code>${esc(m.bienc_orig || "—")}</code> &rarr; <code>${esc(m.bienc_mut || "—")}</code> ${m.bienc_ok ? '<span class="ok-mark">✓</span>' : '<span class="err-mark">✗</span>'}</span>
        <span><strong>${esc(L.mutDual)}</strong> <code>${esc(m.dualview_num_orig)}</code> &rarr; <code>${esc(m.dualview_num_mut)}</code> ${m.dualview_num_ok ? '<span class="ok-mark">✓</span>' : '<span class="err-mark">✗</span>'}</span>
      </div>`;
  }

  // ---- TAB 2: ConditionalQA ----
  function filteredCqa() {
    return BUNDLE.cqa_items.filter((x) => {
      if (state.cqaFilter !== "all" && x.gold_label !== state.cqaFilter) return false;
      if (state.cqaAntiShortcut && !x.in_anti_shortcut_153) return false;
      return true;
    });
  }

  function populateCqaSelect(resetPos) {
    const list = filteredCqa();
    const sel = $("cqaItemSelect");
    sel.innerHTML = list.map((x, pos) => {
      const win = x.pred_shared_nometa_bal === x.gold_label && x.pred_direct !== x.gold_label ? " ★" : "";
      const sc = x.in_anti_shortcut_153 ? "" : " [wh-NA]";
      return `<option value="${pos}">[${esc(x.gold_label)}]${sc}${win} ${esc(x.title.slice(0, 38))} — ${esc(x.question.slice(0, 48))}</option>`;
    }).join("");
    if (resetPos || state.cqaPos >= list.length) state.cqaPos = 0;
    sel.value = String(state.cqaPos);
    renderCqaTab();
  }

  function renderCqaTab() {
    const L = t();
    const list = filteredCqa();
    if (!list.length) {
      $("cqaItemPromptBox").innerHTML = esc(L.cqaNoItems);
      $("cqaClausesList").innerHTML = "";
      $("cqaVerdictBox").innerHTML = "";
      return;
    }
    const item = list[state.cqaPos] || list[0];
    $("cqaItemPromptBox").innerHTML = `
      <div class="profile-label">${esc(item.title)} &middot; <span class="mono">${esc(item.url.replace(/^https?:\/\/[^/]+/, ""))}</span>
        ${item.in_anti_shortcut_153
          ? `<span class="badge badge-green">${esc(L.cqaIn153)}</span>`
          : `<span class="badge badge-amber">${esc(L.cqaExcl153)}</span>`}
      </div>
      <div style="margin-bottom:4px;"><strong>${esc(L.cqaScen)}</strong> ${esc(item.scenario)}</div>
      <div><strong>${esc(L.cqaQues)}</strong> ${esc(item.question)}</div>`;

    $("cqaClausesList").innerHTML = item.top10_clauses.map((cl, idx) => {
      const txt = state.cqaContextualized ? cl.ctx : cl.raw;
      const tags = [];
      if (cl.is_gold_cond) tags.push('<span class="badge badge-vermilion">Gold COND</span>');
      else if (cl.is_gold_ev) tags.push('<span class="badge badge-green">Gold EV</span>');
      return `
        <div class="clause-row">
          <div class="clause-row-head">
            <div><strong class="mono">#${idx + 1} (pos ${cl.pos})</strong> ${tags.join(" ")}</div>
            <span class="badge badge-gray">${esc(state.cqaContextualized ? L.cqaCtxBadge : L.cqaRawBadge)}</span>
          </div>
          <div class="clause-text">${esc(txt)}</div>
          <div class="dual-bar-row">
            <span style="color:var(--oi-blue);font-weight:600;">P(evidence)</span>
            <div class="thin-track"><div class="thin-fill-ev" style="width:${(100 * cl.p_ev).toFixed(1)}%"></div></div>
            <span class="mono" style="text-align:right;">${(100 * cl.p_ev).toFixed(0)}%</span>
          </div>
          <div class="dual-bar-row">
            <span style="color:var(--oi-vermilion);font-weight:600;">P(condition)</span>
            <div class="thin-track"><div class="thin-fill-cond" style="width:${(100 * cl.p_cond).toFixed(1)}%"></div></div>
            <span class="mono" style="text-align:right;">${(100 * cl.p_cond).toFixed(0)}%</span>
          </div>
        </div>`;
    }).join("");

    function probBlock(title, probs, pred, gold, latency) {
      const ok = pred === gold;
      const rows = ["YES", "NO", "COND", "NA"].map((lbl) => `
        <div class="cqa-prob-row">
          <strong style="color:${CQA_COLORS[lbl]};">${lbl}</strong>
          <div class="cqa-track"><div class="cqa-fill" style="width:${(100 * probs[lbl]).toFixed(1)}%;background:${CQA_COLORS[lbl]};"></div></div>
          <span class="mono" style="text-align:right;">${(100 * probs[lbl]).toFixed(1)}%</span>
        </div>`).join("");
      return `<div class="verdict-box ${ok ? "gold" : ""}" style="margin-bottom:10px;">
        <div class="verdict-name">
          <span>${esc(title)}</span>
          <span class="badge ${ok ? "badge-green" : "badge-vermilion"}">${esc(pred)} ${ok ? "✓" : "✗"} &middot; ${esc(latency)}</span>
        </div>
        ${rows}
      </div>`;
    }

    const dirOk = item.pred_direct === item.gold_label;
    $("cqaVerdictBox").innerHTML = `
      <div class="verdict-box gold" style="margin-bottom:10px;display:flex;justify-content:space-between;align-items:center;">
        <strong>${esc(L.cqaGoldLabel)}</strong>
        <span class="badge" style="background:${CQA_COLORS[item.gold_label]};color:#fff;font-size:12px;">${esc(item.gold_label)}</span>
      </div>
      ${probBlock("CQA-Shared (no_meta bal, 1.13 MB)", item.probs_shared_nometa_bal, item.pred_shared_nometa_bal, item.gold_label, "286 ms")}
      ${probBlock("CQA-Shared (unwt + meta, 1.14 MB)", item.probs_shared_unwt, item.pred_shared_unwt, item.gold_label, "286 ms")}
      <div class="verdict-box ${dirOk ? "" : "hardsat"}" style="display:flex;justify-content:space-between;align-items:center;">
        <div>
          <strong>Qwen3-1.7B Direct (Full Doc)</strong>
          <div style="font-size:11px;color:var(--text-soft);">${esc(L.cqaDirectSub)}</div>
        </div>
        <span class="badge ${dirOk ? "badge-green" : "badge-vermilion"}">${esc(item.pred_direct)} ${dirOk ? "✓" : "✗"}</span>
      </div>`;
  }

  // ---- TAB 3: Benchmarks, INTACT, Manifest ----
  function renderBenchTab() {
    const L = t();
    renderParetoChart();
    renderIntactChart();

    const c = (cell) => `<td class="mono">${cell.acc.toFixed(1)} [${cell.lo.toFixed(1)}, ${cell.hi.toFixed(1)}] (${cell.mf1.toFixed(3)})</td>`;
    $("mdcrBenchTable").querySelector("tbody").innerHTML = BUNDLE.benchmarks.mdcr_table1.map((r) => `
      <tr class="${r.highlight ? "highlight" : ""}">
        <td>${esc(r.name)}</td>${c(r.q0)}${c(r.q1)}${c(r.q2)}
      </tr>`).join("");

    $("totalCartBadge").textContent = L.totalCartFmt(BUNDLE.meta.total_cartridges, BUNDLE.meta.total_mb_fp16.toFixed(2));
    $("manifestTable").querySelector("tbody").innerHTML = BUNDLE.meta.cartridges.map((ct) => {
      const zhRole = L.cartRoles[ct.file];
      const roleTxt = zhRole ? zhRole[0] : ct.role;
      const benchTxt = zhRole ? zhRole[1] : ct.benchmark;
      return `
      <tr>
        <td class="mono" style="font-size:11px;"><strong>${esc(ct.file)}</strong></td>
        <td style="font-size:11.5px;">${esc(roleTxt)}<br/><span style="color:var(--text-soft);">${esc(benchTxt)}</span></td>
        <td class="mono">${ct.params.toLocaleString()}</td>
        <td class="mono">${ct.mb_fp16.toFixed(2)} MB</td>
        <td style="font-size:11px;">${esc(ct.backbone_frozen)}</td>
        <td class="mono" style="font-size:10.5px;color:var(--text-soft);">${esc(ct.sha256.slice(0, 12))}…</td>
      </tr>`;
    }).join("");

    const lims = L.limitations || BUNDLE.benchmarks.limitations;
    $("limitationsGrid").innerHTML = lims.map((l) => `
      <div class="lim-card"><strong>${esc(l.title)}</strong>${esc(l.text)}</div>`).join("");
  }

  function renderParetoChart() {
    const L = t();
    const svg = $("paretoSvg");
    const isN10 = state.paretoMode === "n10";
    const pts = isN10 ? BUNDLE.benchmarks.pareto_n10 : BUNDLE.benchmarks.pareto_n60;
    const W = 560, H = 320, padL = 56, padR = 30, padT = 26, padB = 46;
    const xMin = Math.log10(500), xMax = Math.log10(isN10 ? 550000 : 48000);
    const yMin = isN10 ? 5 : 30, yMax = isN10 ? 9 : 72;
    const sx = (ms) => padL + ((Math.log10(ms) - xMin) / (xMax - xMin)) * (W - padL - padR);
    const sy = (y) => padT + ((yMax - y) / (yMax - yMin)) * (H - padT - padB);

    const out = [];
    const yTicks = isN10 ? [5, 6, 7, 8, 9] : [30, 40, 50, 60, 70];
    yTicks.forEach((yt) => {
      const y = sy(yt);
      out.push(`<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#E5E7EB" stroke-dasharray="3,3"/>`);
      out.push(`<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#6B7280">${yt}${isN10 ? "" : "%"}</text>`);
    });
    const xTicks = isN10 ? [1000, 10000, 100000, 300000] : [1000, 5000, 10000, 20000];
    xTicks.forEach((xt) => {
      const x = sx(xt);
      out.push(`<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#F3F4F6"/>`);
      out.push(`<text x="${x}" y="${H - padB + 16}" text-anchor="middle" font-size="10.5" fill="#6B7280">${xt >= 1000 ? (xt / 1000) + "s" : xt + "ms"}</text>`);
    });
    out.push(`<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#374151"/>`);
    out.push(`<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#374151"/>`);
    out.push(`<text x="${(padL + W - padR) / 2}" y="${H - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="#374151">${esc(L.xAxisLat)}</text>`);
    out.push(`<text x="16" y="${(padT + H - padB) / 2}" text-anchor="middle" font-size="11" font-weight="600" fill="#374151" transform="rotate(-90 16 ${(padT + H - padB) / 2})">${esc(isN10 ? L.yAxisN10 : L.yAxisN60)}</text>`);

    if (isN10) {
      const x1 = sx(962), y1 = sy(8), x2 = sx(313459), y2 = sy(7);
      out.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#0072B2" stroke-dasharray="4,3" stroke-width="1.5"/>`);
      out.push(`<text x="${(x1 + x2) / 2}" y="${(y1 + y2) / 2 - 9}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0072B2">${esc(L.faster326)}</text>`);
    }

    pts.forEach((p, idx) => {
      const yVal = isN10 ? p.all3 : p.q2;
      const x = sx(p.ms), y = sy(yVal);
      const col = p.group === "ours" ? "#0072B2" : (p.group === "large" ? "#D55E00" : "#6B7280");
      let dx = 10, dy = 4, anchor = "start";
      if (isN10) {
        if (p.name.includes("Old0D (KV)")) { dx = 0; dy = -13; anchor = "start"; }
        else if (p.name.includes("Old0D+v3")) { dx = 10; dy = -11; anchor = "start"; }
        else if (p.name.includes("Think")) { dx = 0; dy = 19; anchor = "end"; }
        else if (p.name.includes("Direct")) { dx = 10; dy = 14; anchor = "start"; }
      } else {
        if (p.name.includes("1.7B Think")) { dx = -10; dy = -6; anchor = "end"; }
        else if (p.name.includes("27B-8bit Direct")) { dx = -10; dy = 15; anchor = "end"; }
        else if (p.name.includes("Old0D+v3")) { dx = 0; dy = -12; anchor = "middle"; }
        else if (p.name.includes("Old0D (KV)")) { dx = 10; dy = -2; anchor = "start"; }
        else if (p.name.includes("1.7B Direct")) { dx = 10; dy = 4; anchor = "start"; }
      }
      out.push(`<g class="pt-node" data-idx="${idx}" style="cursor:pointer;">
        <circle cx="${x}" cy="${y}" r="${p.group === "ours" ? 8 : 6.5}" fill="${col}" stroke="#FFFFFF" stroke-width="2"/>
        <text x="${x + dx}" y="${y + dy}" text-anchor="${anchor}" font-size="10" font-weight="${p.group === "ours" ? "700" : "500"}" fill="#111827">${esc(p.name)}</text>
      </g>`);
    });

    svg.innerHTML = out.join("");
    svg.querySelectorAll(".pt-node").forEach((g) => {
      g.addEventListener("mousemove", (e) => {
        const p = pts[parseInt(g.dataset.idx, 10)];
        const extra = isN10 ? `All-3: ${p.all3}/10 (${p.note})` : `q2: ${p.q2}% | q1 M-F1: ${p.q1_mf1}`;
        showTooltip(e, `<strong>${esc(p.name)}</strong><br/>${esc(L.ttLat)}: ${p.ms.toLocaleString()} ms | ${esc(L.ttMem)}: ${p.mem}<br/>${esc(extra)}`);
      });
      g.addEventListener("mouseleave", hideTooltip);
    });
  }

  function renderIntactChart() {
    const L = t();
    const svg = $("intactSvg");
    const rows = BUNDLE.benchmarks.intact_rows.filter((r) => r.q1_acc !== null);
    const W = 560, H = 320, padL = 48, padR = 20, padT = 30, padB = 64;
    const cw = (W - padL - padR) / rows.length;
    const yMax = 100;
    const sy = (v) => padT + ((yMax - v) / yMax) * (H - padT - padB);

    const out = [];
    [0, 25, 50, 75, 100].forEach((yt) => {
      const y = sy(yt);
      out.push(`<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#E5E7EB" stroke-dasharray="3,3"/>`);
      out.push(`<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#6B7280">${yt}%</text>`);
    });
    out.push(`<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#374151"/>`);

    rows.forEach((r, i) => {
      const gx = padL + i * cw + cw * 0.14;
      const bw = cw * 0.34;
      const isOurs = r.name === "Shared Trunk, 2 Heads";
      const h1 = H - padB - sy(r.q1_acc);
      const h2 = H - padB - sy(r.q2_acc);
      out.push(`<g class="intact-bar" data-idx="${i}" style="cursor:pointer;">
        <rect x="${gx}" y="${sy(r.q1_acc)}" width="${bw}" height="${h1}" rx="3" fill="${isOurs ? "#0072B2" : "#6B7280"}" opacity="${isOurs ? 1 : 0.72}"/>
        <text x="${gx + bw / 2}" y="${sy(r.q1_acc) - 4}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#111827">${r.q1_acc.toFixed(0)}</text>
        <rect x="${gx + bw + 3}" y="${sy(r.q2_acc)}" width="${bw}" height="${h2}" rx="3" fill="${isOurs ? "#D55E00" : "#9CA3AF"}" opacity="${isOurs ? 1 : 0.78}"/>
        <text x="${gx + bw + 3 + bw / 2}" y="${sy(r.q2_acc) - 4}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#111827">${r.q2_acc.toFixed(0)}</text>
      </g>`);
      const short = r.name
        .replace("Fully Shared ", "Shared\n")
        .replace("Shared Trunk, 2 Heads", "Shared 2H\n(0.855M)")
        .replace("Independent 1x (match)", "Indep. 1×\n(0.772M)")
        .replace("Independent 2x (double)", "Indep. 2×\n(1.708M)");
      short.split("\n").forEach((ln, li) => {
        out.push(`<text x="${gx + bw + 1.5}" y="${H - padB + 15 + li * 12}" text-anchor="middle" font-size="9.5" font-weight="${isOurs ? "700" : "500"}" fill="${isOurs ? "#0072B2" : "#374151"}">${esc(ln)}</text>`);
      });
    });

    out.push(`<rect x="${padL + 10}" y="8" width="12" height="10" rx="2" fill="#0072B2"/>`);
    out.push(`<text x="${padL + 26}" y="17" font-size="10.5" fill="#374151">${esc(L.intactLeg1)}</text>`);
    out.push(`<rect x="${padL + 170}" y="8" width="12" height="10" rx="2" fill="#D55E00"/>`);
    out.push(`<text x="${padL + 186}" y="17" font-size="10.5" fill="#374151">${esc(L.intactLeg2)}</text>`);

    svg.innerHTML = out.join("");
    svg.querySelectorAll(".intact-bar").forEach((g) => {
      g.addEventListener("mousemove", (e) => {
        const r = rows[parseInt(g.dataset.idx, 10)];
        showTooltip(e, `<strong>${esc(r.name)}</strong> (${r.params_m}M params)<br/>LOCAL F1(C/E): ${r.local_f1} | GOAL AUC(F): ${r.goal_auc_f}<br/>q1: ${r.q1_acc}% (M-F1 ${r.q1_mf1}) | q2: ${r.q2_acc}% (M-F1 ${r.q2_mf1})`);
      });
      g.addEventListener("mouseleave", hideTooltip);
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
