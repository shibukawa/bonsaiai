// bonsaiaid's web page (internal/webui): the status, the models, the jobs, the cache and the log.
"use strict";

const JA = (navigator.language || "").toLowerCase().startsWith("ja");
const T = {
  "tab.overview": ["Overview", "概要"],
  "tab.models": ["Models", "モデル"],
  "tab.jobs": ["Jobs", "ジョブ"],
  "tab.cache": ["Cache", "キャッシュ"],
  "tab.log": ["Log", "ログ"],
  "ov.daemon": ["bonsaiaid", "bonsaiaid"],
  "ov.engine": ["Engine", "エンジン"],
  "ov.held": ["Models held", "保持中のモデル"],
  "ov.settings": ["Settings", "設定"],
  "build": ["Build", "ビルド"],
  "protocol": ["Protocol", "プロトコル"],
  "pid": ["Process", "プロセス"],
  "started": ["Started", "起動"],
  "service": ["Started by", "起動元"],
  "byhand": ["by hand (bonsaiaid serve)", "手動 (bonsaiaid serve)"],
  "executable": ["Executable", "実行ファイル"],
  "definitions": ["Definitions", "定義"],
  "engine.state": ["State", "状態"],
  "engine.running": ["running (pid {0})", "動作中 (pid {0})"],
  "engine.stopped": ["not running: it starts at the next request", "停止中: 次の要求で起動します"],
  "idle": ["Idle for", "アイドル"],
  "npu": ["NPU memory", "NPU のメモリー"],
  "busy": ["Busy", "処理中"],
  "none": ["none", "なし"],
  "noheld": ["No model is loaded.", "読み込まれているモデルはありません。"],
  "held.clients": ["{0} clients", "{0} クライアント"],
  "held.client": ["1 client", "1 クライアント"],
  "chatroute": ["chat route", "チャット API"],
  "files": ["Read from", "読み込んだファイル"],
  "nofiles": ["no .env file", ".env ファイルなし"],
  "pending": ["Changed, applied when the engine is idle", "変更あり (エンジンが空いたら反映)"],
  "settingserr": ["Settings file error", "設定ファイルのエラー"],
  "m.search": ["Search models", "モデルを検索"],
  "m.allkinds": ["All kinds", "すべての種類"],
  "m.hereonly": ["Downloaded only", "ダウンロード済みのみ"],
  "m.reload": ["Reload", "再読み込み"],
  "m.name": ["Model", "モデル"],
  "m.kind": ["Kind", "種類"],
  "m.uses": ["Picked for", "用途"],
  "m.download": ["Download", "ダウンロード"],
  "m.disk": ["On disk", "ディスク"],
  "m.memory": ["Memory", "メモリー"],
  "m.license": ["License", "ライセンス"],
  "m.state": ["State", "状態"],
  "m.count": ["{0} models, {1} downloaded", "{0} モデル、{1} ダウンロード済み"],
  "here": ["here", "あり"],
  "loaded": ["loaded", "読み込み中"],
  "develop": ["in development", "開発中"],
  "cpu": ["CPU", "CPU"],
  "prepare": ["Prepare", "準備"],
  "download": ["Download", "ダウンロード"],
  "remove": ["Remove", "削除"],
  "loading": ["Loading…", "読み込み中…"],
  "cancel": ["Cancel", "キャンセル"],
  "close": ["Close", "閉じる"],
  "start": ["Start", "開始"],
  "dlg.prepare": ["Prepare {0}", "{0} を準備"],
  "dlg.download": ["Download {0}", "{0} をダウンロード"],
  "dlg.prepare.what": ["Downloads what is missing, then loads it once on this machine's NPU, which compiles its programs. It then runs without the network.", "足りないものをダウンロードし、この機械の NPU で一度読み込んでプログラムをコンパイルします。その後はネットワークなしで動きます。"],
  "dlg.download.what": ["Downloads what is missing without loading it (no NPU needed); its first run compiles it.", "読み込まずにダウンロードだけします (NPU は不要)。最初の実行時にコンパイルします。"],
  "dlg.ready": ["Everything is here already.", "すべて揃っています。"],
  "dlg.compiled": ["Everything is here and compiled.", "すべて揃っていて、コンパイル済みです。"],
  "dlg.need": ["Downloads about {0}; keeps about {1} on the disk ({2} free).", "約 {0} をダウンロードし、ディスクに約 {1} 置きます (空き {2})。"],
  "dlg.notarget": ["No NPU that runs the models was found here: downloading and converting only.", "モデルを動かせる NPU が見つかりません: ダウンロードと変換だけ行います。"],
  "dlg.memory": ["Takes about {0} GB running; this machine has about {1} GB for models.", "動作時に約 {0} GB 使います。この機械でモデルに使えるのは約 {1} GB です。"],
  "dlg.licenses": ["Licenses", "ライセンス"],
  "dlg.accept": ["I accept the license of {0}", "{0} のライセンスに同意します"],
  "dlg.mustaccept": ["Accept the licenses that ask for it to go on.", "続けるには、同意が必要なライセンスに同意してください。"],
  "dlg.remove": ["Remove {0}?", "{0} を削除しますか？"],
  "dlg.remove.what": ["Removes its files, programs and exports from the cache ({0}). A model bonsaiaid holds loaded is kept. It is downloaded again when it is next used.", "キャッシュからファイル、プログラム、エクスポートを削除します ({0})。読み込み中のモデルは残ります。次に使うときに再ダウンロードされます。"],
  "removed": ["Removed", "削除しました"],
  "j.none": ["No job yet. Prepare or download a model on the Models tab.", "ジョブはまだありません。モデルのタブから準備かダウンロードを始めてください。"],
  "j.running": ["running", "実行中"],
  "j.done": ["done", "完了"],
  "j.failed": ["failed", "失敗"],
  "j.canceled": ["canceled", "取り消し"],
  "j.log": ["Log ({0} lines)", "ログ ({0} 行)"],
  "stage.queued": ["queued", "待機"],
  "stage.download": ["downloading", "ダウンロード中"],
  "stage.downloaded": ["downloaded", "ダウンロード済み"],
  "stage.prepare": ["converting", "変換中"],
  "stage.compile": ["compiling", "コンパイル中"],
  "stage.load": ["loading", "読み込み中"],
  "stage.done": ["done", "完了"],
  "c.root": ["Cache", "キャッシュ"],
  "c.layers": ["Shared layers", "共有レイヤー"],
  "c.disk": ["Disk", "ディスク"],
  "c.free": ["{0} free of {1}", "{1} 中 {0} 空き"],
  "c.used": ["Used by bonsaiai", "bonsaiai の使用量"],
  "c.limits": ["Limits", "上限"],
  "c.maxsize": ["at most {0}", "最大 {0}"],
  "c.minfree": ["leave {0} free", "{0} を空けておく"],
  "c.nolimit": ["no limit", "上限なし"],
  "c.bykind": ["By kind", "種類ごと"],
  "l.follow": ["Follow", "追従"],
  "l.where": ["The whole log: {0}", "ログ全体: {0}"],
  "conn.ok": ["Connected to bonsaiaid", "bonsaiaid に接続中"],
  "conn.bad": ["Not connected: retrying", "未接続: 再接続中"],
};
function t(key, ...args) {
  const v = T[key];
  let s = v ? v[JA ? 1 : 0] : key;
  args.forEach((a, i) => { s = s.replace("{" + i + "}", a); });
  return s;
}

const $ = (sel, el = document) => el.querySelector(sel);
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) {
    if (k == null || k === false) continue;
    el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  }
  return el;
}

function size(n) {
  if (!n) return "–";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1000 && i < u.length - 1) { n /= 1000; i++; }
  return (i === 0 ? n : n.toFixed(n < 10 ? 2 : 1)) + " " + u[i];
}
function ago(ns) {
  if (!ns) return "";
  return new Date(ns / 1e6).toLocaleString();
}
function dur(ms) {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return s + "s";
  const m = Math.floor(s / 60);
  if (m < 60) return m + "m" + String(s % 60).padStart(2, "0") + "s";
  return Math.floor(m / 60) + "h" + String(m % 60).padStart(2, "0") + "m";
}

async function api(method, path, body) {
  const r = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
    credentials: "same-origin",
  });
  const text = await r.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { error: { message: text } }; }
  if (!r.ok) throw new Error((data && data.error && data.error.message) || r.statusText);
  return data;
}

// --- tabs

function showTab(name) {
  for (const b of document.querySelectorAll("#tabs button")) b.setAttribute("aria-selected", b.dataset.tab === name);
  for (const s of document.querySelectorAll("main > .tab")) s.hidden = s.id !== name;
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  if (name === "models" && !state.models) loadModels();
  if (name === "cache") loadCache();
  if (name === "log") scrollLog();
}

// --- state

const state = { status: null, models: null, jobs: [], log: "", logNext: 0, hello: null };

// --- overview

function renderOverview() {
  const st = state.status;
  if (!st) return;
  if (st.error) {
    $("#ov-daemon").replaceChildren(h("dd", { class: "error" }, st.error));
    return;
  }
  const row = (k, v) => [h("dt", {}, t(k)), h("dd", {}, v)];
  $("#ov-daemon").replaceChildren(
    ...row("build", st.build),
    ...row("protocol", String(st.protocol)),
    ...row("pid", String(st.pid)),
    ...row("started", ago(st.started)),
    ...row("service", st.service || t("byhand")),
    ...row("definitions", st.definitions || "–"),
    ...row("executable", st.executable || "–"),
  );
  const busy = (st.busy || []);
  $("#ov-engine").replaceChildren(
    ...row("engine.state", st.engine ? t("engine.running", st.engine) : t("engine.stopped")),
    ...(st.engine ? row("idle", st.idle || "–") : []),
    ...(st.npu_bytes ? row("npu", size(st.npu_bytes)) : []),
    ...row("busy", busy.length ? h("div", {}, busy.map((b) => h("div", {}, b))) : t("none")),
  );
  const held = [];
  for (const m of st.held || []) {
    held.push(h("tr", {}, h("td", {}, m.model), h("td", {}, m.role), h("td", {}, m.uses === 1 ? t("held.client") : t("held.clients", m.uses))));
  }
  for (const m of st.models || []) {
    held.push(h("tr", {}, h("td", {}, m.name), h("td", {}, t("chatroute")), h("td", {}, m.device || (m.on_npu ? "npu" : "cpu"))));
  }
  $("#ov-held").replaceChildren(held.length ? h("table", {}, h("tbody", {}, held)) : h("p", { class: "muted" }, t("noheld")));

  const settings = st.settings || {};
  const keys = Object.keys(settings).sort();
  $("#ov-settings").replaceChildren(
    h("dl", {},
      ...row("files", (st.files || []).length ? h("div", {}, st.files.map((f) => h("div", {}, f))) : t("nofiles")),
      ...keys.flatMap((k) => [h("dt", {}, k), h("dd", {}, settings[k])]),
      ...((st.pending || []).length ? row("pending", st.pending.join(", ")) : []),
      ...(st.settings_error ? row("settingserr", h("span", { class: "error" }, st.settings_error)) : []),
    ),
  );
}

// --- models

async function loadModels() {
  $("#m-error").hidden = true;
  try {
    state.models = await api("GET", "/api/models");
  } catch (e) {
    $("#m-error").textContent = e.message;
    $("#m-error").hidden = false;
    $("#m-rows").replaceChildren();
    return;
  }
  const kinds = [...new Set(state.models.models.map((m) => m.kind))].sort();
  const sel = $("#m-kind");
  const cur = sel.value;
  sel.replaceChildren(h("option", { value: "" }, t("m.allkinds")), ...kinds.map((k) => h("option", { value: k }, k)));
  sel.value = kinds.includes(cur) ? cur : "";
  renderModels();
}

function busyModels() {
  const s = new Set();
  for (const j of state.jobs) if (j.state === "running") for (const m of j.models) s.add(m.toLowerCase());
  return s;
}

function renderModels() {
  const data = state.models;
  if (!data) return;
  const q = $("#m-search").value.trim().toLowerCase();
  const kind = $("#m-kind").value;
  const here = $("#m-here").checked;
  const busy = busyModels();
  const rows = [];
  let shown = 0;
  for (const m of data.models) {
    if (kind && m.kind !== kind) continue;
    if (here && !m.downloaded) continue;
    if (q && ![m.name, m.family, m.tag, m.repo, m.about, ...(m.uses || [])].some((s) => s && s.toLowerCase().includes(q))) continue;
    shown++;
    const lic = m.license || {};
    const states = [];
    if (m.loaded) states.push(h("span", { class: "tag loaded" }, t("loaded")));
    if (m.downloaded) states.push(h("span", { class: "tag here" }, t("here")));
    if (m.develop) states.push(h("span", { class: "tag warn" }, t("develop")));
    if (m.device === "cpu") states.push(h("span", { class: "tag" }, t("cpu")));
    const running = busy.has(m.name.toLowerCase());
    rows.push(h("tr", {},
      h("td", {},
        h("div", {}, h("strong", {}, m.name), m.family && m.tag ? h("span", { class: "muted" }, "  " + m.family + ":" + m.tag) : null),
        m.about ? h("div", { class: "about" }, m.about) : null,
        h("div", { class: "about" }, m.repo),
      ),
      h("td", {}, m.kind),
      h("td", {}, (m.uses || []).map((u) => h("span", { class: "tag" }, u))),
      h("td", { class: "num" }, size(m.download_bytes)),
      h("td", { class: "num" }, size(m.disk_bytes)),
      h("td", { class: "num" }, m.memory_gb ? m.memory_gb.toFixed(1) + " GB" : "–"),
      h("td", {}, h("a", { href: lic.url || "#", target: "_blank", rel: "noreferrer" }, lic.id || "?"),
        lic.class && lic.class !== "open" ? h("div", {}, h("span", { class: "tag warn" }, lic.class)) : null),
      h("td", {}, states),
      h("td", { class: "actions" },
        h("button", { class: "small primary", disabled: running, onclick: () => askJob("prepare", [m.name]) }, t("prepare")),
        h("button", { class: "small", disabled: running, onclick: () => askJob("download", [m.name]) }, t("download")),
        m.disk_bytes > 0 || m.downloaded ? h("button", { class: "small danger", disabled: running || m.loaded, onclick: () => askRemove(m) }, t("remove")) : null,
      ),
    ));
  }
  $("#m-rows").replaceChildren(...rows);
  const downloaded = data.models.filter((m) => m.downloaded).length;
  $("#m-summary").textContent = t("m.count", data.models.length, downloaded) + (shown !== data.models.length ? " · " + shown : "");
}

// --- dialogs

function dialog(title, body, okLabel, okClass = "primary", check) {
  const dlg = $("#dlg");
  $("#dlg-title").textContent = title;
  $("#dlg-body").replaceChildren(...[body].flat());
  const ok = $("#dlg-ok");
  ok.textContent = okLabel;
  ok.className = okClass;
  ok.hidden = !okLabel;
  const update = () => { ok.disabled = check ? !check() : false; };
  dlg.oninput = update;
  update();
  return new Promise((resolve) => {
    dlg.onclose = () => resolve(dlg.returnValue === "ok");
    dlg.returnValue = "";
    dlg.showModal();
  });
}

async function askJob(action, models) {
  const name = models.join(", ");
  const title = t(action === "prepare" ? "dlg.prepare" : "dlg.download", name);
  const wait = h("p", { class: "muted" }, t("loading"));
  const dlg = dialog(title, wait, "");
  let plan;
  try {
    plan = await api("POST", "/api/plan", { models });
  } catch (e) {
    $("#dlg-body").replaceChildren(h("div", { class: "error" }, e.message));
    return;
  }
  const body = [h("p", {}, t(action === "prepare" ? "dlg.prepare.what" : "dlg.download.what"))];
  if (action === "prepare" && !plan.target) body.push(h("p", { class: "note" }, t("dlg.notarget")));
  if (plan.compiled || (action === "download" && plan.ready)) body.push(h("p", {}, t(plan.compiled ? "dlg.compiled" : "dlg.ready")));
  else if (plan.need && plan.need.models && plan.need.models.length) body.push(h("p", {}, t("dlg.need", size(plan.need.download_bytes), size(plan.need.disk_bytes), size(state.models ? state.models.cache.free_bytes : 0))));
  if (plan.memory_gb) body.push(h("p", { class: plan.memory_gb > plan.usable_gb ? "note" : "muted" }, t("dlg.memory", plan.memory_gb.toFixed(1), plan.usable_gb.toFixed(1))));
  const boxes = [];
  if ((plan.licenses || []).length) {
    body.push(h("h3", {}, t("dlg.licenses")));
    for (const l of plan.licenses) {
      const ask = l.accept && !l.accepted;
      const box = ask ? h("input", { type: "checkbox" }) : null;
      if (box) boxes.push(box);
      body.push(h("div", { class: "lic" + (ask ? " ask" : "") },
        h("div", {}, h("strong", {}, l.model), " — ", h("a", { href: l.url, target: "_blank", rel: "noreferrer" }, l.id), " ", l.class ? h("span", { class: "tag" + (l.class === "open" ? "" : " warn") }, l.class) : null),
        l.terms ? h("div", { class: "muted" }, l.terms) : null,
        box ? h("label", { class: "check" }, box, " ", t("dlg.accept", l.model)) : null,
      ));
    }
    if (boxes.length) body.push(h("p", { class: "muted" }, t("dlg.mustaccept")));
  }
  $("#dlg").close();
  await dlg;
  const ok = await dialog(title, body, t("start"), "primary", () => boxes.every((b) => b.checked));
  if (!ok) return;
  try {
    await api("POST", "/api/jobs", { action, models, accept_licenses: boxes.length > 0 });
    showTab("jobs");
  } catch (e) {
    dialog(title, h("div", { class: "error" }, e.message), "");
  }
}

async function askRemove(m) {
  const ok = await dialog(t("dlg.remove", m.name), h("p", {}, t("dlg.remove.what", size(m.disk_bytes))), t("remove"), "danger");
  if (!ok) return;
  let res;
  try {
    res = await api("POST", "/api/remove", { models: [m.name] });
  } catch (e) {
    res = { output: "", error: e.message };
  }
  await dialog(t("removed"), [
    res.output ? h("pre", { class: "log" }, res.output) : null,
    res.error ? h("div", { class: "error" }, res.error) : null,
  ].filter(Boolean), "");
  loadModels();
}

// --- jobs

function renderJobs() {
  const running = state.jobs.filter((j) => j.state === "running").length;
  const badge = $("#jobs-badge");
  badge.hidden = running === 0;
  badge.textContent = running;
  const list = $("#j-list");
  if (!state.jobs.length) {
    list.replaceChildren(h("p", { class: "muted" }, t("j.none")));
    return;
  }
  const open = new Set([...list.querySelectorAll("details[open]")].map((d) => d.dataset.id));
  const now = Date.now();
  list.replaceChildren(...[...state.jobs].reverse().map((j) => {
    const cls = { running: "", done: "here", failed: "err", canceled: "warn" }[j.state];
    const end = j.ended ? new Date(j.ended).getTime() : now;
    return h("div", { class: "job" },
      h("div", { class: "job-head" },
        h("span", { class: "title" }, t(j.action) + ": " + j.models.join(", ")),
        h("span", { class: "tag " + cls }, t("j." + j.state)),
        h("span", { class: "muted" }, dur(end - new Date(j.started).getTime())),
        h("span", { class: "spacer" }),
        j.state === "running" ? h("button", { class: "small danger", onclick: () => api("POST", "/api/jobs/" + j.id + "/cancel").catch(() => {}) }, t("cancel")) : null,
      ),
      j.error ? h("div", { class: "error" }, j.error) : null,
      (j.uses || []).map((u) => {
        const unknown = u.stage !== "done" && u.stage !== "queued" && !(u.fraction >= 0);
        const pct = u.stage === "done" ? 100 : u.fraction > 0 ? Math.round(u.fraction * 100) : 0;
        let detail = u.detail || "";
        if (!detail && u.total_bytes && u.stage !== "done") detail = size(u.bytes) + " / " + size(u.total_bytes);
        if (u.since && j.state === "running" && u.stage !== "done" && u.stage !== "queued") {
          detail += (detail ? " · " : "") + dur(now - new Date(u.since).getTime()) + (u.expected ? " / ~" + dur(u.expected / 1e6) : "");
        }
        return [
          h("div", { class: "use" },
            h("div", {}, h("strong", {}, u.model), u.use && u.use !== u.model ? h("span", { class: "muted" }, " (" + u.use + ")") : null),
            h("div", { class: "muted" }, t("stage." + u.stage)),
            h("div", { class: "bar" + (unknown && j.state === "running" ? " unknown" : "") }, h("i", { style: "width:" + pct + "%" })),
          ),
          detail ? h("div", { class: "use" }, h("div"), h("div"), h("div", { class: "detail" }, detail)) : null,
        ];
      }),
      (j.log || []).length ? h("details", { "data-id": String(j.id), open: open.has(String(j.id)) || null },
        h("summary", {}, t("j.log", j.log.length)),
        h("pre", { class: "log" }, j.log.join("\n"))) : null,
    );
  }));
}

// --- cache

async function loadCache() {
  const body = $("#c-body");
  body.replaceChildren(h("p", { class: "muted" }, t("loading")));
  let c;
  try {
    c = await api("GET", "/api/cache?scan=1");
  } catch (e) {
    body.replaceChildren(h("div", { class: "error" }, e.message));
    return;
  }
  const row = (k, v) => [h("dt", {}, t(k)), h("dd", {}, v)];
  const usedPct = c.total_bytes ? ((c.total_bytes - c.free_bytes) / c.total_bytes) * 100 : 0;
  const lim = [];
  if (c.limits.MaxSize) lim.push(t("c.maxsize", size(c.limits.MaxSize)));
  if (c.limits.MinFree) lim.push(t("c.minfree", size(c.limits.MinFree)));
  if (c.limits.MinFreePercent) lim.push(t("c.minfree", c.limits.MinFreePercent + "%"));
  const kinds = Object.entries(c.by_kind || {}).sort((a, b) => b[1] - a[1]);
  body.replaceChildren(
    h("div", { class: "card" },
      h("dl", {},
        ...row("c.root", c.root),
        ...((c.layers || []).length ? row("c.layers", h("div", {}, c.layers.map((l) => h("div", {}, l)))) : []),
        ...row("c.disk", t("c.free", size(c.free_bytes), size(c.total_bytes))),
        ...row("c.used", size(c.used_bytes)),
        ...row("c.limits", lim.length ? lim.join(", ") : t("c.nolimit")),
      ),
      h("div", { class: "meter" }, h("i", { style: "width:" + usedPct.toFixed(1) + "%" })),
      (c.errors || []).map((e) => h("div", { class: "error" }, e)),
    ),
    kinds.length ? h("div", { class: "card" }, h("h3", {}, t("c.bykind")),
      h("table", {}, h("tbody", {}, kinds.map(([k, n]) => h("tr", {}, h("td", {}, k), h("td", { class: "num" }, size(n))))))) : null,
  );
}

// --- log

function appendLog(text) {
  if (!text) return;
  const pre = $("#l-text");
  state.log = (state.log + text).slice(-400000);
  pre.textContent = state.log;
  scrollLog();
}
function scrollLog() {
  if ($("#l-follow").checked) {
    const pre = $("#l-text");
    pre.scrollTop = pre.scrollHeight;
  }
}

// --- events

function connect() {
  const es = new EventSource("/api/events?log=" + state.logNext);
  const conn = $("#conn");
  es.onopen = () => { conn.className = "conn ok"; conn.title = t("conn.ok"); };
  es.onerror = () => {
    conn.className = "conn bad";
    conn.title = t("conn.bad");
  };
  es.addEventListener("status", (e) => {
    state.status = JSON.parse(e.data);
    renderOverview();
  });
  es.addEventListener("jobs", (e) => {
    const before = state.jobs.filter((j) => j.state === "running").map((j) => j.id);
    state.jobs = JSON.parse(e.data) || [];
    renderJobs();
    renderModels();
    // a job ended: what is here changed
    if (before.some((id) => !state.jobs.some((j) => j.id === id && j.state === "running")) && state.models) loadModels();
  });
  es.addEventListener("log", (e) => {
    const l = JSON.parse(e.data);
    if (l.next < state.logNext) state.log = ""; // the supervisor started again
    state.logNext = l.next;
    appendLog(l.text);
  });
}

async function hello() {
  try {
    state.hello = await api("GET", "/api/hello");
    const h0 = state.hello;
    document.title = "bonsaiaid " + h0.build;
  } catch {}
  try {
    const l = await api("GET", "/api/log");
    $("#l-where").textContent = l.where ? t("l.where", l.where) : "";
  } catch {}
}

function init() {
  document.documentElement.lang = JA ? "ja" : "en";
  for (const el of document.querySelectorAll("[data-t]")) {
    const kid = el.querySelector(".badge");
    el.firstChild.textContent = t(el.dataset.t) + (kid ? " " : "");
  }
  for (const el of document.querySelectorAll("[data-tp]")) el.placeholder = t(el.dataset.tp);
  for (const b of document.querySelectorAll("#tabs button")) b.addEventListener("click", () => showTab(b.dataset.tab));
  $("#m-search").addEventListener("input", renderModels);
  $("#m-kind").addEventListener("change", renderModels);
  $("#m-here").addEventListener("change", renderModels);
  $("#m-reload").addEventListener("click", loadModels);
  $("#c-reload").addEventListener("click", loadCache);
  setInterval(() => { if (state.jobs.some((j) => j.state === "running")) renderJobs(); }, 1000);
  hello();
  connect();
  showTab((location.hash || "#overview").slice(1) || "overview");
}

init();
