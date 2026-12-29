// The backlog page: plain JavaScript over the JSON API, no build step.
"use strict";

const state = {
  token: localStorage.getItem("scrum.token"),
  user: null,
  productId: Number(localStorage.getItem("scrum.product")) || 0,
  items: [],
  sprint: null,
};

const $ = (id) => document.getElementById(id);

// api sends a request to the API and returns its JSON, or throws an Error with the
// message of the API's error.
async function api(method, path, body) {
  const opts = { method, headers: {} };
  if (state.token) opts.headers["Authorization"] = "Bearer " + state.token;
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch("/api" + path, opts);
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.error ? data.error.message : res.statusText);
    err.status = res.status;
    throw err;
  }
  return data;
}

function show(message) {
  const el = $("message");
  el.textContent = message;
  el.hidden = !message;
}

// run calls fn and shows its error, logging out on a 401.
async function run(fn) {
  try {
    show("");
    await fn();
  } catch (err) {
    if (err.status === 401) {
      logout();
    }
    show(err.message);
  }
}

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) {
    if (c !== null && c !== undefined) node.append(c);
  }
  return node;
}

// --- session ---------------------------------------------------------------

async function login(email) {
  const res = await api("POST", "/login", { email });
  state.token = res.token;
  localStorage.setItem("scrum.token", res.token);
  await start();
}

function logout() {
  state.token = null;
  state.user = null;
  localStorage.removeItem("scrum.token");
  $("session").hidden = true;
  $("app").hidden = true;
  $("login").hidden = false;
}

async function start() {
  state.user = await api("GET", "/me");
  document.body.classList.toggle("is-owner", state.user.role === "product_owner");
  $("who").textContent = state.user.name + " (" + state.user.role.replace("_", " ") + ")";
  $("login").hidden = true;
  $("session").hidden = false;
  $("app").hidden = false;
  await loadProducts();
}

async function loadProducts() {
  const { products } = await api("GET", "/products");
  const select = $("product");
  select.replaceChildren(...products.map((p) => el("option", { value: p.id }, p.name)));
  if (!products.some((p) => p.id === state.productId)) {
    state.productId = products.length ? products[0].id : 0;
  }
  select.value = String(state.productId);
  await refresh();
}

async function refresh() {
  if (!state.productId) {
    $("backlog").replaceChildren(el("li", {}, "No product yet."));
    return;
  }
  localStorage.setItem("scrum.product", state.productId);
  await Promise.all([loadBacklog(), loadSprint()]);
}

// --- backlog ---------------------------------------------------------------

async function loadBacklog() {
  const params = new URLSearchParams({ limit: "200" });
  const q = $("search").value.trim();
  const status = $("status-filter").value;
  if (q) params.set("q", q);
  if (status) params.set("status", status);
  const page = await api("GET", `/products/${state.productId}/items?${params}`);
  state.items = page.items;
  $("backlog-count").textContent = page.total + " items";
  renderBacklog(!q && !status);
}

function renderBacklog(draggable) {
  const list = $("backlog");
  const canRank = draggable && state.user.role === "product_owner";
  list.replaceChildren(
    ...state.items.map((it) => {
      const li = el(
        "li",
        { "data-id": it.id, draggable: canRank ? "true" : "false" },
        el("span", { class: "rank" }, it.rank || "–"),
        el(
          "span",
          {},
          it.title,
          it.kind !== "story" ? el("span", { class: "tag " + it.kind }, it.kind) : null,
          ...it.labels.map((l) => el("span", { class: "tag" }, l)),
          el("div", { class: "meta" }, it.status.replace("_", " ") + (it.sprint_id ? " · in sprint" : "")),
        ),
        el("span", { class: "tag" }, it.points ? it.points + " pt" : "?"),
      );
      if (canRank) addDrag(li);
      return li;
    }),
  );
}

let dragged = null;

function addDrag(li) {
  li.addEventListener("dragstart", (e) => {
    dragged = li;
    li.classList.add("dragging");
    e.dataTransfer.effectAllowed = "move";
  });
  li.addEventListener("dragend", () => {
    li.classList.remove("dragging");
    dragged = null;
  });
  li.addEventListener("dragover", (e) => {
    e.preventDefault();
    li.classList.add("over");
  });
  li.addEventListener("dragleave", () => li.classList.remove("over"));
  li.addEventListener("drop", (e) => {
    e.preventDefault();
    li.classList.remove("over");
    if (!dragged || dragged === li) return;
    const target = state.items.find((it) => it.id === Number(li.dataset.id));
    const id = Number(dragged.dataset.id);
    run(async () => {
      await api("POST", `/items/${id}/move`, { rank: target.rank });
      await loadBacklog();
    });
  });
}

async function addItem() {
  const title = $("item-title").value.trim();
  if (!title) return;
  await api("POST", `/products/${state.productId}/items`, {
    title,
    kind: $("item-kind").value,
    points: Number($("item-points").value),
  });
  $("item-title").value = "";
  await loadBacklog();
}

// --- sprint board ----------------------------------------------------------

const next = { ready: "in_progress", in_progress: "done", done: "in_progress" };
const nextLabel = { ready: "Start", in_progress: "Done", done: "Reopen" };

async function loadSprint() {
  const { sprints } = await api("GET", `/products/${state.productId}/sprints`);
  const active = sprints.find((s) => s.state === "active");
  state.sprint = active ? await api("GET", `/sprints/${active.id}`) : null;
  renderBoard();
  if (state.sprint) {
    drawBurndown(await api("GET", `/sprints/${state.sprint.id}/burndown`));
  } else {
    $("burndown").replaceChildren();
  }
  const closed = sprints.filter((s) => s.state === "closed").length;
  if (closed > 0) {
    const v = await api("GET", `/products/${state.productId}/velocity`);
    $("velocity").textContent = `Velocity: ${v.velocity} points per sprint (last ${v.sprints.length})`;
  } else {
    $("velocity").textContent = "";
  }
}

function renderBoard() {
  const sp = state.sprint;
  $("sprint-name").textContent = sp
    ? `${sp.name} · ${sp.start} to ${sp.end} · ${sp.committed}/${sp.capacity} pt`
    : "none active";
  $("sprint-goal").textContent = sp ? sp.goal : "";
  for (const column of document.querySelectorAll(".column")) {
    const status = column.dataset.status;
    const items = sp ? sp.items.filter((it) => it.status === status) : [];
    column.querySelector("ul").replaceChildren(...items.map(card));
  }
}

function card(it) {
  const canMove = state.user.role !== "viewer";
  return el(
    "li",
    { class: "card" },
    el("div", {}, it.title, el("span", { class: "tag" }, it.points + " pt")),
    canMove
      ? el(
          "div",
          { class: "actions" },
          el(
            "button",
            {
              class: "small",
              type: "button",
              onclick: () =>
                run(async () => {
                  await api("POST", `/items/${it.id}/status`, { status: next[it.status] });
                  await refresh();
                }),
            },
            nextLabel[it.status],
          ),
        )
      : null,
  );
}

// --- burndown --------------------------------------------------------------

const SVG = "http://www.w3.org/2000/svg";

function svg(tag, attrs) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

// drawBurndown draws the ideal line and the points remaining, day by day.
function drawBurndown(b) {
  const chart = $("burndown");
  const w = 400, h = 200, pad = 28;
  const days = b.days;
  const top = Math.max(b.total, 1);
  const x = (i) => pad + (i * (w - 2 * pad)) / Math.max(days.length - 1, 1);
  const y = (v) => h - pad - (v * (h - 2 * pad)) / top;

  const parts = [
    svg("line", { class: "axis", x1: pad, y1: h - pad, x2: w - pad, y2: h - pad }),
    svg("line", { class: "axis", x1: pad, y1: pad, x2: pad, y2: h - pad }),
    svg("polyline", { class: "ideal", points: days.map((d, i) => `${x(i)},${y(d.ideal)}`).join(" ") }),
  ];
  const known = days.map((d, i) => [d, i]).filter(([d]) => d.remaining !== null);
  if (known.length) {
    parts.push(svg("polyline", { class: "actual", points: known.map(([d, i]) => `${x(i)},${y(d.remaining)}`).join(" ") }));
  }
  const label = (text, attrs) => {
    const t = svg("text", attrs);
    t.textContent = text;
    return t;
  };
  parts.push(label(String(b.total), { x: 4, y: pad + 4 }));
  parts.push(label("0", { x: 12, y: h - pad + 4 }));
  if (days.length) {
    parts.push(label(days[0].date.slice(5), { x: pad, y: h - 8 }));
    parts.push(label(days[days.length - 1].date.slice(5), { x: w - pad - 24, y: h - 8 }));
  }
  chart.replaceChildren(...parts);
}

// --- wiring ----------------------------------------------------------------

$("login-form").addEventListener("submit", (e) => {
  e.preventDefault();
  run(() => login($("email").value));
});
$("logout").addEventListener("click", logout);
$("product").addEventListener("change", (e) => {
  state.productId = Number(e.target.value);
  run(refresh);
});
$("search-form").addEventListener("submit", (e) => {
  e.preventDefault();
  run(loadBacklog);
});
$("item-form").addEventListener("submit", (e) => {
  e.preventDefault();
  run(addItem);
});

if (state.token) {
  run(start);
}
