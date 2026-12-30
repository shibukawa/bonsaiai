"use strict";

const backlog = document.getElementById("backlog");
const form = document.getElementById("new-item");
const errorLine = document.getElementById("error");

// call sends a request to the API and returns its JSON (null for none); an error is shown.
async function call(method, path, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  const text = await res.text();
  const data = text ? JSON.parse(text) : null;
  if (!res.ok) {
    const message = data && data.error ? data.error.message : res.statusText;
    errorLine.textContent = message;
    throw new Error(message);
  }
  errorLine.textContent = "";
  return data;
}

function button(label, cls, onClick) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = cls;
  b.textContent = label;
  b.addEventListener("click", () => onClick().catch(() => {}));
  return b;
}

async function draw() {
  const items = await call("GET", "/api/items");
  backlog.replaceChildren();
  for (const item of items) {
    const li = document.createElement("li");
    li.dataset.id = item.id;
    const text = document.createElement("span");
    text.textContent = `${item.title} (${item.kind}, ${item.points} points)`;
    li.append(text);
    li.append(button("Up", "up", async () => {
      if (item.rank > 1) {
        await call("POST", `/api/items/${item.id}/move`, { rank: item.rank - 1 });
        await draw();
      }
    }));
    li.append(button("Down", "down", async () => {
      if (item.rank < items.length) {
        await call("POST", `/api/items/${item.id}/move`, { rank: item.rank + 1 });
        await draw();
      }
    }));
    li.append(button("Delete", "delete", async () => {
      await call("DELETE", `/api/items/${item.id}`);
      await draw();
    }));
    backlog.append(li);
  }
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const points = form.elements.points.value;
  try {
    await call("POST", "/api/items", {
      title: form.elements.title.value,
      kind: form.elements.kind.value,
      points: points === "" ? 0 : Number(points),
    });
    form.elements.title.value = "";
    await draw();
  } catch (err) {
    // shown in #error
  }
});

draw().catch(() => {});
