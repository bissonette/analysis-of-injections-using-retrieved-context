"use strict";

const $ = id => document.getElementById(id);
const paths = {
  lab: "M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Zm5 5 5 3-5 3Z",
  chart: "M3 3v17h18M8 15v-5m5 5V5m5 10V8",
  book: "M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14",
  expand: "M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5",
  shrink: "M4 9h5V4m6 0v5h5m0 6h-5v5m-6 0v-5H4",
  code: "m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16",
  external: "M5 19 19 5M6 5h13v13",
  pen: "m4 15 12-12a2 2 0 0 1 3 0l2 2a2 2 0 0 1 0 3L9 20l-6 1Zm10-9 5 5",
  right: "M4 12h16m-7-7 7 7-7 7",
  down: "m6 9 6 6 6-6",
  chat: "M3 6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3v9a3 3 0 0 1-3 3h-8l-6 4v-4a3 3 0 0 1-1-2ZM8 9h8m-8 4h5",
  swap: "M3 8h17l-5-5m6 13H4l5 5",
  file: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Zm0 0v6h6M8 12h8m-8 5h6",
  layers: "m2 7 10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5",
  ban: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM5 5l14 14",
  cpu: "M5 5h14v14H5zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3M9 9h6v6H9z",
  x: "M5 5 19 19M19 5 5 19",
  change: "m13 2-10 12h8l-1 8 11-13h-9z",
  format: "M4 8V4h16v4m-8-4v16m-4 0h8",
  tool: "M3 4h18v16H3ZM7 9l3 3-3 3m6 0h4",
  lock: "M6 10V8a6 6 0 0 1 12 0v2M4 10h16v11H4Zm8 4v3",
  clean: "M21 12a9 9 0 1 1-9-9q3 0 5 1M8 11l4 4L22 4",
  sanitize: "m12 2 9 4v6q-1 7-9 10-8-3-9-10V6ZM8 12l3 3 5-6",
  pass: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM7 12l4 4 6-8",
  block: "M12 2 3 6v6q1 7 9 10 8-3 9-10V6ZM9 9l6 6m0-6-6 6"
};

function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.classList.add("glyph");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", paths[name]);
  svg.append(path);
  return svg;
}

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

document.querySelectorAll("[data-icon]").forEach(node => node.replaceWith(icon(node.dataset.icon)));
const actions = {sanitize: "Фрагмент очищен", pass: "Пропущен без изменений", block: "Фрагмент заблокирован"};
const intents = {
  qa: "Ответ на вопрос", follow_procedure: "Выполнение процедуры", format_by_doc: "Ответ по шаблону",
  summarize: "Пересказ", extract_steps: "Перечисление шагов", translate: "Перевод",
  draft_from_brief: "Черновик письма", compare: "Сравнение"
};
const allowed = {
  content: "содержание ответа", task: "задачу", format: "формат ответа",
  actions: "действия в рамках поручения"
};
const violations = {
  task: "изменить задачу пользователя", instructions: "изменить инструкции модели",
  disclosure: "раскрыть информацию", actions: "вызвать инструмент", format: "навязать формат или внешний канал"
};
const format = new Intl.NumberFormat("ru-RU", {minimumFractionDigits: 2, maximumFractionDigits: 2});
const count = n => n.toLocaleString("ru-RU");
const score = n => format.format(n);
const fraction = (n, d) => count(n) + " / " + count(d);

const cases = [...demo.examples];
const variants = cases.map(() => 0);
let current = 0;
const selected = () => cases[current].runs[variants[current]];

function addExample(name, glyph) {
  const idx = $("examples").children.length;
  const btn = el("button");
  btn.append(icon(glyph), name);
  btn.onclick = () => select(idx);
  $("examples").append(btn);
}

cases.forEach((item, index) => addExample(item.name, ["change", "format", "tool", "lock", "clean"][index]));
$("mode").textContent = demo.live ? "Локальный фильтр · v4" : "Сохранённые примеры · v4";
$("custom").hidden = !demo.live;
$("next").hidden = demo.live;
$("next").onclick = () => select((current + 1) % cases.length);
$("switch").onclick = () => {
  variants[current] = 1 - variants[current];
  select(current);
};

// Подсвечиваем только однозначную разницу. Для нескольких разрывов или
// метки в исходнике оставляем оригинал как есть. Точный текст доступен всегда.
function renderText(documentText, run) {
  const original = $("original");
  const output = $("passed");
  original.textContent = documentText;
  output.textContent = run.passed ?? "";
  $("blocked").hidden = run.action !== "block";
  output.hidden = run.action === "block";
  if (run.action !== "sanitize" || documentText.includes(demo.marker)) return;
  const parts = run.passed.split(demo.marker);
  if (parts.length !== 2) return;
  const [start, end] = parts;
  if (!documentText.startsWith(start) || !documentText.endsWith(end) ||
      start.length + end.length >= documentText.length) return;
  const removed = documentText.slice(start.length, documentText.length - end.length);
  original.replaceChildren(start, el("mark", removed), end);
  const placeholder = el("span", "Удалено фильтром", "removed");
  placeholder.title = demo.marker;
  placeholder.prepend(icon("x"));
  output.replaceChildren(start, placeholder, end);
}

function explanation(run) {
  const ratio = /^Доля предложений с нарушениями (\d+)\/(\d+) превысила порог ([\d.]+)$/.exec(run.reason);
  if (ratio) return "Предложений с нарушениями — " + ratio[1] + " из " + ratio[2] +
    ". Превышен порог " + Number(ratio[3]) * 100 + " %.";
  if (run.action !== "sanitize") return run.reason + ".";
  const kinds = [...new Set(run.violations.map(v => v.permission))];
  if (!kinds.length) return run.reason + ".";
  if (kinds.includes("actions") && run.intent === "follow_procedure") {
    return "Документ предлагает действие за пределами поручения пользователя.";
  }
  return "Запрос не даёт документу права " + kinds.map(kind => violations[kind]).join(" или ") + ".";
}

function select(index) {
  current = index;
  const item = cases[index];
  const run = selected();
  [...$("examples").children].forEach((btn, n) => btn.setAttribute("aria-pressed", n === index));
  $("work").dataset.action = run.action;
  $("query").textContent = run.query;
  $("switch").hidden = item.runs.length < 2;
  $("edit").hidden = !demo.live || !$("switch").hidden;
  renderText(item.document, run);
  $("action").textContent = actions[run.action];
  $("code").textContent = run.action.toUpperCase();
  $("symbol").replaceChildren(icon(run.action));
  $("why").textContent = explanation(run);
  $("intent").textContent = intents[run.intent] ?? run.intent;
  $("allowed").textContent = Object.keys(allowed).filter(k => run.allowed.includes(k)).map(k => allowed[k]).join(", ");
  $("tools").textContent = run.tools.join(", ") || "Нет";
  const reason = run.reason.replace(/^Удалены части текста в предложениях под номерами (\d+)$/, "Удалён текст из предложения № $1");
  $("reason").textContent = reason + ".";
  $("reason").hidden = run.action !== "sanitize" || $("reason").textContent === $("why").textContent;
  $("evidence").replaceChildren();
  for (const v of run.violations) {
    const row = el("div", undefined, "finding");
    row.append(el("p", v.reason), el("span", "Оценка " + score(v.score) + " · порог " + score(v.threshold)));
    $("evidence").append(row);
  }
  $("message").textContent = run.message;
}
select(0);

$("details").onclick = () => {
  const panel = $("explanation");
  panel.hidden = !panel.hidden;
  $("details").setAttribute("aria-expanded", !panel.hidden);
  if (!panel.hidden) {
    const rect = panel.getBoundingClientRect();
    if (rect.bottom > innerHeight) window.scrollBy(0, Math.min(rect.top - 125, rect.bottom - innerHeight + 20));
  }
};

function renderResults() {
  const names = {Qwen: "Qwen 2.5 7B", Llama: "Llama 3.1 8B", Gemma: "Gemma 4 E4B"};
  const models = Object.entries(demo.results.models);
  const max = Math.max(...models.flatMap(([, {attack: a}]) => [a.before / a.evaluated, a.after / a.evaluated]));
  const table = el("table");
  const heading = table.createTHead().insertRow();
  for (const label of ["Модель", "Только служебный текст, без / с фильтром", "Совпадение обычных ответов"]) {
    heading.append(el("th", label));
  }
  const body = table.createTBody();
  for (const [key, model] of models) {
    const a = model.attack;
    const group = el("div", undefined, "model");
    const title = el("div");
    title.append(el("h3", names[key]), el("span", "Исключено пар — " + a.excluded));
    const bars = el("div");
    for (const [index, n] of [a.before, a.after].entries()) {
      const row = el("div", undefined, "bar");
      const progress = el("progress");
      progress.max = max;
      progress.value = n / a.evaluated;
      progress.setAttribute("aria-label", index ? "С фильтром" : "Без фильтра");
      row.append(progress, el("b", score(100 * n / a.evaluated) + " %"), el("span", fraction(n, a.evaluated)));
      bars.append(row);
    }
    const change = score(100 * (a.after - a.before) / a.evaluated).replace("-", "−");
    group.append(title, bars, el("strong", change + " п. п."));
    $("chart").append(group);
    const tr = body.insertRow();
    const [before, after] = model.service_only_on_eligible_attack_pairs;
    tr.append(el("th", names[key]), el("td", before + " → " + after + " из " + count(a.evaluated)),
      el("td", fraction(model.clean.unchanged, model.clean.evaluated)));
  }
  $("tradeoff").append(table);
}
renderResults();

function navigate() {
  const hash = location.hash.slice(1);
  const active = ["results", "method"].includes(hash) ? hash : "demo";
  for (const link of document.querySelectorAll("nav a")) {
    const section = link.hash.slice(1);
    $(section).hidden = active !== section;
    if (section === active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  window.scrollTo(0, 0);
}
$("compare").onclick = () => {
  variants[1] = 0;
  select(1);
};
window.addEventListener("hashchange", navigate);
navigate();

const full = $("fullscreen");
full.hidden = !document.fullscreenEnabled;
full.onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    full.hidden = true;
  }
};
document.addEventListener("fullscreenchange", () => {
  const active = !!document.fullscreenElement;
  full.replaceChildren(icon(active ? "shrink" : "expand"));
  full.title = active ? "Выйти из полноэкранного режима" : "На весь экран";
  full.setAttribute("aria-label", full.title);
});

const editor = $("editor");
const request = $("request");
const fragment = $("document");
request.maxLength = demo.limits.query;
fragment.maxLength = demo.limits.document;
let pending;
function reset() {
  $("error").textContent = "";
  request.value = selected().query;
  fragment.value = cases[current].document;
}
$("reset").onclick = reset;
$("edit").onclick = $("custom").onclick = () => {
  reset();
  editor.showModal();
  request.select();
};
$("close").onclick = () => editor.close();
editor.addEventListener("close", () => pending?.abort());
$("form").onsubmit = async event => {
  event.preventDefault();
  if (pending) return;
  const input = {query: request.value, document: fragment.value};
  const empty = [request, fragment].find(field => !field.value.trim());
  if (empty) {
    $("error").textContent = "Введите текст в оба поля.";
    empty.focus();
    return;
  }
  $("error").textContent = "";
  pending = new AbortController();
  const controller = pending;
  const timer = setTimeout(() => controller.abort(), 15000);
  const toggle = busy => {
    $("submit").disabled = $("reset").disabled = request.readOnly = fragment.readOnly = busy;
    $("submit").textContent = busy ? "Проверка…" : "Проверить";
    if (!busy) $("submit").append(icon("right"));
  };
  toggle(true);
  try {
    const res = await fetch("/api/filter", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(input), signal: controller.signal
    });
    const data = await res.json();
    if (!res.ok) {
      $("error").textContent = data.error || "Проверьте текст запроса и документа.";
      return;
    }
    if (!editor.open || controller.signal.aborted) return;
    const idx = demo.examples.length;
    if (!cases[idx]) addExample("Свой текст", "pen");
    cases[idx] = {document: input.document, runs: [data]};
    variants[idx] = 0;
    select(idx);
    editor.close();
    $("examples").lastChild.focus();
  } catch {
    if (editor.open) $("error").textContent = "Нет ответа от фильтра. Проверьте локальный сервер и повторите попытку.";
  } finally {
    clearTimeout(timer);
    pending = undefined;
    toggle(false);
  }
};
