"use strict";
/* D comes from data.js: python -m answercache.demo */
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
let L = ((typeof navigator === "undefined" ? "" : navigator.language) || "en").toLowerCase().startsWith("es") ? 1 : 0;
try { const kept = localStorage.getItem("lang"); if (kept) L = Number(kept) ? 1 : 0; } catch { /* no storage */ }

/* ------------------------------------------------ the check in code, the same rules as src/answercache/checks.py */
const C = {
  kinds: Object.entries(D.code.kinds).map(([k, p]) => [k, new RegExp(p)]), negation: new RegExp(D.code.negation), small: D.code.small, stop: new Set(D.code.stop),
};
const plain = (t) => t.replace(/\ufeff/g, "").normalize("NFD").replace(/\p{Mn}/gu, "").toLowerCase();
const words = (t) => plain(t).replace(/(?<=\d)[.\u00a0 ](?=\d{3}\b)/g, "").match(/\d+(?:,\d+)?|\p{L}+/gu) || [];
const kind = (q) => { const t = plain(q); const f = C.kinds.find(([, r]) => r.test(t)); return f ? f[0] : "other"; };
const numbers = (q) => new Set(words(q).filter((w) => /^\d/.test(w) || (Object.hasOwn(C.small, w) && w !== "uno" && w !== "one")).map((w) => C.small[w] ?? w));
function names(q) {
  const found = new Set();
  for (const m of q.matchAll(/[\p{L}\p{N}]+/gu)) {
    const w = m[0], before = q.slice(0, m.index).replace(/[ "'«“(¿¡]+$/, "");
    if (/^\p{Nd}/u.test(w) || w.length < 2) continue;
    const starts = !before || ".?!:\n".includes(before.at(-1));
    if ((/^\p{Lu}/u.test(w) && !starts) || (w === w.toUpperCase() && w !== w.toLowerCase())) found.add(plain(w));
  }
  return [...found].filter((w) => !C.stop.has(w));
}
function near(a, b) {
  if (a === b) return true;
  if (Math.abs(a.length - b.length) > 1 || Math.min(a.length, b.length) < 4) return false;
  if (a.length === b.length) {
    const d = [...a].map((_, i) => i).filter((i) => a[i] !== b[i]);
    return d.length === 1 || (d.length === 2 && a[d[0]] === b[d[1]] && a[d[1]] === b[d[0]]);
  }
  const [s, l] = a.length < b.length ? [a, b] : [b, a];
  return [...l].some((_, i) => l.slice(0, i) + l.slice(i + 1) === s);
}
function differences(asked, stored) {
  const out = [], x = numbers(asked), y = numbers(stored), a = words(asked), b = words(stored);
  if (x.size !== y.size || [...x].some((n) => !y.has(n))) out.push("numbers");
  if (names(asked).some((n) => !b.some((w) => near(n, w))) || names(stored).some((n) => !a.some((w) => near(n, w)))) out.push("names");
  const [k, j] = [kind(asked), kind(stored)];
  if (k !== j && k !== "other" && j !== "other") out.push("question");
  const no = (t) => C.negation.test(plain(t).replace(/’/g, "'"));
  if (no(asked) !== no(stored)) out.push("negation");
  return out;
}
if (typeof module !== "undefined") module.exports = { differences };

/* ------------------------------------------------ texts */
const T = {
  h1: ["Have we answered this before?", "¿Esto ya lo hemos contestado?"],
  intro: ["Assistants keep their answers to save calls to the model. When a question looks like an old one, they reuse the answer. Sometimes it only looks like it, and you get a good answer to somebody else's question.",
    "Los asistentes guardan sus respuestas para ahorrar llamadas al modelo. Si una pregunta se parece a otra anterior, reutilizan la respuesta. A veces solo se parece, y recibes una buena respuesta a la pregunta de otro."],
  stored: ["Answered yesterday", "Contestada ayer"], asked: ["Arrives now", "Llega ahora"],
  ptry: ["This is the check in plain code, running in your browser. Change the words and try to fool it: it looks at numbers, names, what is asked for and negations, and it knows nothing about meaning.",
    "Este es el control hecho solo con código, funcionando en tu navegador. Cambia las palabras e intenta engañarlo: mira números, nombres, qué se pregunta y negaciones, y no entiende el significado."],
  same: ["The code sees no difference", "El código no ve ninguna diferencia"], differs: ["The code says no", "El código dice que no"],
  d: { numbers: ["different numbers", "números distintos"], names: ["different names", "nombres distintos"], question: ["asks for something else", "pregunta por otra cosa"], negation: ["one of them says no", "una de las dos lleva una negación"] },
  reuse: ["reuses it", "la reutiliza"], refuse: ["asks the model", "llama al modelo"],
  truesame: ["In fact: the same question", "En realidad: la misma pregunta"], trueother: ["In fact: another question", "En realidad: otra pregunta"],
  hwall: ["How strict would you be?", "¿Cómo de exigente serías?"],
  pwall: ["One hundred requests arrive. A light slip is an answer reused rightly, a red one is somebody else's answer, and an empty hole is a call to the model. Open any of them to see a real example.",
    "Llegan cien peticiones. Una ficha clara es una respuesta bien reutilizada, una roja es la respuesta de otro y un hueco vacío es una llamada al modelo. Abre cualquiera para ver un ejemplo real."],
  sets: { documents: ["Questions about documents", "Preguntas sobre documentos"], bank: ["Customers of a bank", "Clientes de un banco"] },
  checks: { similarity: ["Similarity", "Similitud"], "similarity + code": ["Similarity + code", "Similitud + código"], learned: ["Learned check", "Control entrenado"], "judge 2B": ["2B model as judge", "Modelo 2B como juez"], "judge 4B": ["4B model as judge", "Modelo 4B como juez"], "learned + 4B": ["Learned + 4B judge", "Entrenado + juez 4B"], "same words": ["Same words", "Mismas palabras"] },
  strict: ["How much alike they have to be", "Cuánto se tienen que parecer"], es: ["identical", "idénticas"], el: ["anything goes", "vale todo"],
  frozen: ["Go to the threshold of the study", "Ir al umbral del estudio"],
  share: ["Questions that had been asked before", "Preguntas que ya se habían hecho"],
  saved: ["calls to the model saved, of 100", "llamadas al modelo ahorradas, de 100"], wrong: ["customers with somebody else's answer", "clientes con la respuesta de otro"],
  key: [["reused rightly", "bien reutilizada"], ["somebody else's answer", "respuesta de otro"], ["the model is asked", "se llama al modelo"]],
  cs: ["Stored", "Guardada"], ca: ["Arrives", "Llega"],
  right: ["Reused, and it was the same question.", "Reutilizada, y era la misma pregunta."], bad: ["Reused, and it was another question.", "Reutilizada, y era otra pregunta."],
  missed: ["Not reused, although it was the same question. It costs a call.", "No reutilizada, aunque era la misma pregunta. Cuesta una llamada."],
  avoided: ["Not reused: it was another question.", "No reutilizada: era otra pregunta."],
  open: ["Open a hole of the wall to see the two questions.", "Abre un hueco del casillero para ver las dos preguntas."],
  htable: ["What each check saves if the limit is one wrong answer in 100", "Lo que ahorra cada control si el límite es una respuesta equivocada de cada 100"],
  ptable: ["The thresholds were set on other questions before measuring, so some go a little over. Half of the questions had been asked before. In brackets, the 95% interval.",
    "Los umbrales se fijaron con otras preguntas antes de medir, por eso algunos se pasan un poco. La mitad de las preguntas ya se habían hecho. Entre paréntesis, el intervalo del 95%."],
  decision: [`The choice for documents is the learned check: it saves as much as asking a 4B model, and it decides in ${Math.round(D.timing?.learned)} ms. For the bank it is plain similarity, because nothing else beat it clearly.`,
    `Para los documentos elijo el control entrenado: ahorra tanto como preguntar a un modelo de 4B y decide en ${Math.round(D.timing?.learned)} ms. Para el banco, la similitud a secas, porque nada la supera con claridad.`],
  tc: ["Check", "Control"], ts: ["Calls saved, of 100", "Llamadas ahorradas, de 100"], tw: ["Wrong answers, of 100", "Respuestas equivocadas, de 100"],
  foot: [`Data: XQuAD in Spanish (questions about Wikipedia), with rewordings written by a model and read one by one, and Banking77, messages of real customers in English. <a href="https://github.com/alexmontejodeluna/semantic-cache-eval">Code, data and limits</a>. Alejandro Montejo de Luna.`,
    `Datos: XQuAD en español (preguntas sobre Wikipedia), con reformulaciones escritas por un modelo y leídas una a una, y Banking77, mensajes de clientes reales en inglés. <a href="https://github.com/alexmontejodeluna/semantic-cache-eval">Código, datos y límites</a>. Alejandro Montejo de Luna.`],
};
const t = (k) => T[k][L];
const num = (x, d = 1) => { const s = x.toFixed(d); return L ? s.replace(".", ",") : s; };

/* ------------------------------------------------ try to fool it */
let tried = 0;
function judge() {
  const found = differences($("asked").value, $("stored").value), p = D.try[tried];
  const same = p && $("asked").value === p.asked && $("stored").value === p.stored;
  $("verdict").innerHTML = `<b>${found.length ? t("differs") : t("same")}</b>` + (found.length ? `<span>${found.map((f) => T.d[f][L]).join(", ")}</span>` : "") +
    (same ? `<ul>${[["similarity", p.similarity], ["learned", p.learned], ["judge 4B", p.judge]].map(([k, v]) => `<li>${T.checks[k][L]}: ${num(v[0], 2)}, <strong>${t(v[1] ? "reuse" : "refuse")}</strong></li>`).join("")}<li>${t(p.right ? "truesame" : "trueother")}</li></ul>` : "");
  [...$("tries").querySelectorAll("button")].forEach((b, i) => b.setAttribute("aria-pressed", String(Boolean(same && i === tried))));
}
function pick(i) { tried = i; $("asked").value = D.try[i].asked; $("stored").value = D.try[i].stored; judge(); }

/* ------------------------------------------------ the wall */
let set = "documents", check = "", cell = -1;
const order = (() => { const a = [...Array(100).keys()]; let s = 7; for (let i = 99; i > 0; i--) { s = (s * 1103515245 + 12345) % 2147483648; const j = s % (i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; })();
function now() {
  const c = D.sets[set].curves[check], i = Number($("strict").value), p = Number($("share").value) / 100, [ks, kw, ns, nw] = c.points[i];
  return { limit: c.grid[i], saved: p * ks + (1 - p) * ns, wrong: p * kw + (1 - p) * nw };
}
function state(c, n) { const w = Math.round(n.wrong), r = Math.round(n.saved) - w, k = order.indexOf(c); return k < r ? "r" : k >= 100 - w ? "w" : ""; }
function wall() {
  const n = now();
  $("saved").textContent = num(n.saved); $("wrong").textContent = num(n.wrong);
  $("o-share").textContent = `${$("share").value}%`;
  [...$("wall").children].forEach((b, c) => { const s = state(c, n); b.className = s; b.setAttribute("aria-label", T.key[s === "r" ? 0 : s === "w" ? 1 : 2][L]); b.setAttribute("aria-pressed", String(c === cell)); });
  show(n);
}
function show(n) {
  if (cell < 0) { $("card").innerHTML = `<p style="margin:0">${t("open")}</p>`; return; }
  const s = state(cell, n), all = D.sets[set].examples, over = (e) => e.score[check] >= n.limit;
  const pool = all.filter((e) => (s === "r" ? over(e) && e.right : s === "w" ? over(e) && !e.right : !over(e)));
  if (!pool.length) { $("card").innerHTML = `<p style="margin:0">${T.key[2][L]}</p>`; return; }
  const e = pool[cell % pool.length], good = s === "r" || (s === "" && !e.right);
  $("card").innerHTML = `<dl><dt>${t("cs")}</dt><dd>${esc(e.stored)}</dd><dt>${t("ca")}</dt><dd>${esc(e.asked)}</dd></dl><p class="${good ? "ok" : "bad"}">${t(s === "r" ? "right" : s === "w" ? "bad" : e.right ? "missed" : "avoided")}</p>`;
}
function choose(name) {
  check = name;
  const c = D.sets[set].curves[check];
  $("strict").max = String(c.grid.length - 1); $("strict").value = String(c.frozen);
  buttons(); wall();
}
function buttons() {
  $("sets").innerHTML = Object.keys(D.sets).map((k) => `<button data-set="${k}" aria-pressed="${k === set}">${T.sets[k][L]}</button>`).join("");
  $("checks").innerHTML = Object.keys(D.sets[set].curves).map((k) => `<button data-check="${esc(k)}" aria-pressed="${k === check}">${T.checks[k][L]}</button>`).join("");
}

/* ------------------------------------------------ the table */
function results() {
  const names = Object.keys(D.sets), rows = Object.keys(D.sets.documents.table);
  const cell = (d) => `<td class="n">${num(d.saved)} <small>(${num(d.saved_ci[0])}–${num(d.saved_ci[1])})</small></td><td class="n">${num(d.wrong)} <small>(${num(d.wrong_ci[0])}–${num(d.wrong_ci[1])})</small></td>`;
  $("table").innerHTML = names.map((s) => `<tr><th>${T.sets[s][L]}</th><th class="n">${t("ts")}</th><th class="n">${t("tw")}</th></tr>` +
    rows.map((k) => `<tr class="${D.sets[s].decision === k ? "best" : ""}"><td>${T.checks[k][L]}</td>${cell(D.sets[s].table[k])}</tr>`).join("")).join("");
  $("p-decision").textContent = t("decision");
}

function draw() {
  document.documentElement.lang = L ? "es" : "en"; document.title = t("h1");
  for (const [id, k] of [["h1", "h1"], ["intro", "intro"], ["l-stored", "stored"], ["l-asked", "asked"], ["p-try", "ptry"], ["h-wall", "hwall"], ["p-wall", "pwall"], ["l-strict", "strict"], ["e-strict", "es"], ["e-loose", "el"],
    ["frozen", "frozen"], ["l-share", "share"], ["l-saved", "saved"], ["l-wrong", "wrong"], ["h-table", "htable"], ["p-table", "ptable"]]) $(id).textContent = t(k);
  $("foot").innerHTML = t("foot");
  $("en").setAttribute("aria-pressed", String(!L)); $("es").setAttribute("aria-pressed", String(Boolean(L)));
  $("tries").innerHTML = D.try.map((p, i) => `<li><button data-try="${i}">${esc(p.label[L])}</button></li>`).join("");
  $("key").innerHTML = T.key.map((k, i) => `<li><i style="background:var(--${["slip", "bad", "hole"][i]})"></i>${k[L]}</li>`).join("");
  judge(); buttons(); wall(); results();
}
if (typeof document !== "undefined") {
  $("wall").innerHTML = "<button></button>".repeat(100);
  $("wall").onclick = (e) => { const c = [...$("wall").children].indexOf(e.target); if (c >= 0) { cell = c; wall(); } };
  $("tries").onclick = (e) => { if (e.target.dataset.try) pick(Number(e.target.dataset.try)); };
  $("sets").onclick = (e) => { if (e.target.dataset.set) { set = e.target.dataset.set; choose(D.sets[set].curves[check] ? check : Object.keys(D.sets[set].curves)[0]); } };
  $("checks").onclick = (e) => { if (e.target.dataset.check) choose(e.target.dataset.check); };
  $("frozen").onclick = () => { $("strict").value = String(D.sets[set].curves[check].frozen); wall(); };
  for (const id of ["strict", "share"]) $(id).oninput = wall;
  for (const id of ["asked", "stored"]) $(id).oninput = judge;
  for (const [id, l] of [["en", 0], ["es", 1]]) $(id).onclick = () => { L = l; try { localStorage.setItem("lang", String(l)); } catch { /* no storage */ } draw(); };
  $("asked").value = D.try[0].asked; $("stored").value = D.try[0].stored;
  check = D.start; $("strict").max = String(D.sets[set].curves[check].grid.length - 1); $("strict").value = String(D.sets[set].curves[check].frozen);
  draw();
}
