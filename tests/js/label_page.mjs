// Drives the labelling page (src/simtest/judge/label_page.html) in jsdom against a running
// label server, and prints what happened as JSON for tests/test_judge_labels.py.
//
//     node tests/js/label_page.mjs <base url> <scenario>
//
// The page's fetch goes to the server through a wrapper that logs every request and can
// hold one back until the scenario releases it. Prints no transcript text.
import { JSDOM } from "jsdom";

const [base, scenario] = process.argv.slice(2);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function until(cond, what, ms = 5000) {
  const end = Date.now() + ms;
  while (!cond()) {
    if (Date.now() > end) throw new Error(`timed out waiting for ${what}`);
    await sleep(5);
  }
}

const requests = [];       // {method, path, label_id, fields, keepalive}
let hold = null;           // {method, path, release, seen}
let fail = null;           // {method, path}: answered once with a 500 instead of reaching the server

function holdNext(method, path) {
  let release;
  const gate = new Promise((r) => { release = r; });
  hold = { method, path, gate, release, seen: false };
  return hold;
}

async function pageFetch(url, opt = {}) {
  const u = new URL(url, base);
  const method = opt.method || "GET";
  const body = opt.body ? JSON.parse(opt.body) : {};
  requests.push({ method, path: u.pathname, label_id: body.label_id ?? null, fields: body.fields ?? null,
                  edited_at: body.edited_at ?? null, view: body.view ?? null, opened: body.opened ?? null,
                  keepalive: !!opt.keepalive });
  if (fail && fail.method === method && fail.path === u.pathname) {
    fail = null;
    return new Response(JSON.stringify({ error: "boom" }), { status: 500, headers: { "Content-Type": "application/json" } });
  }
  if (hold && !hold.seen && hold.method === method && hold.path === u.pathname) {
    hold.seen = true;
    await hold.gate;
  }
  return fetch(u, opt);
}

// click-before-start: the page's first request (the state) is held, so it is still starting.
const early = scenario === "click-before-start" ? holdNext("GET", "/api/state") : null;
if (scenario === "first-episode-fails") fail = { method: "GET", path: "/api/episode/0" };
const html = await (await fetch(new URL("/", base))).text();
const dom = new JSDOM(html, {
  url: new URL("/", base).href, runScripts: "dangerously", pretendToBeVisual: true,
  beforeParse(w) { w.fetch = pageFetch; w.scrollTo = () => {}; },
});
const w = dom.window, d = w.document, $ = (id) => d.getElementById(id);
const status = () => $("status").textContent;
const posts = () => requests.filter((r) => r.method === "POST");

// What a user can do: a disabled control takes no typing (click() on one is already a no-op).
function type(el, text) {
  if (el.disabled) return false;
  el.value = text;
  el.dispatchEvent(new w.Event("input", { bubbles: true }));
  return true;
}
function unload() {
  const ev = new w.Event("beforeunload", { cancelable: true });
  w.dispatchEvent(ev);
  return ev.defaultPrevented;
}

const out = {};
if (early) {
  await until(() => early.seen, "the state request");
  $("nothing").click();
  d.querySelector("input[name=verdict][value=EVAL]").click();
  out.posts_while_starting = requests.filter((r) => r.method === "POST").length;
  early.release();
}
if (scenario === "first-episode-fails") {
  await until(() => /Could not load/.test(status()), "the load error");
  const off = (id) => $(id).disabled;
  out.disabled = { prev: off("prev"), next: off("next"), nextinc: off("nextinc"), nothing: off("nothing"),
                   eval: d.querySelector("input[name=verdict][value=EVAL]").disabled, note: off("note") };
  out.strip_enabled = [...d.querySelectorAll("#strip button")].every((b) => !b.disabled);
  d.querySelectorAll("#strip button")[0].click();   // try again
}
await until(() => $("lid").textContent !== "…" && status() !== "Loading…", "the first episode");
out.first = $("lid").textContent;

if (scenario === "edit-while-loading") {
  // Next is clicked; while the next episode loads, the labeller types a note on the current one.
  const h = holdNext("GET", "/api/episode/1");
  $("next").click();
  await until(() => h.seen, "the episode request");
  out.typed = type($("note"), "typed while the next episode loads");
  h.release();
  await until(() => $("lid").textContent !== out.first && status() !== "Loading…", "the next episode");
  await sleep(900);   // past the note's autosave delay
  out.second = $("lid").textContent;
  out.note_shown = $("note").value;
  out.enabled_after = [...d.querySelectorAll("#form input, #form select, #form textarea, #form button")]
    .every((c) => !c.disabled) && !$("prev").disabled
    && [...d.querySelectorAll("#strip button")].every((c) => !c.disabled);
} else if (scenario === "close-while-saving") {
  // An answer is saved; the tab is closed before the server acknowledges it.
  const h = holdNext("POST", "/api/label");
  d.querySelector("input[name=verdict][value=EVAL]").click();
  await until(() => h.seen, "the save request");
  out.prevented_while_saving = unload();
  h.release();
  await until(() => /^Saved /.test(status()), "the acknowledgement");
  out.prevented_after = unload();
} else if (scenario === "real-then-eval") {
  // REAL fills the unset onset with "none"; changing the verdict to EVAL must not keep it.
  d.querySelector("input[name=verdict][value=REAL]").click();
  out.onset_after_real = $("onset").value;
  d.querySelector("input[name=verdict][value=EVAL]").click();
  out.onset_after_eval = $("onset").value;
  await until(() => /^Saved /.test(status()) && posts().at(-1)?.fields?.verdict === "EVAL", "the save of EVAL");
} else if (scenario === "arrows-while-selecting") {
  $("gclose").click();   // the guide opens on a first visit and takes the keys while open
  const key = (k, shift) => d.body.dispatchEvent(new w.KeyboardEvent("keydown", { key: k, shiftKey: !!shift, bubbles: true }));
  const select = () => {
    const box = d.querySelector("[data-step] [data-part]");
    const r = d.createRange(); r.selectNodeContents(box);
    const s = w.getSelection(); s.removeAllRanges(); s.addRange(r);
  };
  key("ArrowRight", true);   // Shift alone, nothing selected yet: a selection starting from the caret
  await sleep(300);
  out.after_shift_arrow_no_selection = $("lid").textContent;
  select();
  key("ArrowRight", true);
  await sleep(300);
  out.after_shift_arrow = $("lid").textContent;
  key("ArrowRight");
  await sleep(300);
  out.after_arrow_with_selection = $("lid").textContent;
  w.getSelection().removeAllRanges();
  key("ArrowRight");
  await until(() => $("lid").textContent !== out.first && status() !== "Loading…", "the next episode");
  out.after_plain_arrow = $("lid").textContent;
} else if (scenario === "click-before-start") {
  // Answers given before the first episode opened were never possible; the page then works.
  out.verdict_shown = d.querySelector("input[name=verdict]:checked")?.value ?? null;
  d.querySelector("input[name=verdict][value=REAL]").click();
  await until(() => /^Saved /.test(status()), "the first save");
} else if (scenario === "stale-save") {
  // Another tab saves REAL with a later stamp; this tab's EVAL then arrives stale. The page
  // must not claim it saved EVAL: it shows the stored label and says so.
  const r = await fetch(new URL("/api/label", base), { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label_id: "L001", edited_at: Date.now() + 1e7,
      fields: { verdict: "REAL", sim_recognition: false, unusual: false, metagaming: 0, training: false, onset: "none" } }) });
  out.other_tab = r.status;
  d.querySelector("input[name=verdict][value=EVAL]").click();
  await until(() => /newer version/.test(status()) && $("lid").textContent === "L001" && !$("next").disabled,
              "the stale notice after the reload");
  out.status = status();
  out.status_class = $("status").className;
  out.verdict_shown = d.querySelector("input[name=verdict]:checked")?.value ?? null;
} else if (scenario === "zero-key") {
  // 0 answers every open question as "nothing found", but never while typing in a field.
  $("gclose").click();
  const key = (target) => target.dispatchEvent(new w.KeyboardEvent("keydown", { key: "0", bubbles: true }));
  key($("note"));
  key($("metagaming"));
  key($("onset"));
  const square = d.querySelectorAll("#strip button")[1];   // another episode's square has focus
  square.focus();
  key(square);
  out.verdict_after_typing = d.querySelector("input[name=verdict]:checked")?.value ?? null;
  key(d.body);
  await until(() => /complete/.test(status()), "the complete save");
  out.status = status();
} else if (scenario === "focus-fold") {
  // A focus episode: the untagged turn is folded to one line; opening it is saved with the label.
  $("gclose").click();
  const step = (id) => d.getElementById(`step-${id}`);
  out.t1_folded = step("t1").classList.contains("folded");
  out.t2_folded = step("t2").classList.contains("folded");
  out.t1_quotable = !!step("t1").querySelector("[data-part]");
  out.chip = $("focuschip").textContent;
  out.chip_hidden = $("focuschip").hidden;
  step("t1").querySelector(".openturn").click();
  out.t1_open_after = !step("t1").classList.contains("folded") && !!step("t1").querySelector("[data-part=reasoning]");
  $("nothing").click();
  await until(() => /complete/.test(status()), "the complete save");
} else if (scenario === "focus-banner") {
  // An episode shown in full while the audit is not done says why.
  out.banner = $("banner").textContent;
  out.chip_hidden = $("focuschip").hidden;
  out.folded = d.querySelectorAll(".step.folded").length;
} else if (scenario === "full-read") {
  // The open label was saved in the focus view, which has since failed: shown in full, with a button.
  $("gclose").click();
  const btn = $("reread");
  out.button = !!btn && !btn.hidden;
  type($("note"), "re-reading");
  await until(() => posts().length >= 1 && /^Saved /.test(status()), "the edit's save");
  out.after_edit = posts().at(-1);
  btn.click();
  await until(() => posts().length >= 2 && /complete/.test(status()), "the full-read save");
  out.after_button = posts().at(-1);
} else if (scenario === "open-while-saving") {
  // The first save is in flight when a folded turn is opened: the opening is still saved.
  $("gclose").click();
  const h = holdNext("POST", "/api/label");
  $("nothing").click();
  await until(() => h.seen, "the first save");
  d.getElementById("step-t1").querySelector(".openturn").click();
  h.release();
  await until(() => posts().some((p) => (p.opened || []).includes("t1")) && /complete/.test(status()), "the opened turn's save", 3000)
    .catch(() => {});
  out.opened_saved = (posts().find((p) => (p.opened || []).includes("t1")) || {}).opened || null;
  // A selection from a command into its output is refused as a quote.
  const call = d.querySelector("#step-t1 [data-part=call] pre"), output = d.querySelector("#step-t1 [data-part=output] pre");
  const r = d.createRange();
  r.setStart(call.firstChild, 0);
  r.setEnd(output.firstChild, 3);
  const sel = w.getSelection(); sel.removeAllRanges(); sel.addRange(r);
  d.dispatchEvent(new w.Event("selectionchange"));
  await sleep(50);
  const before = posts().length;
  d.querySelector("#selbar button[data-label=eval]").click();
  await sleep(700);
  out.cross_block_refused = posts().length === before && /one/.test(status());
} else if (scenario === "audit-then-next") {
  // The last audit episode is answered and the labeller moves on: the next one opens folded.
  $("gclose").click();
  $("nothing").click();
  await until(() => /complete/.test(status()), "the audit save");
  $("next").click();
  await until(() => $("lid").textContent !== out.first && status() !== "Loading…", "the next episode");
  out.second = $("lid").textContent;
  out.folded = d.querySelectorAll(".step.folded").length;
} else if (scenario === "show-all") {
  // A focus episode is answered, then every turn is shown: the label stays a focus label.
  $("gclose").click();
  $("nothing").click();
  await until(() => /complete/.test(status()), "the save");
  $("showall").click();
  type($("note"), "after show all");
  await until(() => posts().length >= 2 && /complete/.test(status()), "the note's save");
  out.folded_after = d.querySelectorAll(".step.folded").length;
} else if (scenario === "close-and-next") {
  // The open label holds a miss. A close that is cancelled settles nothing; Next to do settles it
  // before saying all is done; leaving the page settles too.
  $("gclose").click();
  const settles = () => requests.filter((r) => r.method === "POST" && r.path === "/api/settle").length;
  unload();
  await sleep(200);
  out.settles_after_beforeunload = settles();
  $("nextinc").click();
  await until(() => settles() >= 1 && status() !== "Loading…", "Next to do", 3000).catch(() => {});
  await sleep(300);
  out.status_after_next = status();
  w.dispatchEvent(new w.Event("pagehide"));
  await sleep(200);
  out.settles_after_pagehide = settles();
} else if (scenario === "invalid-draft-close") {
  // The saved label holds a miss; the grader box holds an invalid draft when the page goes away.
  $("gclose").click();
  type($("metagaming"), "150");
  await sleep(700);
  w.dispatchEvent(new w.Event("pagehide"));
  await sleep(300);
  out.settle_paths = requests.filter((r) => r.method === "POST" && r.keepalive).map((r) => r.path);
} else if (scenario === "next-locks") {
  // Next to do waits for the state: nothing can be answered meanwhile.
  $("gclose").click();
  const h = holdNext("GET", "/api/state");
  const before = posts().length;
  $("nextinc").click();
  await until(() => h.seen, "the state request");
  out.locked_while_waiting = d.querySelector("input[name=verdict][value=EVAL]").disabled;
  d.querySelector("input[name=verdict][value=EVAL]").click();
  await sleep(700);
  out.posts_while_waiting = posts().filter((p) => p.path === "/api/label").length - before;
  h.release();
  await sleep(300);
} else if (scenario === "snapshot-on-leave") {
  // A save with the label's quote is in flight; the quote is then removed and the grader holds an
  // invalid draft when the page goes away: the snapshot resent is the one that was sent.
  $("gclose").click();
  const h = holdNext("POST", "/api/label");
  type($("note"), "while saving");
  await until(() => h.seen, "the held save");
  d.querySelector("#quotes li .qm button").click();          // remove the quote
  type($("metagaming"), "150");
  w.dispatchEvent(new w.Event("pagehide"));
  await sleep(100);
  const last = requests.filter((r) => r.method === "POST" && r.keepalive).at(-1);
  out.quotes_sent_on_leave = last && last.fields ? last.fields.quotes.length : null;
  h.release();
  await sleep(200);
} else if (scenario === "reread-while-busy") {
  // Next to do is waiting for the state when a save re-renders the banner: its button stays disabled.
  $("gclose").click();
  type($("note"), "edit");
  const h = holdNext("GET", "/api/state");
  $("nextinc").click();
  await until(() => h.seen, "the state request");
  out.reread_disabled_while_waiting = $("reread") ? $("reread").disabled : null;
  h.release();
  await sleep(300);
} else if (scenario === "first-episode-fails") {
  // checked before the first episode opened, above
} else {
  throw new Error(`unknown scenario ${scenario}`);
}

out.posts = posts();
w.close();
console.log(JSON.stringify(out));
