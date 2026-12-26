// The chat page: talks to the server that served it, through the same addresses any program uses. What a model writes is only
// ever put in the page as text (textContent), never as HTML. The conversation is kept in memory only.
"use strict";

const $ = (id) => document.getElementById(id);
const make = (tag, name, text) => {
  const e = document.createElement(tag);
  if (name) e.className = name;
  if (text !== undefined) e.textContent = text;
  return e;
};

// Each message as the server takes it, with `thoughts`, `facts` and `error` of its own beside.
let messages = [];
let pictures = [];
let running = null;
// Kept for this tab, so that a reload does not ask again; gone when it closes.
let key = sessionStorage.getItem("key") || "";

const headers = () => (key ? { Authorization: "Bearer " + key } : {});

// What an answer that is not a 200 says went wrong.
async function reason(answer) {
  try {
    return (await answer.json()).error.message;
  } catch {
    return "The server answered " + answer.status + ".";
  }
}

async function models() {
  const status = $("status");
  try {
    const answer = await fetch("v1/models", { headers: headers() });
    if (answer.status === 401) {
      status.textContent = "This server needs its API key: type it in Settings.";
      show(true);
      $("key").focus();
      return;
    }
    if (!answer.ok) throw new Error(await reason(answer));
    const list = (await answer.json()).data;
    // Where the server says what each model is for, those for chatting, and any other it has in memory.
    const chats = list.filter((m) => !m.meta || !("kind" in m.meta) || m.meta.kind === "chat" || (!m.meta.kind && m.meta.loaded));
    const pick = $("model");
    const before = pick.value;
    pick.replaceChildren(...chats.map((m) => {
      // A Hugging Face download's name holds its revision, 40 letters that say nothing here.
      const o = make("option", "", m.id.replace(/@[0-9a-f]{40}/, "") + (m.meta && m.meta.loaded ? " (loaded)" : ""));
      o.value = m.id;
      o.title = m.id;
      return o;
    }));
    if (chats.some((m) => m.id === before)) pick.value = before;
    status.textContent = chats.length ? "" : "There are no chat models on this computer yet.";
  } catch (error) {
    status.textContent = "Couldn't get the list of models: " + error.message;
  }
}

// Markdown, as much of it as models write: made of elements, with every piece of text as text.
function inline(into, text) {
  const mark = /(`+)([\s\S]+?)\1(?!`)|\*\*([^\s*][\s\S]*?)\*\*|\*([^\s*][^*]*?)\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()]+[^\s<>().,;:!?'"])/;
  while (text) {
    const m = mark.exec(text);
    if (!m) break;
    into.append(text.slice(0, m.index));
    if (m[1]) into.append(make("code", "", m[2]));
    else if (m[3] || m[4]) {
      const e = make(m[3] ? "strong" : "em");
      inline(e, m[3] || m[4]);
      into.append(e);
    } else {
      const a = make("a", "", m[5] || m[7]);
      a.href = m[6] || m[7];
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      into.append(a);
    }
    text = text.slice(m.index + m[0].length);
  }
  into.append(text);
}

function codeBlock(text) {
  const box = make("div", "code");
  const pre = make("pre");
  pre.append(make("code", "", text));
  box.append(pre, copyButton(() => text));
  return box;
}

function copyButton(what) {
  const b = make("button", "", "Copy");
  b.type = "button";
  b.onclick = async () => {
    try {
      await navigator.clipboard.writeText(what());
      b.textContent = "Copied";
    } catch {
      b.textContent = "Can't copy here";
    }
    setTimeout(() => (b.textContent = "Copy"), 1500);
  };
  return b;
}

// A line across the page: ---, *** or ___.
const rule = /^\s*([-*_])(\s*\1){2,}\s*$/;
const item = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

function blocks(into, lines) {
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    let m;
    if (!line.trim()) {
      i++;
    } else if ((m = /^\s*(`{3,}|~{3,})/.exec(line))) {
      const body = [];
      for (i++; i < lines.length && !lines[i].trim().startsWith(m[1]); i++) body.push(lines[i]);
      i++;
      into.append(codeBlock(body.join("\n")));
    } else if ((m = /^(#{1,6})\s+(.*)$/.exec(line))) {
      const h = make("h" + Math.min(m[1].length, 4));
      inline(h, m[2]);
      into.append(h);
      i++;
    } else if (rule.test(line)) {
      into.append(make("hr"));
      i++;
    } else if (/^\s*>/.test(line)) {
      const inside = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) inside.push(lines[i].replace(/^\s*> ?/, ""));
      const q = make("blockquote");
      blocks(q, inside);
      into.append(q);
    } else if (line.includes("|") && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(lines[i + 1] || "")) {
      const table = make("table");
      const row = (text, tag) => {
        const r = make("tr");
        for (const c of cells(text)) {
          const cell = make(tag);
          inline(cell, c);
          r.append(cell);
        }
        table.append(r);
      };
      row(line, "th");
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) row(lines[i], "td");
      const scroll = make("div", "scroll");
      scroll.append(table);
      into.append(scroll);
    } else if ((m = item.exec(line))) {
      const numbered = /\d/.test(m[2]);
      const depth = m[1].length;
      const list = make(numbered ? "ol" : "ul");
      if (numbered) list.start = parseInt(m[2], 10);
      while (i < lines.length && (m = item.exec(lines[i])) && m[1].length === depth && /\d/.test(m[2]) === numbered) {
        const inside = [m[3]];
        // The lines further in, and a blank line before one of them, are the item's.
        for (i++; i < lines.length; i++) {
          const next = lines[i].trim() ? lines[i] : lines[i + 1] || "";
          if (!next.trim() || next.search(/\S/) <= depth) break;
          inside.push(lines[i].slice(Math.min(depth + 2, Math.max(0, lines[i].search(/\S/)))));
        }
        const li = make("li");
        blocks(li, inside);
        list.append(li);
        while (i + 1 < lines.length && !lines[i].trim() && item.test(lines[i + 1])) i++;
      }
      into.append(list);
    } else {
      const text = [line];
      for (i++; i < lines.length && lines[i].trim() && !/^\s*(#{1,6}\s|>|`{3,}|~{3,})/.test(lines[i]) && !rule.test(lines[i]) && !item.test(lines[i]); i++) text.push(lines[i]);
      const p = make("p");
      inline(p, text.join("\n"));
      into.append(p);
    }
  }
}

const textOf = (m) => (typeof m.content === "string" ? m.content : m.content.filter((p) => p.type === "text").map((p) => p.text).join(""));

function draw(m, box) {
  const body = make("div", "body");
  if (m.role === "user") {
    if (typeof m.content !== "string") {
      for (const p of m.content.filter((p) => p.type === "image_url")) {
        const img = make("img");
        img.src = p.image_url.url;
        img.alt = "Your picture";
        body.append(img);
      }
    }
    body.append(textOf(m));
    box.replaceChildren(body);
    return;
  }
  const parts = [];
  if (m.thoughts) {
    const open = box.querySelector("details");
    const d = make("details");
    d.open = open ? open.open : false;
    d.append(make("summary", "", m.content || !m.live ? "What it thought" : "Thinking..."), make("div", "thoughts", m.thoughts));
    parts.push(d);
  }
  blocks(body, m.content.split("\n"));
  parts.push(body);
  if (m.error) parts.push(make("p", "error", m.error));
  if (!m.live) {
    const facts = make("div", "facts");
    if (m.content) facts.append(copyButton(() => m.content));
    if (m === messages[messages.length - 1]) {
      const again = make("button", "", "Try again");
      again.type = "button";
      again.onclick = () => {
        if (running) return;
        messages.pop();
        box.remove();
        reply();
      };
      facts.append(again);
    }
    if (m.facts) facts.append(m.facts);
    parts.push(facts);
  }
  box.replaceChildren(...parts);
}

function add(m) {
  const box = make("article", m.role);
  messages.push(m);
  $("empty").hidden = true;
  $("chat").append(box);
  draw(m, box);
  // Only the last reply can be tried again.
  const before = messages[messages.length - 3];
  if (m.role === "assistant" && before && before.role === "assistant") draw(before, $("chat").children[messages.length - 2]);
  return box;
}

// The events of a streamed answer, each its JSON.
async function* events(answer) {
  const reader = answer.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    rest += value;
    const lines = rest.split("\n");
    rest = lines.pop();
    for (const line of lines) {
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (data === "[DONE]") return;
      yield JSON.parse(data);
    }
  }
}

function request() {
  // A question that got no reply (an error, or stopped too soon) is left out with it: many models take only questions and
  // replies in turn.
  const said = [];
  for (const m of messages) {
    if (m.role === "assistant" && !m.content) said.pop();
    else said.push({ role: m.role, content: m.content });
  }
  const system = $("system").value.trim();
  if (system) said.unshift({ role: "system", content: system });
  const body = { model: $("model").value, messages: said, stream: true, stream_options: { include_usage: true } };
  if ($("effort").value) body.reasoning_effort = $("effort").value;
  if ($("temperature").value !== "") body.temperature = Number($("temperature").value);
  if ($("max").value !== "") body.max_tokens = Number($("max").value);
  return body;
}

async function reply() {
  const body = request();
  const m = { role: "assistant", content: "", thoughts: "", live: true };
  const box = add(m);
  const chat = $("chat");
  running = new AbortController();
  $("send").textContent = "Stop";
  $("status").textContent = "Reading. If the model isn't loaded yet, that comes first.";
  let drawing = false;
  const redraw = () => {
    if (drawing) return;
    drawing = true;
    requestAnimationFrame(() => {
      drawing = false;
      const atEnd = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 80;
      draw(m, box);
      if (atEnd) chat.scrollTop = chat.scrollHeight;
    });
  };
  chat.scrollTop = chat.scrollHeight;
  try {
    const answer = await fetch("v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...headers() },
      body: JSON.stringify(body),
      signal: running.signal,
    });
    if (!answer.ok) throw new Error(await reason(answer));
    let cut = false;
    for await (const event of events(answer)) {
      if (event.error) throw new Error(event.error.message);
      const choice = event.choices && event.choices[0];
      if (choice && choice.delta) {
        const thought = choice.delta.reasoning_content || "";
        const text = choice.delta.content || "";
        if (thought || text) $("status").textContent = "";
        m.thoughts += thought;
        m.content += text;
        if (choice.finish_reason === "length") cut = true;
      }
      const t = event.timings;
      if (t && t.predicted_n) m.facts = t.predicted_n + " tokens, " + t.predicted_per_second.toFixed(1) + " a second";
      redraw();
    }
    if (cut) m.facts = "Cut short: it reached the longest reply allowed. " + (m.facts || "");
  } catch (error) {
    if (error.name === "AbortError") m.facts = "Stopped";
    else m.error = error instanceof TypeError ? "The server can't be reached. Is it still running?" : error.message;
  }
  m.live = false;
  running = null;
  $("send").textContent = "Send";
  $("status").textContent = "";
  $("save").disabled = false;
  redraw();
  $("text").focus();
  models();
}

function show(open) {
  $("options").hidden = !open;
  $("settings").setAttribute("aria-expanded", String(open));
}

function drawPictures() {
  $("pictures").replaceChildren(...pictures.map((url, i) => {
    const img = make("img");
    img.src = url;
    img.alt = "Picture " + (i + 1) + ", press to take it out";
    img.title = "Press to take it out";
    img.onclick = () => {
      pictures.splice(i, 1);
      drawPictures();
    };
    return img;
  }));
}

function addPictures(files) {
  for (const file of files) {
    if (!/^image\/(png|jpeg)$/.test(file.type)) {
      $("status").textContent = "Only PNG and JPEG pictures work.";
      continue;
    }
    const reader = new FileReader();
    reader.onload = () => {
      pictures.push(reader.result);
      drawPictures();
    };
    reader.readAsDataURL(file);
  }
}

const grow = () => {
  const t = $("text");
  t.style.height = "auto";
  t.style.height = t.scrollHeight + 2 + "px";
};

$("form").onsubmit = (event) => {
  event.preventDefault();
  if (running) {
    running.abort();
    return;
  }
  const text = $("text").value.trim();
  if (!text && !pictures.length) return;
  const content = pictures.length
    ? [...pictures.map((url) => ({ type: "image_url", image_url: { url } })), { type: "text", text }]
    : text;
  pictures = [];
  drawPictures();
  $("text").value = "";
  grow();
  show(false);
  add({ role: "user", content });
  reply();
};
$("text").oninput = grow;
$("text").onkeydown = (event) => {
  // Enter that ends a word being composed (Japanese, Chinese) is not Send.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!running) $("form").requestSubmit();
  }
};
$("text").onpaste = (event) => {
  if (event.clipboardData.files.length) {
    event.preventDefault();
    addPictures(event.clipboardData.files);
  }
};
$("attach").onclick = () => $("file").click();
$("file").onchange = () => {
  addPictures($("file").files);
  $("file").value = "";
};
$("settings").onclick = () => show($("options").hidden);
$("new").onclick = () => {
  if (running) running.abort();
  messages = [];
  for (const e of document.querySelectorAll("article")) e.remove();
  $("empty").hidden = false;
  $("save").disabled = true;
  $("text").focus();
};
$("save").onclick = () => {
  const text = messages.map((m) => "## " + (m.role === "user" ? "You" : "Model") + "\n\n" + textOf(m) + "\n").join("\n");
  const a = make("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/markdown" }));
  a.download = "chat.md";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
$("key").value = key;
$("key").onchange = () => {
  key = $("key").value;
  sessionStorage.setItem("key", key);
  models();
};
models();
