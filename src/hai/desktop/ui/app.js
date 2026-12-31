(function () {
  "use strict";

  const MODES = {
    "dry-run": "Preview shows what Seadive would do. It never clicks or types.",
    "confirm": "Seadive asks before every click and keystroke.",
    "supervised-auto": "Seadive asks only before it changes something.",
    "super-access": "Seadive never asks. Press Esc twice to stop it.",
  };
  const DONE_LABEL = {
    screenshot: "Looked at the screen", move_mouse: "Moved the mouse", click: "Clicked", mouse_down: "Pressed the mouse",
    mouse_up: "Released the mouse", drag: "Dragged", scroll: "Scrolled", type_text: "Typed text", press_key: "Pressed a key",
    key_down: "Held a key", key_up: "Released a key", hotkey: "Used a shortcut", menu: "Used a menu", open: "Opened", wait: "Waited",
    quit_app: "Closed an app", minimize_app: "Minimized an app", hide_app: "Hid an app",
  };
  const ASK_LABEL = {
    move_mouse: "move the mouse", click: "click here", mouse_down: "press the mouse here", mouse_up: "release the mouse here",
    drag: "drag this", scroll: "scroll", type_text: "type this", press_key: "press a key", key_down: "hold a key",
    key_up: "release a key", hotkey: "use a keyboard shortcut", menu: "use this menu command", open: "open this",
    quit_app: "close this app", minimize_app: "minimize this app", hide_app: "hide this app",
  };
  const OUTCOME = { "dry-run": "Preview only", denied: "You said no", blocked: "Blocked", warning: "Problem" };

  const CLOUD_LEVELS = (automatic, low = "Fastest and cheapest") => [
    ["auto", "Automatic", automatic],
    ["low", "Low", low],
    ["medium", "Medium", "For most tasks"],
    ["high", "High", "For difficult tasks"],
    ["xhigh", "Extra high", "Slowest and most expensive"],
  ];
  const CLOUD = {
    claude: { name: "Claude", company: "Anthropic", cost: "Paid per use, not part of a Claude plan" },
    chatgpt: { name: "ChatGPT", company: "OpenAI", cost: "Paid per use, not part of a ChatGPT plan" },
    gemini: { name: "Gemini", company: "Google", cost: "Google may charge per use" },
  };
  // What can be chosen depends on where the model runs: these always think, a local model only if it is told to.
  const REASONING = {
    lmstudio: [
      ["auto", "Automatic", "Off, unless Speed is Careful"],
      ["off", "Off", "Fastest"],
      ["low", "Low", "Thinks before it answers questions"],
      ["medium", "Medium", "Also thinks before each step. Slower"],
      ["high", "High", "Thinks longer and checks its work. Slowest"],
    ],
    claude: CLOUD_LEVELS("Low, or medium if Speed is Careful"),
    chatgpt: CLOUD_LEVELS("Low, or medium if Speed is Careful"),
    gemini: CLOUD_LEVELS("Fastest, or medium if Speed is Careful", "Thinks a little before each step"),
  };

  let mode = "confirm";
  let approvalId = null;
  let lastState = null;
  let wasListening = false;
  let voiceFilledInput = false;
  let threadKey = "";
  const THREAD_PADDING = 14; // As in .thread-list.
  let settingsOpen = false;
  let ready = false;
  let noteTimer = 0;

  const $ = (id) => document.getElementById(id);
  const api = () => (window.pywebview && window.pywebview.api) || null;
  const show = (el, visible) => el.classList.toggle("hidden", !visible);
  const isImage = (src) => String(src || "").startsWith("data:image/jpeg;base64,");

  function make(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = String(text);
    return el;
  }

  /* ---------- Settings ---------- */

  function note(text, isError) {
    $("save-note").textContent = text;
    $("save-note").className = isError ? "err" : "";
    clearTimeout(noteTimer);
    if (!isError) noteTimer = setTimeout(() => ($("save-note").textContent = ""), 1500);
  }

  async function save(patch) {
    if (!api()) return null;
    const res = await api().save_config(patch);
    if (res.ok) note("Saved");
    else note(res.error || "Could not save that.", true);
    return res;
  }

  function setMode(next) {
    if (!MODES[next]) return;
    mode = next;
    const sel = $("hud-mode-select");
    sel.value = next;
    sel.classList.toggle("danger", next === "super-access");
    // As wide as the chosen word, not as the longest one.
    const pen = document.createElement("canvas").getContext("2d");
    pen.font = "500 13px -apple-system, BlinkMacSystemFont, system-ui, sans-serif";
    sel.style.width = Math.ceil(pen.measureText(sel.selectedOptions[0].text).width) + 3 + "px";
  }

  function fillModels(models, chosen) {
    const sel = $("model-select");
    const names = [...new Set([...(models || []), chosen].filter(Boolean))];
    const automatic = $("provider-select").value === "gemini" ? "Automatic (fastest)" : "Automatic";
    sel.replaceChildren(new Option(automatic, ""), ...names.map((name) => new Option(name, name)));
    sel.value = chosen || "";
  }

  function fillReasoning(provider, chosen) {
    const options = REASONING[provider] || REASONING.lmstudio;
    const sel = $("reasoning-select");
    sel.replaceChildren(...options.map(([value, label]) => new Option(label, value)));
    // The nearest one, if the other kind of model does not have it.
    const nearest = { off: "low", xhigh: "high" };
    sel.value = options.some(([value]) => value === chosen) ? chosen : nearest[chosen] || "auto";
    noteReasoning();
  }

  function noteReasoning() {
    const own = REASONING[$("provider-select").value] || REASONING.lmstudio;
    $("reasoning-note").textContent = (own.find(([value]) => value === $("reasoning-select").value) || ["", "", ""])[2];
  }

  function applyConfig(cfg) {
    if (!cfg) return;
    const cloud = CLOUD[cfg.provider];
    $("provider-select").value = cloud ? cfg.provider : "lmstudio";
    $("provider-note").textContent = cloud ? `Your requests and screenshots go to ${cloud.company}` : "On this Mac or your own server";
    $("base-url-input").value = cfg.base_url || "";
    fillModels([], cfg.model || "");
    $("max-steps-input").value = String(cfg.max_steps ?? 25);
    $("wall-time-input").value = String(Math.round(cfg.max_wall_time ?? 300));
    $("chk-hide-capture").checked = Boolean(cfg.hide_from_capture);
    $("chk-mouse-takeover").checked = Boolean(cfg.mouse_takeover_stop);
    $("chk-voice-replies").checked = cfg.voice_replies !== false;
    $("hotkey-select").value = cfg.summon_hotkey || "cmd+shift+space";
    $("hud-speed-select").value = cfg.action_speed || "balanced";
    fillReasoning(cfg.provider, cfg.reasoning || "auto");
    $("instructions-input").value = cfg.custom_instructions || "";
    $("keep-select").value = String(cfg.keep_days ?? 7);
    $("chk-updates").checked = cfg.check_updates !== false;
    document.querySelectorAll(".cloud").forEach((row) => show(row, Boolean(cloud)));
    document.querySelectorAll(".lan").forEach((row) => show(row, !cloud));
    if (cloud) {
      $("cloud-key-name").textContent = `${cloud.name} key`;
      $("cloud-cost").textContent = cloud.cost;
    }
    setMode(cfg.mode || "confirm");
  }

  function noteCloudKey(hasKey) {
    const provider = $("provider-select").value;
    $("cloud-key-input").placeholder = hasKey ? "Stored" : "Paste your key";
    show($("btn-key-page"), !hasKey);
    show($("btn-key-delete"), hasKey);
    $("btn-key-delete").textContent = "Delete key";
    if (!hasKey) connectionNote(`Enter your ${CLOUD[provider].name} key under More`, "err");
    else checkConnection(); // Also lists the models that this key can use.
  }

  function connectionNote(text, kind) {
    $("conn-feedback").textContent = text;
    $("conn-feedback").className = kind || "";
  }

  async function checkConnection() {
    if (!api()) return;
    const provider = $("provider-select").value;
    connectionNote("Connecting…");
    try {
      const res = await api().test_connection($("base-url-input").value.trim(), null);
      if ($("provider-select").value !== provider) return; // Changed in the meantime.
      if (!res.ok) return connectionNote(res.error || "Can't reach the server.", "err");
      const models = res.models || [];
      fillModels(models, $("model-select").value);
      connectionNote(models.length ? res.note || "Connected" : CLOUD[provider] ? "This key has no model that Seadive can use." : "No model is loaded in LM Studio.", models.length ? "ok" : "err");
    } catch (err) {
      connectionNote(String(err), "err");
    }
  }

  /* ---------- Setup ---------- */

  let setupTimer = 0;

  /** Shows what is missing, and returns whether everything is ready. */
  function renderSetup(status) {
    const diag = status.diagnostics || {};
    const steps = [];
    if (diag.is_macos) {
      const access = diag.accessibility_trusted === true;
      const screen = Boolean(diag.capture_pixels);
      steps.push([access, "Accessibility", "Lets Seadive click and type", "Turn on", () => api().open_privacy_settings("accessibility")]);
      steps.push([screen, "Screen Recording", "Lets Seadive see the screen", "Turn on", () => api().open_privacy_settings("screen_recording")]);
      show($("setup-hint"), !screen);
    }
    const model = status.model;
    const busy = { download_model: "Downloading… This takes a while.", start_server: "Starting…" }[status.busy];
    steps.push([!model, "Model", busy || status.error || (model ? model.text : "Ready"), busy || !model ? "" : model.button, () => api().run_setup_step(model.step)]);
    $("setup-list").replaceChildren(
      ...steps.map(([done, title, text, button, act]) => {
        const row = make("div", "line step" + (done ? " done" : ""));
        const label = make("span", "", title);
        label.appendChild(make("small", title === "Model" && status.error && !busy ? "err" : "", text));
        row.appendChild(label);
        if (!done && button) {
          const el = make("button", "btn", button);
          el.type = "button";
          el.addEventListener("click", async () => {
            el.disabled = true;
            await act();
            checkSetup();
          });
          row.appendChild(el);
        }
        return row;
      })
    );
    return steps.every(([done]) => done);
  }

  async function checkSetup() {
    clearTimeout(setupTimer);
    const status = await api().setup_status();
    const allDone = renderSetup(status);
    const first = document.body.classList.contains("first-setup");
    show($("setup"), first || !allDone);
    // The user is in System Settings or LM Studio meanwhile, so look again until it is done.
    if (!allDone && !document.body.classList.contains("hud-mode")) setupTimer = setTimeout(checkSetup, 3000);
    return allDone;
  }

  function warnAboutPermissions(diag) {
    const missing = [];
    if (diag && diag.is_macos) {
      if (diag.accessibility_trusted !== true) missing.push("Accessibility");
      if (!diag.capture_pixels) missing.push("Screen Recording");
    }
    if (missing.length) showBarError("Seadive needs " + missing.join(" and ") + " permission. Open settings to turn it on.");
  }

  /* ---------- Approval ---------- */

  const appLabel = (info) =>
    info ? (info.name || "Unknown app") + (info.pid === null || info.pid === undefined ? "" : " (pid " + info.pid + ")") : null;

  function renderApproval(box, approval, focusDeny) {
    box.replaceChildren();
    show(box, Boolean(approval));
    if (!approval) return;

    const kind = String(approval.action_kind || "");
    box.appendChild(make("h3", "", "Allow Seadive to " + (ASK_LABEL[kind] || kind.replace(/_/g, " ")) + "?"));

    if (kind === "type_text" && approval.full_text !== null && approval.full_text !== undefined) {
      box.appendChild(make("pre", "approval-text selectable", approval.full_text));
    }
    if (isImage(approval.annotated_image)) {
      const img = make("img", "approval-thumb");
      img.alt = "Where Seadive will act";
      img.src = approval.annotated_image;
      box.appendChild(img);
    }

    const facts = make("dl", "facts");
    const fact = (name, value) => {
      if (!value) return;
      facts.append(make("dt", "", name), make("dd", "", value));
    };
    fact("App", appLabel(approval.target_app));
    const pointApp = appLabel(approval.point_app);
    if (kind === "drag" || pointApp !== appLabel(approval.target_app)) fact(kind === "drag" ? "From" : "Under pointer", pointApp);
    fact("To", appLabel(approval.drop_target));
    // The picture already shows an ordinary left click, and typed text is shown in full above.
    const detail = String(approval.action_detail || "");
    const plainClick = kind === "click" && detail.includes("button=left") && detail.includes("clicks=1)");
    if (!plainClick && kind !== "type_text") fact("Details", detail);
    if (kind === "type_text" && approval.press_enter) fact("Then", "Presses Return");
    if (!/^state-mutating action '\w+' requires confirmation$/.test(String(approval.reason || ""))) fact("Why it asks", approval.reason);
    fact("The model says", approval.model_intent);
    box.appendChild(facts);

    const deny = make("button", "btn", "Don't allow");
    const allow = make("button", "btn solid", "Allow");
    deny.type = allow.type = "button";
    deny.title = "Esc";
    deny.addEventListener("click", () => decide(approval.approval_id, false));
    allow.addEventListener("click", () => decide(approval.approval_id, true));
    const actions = make("div", "approval-actions");
    actions.append(deny, allow);
    box.appendChild(actions);
    if (focusDeny) setTimeout(() => deny.focus(), 10);
  }

  async function decide(id, approved) {
    if (!api()) return;
    approvalId = null;
    try {
      await api().resolve_approval(id, Boolean(approved));
    } catch (_e) {}
  }

  /* ---------- Command bar ---------- */

  function showBarError(text, isInfo) {
    $("hud-feedback").classList.toggle("info", Boolean(isInfo));
    $("hud-feedback").textContent = text || "";
    $("hud-feedback").title = text || "";
    show($("hud-feedback"), Boolean(text));
  }

  function liveStatus(state) {
    const detail = String(state.status_detail || "");
    if (state.status === "thinking") return "Thinking…";
    if (state.status === "starting") return "Starting…";
    if (state.status === "stopping") return "Stopping…";
    if (state.status === "running" && detail.startsWith("Turn ")) {
      const last = (state.timeline || []).slice(-1)[0];
      return last ? (OUTCOME[last.status] || DONE_LABEL[last.kind] || "Working") + "…" : "Looking at the screen…";
    }
    return detail.replace(/\.\.\.$/, "…");
  }

  function niceMeta(msg) {
    const meta = String(msg.meta || "");
    return meta.replace(/(\d+) step\(s\)/, (_m, n) => n + (n === "1" ? " step" : " steps"));
  }

  const niceReply = (text) => (text === "stopped by user" ? "You stopped it." : text.charAt(0).toUpperCase() + text.slice(1));

  function renderThread(state) {
    const messages = state.chat_messages || [];
    const live = state.running && !state.pending_approval ? liveStatus(state) : "";
    show($("hud-chat-card"), messages.length > 0 && !state.pending_approval);
    show($("btn-hud-clear"), !state.running);
    // Preview never touches the Mac, so its result is the marked-up screenshot.
    const shot = !state.running && mode === "dry-run" && isImage(state.latest_image) ? state.latest_image : "";
    const key = JSON.stringify([messages, live, shot.length]);
    if (key === threadKey) return;
    threadKey = key;

    const log = $("hud-chat-log");
    log.replaceChildren();
    let request = null;
    messages.forEach((msg) => {
      if (msg.role === "user") {
        const correction = msg.meta === "Live steer";
        const row = make("div", "request selectable" + (correction ? " correction" : ""), msg.text);
        if (!correction) request = row;
        log.appendChild(row);
        return;
      }
      const text = niceReply(String(msg.text || ""));
      const plain = /^done\.?$/i.test(text);
      const row = make("div", "reply selectable" + (msg.tone === "err" ? " err" : plain ? " plain" : ""));
      row.title = niceMeta(msg);
      appendText(row, plain ? "Done" : text);
      log.appendChild(row);
    });
    if (shot && messages.length) {
      const img = make("img", "shot");
      img.alt = "What Seadive would do";
      img.src = shot;
      img.addEventListener("load", fitThread);
      log.appendChild(img);
    }
    if (live) log.appendChild(make("div", "live", live));
    latestRequest = request;
    fitThread();
  }

  /** Models write **bold**. Everything else stays text, so a reply can never add markup. */
  function appendText(el, text) {
    text.split(/\*\*(.+?)\*\*/g).forEach((part, i) => {
      if (part) el.appendChild(i % 2 ? make("strong", "", part) : document.createTextNode(part));
    });
  }

  let latestRequest = null;
  let fitted = 0;

  /** The bar is as high as the latest request and its reply. Earlier ones are a scroll away. */
  function fitThread() {
    const log = $("hud-chat-log");
    if (!log.offsetHeight) return;
    const top = latestRequest ? latestRequest.offsetTop - THREAD_PADDING : 0;
    const height = Math.ceil(log.offsetHeight - top) + 2; // With the lines above and below.
    log.parentElement.scrollTop = top;
    if (height !== fitted && api()) {
      fitted = height;
      api().fit_chat(height);
    }
  }

  /** Speech can be longer than the bar: keep its end in view, as typing does. */
  function showNewestWords(input) {
    const end = input.scrollWidth;
    input.scrollLeft = getComputedStyle(input).direction === "rtl" ? -end : end;
  }

  function updateButtons() {
    const running = Boolean(lastState && lastState.running);
    const listening = Boolean(lastState && lastState.voice_listening);
    const hasText = !listening && $("hud-chat-input").value.trim() !== "";
    show($("btn-hud-erase"), hasText);
    show($("btn-hud-send"), hasText);
    show($("btn-hud-mic"), !hasText);
    show($("btn-hud-stop"), running);
  }

  /* ---------- State from Python ---------- */

  function renderState(state) {
    if (!state) return;
    lastState = state;
    const running = Boolean(state.running);
    const listening = Boolean(state.voice_listening);
    const collapsed = Boolean(state.hud_collapsed);

    if (state.mode && state.mode !== mode) setMode(state.mode);
    document.body.classList.toggle("hud-mode", collapsed);
    if (!collapsed && !settingsOpen) {
      checkSetup();
      checkConnection();
    }
    settingsOpen = !collapsed;
    show($("crash-row"), Boolean(state.crashed));
    show($("btn-update"), Boolean(state.update));
    $("btn-update").textContent = "Get version " + (state.update || "");

    const input = $("hud-chat-input");
    if (listening && state.voice_partial) {
      const heard = String(state.voice_partial);
      if (input.value !== heard) {
        input.value = heard;
        showNewestWords(input);
      }
      voiceFilledInput = true;
    } else if (wasListening && !listening && voiceFilledInput) {
      input.value = "";
      voiceFilledInput = false;
    }
    wasListening = listening;
    input.placeholder = listening ? "Listening…" : running ? "Tell Seadive to change course" : "What should I do on your Mac?";

    $("btn-hud-mic").classList.toggle("listening", listening);
    $("btn-quit").classList.toggle("working", running);
    $("btn-quit").title = running ? "Hide while Seadive works" : "Quit Seadive";
    $("btn-quit").setAttribute("aria-label", $("btn-quit").title);
    $("hud-mode-select").disabled = running;
    updateButtons();
    renderThread(state);
    show($("log-row"), Boolean(state.audit_dir));

    const approval = state.pending_approval || null;
    const isNew = Boolean(approval && approval.approval_id !== approvalId);
    approvalId = approval ? approval.approval_id : null;
    renderApproval($("approval-hud"), collapsed ? approval : null, isNew);
    renderApproval($("approval-full"), collapsed ? null : approval, isNew);
  }

  window.__haiUpdateState = renderState;
  window.__haiFocusInput = function () {
    $("hud-chat-input").focus();
    $("hud-chat-input").select();
  };

  /* ---------- Actions ---------- */

  async function send(ev) {
    ev.preventDefault();
    const input = $("hud-chat-input");
    const text = input.value.trim();
    if (!text || !api()) return;
    showBarError("");
    const res = await api().submit_command(text, true, mode);
    if (res.ok) {
      input.value = "";
      // A correction was sent: back to the small pointer.
      if (lastState && lastState.running) api().minimize_bar();
    }
    else showBarError(res.error || "That didn't work. Try again.");
    updateButtons();
  }

  async function toggleVoice() {
    if (!api()) return;
    showBarError("");
    const res = await api().toggle_voice();
    if (!res.ok && res.message) showBarError(res.message);
  }

  const call = (name, ...args) => () => api() && api()[name](...args);

  function onChange(id, key, read) {
    $(id).addEventListener("change", () => save({ [key]: read($(id)) }));
  }

  /* The bar moves from anywhere except its buttons and text that can be selected. */
  function wireDrag() {
    let start = null;
    $("hud-chat-form").addEventListener("mousedown", (ev) => {
      const el = ev.target;
      const taken = el.closest("button, select") || (el.id === "hud-chat-input" && el.value !== "");
      start = ev.button === 0 && !taken ? { x: ev.screenX, y: ev.screenY } : null;
    });
    window.addEventListener("mousemove", (ev) => {
      if (!start) return;
      if (!(ev.buttons & 1)) start = null;
      else if (Math.hypot(ev.screenX - start.x, ev.screenY - start.y) > 3) {
        start = null;
        if (api()) api().drag_window();
      }
    });
    window.addEventListener("mouseup", () => (start = null));
  }

  function wire() {
    wireDrag();
    $("hud-chat-form").addEventListener("submit", send);
    let readyAt = 0;
    $("hud-chat-input").addEventListener("input", () => {
      voiceFilledInput = false;
      updateButtons();
      if (!api() || Date.now() - readyAt < 15000) return;
      readyAt = Date.now();
      api().get_ready(); // Connects now, so that the first answer comes sooner.
    });
    $("hud-feedback").addEventListener("click", () => {
      showBarError("");
      window.__haiFocusInput();
    });
    $("hud-mode-select").addEventListener("change", () => {
      setMode($("hud-mode-select").value);
      save({ mode: mode });
      showBarError(MODES[mode], true);
      setTimeout(() => $("hud-feedback").textContent === MODES[mode] && showBarError(""), 2600);
    });
    $("btn-hud-erase").addEventListener("click", () => {
      $("hud-chat-input").value = "";
      voiceFilledInput = false;
      updateButtons();
      window.__haiFocusInput();
    });
    $("btn-hud-mic").addEventListener("click", toggleVoice);
    $("btn-hud-stop").addEventListener("click", call("stop_run"));
    $("btn-hud-clear").addEventListener("click", call("clear_chat"));
    new ResizeObserver(fitThread).observe($("hud-chat-log"));
    new ResizeObserver(fitThread).observe($("hud-chat-log").parentElement);
    $("btn-expand-hud").addEventListener("click", call("toggle_hud", false));
    // While Seadive works, this button only puts the bar away; the task goes on.
    $("btn-quit").addEventListener("click", () => call(lastState && lastState.running ? "minimize_bar" : "quit_app")());
    $("btn-enter-hud").addEventListener("click", async () => {
      if (!api()) return;
      if (document.body.classList.contains("first-setup")) finishSetup();
      showBarError("");
      await api().toggle_hud(true);
      setTimeout(window.__haiFocusInput, 60);
    });

    onChange("model-select", "model", (el) => el.value);
    onChange("hud-speed-select", "action_speed", (el) => el.value);
    onChange("reasoning-select", "reasoning", (el) => el.value);
    $("reasoning-select").addEventListener("change", noteReasoning);
    onChange("hotkey-select", "summon_hotkey", (el) => el.value);
    onChange("max-steps-input", "max_steps", (el) => Number(el.value || 25));
    onChange("wall-time-input", "max_wall_time", (el) => Number(el.value || 300));
    onChange("chk-voice-replies", "voice_replies", (el) => el.checked);
    onChange("chk-mouse-takeover", "mouse_takeover_stop", (el) => el.checked);
    onChange("keep-select", "keep_days", (el) => Number(el.value));
    onChange("chk-updates", "check_updates", (el) => el.checked);
    onChange("chk-hide-capture", "hide_from_capture", (el) => el.checked);

    // Saved shortly after typing stops, so closing the window right away does not lose the text.
    let typing = 0;
    $("instructions-input").addEventListener("input", () => {
      clearTimeout(typing);
      typing = setTimeout(() => save({ custom_instructions: $("instructions-input").value }), 500);
    });
    $("provider-select").addEventListener("change", async () => {
      // Model names belong to one provider, so a switch goes back to automatic.
      const res = await save({ provider: $("provider-select").value, model: "" });
      if (!res || !res.ok) return;
      applyConfig(res.config);
      if (CLOUD[res.config.provider]) noteCloudKey(res.has_cloud_key);
      else checkConnection();
    });
    $("base-url-input").addEventListener("change", async () => {
      const res = await save({ base_url: $("base-url-input").value.trim() });
      if (!res || !res.ok) return;
      $("base-url-input").value = res.config.base_url;
      checkConnection();
    });
    $("btn-key-page").addEventListener("click", call("open_key_page"));
    $("btn-key-delete").addEventListener("click", async () => {
      // The services show a key only once, so it takes a second click.
      const button = $("btn-key-delete");
      if (button.textContent === "Delete key") {
        button.textContent = "Really delete?";
        setTimeout(() => (button.textContent = "Delete key"), 4000);
        return;
      }
      const res = await save({ provider: $("provider-select").value, cloud_key: "" });
      if (!res || !res.ok) return;
      if (res.has_cloud_key) return note("This key comes from your shell, not from Seadive.", true);
      note("Key deleted");
      fillModels([], $("model-select").value);
      noteCloudKey(false);
      checkSetup();
    });
    $("cloud-key-input").addEventListener("change", async () => {
      const res = await save({ provider: $("provider-select").value, cloud_key: $("cloud-key-input").value });
      if (!res || !res.ok) return;
      $("cloud-key-input").value = "";
      noteCloudKey(res.has_cloud_key);
      checkSetup();
    });
    $("api-key-input").addEventListener("change", async () => {
      const res = await save({ api_key: $("api-key-input").value });
      if (!res || !res.ok) return;
      $("api-key-input").value = "";
      $("api-key-input").placeholder = res.has_session_api_key ? "Set" : "Usually not needed";
    });

    $("btn-open-audit").addEventListener("click", call("open_audit_folder"));
    $("btn-crash").addEventListener("click", call("open_crash_report"));
    $("btn-update").addEventListener("click", call("open_update"));
    $("btn-reopen").addEventListener("click", async () => {
      const res = await api().reopen_app();
      if (res && !res.ok) note(res.error, true);
    });
    $("btn-setup-more").addEventListener("click", () => {
      document.body.classList.remove("first-setup");
      document.querySelector("details").open = true;
      $("provider-select").focus();
    });

    // Escape refuses an approval; Cmd/Ctrl+D starts or finishes voice input.
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && approvalId) {
        ev.preventDefault();
        decide(approvalId, false);
      } else if ((ev.metaKey || ev.ctrlKey) && !ev.shiftKey && !ev.altKey && ev.key.toLowerCase() === "d") {
        ev.preventDefault();
        toggleVoice();
      }
    });
  }

  async function init() {
    // The bridge object can exist before its methods do; "pywebviewready" calls this again then.
    if (ready || !api() || typeof api().get_bootstrap !== "function") return;
    ready = true;
    const boot = await api().get_bootstrap();
    applyConfig(boot.config);
    if (boot.config && CLOUD[boot.config.provider]) noteCloudKey(boot.has_cloud_key);
    $("version").textContent = boot.version || "";
    warnAboutPermissions(boot.diagnostics);
    renderState(boot.state);
    if (boot.config && !boot.config.setup_done) {
      document.body.classList.add("first-setup");
      if (await checkSetup()) finishSetup(); // Everything was there already.
      else await api().toggle_hud(false);
    }
  }

  function finishSetup() {
    document.body.classList.remove("first-setup");
    show($("setup"), false);
    api().save_config({ setup_done: true });
  }

  wire();
  window.addEventListener("pywebviewready", init);
  setTimeout(init, 20);
})();
