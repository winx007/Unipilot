const API_BASE =
  window.location.protocol === "file:" ? "http://127.0.0.1:8000" : window.location.origin;

let authToken = sessionStorage.getItem("unipilot_auth_token") || "";
let authUsername = sessionStorage.getItem("unipilot_username") || "";
let authGatePromise = null;
let authGateResolve = null;
let globalProfileImageUrl = "";

async function apiJson(path, options = {}) {
  if (!path.startsWith("/api/auth/")) await requireLogin();
  const headers = { "Content-Type": "application/json", ...(options.headers || {}), ...authHeaders() };
  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (res.status === 401) expireLogin();
    if (Array.isArray(data.detail)) {
      throw new Error(data.detail.map(issue =>
        [issue.loc?.slice(1).join(" "), issue.msg].filter(Boolean).join(": ")
      ).join("\n"));
    }
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function authHeaders() {
  return authToken ? { Authorization: `Bearer ${authToken}` } : {};
}

function expireLogin() {
  authToken = "";
  authUsername = "";
  sessionStorage.removeItem("unipilot_auth_token");
  sessionStorage.removeItem("unipilot_username");
  authGatePromise = null;
  requireLogin();
}

async function loadGlobalProfileShortcut() {
  const avatar = document.getElementById("globalProfileAvatar");
  if (!avatar) return;
  try {
    const profile = await apiJson("/api/scheduler/profile");
    const displayName = profile.name && profile.name !== "Student"
      ? profile.name
      : (sessionStorage.getItem("unipilot_username") || "Profile");
    const words = displayName.trim().split(/\s+/);
    const initials = `${words[0]?.[0] || "P"}${words.length > 1 ? words[words.length - 1][0] : ""}`.toUpperCase();
    const name = document.getElementById("globalProfileName");
    if (name) name.textContent = displayName;
    const shortcut = document.getElementById("globalProfileShortcut");
    if (shortcut) {
      shortcut.title = displayName;
      shortcut.setAttribute("aria-label", `Open profile for ${displayName}`);
    }
    if (globalProfileImageUrl) URL.revokeObjectURL(globalProfileImageUrl);
    globalProfileImageUrl = "";
    if (profile.profile_image_url) {
      const response = await fetch(`${API_BASE}${profile.profile_image_url}`, {
        headers: authHeaders(),
        cache: "no-store",
      });
      if (response.ok) globalProfileImageUrl = URL.createObjectURL(await response.blob());
    }
    avatar.innerHTML = globalProfileImageUrl
      ? `<img src="${escapeHtml(globalProfileImageUrl)}" alt="" />`
      : escapeHtml(initials);
  } catch (_) {
    // Keep the account initials visible if profile details are temporarily unavailable.
  }
}

function renderNav(activePage) {
  const pages = [
    ["index.html", "Home"],
    ["gpa.html", "GPA Predictor"],
    ["wellbeing.html", "Well-Being & Stress"],
    ["rag.html", "University RAG"],
    ["scheduler.html", "AI Study Scheduler"],
  ];
  const nav = document.getElementById("main-nav");
  if (nav) {
    const links = pages
      .map(([href, label]) => `<a href="${href}" class="${href === activePage ? "active" : ""}">${label}</a>`)
      .join("");
    const username = sessionStorage.getItem("unipilot_username") || "Profile";
    const words = username.trim().split(/\s+/);
    const initials = `${words[0]?.[0] || "P"}${words.length > 1 ? words[words.length - 1][0] : ""}`.toUpperCase();
    const title = document.querySelector(".container > h1");
    if (activePage === "scheduler.html" && title) {
      title.innerHTML = '<div>AI <span>Study Scheduler</span></div><small>Plan smarter. Study better. Achieve more.</small>';
    }
    nav.innerHTML = `<a class="brand" href="index.html"><i></i>UniPilot</a><div class="routes">${links}</div><button id="globalProfileShortcut" class="nav-profile-shortcut" onclick="openGlobalProfile()" aria-label="Open profile" title="${escapeHtml(username)}"><span id="globalProfileAvatar" class="profile-shortcut-avatar">${escapeHtml(initials)}</span><span id="globalProfileName">${escapeHtml(username)}</span></button>`;
  }
  document.querySelectorAll("label:not([for])").forEach(label => {
    const field = label.nextElementSibling;
    if (field?.matches("input[id],select[id],textarea[id]")) label.htmlFor = field.id;
  });
  requireLogin().then(loadGlobalProfileShortcut).catch(() => {});
}

function openGlobalProfile() {
  window.location.href = "profile.html";
}

function requireLogin() {
  if (authGatePromise) return authGatePromise;
  authGatePromise = new Promise((resolve) => { authGateResolve = resolve; });
  const gate = document.createElement("div");
  gate.id = "app-auth-gate";
  gate.className = "required-profile-gate";
  gate.innerHTML = `<section class="required-profile-card auth-card" role="dialog" aria-modal="true" aria-labelledby="auth-title">
    <div class="required-profile-mark" aria-hidden="true">✦</div>
    <h2 id="auth-title">Welcome to UniPilot</h2>
    <p id="auth-intro">Sign in to continue.</p>
    <form id="auth-main-form">
      <label for="auth-username">Username</label>
      <input id="auth-username" autocomplete="username" minlength="2" maxlength="40" required />
      <label for="auth-pin">4-digit PIN</label>
      <input id="auth-pin" type="password" inputmode="numeric" pattern="[0-9]{4}" maxlength="4" autocomplete="current-password" required />
      <div id="auth-signup-fields" hidden>
        <label for="auth-question">Your recovery question</label>
        <input id="auth-question" maxlength="200" placeholder="Write a question only you can answer" />
        <label for="auth-answer">Your answer</label>
        <input id="auth-answer" maxlength="200" autocomplete="off" />
        <p class="muted">Answers are normalized to lowercase for matching.</p>
      </div>
      <p id="auth-error" class="error-text" aria-live="polite"></p>
      <button id="auth-submit" type="submit">Log in</button>
    </form>
    <button id="auth-forgot" class="auth-text-button" type="button">Forgot PIN?</button>
    <form id="auth-recovery-form" hidden>
      <h3>Recover your PIN</h3>
      <label for="recovery-username">Username</label>
      <input id="recovery-username" autocomplete="username" required />
      <button id="recovery-question-button" class="secondary" type="button">Show recovery question</button>
      <p id="recovery-question-display" class="recovery-question"></p>
      <label for="recovery-answer">Answer</label>
      <input id="recovery-answer" autocomplete="off" required />
      <label for="recovery-new-pin">New 4-digit PIN</label>
      <input id="recovery-new-pin" type="password" inputmode="numeric" pattern="[0-9]{4}" maxlength="4" required />
      <p id="recovery-error" class="error-text" aria-live="polite"></p>
      <button type="submit">Reset PIN and log in</button>
      <button id="recovery-back" class="auth-text-button" type="button">Back to login</button>
    </form>
  </section>`;
  document.body.appendChild(gate);
  document.querySelector(".container").inert = true;

  const mainForm = gate.querySelector("#auth-main-form");
  const signupFields = gate.querySelector("#auth-signup-fields");
  const error = gate.querySelector("#auth-error");
  const intro = gate.querySelector("#auth-intro");
  const mainButton = gate.querySelector("#auth-submit");
  const recoveryForm = gate.querySelector("#auth-recovery-form");
  let registered = null;

  const finish = (result) => {
    authToken = result.token;
    authUsername = result.username;
    sessionStorage.setItem("unipilot_auth_token", authToken);
    sessionStorage.setItem("unipilot_username", authUsername);
    gate.remove();
    document.querySelector(".container").inert = false;
    const shortcutName = document.getElementById("globalProfileName");
    const shortcutAvatar = document.getElementById("globalProfileAvatar");
    if (shortcutName) shortcutName.textContent = authUsername;
    if (shortcutAvatar) {
      const words = authUsername.trim().split(/\s+/);
      shortcutAvatar.textContent = `${words[0]?.[0] || ""}${words.length > 1 ? words[words.length - 1][0] : ""}`.toUpperCase();
    }
    authGateResolve?.();
    authGateResolve = null;
    authGatePromise = Promise.resolve();
  };

  const showAccountForm = (hasAccount) => {
    registered = hasAccount;
    signupFields.hidden = hasAccount;
    gate.querySelector("#auth-question").required = !hasAccount;
    gate.querySelector("#auth-answer").required = !hasAccount;
    intro.textContent = hasAccount ? "Enter your username and PIN to log in." : "Create your account with a username and 4-digit PIN.";
    mainButton.textContent = hasAccount ? "Log in" : "Create account";
    gate.querySelector("#auth-forgot").hidden = !hasAccount;
  };

  mainForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const username = gate.querySelector("#auth-username").value.trim();
    const pin = gate.querySelector("#auth-pin").value;
    const payload = registered
      ? { username, pin }
      : { username, pin, security_question: gate.querySelector("#auth-question").value.trim(), security_answer: gate.querySelector("#auth-answer").value.trim() };
    const button = mainButton;
    button.disabled = true;
    error.textContent = registered ? "Logging in…" : "Creating account…";
    try {
      const response = await fetch(`${API_BASE}/api/auth/${registered ? "login" : "signup"}`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(result.detail || `Request failed (${response.status})`);
      finish(result);
      window.location.reload();
    } catch (err) {
      error.textContent = err.message;
    } finally {
      button.disabled = false;
    }
  });

  gate.querySelector("#auth-forgot").addEventListener("click", () => {
    mainForm.hidden = true;
    gate.querySelector("#auth-forgot").hidden = true;
    recoveryForm.hidden = false;
    gate.querySelector("#recovery-username").value = gate.querySelector("#auth-username").value;
    gate.querySelector("#recovery-username").focus();
  });
  gate.querySelector("#recovery-back").addEventListener("click", () => {
    recoveryForm.hidden = true;
    mainForm.hidden = false;
    gate.querySelector("#auth-forgot").hidden = false;
  });
  gate.querySelector("#recovery-question-button").addEventListener("click", async () => {
    const username = gate.querySelector("#recovery-username").value.trim();
    const display = gate.querySelector("#recovery-question-display");
    try {
      const response = await fetch(`${API_BASE}/api/auth/recovery-question`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ username }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
      display.textContent = data.question;
    } catch (err) { gate.querySelector("#recovery-error").textContent = err.message; }
  });
  recoveryForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const payload = {
      username: gate.querySelector("#recovery-username").value.trim(),
      answer: gate.querySelector("#recovery-answer").value,
      new_pin: gate.querySelector("#recovery-new-pin").value,
    };
    const recoveryError = gate.querySelector("#recovery-error");
    try {
      const response = await fetch(`${API_BASE}/api/auth/recover-pin`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(result.detail || `Request failed (${response.status})`);
      finish(result);
      window.location.reload();
    } catch (err) { recoveryError.textContent = err.message; }
  });

  (async () => {
    try {
      if (authToken) {
        const response = await fetch(`${API_BASE}/api/auth/session`, { headers: authHeaders() });
        if (response.ok) {
          const session = await response.json();
          finish({ token: authToken, username: session.username });
          return;
        }
        sessionStorage.removeItem("unipilot_auth_token");
        sessionStorage.removeItem("unipilot_username");
        authToken = "";
      }
      const response = await fetch(`${API_BASE}/api/auth/state`);
      const state = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(state.detail || `Account check failed (${response.status})`);
      showAccountForm(Boolean(state.registered));
      gate.querySelector("#auth-username").focus();
    } catch (err) {
      error.textContent = `${err.message}. Start the backend, then reload this page.`;
      mainButton.disabled = true;
    }
  })();

  return authGatePromise;
}

function showActionError(error, targetId) {
  const target = targetId && document.getElementById(targetId);
  const message = error?.message || String(error);
  if (target) target.textContent = message;
  else window.alert(`Request failed: ${message}`);
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[char]);
}
