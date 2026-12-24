const NAV_ITEMS = [
  ["overview", "Overview", "Unified core, conversation & live execution"],
  ["agents", "AI Agents", "Manage permanent & dynamic specialized agents"],
  ["registry", "Agent Registry", "Capabilities, roles & model assignments"],
  ["tasks", "Tasks", "Pending tasks & scheduled reminders"],
  ["workflows", "Workflows", "Execution plans, dependencies & run status"],
  ["comms", "Agent Communication", "Inter-agent messages & evidence"],
  ["memory", "Memory", "User, agent, shared & workflow memory"],
  ["tools", "Tools", "Registered tools & risk tiers"],
  ["automation", "Browser Automation", "Screen observation & safe web actions"],
  ["integrations", "Integrations", "Connected external services & scopes"],
  ["approvals", "Approvals", "Pending authorization requests"],
  ["activity", "Activity History", "Execution runs & trace log"],
  ["analytics", "Analytics", "Usage metrics & model latency"],
  ["monitoring", "System Monitoring", "Live CPU, memory, disk & health"],
  ["settings", "Settings", "Brain provider, fallbacks & security policy"],
];

const shellEl = document.querySelector(".shell");
const sidebarToggle = document.getElementById("sidebarToggle");
const navList = document.getElementById("navList");
const viewOverview = document.getElementById("view-overview");
const viewPanel = document.getElementById("view-panel");
const panelTitle = document.getElementById("panelTitle");
const panelSubtitle = document.getElementById("panelSubtitle");
const panelSearch = document.getElementById("panelSearch");
const panelRefresh = document.getElementById("panelRefresh");
const panelBody = document.getElementById("panelBody");
const overviewKpis = document.getElementById("overviewKpis");
const agentCountVal = document.getElementById("agentCountVal");

let activeView = "overview";
let searchTerm = "";

async function fetchJSON(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderSidebar() {
  if (!navList) return;
  navList.innerHTML = "";
  for (const [id, label] of NAV_ITEMS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `nav-item${id === activeView ? " active" : ""}`;
    btn.textContent = label;
    btn.addEventListener("click", () => selectView(id));
    navList.appendChild(btn);
  }
}

async function refreshOverviewKpis() {
  try {
    const sum = await fetchJSON("/api/cc/summary");
    if (agentCountVal) agentCountVal.textContent = `${sum.active_agents_count}`;
    if (overviewKpis) {
      overviewKpis.innerHTML = `
        <div class="kpi-mini"><span>Agents</span><strong>${sum.active_agents_count}/${sum.agents_count}</strong></div>
        <div class="kpi-mini"><span>Tools</span><strong>${sum.tools_count}</strong></div>
        <div class="kpi-mini"><span>Memory</span><strong>${sum.facts_count}</strong></div>
        <div class="kpi-mini"><span>Tasks</span><strong>${sum.reminders_count}</strong></div>
      `;
    }
  } catch {
    // Keep silent if offline/booting
  }
}

function selectView(id) {
  activeView = id;
  searchTerm = "";
  if (panelSearch) panelSearch.value = "";
  renderSidebar();
  if (id === "overview") {
    viewOverview.hidden = false;
    viewPanel.hidden = true;
    refreshOverviewKpis();
    return;
  }
  viewOverview.hidden = true;
  viewPanel.hidden = false;
  renderPanel(id);
}

function pendingContractCard(title, endpoint) {
  return `
    <div class="cc-card">
      <strong>${esc(title)}</strong>
      <p class="muted">No simulated data shown. Backend REST contract pending: <code>${esc(endpoint)}</code>.</p>
    </div>`;
}

async function renderPanel(id) {
  const meta = NAV_ITEMS.find(([k]) => k === id) || [id, id, ""];
  panelTitle.textContent = meta[1];
  panelSubtitle.textContent = meta[2];
  const searchable = new Set(["agents", "registry", "memory", "tools"]);
  panelSearch.hidden = !searchable.has(id);
  panelBody.innerHTML = `<div class="cc-card"><p class="muted">Loading ${esc(meta[1])}…</p></div>`;

  try {
    if (id === "agents" || id === "registry") {
      const agents = await fetchJSON("/api/cc/agents");
      const q = searchTerm.toLowerCase();
      const filtered = agents.filter(
        (a) =>
          !q ||
          a.name.toLowerCase().includes(q) ||
          a.role.toLowerCase().includes(q) ||
          (a.capabilities || []).some((c) => c.toLowerCase().includes(q))
      );
      panelBody.innerHTML = `
        <form id="ccCreateAgent" class="cc-card">
          <strong>Create Dynamic Agent</strong>
          <div class="cc-form-row">
            <input id="ccNewName" placeholder="Name (e.g. SecurityBot)" required />
            <input id="ccNewRole" placeholder="Role / Responsibility" required />
            <input id="ccNewCaps" placeholder="Capabilities (comma-separated)" />
            <button class="btn primary" type="submit">Create Agent</button>
          </div>
        </form>
        <div class="cc-grid">
          ${
            filtered.length
              ? filtered
                  .map(
                    (a) => `
              <div class="cc-card">
                <div class="cc-row">
                  <strong>${esc(a.name)}</strong>
                  <span class="cc-badge ${a.active ? "ok" : "off"}">${esc(a.kind)} · ${esc(a.status)}</span>
                </div>
                <span class="muted">${esc(a.role)}</span>
                <span class="small muted">Capabilities: ${esc((a.capabilities || []).join(", ") || "none")}</span>
                <span class="small muted">Tools: ${esc((a.tools || []).join(", ") || "none")}</span>
                <span class="small muted">Model: <code>${esc(a.model_config_spec?.model || "default")}</code></span>
                <div class="cc-form-row">
                  <button class="btn small ghost" data-act="${a.active ? "deactivate" : "activate"}" data-id="${esc(a.id)}">
                    ${a.active ? "Deactivate" : "Activate"}
                  </button>
                </div>
              </div>`
                  )
                  .join("")
              : `<div class="cc-card"><p class="muted">No matching agents.</p></div>`
          }
        </div>`;

      document.getElementById("ccCreateAgent")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const name = document.getElementById("ccNewName").value.trim();
        const role = document.getElementById("ccNewRole").value.trim();
        const capsRaw = document.getElementById("ccNewCaps").value.trim();
        const capabilities = capsRaw ? capsRaw.split(",").map((s) => s.trim()).filter(Boolean) : [];
        await fetchJSON("/api/cc/agents", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, role, capabilities }),
        });
        renderPanel(id);
        refreshOverviewKpis();
      });

      panelBody.querySelectorAll("button[data-act]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const { act, id: agentId } = btn.dataset;
          await fetchJSON(`/api/cc/agents/${agentId}/${act}`, { method: "POST" });
          renderPanel(id);
          refreshOverviewKpis();
        });
      });
    } else if (id === "tasks") {
      const rems = await fetchJSON("/api/reminders");
      panelBody.innerHTML = rems.length
        ? `<div class="cc-grid">${rems
            .map(
              (r) =>
                `<div class="cc-card"><strong>${esc(r.text)}</strong><span class="small muted">ID: ${esc(r.id)}</span></div>`
            )
            .join("")}</div>`
        : `<div class="cc-card"><p class="muted">No pending tasks or reminders.</p></div>`;
    } else if (id === "memory") {
      const facts = await fetchJSON("/api/memory");
      const q = searchTerm.toLowerCase();
      const filtered = facts.filter(
        (f) =>
          !q ||
          f.key.toLowerCase().includes(q) ||
          f.value.toLowerCase().includes(q) ||
          f.category.toLowerCase().includes(q)
      );
      panelBody.innerHTML = filtered.length
        ? `<div class="cc-grid">${filtered
            .map(
              (f) =>
                `<div class="cc-card"><div class="cc-row"><span class="cc-badge ok">${esc(f.category)}</span></div><strong>${esc(f.key)}</strong><span class="muted">${esc(f.value)}</span></div>`
            )
            .join("")}</div>`
        : `<div class="cc-card"><p class="muted">No memory records match your filter.</p></div>`;
    } else if (id === "tools") {
      const tools = await fetchJSON("/api/tools");
      const q = searchTerm.toLowerCase();
      const filtered = tools.filter(
        (t) => !q || t.name.toLowerCase().includes(q) || t.description.toLowerCase().includes(q)
      );
      panelBody.innerHTML = `<div class="cc-grid">${filtered
        .map(
          (t) => `
          <div class="cc-card">
            <div class="cc-row"><strong>${esc(t.name)}</strong><span class="cc-badge ${t.risk === "safe" ? "ok" : "warn"}">${esc(t.risk)}</span></div>
            <span class="small muted">${esc(t.description)}</span>
          </div>`
        )
        .join("")}</div>`;
    } else if (id === "approvals") {
      const pending = await fetchJSON("/api/approvals");
      panelBody.innerHTML = pending.length
        ? `<div class="cc-grid">${pending
            .map(
              (p) => `
            <div class="cc-card">
              <div class="cc-row"><strong>${esc(p.tool)}</strong><span class="cc-badge warn">${esc(p.risk)}</span></div>
              <pre class="small">${esc(JSON.stringify(p.args, null, 2))}</pre>
            </div>`
            )
            .join("")}</div>`
        : `<div class="cc-card"><p class="muted">No pending approval requests.</p></div>`;
    } else if (id === "activity") {
      const runs = await fetchJSON("/api/runs");
      panelBody.innerHTML = runs.length
        ? `<div class="cc-grid">${runs
            .map(
              (r) => `
            <div class="cc-card">
              <div class="cc-row"><strong>${esc(r.id)}</strong><span class="cc-badge ${r.ok ? "ok" : "warn"}">${r.ok ? "ok" : "error"}</span></div>
              <span class="small muted">${esc(r.user_text || r.summary || "")}</span>
            </div>`
            )
            .join("")}</div>`
        : `<div class="cc-card"><p class="muted">No recorded runs yet.</p></div>`;
    } else if (id === "analytics") {
      const stats = await fetchJSON("/api/stats");
      panelBody.innerHTML = `<div class="cc-card"><strong>Usage & Trace Statistics</strong><pre>${esc(JSON.stringify(stats, null, 2))}</pre></div>`;
    } else if (id === "monitoring") {
      const [res, sum] = await Promise.all([
        fetchJSON("/api/cc/resources"),
        fetchJSON("/api/cc/summary"),
      ]);
      panelBody.innerHTML = `
        <div class="cc-grid">
          <div class="cc-card"><span class="muted">CPU Usage</span><strong>${res.cpu_percent}%</strong></div>
          <div class="cc-card"><span class="muted">Memory Usage</span><strong>${res.memory_percent}%</strong></div>
          <div class="cc-card"><span class="muted">Disk Usage</span><strong>${res.disk_percent}%</strong></div>
          <div class="cc-card"><span class="muted">Brain Mode</span><strong>${esc(sum.mode)}</strong></div>
        </div>`;
    } else if (id === "settings") {
      const cfg = await fetchJSON("/api/cc/config");
      panelBody.innerHTML = `
        <div class="cc-card">
          <strong>Brain & Model Configuration</strong>
          <span>Provider: <b>${esc(cfg.provider)}</b> · Primary: <code>${esc(cfg.model)}</code></span>
          <span>Fallbacks: <code>${esc(cfg.fallback_models.join(" → "))}</code></span>
          <span>Approval Mode: <b>${esc(cfg.approval_mode)}</b> · Timeout: <b>${cfg.approval_timeout_s}s</b></span>
          <span>Shell Allowlist: <code>${esc(cfg.shell_allowlist.join(", "))}</code></span>
          <div class="cc-form-row"><button id="ccOpenKeyBtn" class="btn primary" type="button">Configure API Key</button></div>
        </div>`;
      document.getElementById("ccOpenKeyBtn")?.addEventListener("click", () => {
        document.getElementById("mode")?.click();
      });
    } else if (id === "automation") {
      panelBody.innerHTML = `
        <div class="cc-card">
          <strong>Screen Observation & Browser Automation</strong>
          <p class="muted">Use the screen-share button in the Overview composer or delegate browser tasks via the chat.</p>
          <div class="cc-form-row"><button id="ccTriggerEye" class="btn primary" type="button">Toggle Screen Share</button></div>
        </div>`;
      document.getElementById("ccTriggerEye")?.addEventListener("click", () => {
        document.getElementById("eyeBtn")?.click();
      });
    } else if (id === "workflows") {
      panelBody.innerHTML = pendingContractCard("Workflow Orchestration Controls", "/api/cc/workflows");
    } else if (id === "comms") {
      panelBody.innerHTML = pendingContractCard("Agent Communication Viewer", "/api/cc/comms");
    } else if (id === "integrations") {
      panelBody.innerHTML = pendingContractCard("Integration Manager", "/api/cc/integrations");
    }
  } catch (err) {
    panelBody.innerHTML = `<div class="cc-card"><strong>Error</strong><p class="muted">${esc(err.message)}</p></div>`;
  }
}

sidebarToggle?.addEventListener("click", () => {
  if (window.innerWidth <= 820) {
    shellEl?.classList.toggle("open-mobile");
  } else {
    shellEl?.classList.toggle("collapsed");
  }
});

document.getElementById("agentCountBtn")?.addEventListener("click", () => selectView("agents"));
document.getElementById("settingsNavBtn")?.addEventListener("click", () => selectView("settings"));
panelRefresh?.addEventListener("click", () => renderPanel(activeView));
panelSearch?.addEventListener("input", (e) => {
  searchTerm = e.target.value;
  renderPanel(activeView);
});

renderSidebar();
refreshOverviewKpis();
setInterval(refreshOverviewKpis, 10000);
