const byId = (id) => document.getElementById(id);
const form = byId("distance-form");
const nearInput = byId("near");
const farInput = byId("far");
const camera = byId("camera");
const commands = Array.from(document.querySelectorAll("[data-command]"));
let online = false;
let editing = false;
let saving = false;
let cameraRetryAt = 0;

const labels = {
  observe: "观察模式", live: "真机模式",
  forward: "前进", hold: "保持", turn_left: "左转", turn_right: "右转", stop: "停车",
  idle: "待命", standby: "待机", shadow: "决策预览", armed: "运动已启用",
  arming: "正在取得控制权", stopping: "正在停车", stop_unconfirmed: "停车回报未确认", estop: "急停",
  startup: "系统启动", frame_timeout: "相机数据超时", perception_timeout: "感知数据超时",
  waiting_for_frame: "等待新帧", target_lost: "目标丢失", target_ambiguous: "目标不明确",
  ambiguous_target: "目标不明确", target_or_depth_lost: "目标或深度丢失", invalid_depth: "深度无效",
  invalid_frame: "相机帧错误", inference_error: "检测失败", too_close: "目标过近",
  operator_stop: "操作员停车", operator_end: "操作员释放目标", obstacle: "前方有障碍",
  forward_coverage_lost: "前方深度覆盖不足", distance_band_changed: "已调整距离区间",
  calibration_required: "待现场标定", hardware_disabled: "步态未启用",
  walking_ready: "行走准备就绪", step_complete: "步态完成", head: "头部调整",
  invalid_distance_band: "请输入大于零的距离，上限须高于下限。",
  follower_unavailable: "跟随节点暂不可用。", request_failed: "请求失败，请检查连接。",
};

function label(value) {
  return value ? labels[value] ?? value : "—";
}

function numeric(value, precision, suffix = "") {
  return Number.isFinite(value) ? value.toFixed(precision) + suffix : "—";
}

function updateVideo(available) {
  if (!available) {
    camera.removeAttribute("src");
    camera.hidden = true;
    byId("camera-placeholder").hidden = false;
  } else if (!camera.hasAttribute("src") && Date.now() >= cameraRetryAt) {
    camera.src = "/video.mjpg";
  }
}

camera.addEventListener("load", () => {
  camera.hidden = false;
  byId("camera-placeholder").hidden = true;
});
camera.addEventListener("error", () => {
  cameraRetryAt = Date.now() + 1000;
  updateVideo(false);
});

function setActions() {
  byId("save").disabled = !online || saving;
  commands.forEach((button) => { button.disabled = !online; });
}

function render(data) {
  online = data.online === true;
  const status = data.status || {};
  const target = data.target || {};
  const motion = data.motion || {};
  byId("connection").classList.toggle("online", online);
  byId("connection-label").textContent = online ? "机器人已连接" : "等待机器人";
  byId("mode").textContent = status.mode ? label(status.mode) : "等待数据";
  byId("distance").textContent = numeric(target.distance_m, 2, " m");
  byId("track").textContent = Number.isInteger(target.track_id) ? "#" + target.track_id : "—";
  byId("latency").textContent = numeric(status.latency_ms, 0, " ms");
  byId("tracking").textContent = online ? (status.enabled ? "运行中" : "待命") : "—";
  byId("decision").textContent = label(status.decision);
  byId("decision").dataset.tone = status.decision === "stop" ? "stop" : (status.decision ? "move" : "");
  const motionStop = ["stopping", "stop_unconfirmed", "estop"].includes(motion.phase);
  const reason = motionStop ? motion.reason : status.stop_reason;
  byId("stop-reason").textContent = label(reason);
  const motionAction = motion.action && motion.action !== "none" ? " · " + label(motion.action) : "";
  byId("motion").textContent = motion.phase ? label(motion.phase) + motionAction : (online ? "未启用" : "—");
  byId("steps").textContent = Number.isInteger(motion.steps) ? String(motion.steps) : "—";
  if (Number.isFinite(status.near_m) && Number.isFinite(status.far_m)) {
    byId("applied-band").textContent = status.near_m.toFixed(2) + "–" + status.far_m.toFixed(2) + " m";
    if (!editing && !saving) {
      nearInput.value = status.near_m.toFixed(2);
      farInput.value = status.far_m.toFixed(2);
    }
  } else {
    byId("applied-band").textContent = "—";
  }
  setActions();
  updateVideo(data.video === true);
}

async function poll() {
  try {
    const response = await fetch("/api/status", { signal: AbortSignal.timeout(3000) });
    if (!response.ok) throw new Error("request_failed");
    render(await response.json());
  } catch {
    render({});
  } finally {
    setTimeout(poll, 500);
  }
}

async function post(path, data) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
    signal: AbortSignal.timeout(4000),
  });
  const result = await response.json();
  if (!response.ok || !result.ok) throw new Error(result.error || "request_failed");
}

function feedback(id, message, error = false) {
  const output = byId(id);
  output.textContent = message;
  output.dataset.tone = error ? "error" : "ok";
}

form.addEventListener("input", () => { editing = true; });
document.querySelectorAll("[data-near]").forEach((button) => button.addEventListener("click", () => {
  nearInput.value = button.dataset.near;
  farInput.value = button.dataset.far;
  editing = true;
  feedback("settings-feedback", "");
}));

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!online || saving) return;
  const near = nearInput.valueAsNumber;
  const far = farInput.valueAsNumber;
  if (!(near > 0 && far > near)) {
    feedback("settings-feedback", label("invalid_distance_band"), true);
    return;
  }
  saving = true;
  setActions();
  try {
    await post("/api/distance", { near_m: near, far_m: far });
    editing = false;
    feedback("settings-feedback", "已应用到本次运行");
  } catch (error) {
    feedback("settings-feedback", labels[error.message] || label("request_failed"), true);
  } finally {
    saving = false;
    setActions();
  }
});

commands.forEach((button) => button.addEventListener("click", async () => {
  try {
    await post("/api/tracking", { command: button.dataset.command });
    feedback("tracking-feedback", button.textContent + "指令已发送");
  } catch (error) {
    feedback("tracking-feedback", labels[error.message] || label("request_failed"), true);
  }
}));

poll();
