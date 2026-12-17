const byId = (id) => document.getElementById(id);
const form = byId("distance-form");
const nearInput = byId("near");
const farInput = byId("far");
const camera = byId("camera");
const strideForm = byId("stride-form");
const forwardInput = byId("forward-step");
const approachInput = byId("approach-step");
const stridePresets = Array.from(strideForm.querySelectorAll("[data-forward]"));
let editingStride = false;
let savingStride = false;
let strideReady = false;
const commands = Array.from(document.querySelectorAll("[data-command]"));
const motionCommands = Array.from(document.querySelectorAll("[data-motion]"));
let online = false;
let editing = false;
let saving = false;
const connectMotion = byId("connect-motion");
let connectingMotion = false;
let sendingMotion = false;
let sendingStop = false;
let motionStopAvailable = false;
let motionArmError = "motion_unavailable";
let motionArmOnceError = motionArmError;
let cameraRetryAt = 0;

const labels = {
  observe: "观察模式", live: "真机模式", field_test: "现场实测 · 人工看护",
  forward: "前进", hold: "保持", turn_left: "左转", turn_right: "右转", stop: "停车",
  idle: "待命", standby: "待机", shadow: "决策预览", armed: "运动已启用",
  waiting_for_depth: "持续跟随已开启",
  waiting_for_target: "持续跟随 · 等待原目标",
  recovering: "正在确认站定",
  arming: "正在取得控制权", stopping: "正在停车", stop_unconfirmed: "停车回报未确认", estop: "急停",
  startup: "系统启动", frame_timeout: "相机数据超时", perception_timeout: "感知数据超时",
  target_searching: "等待原目标返回", reid_confirming: "正在复核新轨迹",
  reid_crop: "等待清晰的单人画面", reid_mismatch: "外观不符，继续等待原目标",
  reid_ambiguous: "多人同框，暂不恢复跟随",
  reid_color: "衣着颜色差异较大，请调整朝向或光照",
  reid_low_score: "相似度不足，请保持入镜并尝试原来的朝向",
  target_confirming: "正在确认目标", target_recovering: "正在复核原目标",
  target_overlap: "多人重叠，等待分开", target_mismatch: "目标外观或位置变化过大",
  target_id_missing: "画面中未找到原 ID", target_recovery_depth: "等待原目标深度",
  target_stale: "等待新画面", target_reselect: "原目标已超时，请重新选人",
  waiting_for_frame: "等待新帧", target_lost: "目标丢失", target_ambiguous: "目标不明确",
  ambiguous_target: "目标不明确", target_or_depth_lost: "目标或深度丢失", invalid_depth: "深度无效",
  waiting_for_target_depth: "暂停发步，等待目标深度", target_depth_timeout: "目标深度恢复超时",
  target_changed: "目标轨迹变更",
  view_obstructed: "视野受遮挡或测距无效，等待清晰画面",
  invalid_frame: "相机帧错误", inference_error: "检测失败", too_close: "目标过近",
  operator_stop: "操作员停车", operator_end: "操作员释放目标", obstacle: "前方有障碍",
  forward_coverage_lost: "前方深度覆盖不足", distance_band_changed: "已调整距离区间",
  calibration_required: "待现场标定", hardware_disabled: "步态未启用",
  connection_required: "连接后保持待机，开始跟随需另行操作",
  bodyhub_busy: "BodyHub 尚未回到空闲状态，请确认机器人已停稳后重试。",
  bodyhub_unavailable: "无法读取 BodyHub 状态，请检查机器人启动情况。",
  motion_unavailable: "步态节点未连接", motion_busy: "步态会话已启用或尚未回到待机",
  tracking_required: "请先开始识别", target_required: "等待锁定目标", target_depth_required: "等待目标的有效深度",
  walking_ready: "行走准备就绪", step_complete: "步态完成", head: "头部调整",
  prepared_for_departure: "目标正在远离，已提前准备起步",
  walking_ready_hold: "短时保留行走就绪", walking_resume_retry: "步态请求未恢复，重新准备起步",
  approach_braking: "接近目标，提前收步", bodyhub_cycle_ended: "BodyHub 结束当前步态段",
  walking_feedback_timeout: "步态结束反馈超时", walking_feedback_recovered: "已确认站定，等待新画面恢复跟随",
  gait_request_timeout: "等待步态请求超时", trial_timeout: "跟随会话超时", single_step_complete: "单步完成",
  turn_pending: "等待偏角稳定", distance_band: "进入跟随距离区间", standing: "站定",
  invalid_stride: "步幅范围为 0.5–5.0 cm，接近步幅不能大于直行步幅。",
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

const switches = document.querySelectorAll(".settings-switch button");
switches.forEach((button) => button.addEventListener("click", () => {
  switches.forEach((item) => {
    item.setAttribute("aria-pressed", String(item === button));
    byId(item.getAttribute("aria-controls")).hidden = item !== button;
  });
}));

function renderStride(motion) {
  const available = online && motionStopAvailable && motion.hardware_enabled === true
    && Number.isFinite(motion.forward_step_m) && Number.isFinite(motion.approach_step_m);
  strideReady = available && motion.phase === "standby";
  byId("stride-hint").textContent = !available ? "连接并启用步态节点后可调整。"
    : !strideReady ? "请先停止跟随，待步态回到待机后再调整。"
    : "范围 0.5–5.0 cm。接近目标时使用较小步幅。";
  if (!available) {
    byId("applied-stride").textContent = "—";
    return;
  }
  const forward = (motion.forward_step_m * 100).toFixed(1);
  const approach = (motion.approach_step_m * 100).toFixed(1);
  byId("applied-stride").textContent = forward + " / " + approach + " cm";
  if (!editingStride && !savingStride) {
    forwardInput.value = forward;
    approachInput.value = approach;
  }
}

function setActions() {
  const locked = !strideReady || savingStride || sendingMotion || sendingStop;
  [forwardInput, approachInput, ...stridePresets, byId("save-stride")].forEach((control) => {
    control.disabled = locked;
  });
  byId("save").disabled = !online || saving;
  commands.forEach((button) => { button.disabled = !online; });
  motionCommands.forEach((button) => {
    if (button.dataset.motion === "stop") {
      button.disabled = !motionStopAvailable || sendingStop;
      return;
    }
    const reason = button.dataset.motion === "arm_once" ? motionArmOnceError : motionArmError;
    button.disabled = !online || savingStride || sendingMotion || sendingStop || Boolean(reason);
  });
}

function renderMotionLink(motion) {
  const state = byId("motion-link-state");
  const reachable = motionStopAvailable && Boolean(motion.phase);
  const connected = reachable && motion.hardware_enabled === true;
  const pending = reachable && motion.connection_pending === true;
  state.classList.toggle("connected", connected);
  state.textContent = connected ? "已连接" : !online ? "等待数据"
    : !reachable ? "离线" : !pending ? "未启用" : connectingMotion ? "连接中…" : "未连接";
  connectMotion.hidden = connected || !pending;
  connectMotion.disabled = !online || !pending || connectingMotion || motion.phase !== "standby";
  connectMotion.textContent = connectingMotion ? "正在连接…" : "连接步态节点";
}

function render(data) {
  online = data.online === true;
  const status = data.status || {};
  const target = data.target || {};
  const motion = data.motion || {};
  motionArmError = data.motion_arm_error ?? "motion_unavailable";
  motionArmOnceError = data.motion_arm_once_error ?? motionArmError;
  motionStopAvailable = data.motion_stop_available === true;
  renderMotionLink(motion);
  renderStride(motion);
  byId("connection").classList.toggle("online", online);
  byId("connection-label").textContent = online ? "机器人已连接" : "等待机器人";
  byId("mode").textContent = status.mode ? label(status.mode) : "等待数据";
  byId("distance").textContent = numeric(target.distance_m, 2, " m");
  byId("track").textContent = status.enabled && Number.isInteger(target.track_id) ? "#" + target.track_id : "—";
  byId("latency").textContent = numeric(status.latency_ms, 0, " ms");
  byId("tracking").textContent = online ? (status.enabled ? "运行中" : "待命") : "—";
  byId("decision").textContent = label(status.decision);
  byId("decision").dataset.tone = status.decision === "stop" ? "stop" : (status.decision ? "move" : "");
  const motionStop = ["waiting_for_depth", "waiting_for_target", "recovering", "stopping", "stop_unconfirmed", "estop"].includes(motion.phase)
    || (motion.phase === "standby" && motion.reason && motion.reason !== "startup");
  const motionHold = motion.phase === "armed" && motion.action === "hold" && motion.reason;
  const trackingInStandby = motion.phase === "standby" && status.enabled
    && ["startup", "operator_stop", "operator_end"].includes(motion.reason);
  const trackWait = (motion.phase === "waiting_for_target" || trackingInStandby) && status.stop_reason;
  const reason = !trackWait && (motionStop || motionHold) ? motion.reason : status.stop_reason;
  byId("stop-reason").textContent = label(reason);
  const motionAction = motion.action && motion.action !== "none" ? " · " + label(motion.action) : "";
  byId("motion").textContent = motion.connection_pending && motion.phase === "standby"
    ? "等待连接" : motion.phase ? label(motion.phase) + motionAction : (online ? "未启用" : "—");
  let motionHint = "";
  if (online && status.stop_reason === "target_reselect" && ["waiting_for_target", "standby"].includes(motion.phase)) {
    motionHint = motion.phase === "standby"
      ? "点击「释放目标」，让原目标居中，再点「开始识别」"
      : "先停止跟随，待步态停止后释放目标，再重新开始识别";
  } else if (online && status.mode === "observe" && !data.motion) {
    motionHint = "观察模式仅支持识别，请使用按需连接配置启动控制台";
  } else if (online && motionArmError && motionArmError !== "motion_busy") {
    motionHint = label(motionArmError);
  } else if (online && !motionArmError && motionArmOnceError === "target_depth_required") {
    motionHint = "可先开启持续跟随，深度恢复后才会发步";
  } else if (online && !motionArmError && motionArmOnceError === "too_close") {
    motionHint = "可先开启持续跟随，目标退到合适距离后才会发步";
  }
  byId("motion-hint").textContent = motionHint;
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

function editStride() {
  editingStride = true;
  feedback("stride-feedback", "尚未应用");
}

strideForm.addEventListener("input", editStride);
stridePresets.forEach((button) => button.addEventListener("click", () => {
  forwardInput.value = button.dataset.forward;
  approachInput.value = button.dataset.approach;
  editStride();
}));

strideForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (byId("save-stride").disabled) return;
  const forward = forwardInput.valueAsNumber;
  const approach = approachInput.valueAsNumber;
  if (!(approach >= 0.5 && approach <= forward && forward <= 5)) {
    feedback("stride-feedback", label("invalid_stride"), true);
    return;
  }
  savingStride = true;
  setActions();
  try {
    await post("/api/stride", {
      forward_step_m: Math.round(forward * 10) / 1000,
      approach_step_m: Math.round(approach * 10) / 1000,
    });
    editingStride = false;
    feedback("stride-feedback", "已应用到本次运行，重启后恢复配置值。");
  } catch (error) {
    feedback("stride-feedback", labels[error.message] || label("request_failed"), true);
  } finally {
    savingStride = false;
    setActions();
  }
});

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

connectMotion.addEventListener("click", async () => {
  if (connectMotion.disabled || connectingMotion) return;
  connectingMotion = true;
  connectMotion.disabled = true;
  connectMotion.textContent = "正在连接…";
  feedback("tracking-feedback", "正在检查 BodyHub 状态…");
  try {
    await post("/api/motion/connect", {});
    feedback("tracking-feedback", "步态节点已连接，未启动跟随");
  } catch (error) {
    feedback("tracking-feedback", labels[error.message] || label("request_failed"), true);
  } finally {
    connectingMotion = false;
    // The next status poll confirms the link before enabling any controls.
  }
});

motionCommands.forEach((button) => button.addEventListener("click", async () => {
  if (button.disabled) return;
  const stopping = button.dataset.motion === "stop";
  if (stopping) sendingStop = true;
  else sendingMotion = true;
  setActions();
  try {
    await post("/api/motion", { command: button.dataset.motion });
    feedback("tracking-feedback", button.textContent + "指令已发送");
  } catch (error) {
    feedback("tracking-feedback", labels[error.message] || label("request_failed"), true);
  } finally {
    if (stopping) sendingStop = false;
    else sendingMotion = false;
    setActions();
  }
}));

poll();
