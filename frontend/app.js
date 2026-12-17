class SnakeLabApp {
  constructor() {
    this.gameCanvas = document.getElementById("gameCanvas");
    this.networkCanvas = document.getElementById("networkCanvas");
    this.chartCanvas = document.getElementById("chartCanvas");
    this.deathSnapshotCanvas = document.getElementById("deathSnapshotCanvas");

    this.gameCtx = this.getCanvasContext(this.gameCanvas);
    this.networkCtx = this.getCanvasContext(this.networkCanvas);
    this.chartCtx = this.getCanvasContext(this.chartCanvas);
    this.deathSnapshotCtx = this.getCanvasContext(this.deathSnapshotCanvas);

    this.agentModeSelect = document.getElementById("agentMode");
    this.smartModelControl = document.getElementById("smartModelControl");
    this.smartModelTrigger = document.getElementById("smartModelTrigger");
    this.smartModelActiveLabel = document.getElementById("smartModelActiveLabel");
    this.smartModelPopover = document.getElementById("smartModelPopover");
    this.smartModelCount = document.getElementById("smartModelCount");
    this.smartModelList = document.getElementById("smartModelList");
    this.boardSizeSelect = document.getElementById("boardSize");
    this.speedControl = document.getElementById("speedControl");
    this.speedPresetLabel = document.getElementById("speedPresetLabel");
    this.speedRange = document.getElementById("speedRange");
    this.runToggle = document.getElementById("runToggle");
    this.aiModeButton = document.getElementById("aiMode");
    this.trainToggle = document.getElementById("trainToggle");
    this.evalGreedyButton = document.getElementById("evalGreedy");
    this.evalResultBar = document.getElementById("evalResultBar");
    this.resetAgentButton = document.getElementById("resetAgent");
    this.restartBackendButton = document.getElementById("restartBackend");
    this.shutdownBackendButton = document.getElementById("shutdownBackend");
    this.weightHeaderDivider = document.getElementById("weightHeaderDivider");
    this.weightFileControl = document.getElementById("weightFileControl");
    this.weightMenuTrigger = document.getElementById("weightMenuTrigger");
    this.weightActiveLabel = document.getElementById("weightActiveLabel");
    this.weightMultiboardTag = document.getElementById("weightMultiboardTag");
    this.weightPopover = document.getElementById("weightPopover");
    this.weightPopoverTitle = document.getElementById("weightPopoverTitle");
    this.weightFileCount = document.getElementById("weightFileCount");
    this.weightFileList = document.getElementById("weightFileList");
    this.weightCreateForm = document.getElementById("weightCreateForm");
    this.weightNameInput = document.getElementById("weightNameInput");
    this.weightCreateMbBtn = document.getElementById("weightCreateMbBtn");
    this.weightCreateMbText = document.getElementById("weightCreateMbText");
    this.weightCreateNewBtn = document.getElementById("weightCreateNewBtn");

    this.networkPanel = document.getElementById("networkPanel");
    this.networkGraphCard = document.getElementById("networkGraphCard");

    this.deviceBadge = document.getElementById("deviceBadge");
    this.boardSizeBadge = document.getElementById("boardSizeBadge");
    this.inputGridBadge = document.getElementById("inputGridBadge");
    this.networkSourceBadge = document.getElementById("networkSourceBadge");

    this.modeStat = document.getElementById("modeStat");
    this.epochStat = document.getElementById("epochStat");
    this.scoreStat = document.getElementById("scoreStat");
    this.gamePanelKicker = document.getElementById("gamePanelKicker");
    this.bestScoreStat = document.getElementById("bestScoreStat");
    this.avgScoreStat = document.getElementById("avgScoreStat");
    this.epsilonStat = document.getElementById("epsilonStat");
    this.updatesLabel = document.getElementById("updatesLabel");
    this.leaderStat = document.getElementById("leaderStat");
    this.auxMetricLabel = document.getElementById("auxMetricLabel");
    this.auxMetricStat = document.getElementById("auxMetricStat");
    this.ppoPhaseBar = document.getElementById("ppoPhaseBar");
    this.ppoPhaseBadge = document.getElementById("ppoPhaseBadge");
    this.ppoPhaseBaseFill = document.getElementById("ppoPhaseBaseFill");
    this.ppoPhasePolishFill = document.getElementById("ppoPhasePolishFill");
    this.ppoPhaseMeta = document.getElementById("ppoPhaseMeta");
    this.decisionMeta = document.getElementById("decisionMeta");
    this.chartMetricLabel = document.getElementById("chartMetricLabel");
    this.chartMetricDescription = document.getElementById("chartMetricDescription");
    this.rewardRulesBody = document.getElementById("rewardRulesBody");

    this.decisionText = document.getElementById("decisionText");
    this.decisionStatsTable = document.getElementById("decisionStatsTable");
    this.deathHeaderBadges = document.getElementById("deathHeaderBadges");
    this.deathEmptyState = document.getElementById("deathEmptyState");
    this.deathSnapshotMeta = document.getElementById("deathSnapshotMeta");
    this.deathChoiceMeta = document.getElementById("deathChoiceMeta");
    this.deathStepTimeline = document.getElementById("deathStepTimeline");
    this.deathRiskTable = document.getElementById("deathRiskTable");

    this.state = null;
    this.stateDetailsFresh = false;
    this.stableHeroProfile = null;
    this.showNetwork = true;
    this.networkPanelVisible = true;
    this.networkPanelObserver = null;
    this._hungerEls = null;
    this._decisionMetaMode = "";
    this._decisionMetaStrong = null;
    this._decisionPillKey = "";
    this._decisionPillEls = null;
    this.isFetching = false;
    this.isFetchingFrame = false;
    this.pendingInspectRefresh = false;
    this.pendingForceRefresh = null;
    this.commandEpoch = 0;
    this.pendingCommands = 0;
    this.backendBootId = "";
    this.restartWatchActive = false;
    this.speedDragging = false;
    this.speedDebounce = null;
    this.pollHandle = null;
    this.framePollHandle = null;
    this.frameEventSource = null;
    this.sseConnected = false;
    this.sseReconnectTimer = null;
    this.gameLoopHandle = null;
    this.prevGameSnapshot = null;
    this.currGameSnapshot = null;
    this.gameTransitionStart = 0;
    this.gameStepDurationMs = 125;
    this.lastGameFrameArrivalAt = 0;
    this.lastSettledGameSignature = "";
    this.currentPollMs = API_POLL_MS;
    this.restartPendingUntil = 0;
    this.selectedDeathStepIndex = -1;
    this.lastDeathSnapshotKey = "";
    this.lastDeathTimelineMarkup = "";
    this.lastNetworkRenderAt = -Infinity;
    this.lastChartRenderAt = -Infinity;
    this.lastNetworkPayloadAt = 0;
    this.lastNetworkFrameId = -1;
    this.lastDetailPayloadAt = 0;
    this.lastPanelRenderAt = -Infinity;
    this.lastSnapshotRenderAt = -Infinity;
    this.lastRenderedSnapshotKey = "";
    this.lastGameRenderSignature = "";
    this.lastNetworkRenderSignature = "";
    this.networkHoverState = null;
    this.networkHitCache = { signals: [], hidden1: [], hidden2: [], outputs: [] };
    this.lastChartRenderSignature = "";
    this.lastChartRenderedPointsCount = -1;
    this.lastSnapshotRenderSignature = "";
    this.lastGameRenderTime = 0;
    this.lastRewardRulesMarkup = "";
    this.lastDecisionStatsMarkup = "";
    this.agentModeFocused = false;
    this.smartContextActive = false;
    this.smartModelPopoverOpen = false;
    this.lastSmartModelSignature = "";
    this.weightPopoverOpen = false;
    this.weightRenamingFile = null;
    this.weightRenderedRenameFile = null;
    this.weightCloningDraft = null;
    this.weightRenderedCloneSource = null;
    this.weightDeleteConfirmFile = null;
    this.weightDeleteConfirmTimer = null;
    this.weightCreateMultiboard = true;
    this.lastWeightListSignature = "";
    this.renderFrameHandle = null;
    this.renderFrameScheduledAt = 0;
    this.liveFrameRenderHandle = null;
    this.liveFrameScheduledAt = 0;
    this.heavyFrameHandle = null;
    this.pendingHeavyTasks = [];
    this.pendingHeavyTaskNames = new Set();
    this.pendingControlSync = false;
    this.resetConfirmArmed = false;
    this.resetConfirmTimer = null;

    this.boardLayout = { boardX: 0, boardY: 0, boardSize: 0, cell: 0 };

    // Открываем панель визуализации до инициализации наблюдателей, чтобы размеры измерялись корректно
    this.setHidden(this.networkPanel, false);
    this.canvasDimensions = new WeakMap();
    this.initResizeObserver();
    this.initNetworkPanelObserver();
    this.setDecisionText("Подключение к Python backend...");
    this.bindEvents();
    this.refreshState();
    this.resetPolling(this.currentPollMs);
    this.connectFrameStream();
    this.startGameRenderLoop();
  }

  getCanvasContext(canvas) {
    return canvas ? canvas.getContext("2d") : null;
  }

  syncCanvasDimension(canvas, fallback = false) {
    if (!canvas) return;
    const cw = Math.round(canvas.clientWidth || 0);
    const ch = Math.round(canvas.clientHeight || 0);
    if (cw > 2 && ch > 2) {
      this.canvasDimensions.set(canvas, { width: cw, height: ch, dirty: true, dpr: 0 });
    } else if (fallback) {
      this.canvasDimensions.set(canvas, { width: canvas.width || 300, height: canvas.height || 150, dirty: true, dpr: 0 });
    } else {
      const dim = this.canvasDimensions.get(canvas);
      if (dim) dim.dirty = true;
    }
  }

  initResizeObserver() {
    this.resizeObserver = new ResizeObserver((entries) => {
      let changed = false;
      for (const entry of entries) {
        const canvas = entry.target;
        const width = Math.round(entry.contentRect.width || canvas.clientWidth || 0);
        const height = Math.round(entry.contentRect.height || canvas.clientHeight || 0);
        if (width <= 2 || height <= 2) continue;

        const existing = this.canvasDimensions.get(canvas);
        if (!existing || existing.width !== width || existing.height !== height) {
          this.canvasDimensions.set(canvas, { width, height, dirty: true, dpr: 0 });
          changed = true;
        }
      }
      if (changed) {
        this.forceNextVisualRefresh();
        this.scheduleRender();
      }
    });

    [this.gameCanvas, this.networkCanvas, this.chartCanvas, this.deathSnapshotCanvas].forEach((canvas) => {
      if (!canvas) return;
      this.resizeObserver.observe(canvas);
      this.syncCanvasDimension(canvas, true);
    });
  }

  initNetworkPanelObserver() {
    if (typeof window.IntersectionObserver !== "function" || !this.networkPanel) return;
    this.networkPanelObserver = new IntersectionObserver(
      (entries) => {
        const entry = entries[entries.length - 1];
        if (!entry) return;
        const wasVisible = this.networkPanelVisible;
        const nextVisible = Boolean(entry.isIntersecting);
        this.networkPanelVisible = nextVisible;
        if (!wasVisible && nextVisible && !document.hidden) {
          this.lastNetworkRenderAt = -Infinity;
          this.lastChartRenderAt = -Infinity;
          this.lastSnapshotRenderAt = -Infinity;
          this.lastNetworkRenderSignature = "";
          this.lastChartRenderSignature = "";
          this.lastSnapshotRenderSignature = "";
          [this.networkCanvas, this.chartCanvas, this.deathSnapshotCanvas].forEach((c) => this.syncCanvasDimension(c));
          this.refreshState({ forceNetwork: this.shouldUseNetworkVisuals(), forceDetails: true });
          this.scheduleRender();
        }
      },
      { rootMargin: "120px 0px", threshold: 0.01 }
    );
    this.networkPanelObserver.observe(this.networkPanel);
  }

  setText(element, value) {
    if (!element) return;
    const nextValue = String(value ?? "");
    if (element.textContent !== nextValue) element.textContent = nextValue;
  }

  setHtml(element, value) {
    if (!element) return;
    const nextValue = String(value ?? "");
    if (element.innerHTML !== nextValue) element.innerHTML = nextValue;
  }

  resetPolling(intervalMs) {
    const nextInterval = Math.max(40, Number(intervalMs) || API_POLL_MS);
    if (this.pollHandle && this.currentPollMs === nextInterval) return;
    if (this.pollHandle) window.clearInterval(this.pollHandle);
    this.currentPollMs = nextInterval;
    this.pollHandle = window.setInterval(() => this.refreshState(), nextInterval);
  }

  nextFramePollDelay() {
    if (document.hidden) return FRAME_HIDDEN_POLL_MS;
    if (!this.state || this.state.running) return 32;
    if (this.state.stats?.eval_running) return 250;
    return FRAME_IDLE_POLL_MS;
  }

  stopFramePolling() {
    if (this.framePollHandle) {
      window.clearTimeout(this.framePollHandle);
      this.framePollHandle = null;
    }
  }

  resetFramePolling() {
    if (this.sseConnected || this.framePollHandle) return;
    const pollFrame = async () => {
      this.framePollHandle = null;
      if (this.sseConnected) return;
      if (!document.hidden) {
        await this.refreshFrame();
      }
      if (!this.sseConnected && !this.framePollHandle) {
        this.framePollHandle = window.setTimeout(pollFrame, this.nextFramePollDelay());
      }
    };
    this.framePollHandle = window.setTimeout(pollFrame, 0);
  }

  disconnectFrameStream() {
    if (this.sseReconnectTimer) {
      window.clearTimeout(this.sseReconnectTimer);
      this.sseReconnectTimer = null;
    }
    if (this.frameEventSource) {
      try { this.frameEventSource.close(); } catch (_) {}
      this.frameEventSource = null;
    }
    this.sseConnected = false;
  }

  connectFrameStream() {
    if (typeof window.EventSource !== "function") {
      this.resetFramePolling();
      return;
    }
    if (this.frameEventSource) return;
    try {
      const source = new EventSource("/api/frame_stream");
      this.frameEventSource = source;
      source.onopen = () => {
        this.sseConnected = true;
        this.stopFramePolling();
      };
      source.onmessage = (event) => {
        if (!event.data || document.hidden) return;
        try {
          const frameState = JSON.parse(event.data);
          this.applyIncomingFrameState(frameState);
        } catch (err) {
          console.warn("Snake SSE parse error:", err);
        }
      };
      source.onerror = () => {
        this.sseConnected = false;
        this.resetFramePolling();
        if (source.readyState === EventSource.CLOSED) {
          this.disconnectFrameStream();
          if (!this.sseReconnectTimer) {
            this.sseReconnectTimer = window.setTimeout(() => {
              this.sseReconnectTimer = null;
              this.connectFrameStream();
            }, 1200);
          }
        }
      };
    } catch (_) {
      this.sseConnected = false;
      this.resetFramePolling();
    }
  }

  applyIncomingFrameState(frameState) {
    if (!frameState || typeof frameState !== "object") return;
    if (this.pendingCommands > 0 || this.restartWatchActive) return;
    if (frameState.boot_id) {
      if (this.backendBootId && frameState.boot_id !== this.backendBootId) {
        this.backendBootId = String(frameState.boot_id);
        this.state = null;
        this.lastNetworkFrameId = -1;
        this.restartPendingUntil = 0;
        this.forceNextVisualRefresh();
        this.refreshState({ forceDetails: true, forceNetwork: this.shouldUseNetworkVisuals() });
        return;
      }
      if (!this.backendBootId) this.backendBootId = String(frameState.boot_id);
    }
    const previousFrameId = Number(this.state?.frame_id ?? -1);
    const nextFrameId = Number(frameState?.frame_id ?? previousFrameId);
    if (Number.isFinite(previousFrameId) && Number.isFinite(nextFrameId) && nextFrameId <= previousFrameId && this.state) {
      return;
    }
    this.state = this.state ? this.mergeFrameState(frameState, this.state) : frameState;
    applyRuntimeReasonConfig(frameState);
    this.stateDetailsFresh = false;
    this.ingestGameFrame(this.state);
    this.updateGameHeaderMeta();
    this.scheduleRender();
    if (this.state?.running && this.getCurrentSpeedPreset().id === 1 && !document.hidden) {
      if (this.isFetching) this.pendingInspectRefresh = true;
      else this.refreshState({ forceNetwork: this.shouldUseNetworkVisuals(), forceDetails: true });
    }
  }

  updateGameHeaderMeta() {
    if (!this.state) return;
    const score = Number(this.currGameSnapshot?.score ?? this.state?.game?.score ?? 0);
    this.setText(this.scoreStat, String(score));
    const isPpoTraining = Boolean(this.state.training && this.state.agent_kind === "ppo" && this.state.mode !== "smart");
    const ppoEnvs = Number(this.state.stats?.population ?? 0);
    const mbSummary = String(this.state.ppo_multiboard_summary ?? "");
    const kickerText = isPpoTraining && ppoEnvs > 0
      ? (this.state.ppo_multiboard && mbSummary ? `Поле • Мульти: ${mbSummary}` : `Поле • ${ppoEnvs} сред в фоне`)
      : "Поле";
    this.setText(this.gamePanelKicker, kickerText);
    this.renderEvalResultBar();
  }

  ingestGameFrame(state) {
    const nextGame = state?.game;
    if (!nextGame || !Array.isArray(nextGame.snake)) return;
    const now = performance.now();
    const preset = this.getCurrentSpeedPreset();
    const visualSpeed = Math.max(0.5, Number(state?.visual_speed ?? preset.aiFps));
    const nominalMs = clamp(1000 / visualSpeed, 16, 1000);
    const prev = this.currGameSnapshot;

    const headChanged = !prev
      || prev.size !== nextGame.size
      || prev.step_count !== nextGame.step_count
      || prev.score !== nextGame.score
      || prev.snake?.length !== nextGame.snake.length
      || prev.snake?.[0]?.x !== nextGame.snake?.[0]?.x
      || prev.snake?.[0]?.y !== nextGame.snake?.[0]?.y;

    if (headChanged) {
      this.prevGameSnapshot = prev;
      this.currGameSnapshot = nextGame;
      if (this.lastGameFrameArrivalAt > 0 && state?.running) {
        const dt = now - this.lastGameFrameArrivalAt;
        if (dt >= nominalMs * 0.5 && dt <= nominalMs * 2.2) {
          this.gameStepDurationMs = clamp(this.gameStepDurationMs * 0.6 + dt * 0.4, 18, 1000);
        } else {
          this.gameStepDurationMs = nominalMs;
        }
      } else {
        this.gameStepDurationMs = nominalMs;
      }
      this.gameTransitionStart = now;
      this.lastGameFrameArrivalAt = now;
      this.lastSettledGameSignature = "";
    }
  }

  canInterpolateSnake(prevGame, currGame) {
    if (!prevGame || !currGame) return false;
    if (prevGame.size !== currGame.size) return false;
    if (Number(currGame.step_count) !== Number(prevGame.step_count) + 1) return false;
    const pSnake = prevGame.snake;
    const cSnake = currGame.snake;
    if (!Array.isArray(pSnake) || !Array.isArray(cSnake) || pSnake.length < 2 || cSnake.length < 2) return false;
    if (cSnake.length !== pSnake.length && cSnake.length !== pSnake.length + 1) return false;
    if (cSnake[1].x !== pSnake[0].x || cSnake[1].y !== pSnake[0].y) return false;
    const manhattan = Math.abs(cSnake[0].x - pSnake[0].x) + Math.abs(cSnake[0].y - pSnake[0].y);
    return manhattan === 1;
  }

  buildInterpolatedSnake(prevGame, currGame, t) {
    const cSnake = currGame.snake;
    if (t >= 0.999 || !this.canInterpolateSnake(prevGame, currGame)) {
      return { snake: cSnake, interpolated: false };
    }
    const pSnake = prevGame.snake;
    const head = {
      x: pSnake[0].x + (cSnake[0].x - pSnake[0].x) * t,
      y: pSnake[0].y + (cSnake[0].y - pSnake[0].y) * t,
    };
    const grew = cSnake.length > pSnake.length;
    const result = [head];
    for (let i = 1; i < cSnake.length; i += 1) {
      result.push(cSnake[i]);
    }
    if (!grew) {
      const pTail = pSnake[pSnake.length - 1];
      const cTail = cSnake[cSnake.length - 1];
      result.push({
        x: pTail.x + (cTail.x - pTail.x) * t,
        y: pTail.y + (cTail.y - pTail.y) * t,
      });
    }
    return { snake: result, interpolated: true };
  }

  startGameRenderLoop() {
    if (this.gameLoopHandle) return;
    const tick = (now) => {
      this.gameLoopHandle = window.requestAnimationFrame(tick);
      if (document.hidden || !this.state) return;
      this.renderGame(now);
    };
    this.gameLoopHandle = window.requestAnimationFrame(tick);
  }

  setHidden(element, hidden) {
    if (element && element.hidden !== hidden) element.hidden = hidden;
  }

  toggleClass(element, className, enabled) {
    if (element) element.classList.toggle(className, enabled);
  }

  setDecisionText(text) {
    this.setText(this.decisionText, text);
  }

  outputLabels() {
    return this.state?.output_labels ?? DEFAULT_OUTPUT_LABELS;
  }

  outputDisplayOrder(labels = this.outputLabels()) {
    const preferred = OUTPUT_DISPLAY_ORDER.filter((index) => index < labels.length);
    const remaining = labels.map((_, index) => index).filter((index) => !preferred.includes(index));
    return [...preferred, ...remaining];
  }

  formatOrderedQValues(values = this.state?.q_values ?? []) {
    return this.outputDisplayOrder()
      .map((index) => values[index])
      .filter((value) => Number.isFinite(value))
      .map((value) => value.toFixed(2))
      .join(" / ");
  }

  arrowForAction(actionIndex) {
    if (actionIndex === 0) return "↑";
    if (actionIndex === 1) return "←";
    if (actionIndex === 2) return "→";
    return "-";
  }

  shouldUseNetworkVisuals() {
    return Boolean(this.showNetwork && this.networkPanelVisible && !document.hidden);
  }

  resizeCanvas(canvas, ctx) {
    if (!canvas || !ctx) return { width: 0, height: 0, resized: false };
    const dpr = Math.max(1, window.devicePixelRatio || 1);

    let dim = this.canvasDimensions.get(canvas);
    if (!dim || dim.width <= 2 || dim.height <= 2) {
      const cw = Math.round(canvas.clientWidth || 0);
      const ch = Math.round(canvas.clientHeight || 0);
      if (cw > 2 && ch > 2) {
        dim = { width: cw, height: ch, dirty: true, dpr: 0 };
        this.canvasDimensions.set(canvas, dim);
      } else if (!dim) {
        dim = { width: canvas.width || 300, height: canvas.height || 150, dirty: true, dpr: 0 };
        this.canvasDimensions.set(canvas, dim);
      }
    }

    const targetWidth = Math.max(1, Math.round(dim.width * dpr));
    const targetHeight = Math.max(1, Math.round(dim.height * dpr));
    const resized = dim.dirty || dim.dpr !== dpr || canvas.width !== targetWidth || canvas.height !== targetHeight;

    if (resized) {
      canvas.width = targetWidth;
      canvas.height = targetHeight;
      dim.dirty = false;
      dim.dpr = dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { width: dim.width, height: dim.height, resized };
  }

  bindEvents() {
    window.addEventListener("keydown", (event) => this.handleKeydown(event));
    window.addEventListener("resize", () => {
      this.forceNextVisualRefresh();
      this.scheduleRender();
    });
    window.addEventListener("pagehide", () => this.disconnectFrameStream());
    window.addEventListener("beforeunload", () => this.disconnectFrameStream());
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        this.disconnectFrameStream();
        this.stopFramePolling();
        return;
      }
      this.forceNextVisualRefresh();
      if (!this.sseConnected) this.connectFrameStream();
      this.refreshState({ forceDetails: true, forceNetwork: this.shouldUseNetworkVisuals() });
      this.safeRenderAll();
    });
    this.agentModeSelect?.addEventListener("change", () => {
      const selectedAgent = this.agentModeSelect.value;
      this.agentModeFocused = false;
      this.agentModeSelect.blur();
      if (selectedAgent === "smart") { this.smartContextActive = true; this.sendCommand("set_mode", "smart", this.agentModeSelect); }
      else { this.smartContextActive = false; this.sendCommand("set_agent_kind", selectedAgent, this.agentModeSelect); }
    });
    this.agentModeSelect?.addEventListener("focus", () => { this.agentModeFocused = true; });
    this.agentModeSelect?.addEventListener("blur", () => { this.agentModeFocused = false; });
    this.agentModeSelect?.addEventListener("pointerdown", () => { this.agentModeFocused = true; });
    this.smartModelTrigger?.addEventListener("click", (event) => {
      event.stopPropagation();
      this.toggleSmartModelPopover();
    });
    this.smartModelPopover?.addEventListener("click", (event) => {
      event.stopPropagation();
    });
    this.smartModelList?.addEventListener("click", (event) => {
      const target = event.target instanceof Element ? event.target : null;
      const row = target?.closest(".weight-row[data-smart-model]");
      const selectedModel = row?.getAttribute("data-smart-model") || "";
      if (!selectedModel) return;
      this.closeSmartModelPopover();
      const activeModel = String(this.state?.smart_model?.name ?? "");
      if (selectedModel !== activeModel) {
        this.sendCommand("set_smart_model", selectedModel, this.smartModelTrigger);
      }
    });
    this.boardSizeSelect?.addEventListener("change", () => { this.sendCommand("set_board_size", Number(this.boardSizeSelect.value), this.boardSizeSelect); });
    this.speedRange?.addEventListener("pointerdown", () => { this.speedDragging = true; });
    this.speedRange?.addEventListener("pointerup", () => { this.speedDragging = false; });
    this.speedRange?.addEventListener("blur", () => { this.speedDragging = false; });
    this.speedRange?.addEventListener("change", () => { this.speedDragging = false; });
    this.speedRange?.addEventListener("input", () => {
      const presetId = coerceSpeedPreset(Number(this.speedRange.value));
      this.updateSpeedControlUi(getSpeedPreset(presetId));
      window.clearTimeout(this.speedDebounce);
      this.speedDebounce = window.setTimeout(() => this.sendCommand("set_speed", presetId), 30);
    });
    this.runToggle?.addEventListener("click", () => this.sendCommand("toggle_running", undefined, this.runToggle));
    this.aiModeButton?.addEventListener("click", () => { this.sendCommand("set_mode", this.smartContextActive ? "smart" : "ai", this.aiModeButton); });
    
    this.trainToggle?.addEventListener("click", () => { 
      if (this.trainToggle.disabled) return; 
      this.sendCommand("toggle_training", !this.state?.training, this.trainToggle); 
    });

    this.evalGreedyButton?.addEventListener("click", () => {
      if (this.evalGreedyButton.disabled) return;
      this.sendCommand("eval_greedy", undefined, this.evalGreedyButton);
    });

    this.resetAgentButton?.addEventListener("click", () => {
      if (this.resetAgentButton.disabled) return;
      if (!this.resetConfirmArmed) {
        this.resetConfirmArmed = true;
        this.setText(this.resetAgentButton, "Точно?");
        this.toggleClass(this.resetAgentButton, "is-confirm", true);
        if (this.resetConfirmTimer) window.clearTimeout(this.resetConfirmTimer);
        this.resetConfirmTimer = window.setTimeout(() => {
          this.resetConfirmArmed = false;
          this.resetConfirmTimer = null;
          this.setText(this.resetAgentButton, "↺ Сброс");
          this.toggleClass(this.resetAgentButton, "is-confirm", false);
        }, 2600);
        return;
      }
      if (this.resetConfirmTimer) { window.clearTimeout(this.resetConfirmTimer); this.resetConfirmTimer = null; }
      this.resetConfirmArmed = false;
      this.setText(this.resetAgentButton, "↺ Сброс");
      this.toggleClass(this.resetAgentButton, "is-confirm", false);
      this.sendCommand("reset_agent", undefined, this.resetAgentButton);
    });
    this.restartBackendButton?.addEventListener("click", () => this.restartBackend());
    this.shutdownBackendButton?.addEventListener("click", () => this.shutdownBackend());
    this.weightMenuTrigger?.addEventListener("click", (event) => {
      event.stopPropagation();
      this.toggleWeightPopover();
    });
    this.weightPopover?.addEventListener("click", (event) => {
      event.stopPropagation();
    });
    document.addEventListener("click", (event) => {
      const target = event.target instanceof Node ? event.target : null;
      if (this.weightPopoverOpen && !(target && this.weightFileControl?.contains(target))) {
        this.closeWeightPopover();
      }
      if (this.smartModelPopoverOpen && !(target && this.smartModelControl?.contains(target))) {
        this.closeSmartModelPopover();
      }
    });
    document.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      if (this.weightPopoverOpen) {
        if (this.weightCloningDraft) {
          this.cancelWeightClone();
          return;
        }
        if (this.weightRenamingFile) {
          this.cancelWeightRename();
          return;
        }
        this.closeWeightPopover();
      }
      if (this.smartModelPopoverOpen) {
        this.closeSmartModelPopover();
      }
    });
    this.weightCreateMbBtn?.addEventListener("click", () => {
      this.weightCreateMultiboard = !this.weightCreateMultiboard;
      this.syncWeightFileControl();
    });
    this.weightNameInput?.addEventListener("input", () => {
      this.weightNameInput.classList.remove("is-invalid");
      this.weightNameInput.title = "";
    });
    this.weightNameInput?.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        this.closeWeightPopover();
      }
    });
    this.weightCreateForm?.addEventListener("submit", async (event) => {
      event.preventDefault();
      const rawName = String(this.weightNameInput?.value ?? "").trim();
      if (!rawName) {
        if (this.weightNameInput) { this.weightNameInput.classList.add("is-invalid"); this.weightNameInput.focus(); }
        return;
      }
      const createPayload = { name: rawName, copy: false };
      if (this.state?.agent_kind === "ppo") createPayload.multiboard = this.weightCreateMultiboard;
      const res = await this.sendCommand("create_weight_file", createPayload, this.weightCreateNewBtn);
      if (res?.ok) {
        if (this.weightNameInput) {
          this.weightNameInput.value = "";
          this.weightNameInput.classList.remove("is-invalid");
          this.weightNameInput.title = "";
        }
        this.disarmWeightDeleteConfirm();
      } else if (this.weightNameInput) {
        this.weightNameInput.classList.add("is-invalid");
        this.weightNameInput.title = String(res?.error || "Ошибка создания файла");
        this.weightNameInput.focus();
      }
    });
    this.weightFileList?.addEventListener("click", (event) => {
      const target = event.target instanceof Element ? event.target : null;
      if (!target) return;
      const actionBtn = target.closest("button[data-weight-action]");
      if (actionBtn) {
        event.stopPropagation();
        const action = actionBtn.getAttribute("data-weight-action");
        if (action === "cancel-rename") {
          this.cancelWeightRename();
          return;
        }
        if (action === "cancel-clone") {
          this.cancelWeightClone();
          return;
        }
        if (action === "cancel-delete") {
          this.disarmWeightDeleteConfirm();
          return;
        }
        const row = actionBtn.closest("[data-weight-file]");
        const filename = row?.getAttribute("data-weight-file") || "";
        if (!filename) return;
        if (action === "toggle-mb") {
          const files = Array.isArray(this.state?.weights?.files) ? this.state.weights.files : [];
          const fileEntry = files.find((item) => String(item.name ?? "") === filename);
          const nextMb = fileEntry ? fileEntry.multiboard === false : !this.state?.ppo_multiboard;
          this.sendCommand("set_ppo_multiboard", { value: nextMb, file: filename }, actionBtn);
        } else if (action === "rename") {
          this.startWeightRename(filename);
        } else if (action === "clone") {
          this.startWeightClone(filename);
        } else if (action === "delete") {
          if (this.weightDeleteConfirmFile !== filename) {
            this.armWeightDeleteConfirm(filename);
          } else {
            this.disarmWeightDeleteConfirm();
            this.sendCommand("delete_weight_file", filename, actionBtn);
          }
        }
        return;
      }
      if (target.closest(".weight-rename-form")) {
        event.stopPropagation();
        return;
      }
      const row = target.closest(".weight-row[data-weight-file]");
      const filename = row?.getAttribute("data-weight-file") || "";
      if (!filename || this.weightRenamingFile === filename || this.weightCloningDraft?.sourceFile === filename) return;
      if (this.weightDeleteConfirmFile === filename) {
        this.disarmWeightDeleteConfirm();
        return;
      }
      this.disarmWeightDeleteConfirm();
      const activeName = String(this.state?.weights?.active ?? "");
      if (filename !== activeName) {
        this.sendCommand("set_weight_file", filename, this.weightMenuTrigger);
      }
    });
    this.weightFileList?.addEventListener("submit", async (event) => {
      const form = event.target instanceof Element ? event.target.closest(".weight-rename-form") : null;
      if (!form) return;
      event.preventDefault();
      event.stopPropagation();
      const isCloneForm = form.classList.contains("weight-clone-form");
      const input = form.querySelector(".weight-rename-input");
      const rawName = String(input?.value ?? "").trim();
      const submitBtn = form.querySelector('button[type="submit"]');
      const busyTarget = submitBtn instanceof HTMLElement ? submitBtn : this.weightMenuTrigger;

      if (isCloneForm) {
        const sourceFile = form.getAttribute("data-clone-source") || "";
        if (!sourceFile || !rawName) {
          if (input instanceof HTMLInputElement) {
            input.classList.add("is-invalid");
            input.focus();
          }
          return;
        }
        const res = await this.sendCommand(
          "create_weight_file",
          { name: rawName, copy: true, source: sourceFile },
          busyTarget
        );
        if (res?.ok) {
          this.weightCloningDraft = null;
          this.weightRenderedCloneSource = null;
          this.syncWeightFileControl();
        } else if (input instanceof HTMLInputElement) {
          input.classList.add("is-invalid");
          input.title = String(res?.error || "Ошибка создания копии");
          input.focus();
        }
        return;
      }

      const oldName = form.getAttribute("data-weight-file") || "";
      if (!oldName || !rawName) {
        if (input instanceof HTMLInputElement) {
          input.classList.add("is-invalid");
          input.focus();
        }
        return;
      }
      const res = await this.sendCommand(
        "rename_weight_file",
        { old_name: oldName, new_name: rawName },
        busyTarget
      );
      if (res?.ok) {
        this.weightRenamingFile = null;
        this.weightRenderedRenameFile = null;
        this.syncWeightFileControl();
      } else if (input instanceof HTMLInputElement) {
        input.classList.add("is-invalid");
        input.title = String(res?.error || "Ошибка переименования");
        input.focus();
      }
    });
    this.weightFileList?.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      if (this.weightCloningDraft) {
        event.preventDefault();
        event.stopPropagation();
        this.cancelWeightClone();
      } else if (this.weightRenamingFile) {
        event.preventDefault();
        event.stopPropagation();
        this.cancelWeightRename();
      } else if (this.weightDeleteConfirmFile) {
        event.preventDefault();
        event.stopPropagation();
        this.disarmWeightDeleteConfirm();
      }
    });
    this.weightFileList?.addEventListener("input", (event) => {
      const input = event.target instanceof HTMLInputElement ? event.target : null;
      if (!input || !input.classList.contains("weight-rename-input")) return;
      input.classList.remove("is-invalid");
      input.removeAttribute("title");
      const form = input.closest(".weight-rename-form");
      const preview = form?.querySelector(".weight-preview-filename");
      if (preview) {
        preview.textContent = this.formatWeightFilenamePreview(input.value);
      }
    });
    this.deathStepTimeline?.addEventListener("click", (event) => {
      const button = event.target instanceof Element ? event.target.closest("button[data-death-step]") : null;
      if (!button) return;
      const nextIndex = Number(button.getAttribute("data-death-step"));
      if (Number.isFinite(nextIndex)) { this.selectedDeathStepIndex = nextIndex; this.renderLastDeathSnapshot(); }
    });
    this.networkCanvas?.addEventListener("mousemove", (event) => this.handleNetworkPointerMove(event));
    this.networkCanvas?.addEventListener("mouseleave", () => this.clearNetworkHover());
  }

  getNetworkHoverKey(hoverState) {
    if (!hoverState) return "";
    return `${hoverState.layer}:${hoverState.index}`;
  }

  hitTestNetworkGraph(x, y) {
    const cache = this.networkHitCache;
    if (!cache) return null;

    for (const circleList of [cache.hidden1, cache.hidden2]) {
      for (const item of circleList || []) {
        const dx = x - item.x;
        const dy = y - item.y;
        const hitRadius = item.r + 4;
        if (dx * dx + dy * dy <= hitRadius * hitRadius) {
          return { ...item, anchorX: x, anchorY: y };
        }
      }
    }

    for (const rectList of [cache.signals, cache.outputs]) {
      for (const item of rectList || []) {
        if (x >= item.x && x <= item.x + item.w && y >= item.y && y <= item.y + item.h) {
          return { ...item, anchorX: x, anchorY: y };
        }
      }
    }

    return null;
  }

  handleNetworkPointerMove(event) {
    if (!this.networkCanvas) return;
    const rect = this.networkCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const nextHover = this.hitTestNetworkGraph(x, y);
    const prevKey = this.getNetworkHoverKey(this.networkHoverState);
    const nextKey = this.getNetworkHoverKey(nextHover);

    this.networkCanvas.style.cursor = nextHover ? "pointer" : "default";
    if (!nextHover && !this.networkHoverState) return;

    this.networkHoverState = nextHover;
    if (prevKey !== nextKey || nextHover) {
      this.renderNetworkGraph();
    }
  }

  clearNetworkHover() {
    if (!this.networkCanvas) return;
    this.networkCanvas.style.cursor = "default";
    if (!this.networkHoverState) return;
    this.networkHoverState = null;
    this.renderNetworkGraph();
  }

  async sendCommand(type, value = undefined, triggerEl = null) {
    if (triggerEl) triggerEl.classList.add("is-busy");
    const wasRunning = Boolean(this.state?.running);
    this.pendingCommands += 1;
    const myEpoch = ++this.commandEpoch;
    let followUpRefresh = null;
    let commandResult = null;
    if (type === "set_mode" && value === "smart") {
      this.setDecisionText("Загрузка Zmey-smart...");
    }
    try {
      const payload = { type };
      if (value !== undefined) payload.value = value;
      const isSmartLoad = type === "set_smart_model" || (type === "set_mode" && value === "smart");
      const isWeightCmd = (
        type === "set_weight_file"
        || type === "create_weight_file"
        || type === "rename_weight_file"
        || type === "delete_weight_file"
      );
      const response = await apiJson("/api/command", { method: "POST", body: JSON.stringify(payload), timeoutMs: isSmartLoad ? 30000 : (isWeightCmd ? 8000 : 2500) });
      commandResult = response;
      if (response.busy && type === "toggle_training" && this.state) {
        this.state.training = Boolean(value);
        this.state.mode = "ai";
        if (this.state.training) this.state.running = true;
        this.safeRenderAll();
        return response;
      }
      if (!response.ok) {
        if (response.error) this.setDecisionText(String(response.error));
        return response;
      }
      if (myEpoch !== this.commandEpoch) return response;
      const forcePanelRefresh = this.shouldForcePanelRefresh(type);
      if (response.state) {
        this.state = this.isFrameOnlyState(response.state) && this.state ? this.mergeFrameState(response.state, this.state) : this.mergeDeferredState(response.state, this.state);
        if (this.state?.mode === "smart") this.smartContextActive = true;
        else if (this.state?.mode === "ai") this.smartContextActive = false;
        applyRuntimeReasonConfig(this.state);
        this.ingestGameFrame(this.state);
        this.pendingControlSync = true;
        this.stateDetailsFresh = false;
        if (forcePanelRefresh) this.forceNextVisualRefresh();
        this.safeRenderAll();
        const pausedNow = wasRunning && !this.state?.running;
        if (forcePanelRefresh || pausedNow || (type === "set_speed" && (this.getCurrentSpeedPreset().id <= 3 || !this.state?.running))) {
          followUpRefresh = { forceDetails: true, forceNetwork: this.shouldUseNetworkVisuals() };
        }
      } else {
        followUpRefresh = { forceDetails: forcePanelRefresh, forceNetwork: forcePanelRefresh && this.shouldUseNetworkVisuals() };
      }
    } catch (error) {
      console.error("Snake command error:", error);
      const errMsg = String(error.message || error);
      this.setDecisionText(`Ошибка команды: ${errMsg}`);
      commandResult = { ok: false, error: errMsg };
    } finally {
      this.pendingCommands = Math.max(0, this.pendingCommands - 1);
      if (triggerEl) triggerEl.classList.remove("is-busy");
    }
    if (followUpRefresh && myEpoch === this.commandEpoch) {
      await this.refreshState(followUpRefresh);
    }
    return commandResult;
  }

  shouldForcePanelRefresh(type) { return FORCE_PANEL_REFRESH_COMMANDS.has(type); }
  isFrameOnlyState(state) { return Boolean(state && !("available_devices" in state) && !("smart_model" in state)); }

  forceNextVisualRefresh() {
    this.lastPanelRenderAt = -Infinity; this.lastSnapshotRenderAt = -Infinity; this.lastChartRenderAt = -Infinity; this.lastNetworkRenderAt = -Infinity;
    this.lastNetworkPayloadAt = 0; this.lastDetailPayloadAt = 0; this.lastRenderedSnapshotKey = ""; this.lastDeathTimelineMarkup = "";
    this.lastGameRenderSignature = ""; this.lastSettledGameSignature = ""; this.lastNetworkRenderSignature = ""; this.lastChartRenderSignature = ""; this.lastChartRenderedPointsCount = -1; this.lastSnapshotRenderSignature = "";
    this.lastGameRenderTime = 0; this.lastRewardRulesMarkup = ""; this.lastDecisionStatsMarkup = ""; this.lastSmartModelSignature = ""; this.lastWeightListSignature = "";
    this.pendingHeavyTasks = []; this.pendingHeavyTaskNames.clear();

    [this.gameCanvas, this.networkCanvas, this.chartCanvas, this.deathSnapshotCanvas].forEach((c) => this.syncCanvasDimension(c));
  }

  mergeDeferredState(nextState, previousState) {
    if (!previousState) return nextState;
    if (nextState.backend_busy) return previousState;
    if (nextState.boot_id && previousState.boot_id && nextState.boot_id !== previousState.boot_id) {
      return nextState;
    }
    const carryDeferredFields = () => {
      DEFERRED_STATE_FIELDS.forEach((key) => { if (!(key in nextState) && key in previousState) nextState[key] = previousState[key]; });
      if (!("weights" in nextState) && "weights" in previousState) {
        nextState.weights = previousState.weights;
      } else if (
        nextState.weights
        && !Array.isArray(nextState.weights.files)
        && Array.isArray(previousState.weights?.files)
        && nextState.agent_kind === previousState.agent_kind
      ) {
        nextState.weights = { ...nextState.weights, files: previousState.weights.files };
      }
      if (previousState.network && !nextState.network) nextState.network = previousState.network;
    };
    const previousFrameId = Number(previousState.frame_id ?? -1);
    const nextFrameId = Number(nextState.frame_id ?? previousFrameId);
    const staleFrame = Number.isFinite(previousFrameId) && Number.isFinite(nextFrameId) && nextFrameId < previousFrameId;
    if (staleFrame) {
      // SSE мог опередить /api/state на 1–3 кадра: сохраняем свежий кадр, но забираем history/network/details/weights из /api/state
      const sameShape = previousState.agent_kind === nextState.agent_kind
        && previousState.mode === nextState.mode
        && previousState.game?.size === nextState.game?.size;
      if (!sameShape) return previousState;
      const merged = { ...previousState };
      DEFERRED_STATE_FIELDS.forEach((key) => { if (key in nextState) merged[key] = nextState[key]; });
      [
        "smart_model",
        "available_devices",
        "available_agent_kinds",
        "output_labels",
        "agent_slots",
        "ppo_map_size",
        "model_input_size",
        "device_details",
        "network_input_adapter_mode",
      ].forEach((key) => { if (key in nextState) merged[key] = nextState[key]; });
      if (nextState.weights && Array.isArray(nextState.weights.files)) {
        merged.weights = nextState.weights;
      }
      if (nextState.network) {
        const nextConnections = nextState.network.connections ?? {};
        const previousConnections = previousState.network?.connections ?? {};
        const shouldReuseConnections = NETWORK_CONNECTION_KEYS.every((key) => Array.isArray(nextConnections[key]) && nextConnections[key].length === 0)
          && NETWORK_CONNECTION_KEYS.some((key) => Array.isArray(previousConnections[key]) && previousConnections[key].length > 0);
        merged.network = shouldReuseConnections
          ? { ...nextState.network, connections: previousConnections }
          : nextState.network;
      }
      return merged;
    }
    const stateShapeChanged = previousState.agent_kind !== nextState.agent_kind || previousState.mode !== nextState.mode || previousState.game?.size !== nextState.game?.size;
    if (stateShapeChanged) { carryDeferredFields(); return nextState; }
    carryDeferredFields();
    if (nextState.network && previousState.network) {
      const nextConnections = nextState.network.connections ?? {};
      const previousConnections = previousState.network.connections ?? {};
      const shouldReuseConnections = NETWORK_CONNECTION_KEYS.every((key) => Array.isArray(nextConnections[key]) && nextConnections[key].length === 0) && NETWORK_CONNECTION_KEYS.some((key) => Array.isArray(previousConnections[key]) && previousConnections[key].length > 0);
      if (shouldReuseConnections) nextState.network.connections = previousConnections;
    }
    return nextState;
  }

  mergeFrameState(frameState, previousState) {
    if (!previousState) return frameState;
    if (frameState.boot_id && previousState.boot_id && frameState.boot_id !== previousState.boot_id) {
      return frameState;
    }
    const previousFrameId = Number(previousState.frame_id ?? -1);
    const nextFrameId = Number(frameState.frame_id ?? previousFrameId);
    if (Number.isFinite(previousFrameId) && Number.isFinite(nextFrameId) && nextFrameId < previousFrameId) return previousState;
    const merged = { ...previousState, ...frameState };
    FRAME_PRESERVED_FIELDS.forEach((key) => { if (key in previousState) merged[key] = previousState[key]; });
    if (
      frameState.weights
      && !Array.isArray(frameState.weights.files)
      && Array.isArray(previousState.weights?.files)
      && frameState.agent_kind === previousState.agent_kind
    ) {
      merged.weights = { ...frameState.weights, files: previousState.weights.files };
    }
    return merged;
  }

  async restartBackend() {
    if (this.restartWatchActive) return;
    const prevBootId = this.backendBootId || String(this.state?.boot_id ?? "");
    this.restartWatchActive = true;
    this.restartPendingUntil = Date.now() + 15000;
    this.disconnectFrameStream();
    this.stopFramePolling();
    this.setDecisionText("Backend перезапускается. Состояние сохранено.");
    try {
      try {
        await apiJson("/api/command", { method: "POST", body: JSON.stringify({ type: "restart_server" }), timeoutMs: 2500 });
      } catch (error) {
        console.warn("Backend restart command interrupted:", error);
      }
      await new Promise((resolve) => window.setTimeout(resolve, 250));
      while (Date.now() < this.restartPendingUntil) {
        try {
          const frame = await apiJson("/api/frame", { timeoutMs: 600 });
          if (frame && !frame.restart_pending && (!prevBootId || (frame.boot_id && frame.boot_id !== prevBootId))) {
            this.restartPendingUntil = 0;
            this.restartWatchActive = false;
            this.backendBootId = String(frame.boot_id ?? "");
            this.state = null;
            this.lastNetworkFrameId = -1;
            this.isFetching = false;
            this.forceNextVisualRefresh();
            this.connectFrameStream();
            await this.refreshState({ forceDetails: true, forceNetwork: this.shouldUseNetworkVisuals() });
            return;
          }
        } catch (_) {
          // Сервер ещё перезапускается
        }
        await new Promise((resolve) => window.setTimeout(resolve, 200));
      }
      if (!this.sseConnected) this.connectFrameStream();
      this.refreshState({ forceDetails: true, forceNetwork: this.shouldUseNetworkVisuals() });
    } finally {
      this.restartWatchActive = false;
    }
  }

  async shutdownBackend() {
    this.setDecisionText("Выключаю backend и закрываю консоль. Страница больше не будет обновляться.");
    try { await apiJson("/api/command", { method: "POST", body: JSON.stringify({ type: "shutdown_server", close_console: true }), timeoutMs: 1800 }); } catch (error) { console.warn("Backend shutdown command interrupted:", error); }
    if (this.pollHandle) { window.clearInterval(this.pollHandle); this.pollHandle = null; }
    this.stopFramePolling();
    this.disconnectFrameStream();
    this.networkPanelObserver?.disconnect();
    if (this.gameLoopHandle) { window.cancelAnimationFrame(this.gameLoopHandle); this.gameLoopHandle = null; }
    if (this.renderFrameHandle) { window.cancelAnimationFrame(this.renderFrameHandle); this.renderFrameHandle = null; }
    if (this.liveFrameRenderHandle) { window.cancelAnimationFrame(this.liveFrameRenderHandle); this.liveFrameRenderHandle = null; }
    if (this.heavyFrameHandle) { window.cancelAnimationFrame(this.heavyFrameHandle); this.heavyFrameHandle = null; }
    this.pendingHeavyTasks = []; this.pendingHeavyTaskNames.clear(); this.isFetching = false; this.isFetchingFrame = false;
    this.setDecisionText("Backend выключен. Консоль закрывается, вкладку можно закрыть.");
    window.setTimeout(() => { try { window.close(); } catch (error) { console.warn("Window close blocked:", error); } }, 250);
  }

  async refreshState(options = {}) {
    if ((this.pendingCommands > 0 || this.restartWatchActive) && !options.forceDetails && !options.forceNetwork && !options.forceWeights) return;
    if (this.isFetching) {
      if (options.forceDetails || options.forceNetwork || options.forceWeights) {
        this.pendingForceRefresh = {
          forceDetails: Boolean(this.pendingForceRefresh?.forceDetails || options.forceDetails),
          forceNetwork: Boolean(this.pendingForceRefresh?.forceNetwork || options.forceNetwork),
          forceWeights: Boolean(this.pendingForceRefresh?.forceWeights || options.forceWeights),
        };
      }
      return;
    }
    if (document.hidden && !options.forceDetails && !options.forceNetwork) return;
    this.isFetching = true;
    const fetchEpoch = this.commandEpoch;
    try {
      const previousState = this.state;
      const previousNetwork = previousState?.network ?? null;
      const now = performance.now();
      const liveTraining = Boolean(previousState?.training && previousState?.running);
      const preset = this.getCurrentSpeedPreset();
      const networkPayloadMs = liveTraining ? preset.networkTrainMs : preset.networkAiMs;
      const detailPayloadMs = liveTraining ? preset.detailTrainMs : preset.detailAiMs;
      const currentFrameId = Number(previousState?.frame_id ?? -1);
      const samePausedNetwork = Boolean(!this.state?.running && previousNetwork && currentFrameId === this.lastNetworkFrameId);
      const networkDue = networkPayloadMs === 0
        ? currentFrameId !== this.lastNetworkFrameId
        : (now - this.lastNetworkPayloadAt >= networkPayloadMs);
      const shouldFetchNetwork = Boolean(options.forceNetwork) || (this.shouldUseNetworkVisuals() && (!previousNetwork || (!samePausedNetwork && (!this.state?.running || networkDue))));
      const shouldFetchDetails = Boolean(options.forceDetails) || !previousState || !this.state?.running || (detailPayloadMs === 0 ? currentFrameId !== this.lastNetworkFrameId : now - this.lastDetailPayloadAt >= detailPayloadMs);
      const shouldFetchWeights = Boolean(options.forceWeights || !previousState || this.weightPopoverOpen);
      // При подключённом SSE во время живого обучения кадры и stats уже идут потоком — не делаем пустой /api/state?network=0&details=0
      if (this.sseConnected && liveTraining && !shouldFetchNetwork && !shouldFetchDetails && !shouldFetchWeights) {
        return;
      }
      const nextState = await apiJson(`/api/state?network=${shouldFetchNetwork ? "1" : "0"}&details=${shouldFetchDetails ? "1" : "0"}&weights=${shouldFetchWeights ? "1" : "0"}`, { timeoutMs: 3500 });
      if (fetchEpoch !== this.commandEpoch) return;
      if (nextState.boot_id) {
        if (this.backendBootId && nextState.boot_id !== this.backendBootId) {
          this.lastNetworkFrameId = -1;
          this.restartPendingUntil = 0;
          this.forceNextVisualRefresh();
          if (!this.sseConnected) this.connectFrameStream();
        }
        this.backendBootId = String(nextState.boot_id);
      }
      if (!nextState.network && previousNetwork) nextState.network = previousNetwork;
      else if (nextState.network) {
        this.lastNetworkPayloadAt = now;
        this.lastNetworkFrameId = Number(nextState.frame_id ?? this.lastNetworkFrameId);
      }
      if (shouldFetchDetails && !nextState.backend_busy && ("history" in nextState || "global_signals" in nextState)) {
        this.lastDetailPayloadAt = now;
      }
      this.state = this.mergeDeferredState(nextState, this.state ?? previousState);
      applyRuntimeReasonConfig(this.state);
      this.ingestGameFrame(this.state);
      this.pendingControlSync = true;
      this.stateDetailsFresh = Boolean(shouldFetchDetails && nextState.global_signals);
      if (this.stateDetailsFresh) this.captureStableHeroProfile();
      if (!this.state.restart_pending) this.restartPendingUntil = 0;
      try {
        this.safeRenderAll();
      } catch (renderError) {
        console.error("Snake render error:", renderError);
        this.setDecisionText(`Ошибка интерфейса: ${String(renderError.message || renderError)}`);
      }
    } catch (error) {
      if (fetchEpoch === this.commandEpoch) {
        console.error("Snake state error:", error);
        if (Date.now() < this.restartPendingUntil) this.setDecisionText("Жду, пока Python backend поднимется заново...");
        else this.setDecisionText(`Нет связи с Python backend: ${String(error.message || error)}`);
      }
    } finally {
      this.isFetching = false;
      const queuedForce = this.pendingForceRefresh;
      this.pendingForceRefresh = null;
      if (queuedForce && !document.hidden) {
        this.pendingInspectRefresh = false;
        this.refreshState(queuedForce);
      } else if (this.pendingInspectRefresh && !document.hidden) {
        this.pendingInspectRefresh = false;
        this.refreshState({ forceNetwork: this.shouldUseNetworkVisuals(), forceDetails: true });
      }
    }
  }

  async refreshFrame() {
    if (this.isFetchingFrame || this.sseConnected || !this.state || document.hidden) return;
    this.isFetchingFrame = true;
    try {
      const frameState = await apiJson("/api/frame", { timeoutMs: 1200 });
      this.applyIncomingFrameState(frameState);
    } catch (error) {
      if (Date.now() >= this.restartPendingUntil) console.warn("Snake frame error:", error);
    } finally {
      this.isFetchingFrame = false;
    }
  }

  handleKeydown(event) {
    const target = event.target instanceof Element ? event.target : null;
    if (target && (target.matches("input, textarea, select") || target.isContentEditable)) return;
    if (event.code === "Space") { event.preventDefault(); this.sendCommand("toggle_running"); }
  }

  scheduleRender() {
    if (this.renderFrameHandle) {
      if (performance.now() - this.renderFrameScheduledAt < 200) return;
      window.cancelAnimationFrame(this.renderFrameHandle);
      this.renderFrameHandle = null;
    }
    this.renderFrameScheduledAt = performance.now();
    this.renderFrameHandle = window.requestAnimationFrame(() => {
      this.renderFrameHandle = null;
      this.renderFrameScheduledAt = 0;
      try { this.renderAll(); } catch (error) { console.error("Snake render error:", error); this.setDecisionText(`Ошибка интерфейса: ${String(error.message || error)}`); }
    });
  }



  queueHeavyRender(name, callback) {
    if (this.pendingHeavyTaskNames.has(name)) return;
    this.pendingHeavyTaskNames.add(name);
    this.pendingHeavyTasks.push({ name, callback });
    this.scheduleNextHeavyRender();
  }

  scheduleNextHeavyRender() {
    if (this.heavyFrameHandle || !this.pendingHeavyTasks.length) return;
    this.heavyFrameHandle = window.requestAnimationFrame(() => {
      this.heavyFrameHandle = null;
      const task = this.pendingHeavyTasks.shift();
      if (!task) return;
      this.pendingHeavyTaskNames.delete(task.name);
      try { task.callback(); } catch (error) { console.error(`Snake ${task.name} render error:`, error); }
      this.scheduleNextHeavyRender();
    });
  }

  // Оптимизированное распределение рендеринга при активном воспроизведении
  renderAll() {
    if (!this.state) return;
    const now = performance.now();
    const isRunning = this.state.running;

    const shouldRenderPanels = now - this.lastPanelRenderAt >= (isRunning ? 160 : UI_PANEL_RENDER_MS);
    if (shouldRenderPanels || this.pendingControlSync) { 
      this.syncControlsFromState(); 
      this.updateHeroBadges(); 
      this.updateStats(); 
      this.lastPanelRenderAt = now; 
      this.pendingControlSync = false; 
    }
    
    const historyLen = Array.isArray(this.state?.history) ? this.state.history.length : 0;
    const chartNeedsInitialPaint = !this.lastChartRenderSignature || (this.lastChartRenderedPointsCount < 2 && historyLen >= 2);
    if (this.networkPanelVisible || chartNeedsInitialPaint) {
      if (this.networkPanelVisible) {
        const snapshot = this.state?.last_death_snapshot;
        const snapshotKey = snapshot ? `${snapshot.source ?? ""}:${snapshot.step_count ?? "-"}:${snapshot.score ?? "-"}:${snapshot.reason ?? "-"}` : "";
        if (snapshotKey !== this.lastRenderedSnapshotKey || now - this.lastSnapshotRenderAt >= SNAPSHOT_RENDER_MS) { 
          this.renderLastDeathSnapshot(); 
          this.lastRenderedSnapshotKey = snapshotKey; 
          this.lastSnapshotRenderAt = now; 
        }
      }
      
      if (this.showNetwork) {
        const shouldRenderNetworkVisuals = this.shouldUseNetworkVisuals();
        const preset = this.getCurrentSpeedPreset();
        const liveTraining = Boolean(this.state?.training && isRunning);
        const netMs = liveTraining ? preset.networkTrainMs : preset.networkAiMs;

        // Троттлинг отрисовки сети и графиков зависит от выбранного режима скорости
        const networkInterval = isRunning ? (netMs === 0 ? 0 : Math.max(120, Math.min(netMs, 900))) : NETWORK_RENDER_MS;
        const shouldRenderNetwork = now - this.lastNetworkRenderAt >= networkInterval;

        const chartInterval = isRunning ? preset.chartMs : CHART_RENDER_MS;
        const shouldRenderChart = chartNeedsInitialPaint || (now - this.lastChartRenderAt >= chartInterval);

        if (shouldRenderNetworkVisuals && shouldRenderNetwork) {
          this.lastNetworkRenderAt = now;
          this.queueHeavyRender("networkGraph", () => { if (this.shouldUseNetworkVisuals()) this.renderNetworkGraph(); });
        }
        if (shouldRenderChart) {
          this.lastChartRenderAt = now;
          this.queueHeavyRender("chart", () => {
            const curHistLen = Array.isArray(this.state?.history) ? this.state.history.length : 0;
            const needsInitial = !this.lastChartRenderSignature || (this.lastChartRenderedPointsCount < 2 && curHistLen >= 2);
            if (this.showNetwork && (this.networkPanelVisible || needsInitial)) this.renderChart();
          });
        }
      }
    }
  }

  safeRenderAll() {
    const preset = this.getCurrentSpeedPreset();
    let preferredPollMs = API_POLL_MS;
    if (this.state?.running) {
      if (this.state?.training) {
        preferredPollMs = Math.max(250, Math.min(preset.detailTrainMs || 350, preset.networkTrainMs || 350, 1000));
      } else {
        preferredPollMs = preset.id === 1 ? 150 : Math.max(120, Math.min(preset.detailAiMs || 150, 400));
      }
    }
    this.resetPolling(preferredPollMs);
    if (document.hidden) return;
    if (!this.sseConnected) this.resetFramePolling();
    this.startGameRenderLoop();
    this.updateVisualizationVisibility();
    this.scheduleRender();
  }

  getCurrentSpeedPreset() {
    return getSpeedPreset(this.state?.speed ?? this.speedRange?.value ?? DEFAULT_SPEED_PRESET);
  }

  updateSpeedControlUi(preset = this.getCurrentSpeedPreset()) {
    this.setText(this.speedPresetLabel, preset.label);
    if (this.speedControl) {
      const isTraining = Boolean(this.state?.training);
      const isPpo = isTraining && this.state?.agent_kind === "ppo" && this.state?.mode !== "smart";
      const netMs = isTraining ? preset.networkTrainMs : preset.networkAiMs;
      const netRate = netMs === 0 ? "на каждый ход" : `раз в ${(netMs / 1000).toFixed(netMs % 1000 === 0 ? 0 : 2)} с`;
      const snakeFps = isPpo ? preset.trainVisualFps : preset.aiFps;
      const cpuPart = isTraining
        ? (isPpo ? `Обучение PPO: ${preset.ppoCpuLabel}` : `Обучение DQN: ${preset.dqnBurst} ш/тик`)
        : "Режим просмотра";
      this.speedControl.title = `${preset.label} (${preset.id}/5): змейка ${snakeFps} ш/с • ${cpuPart} • граф весов ${netRate}`;
    }
  }

  updateVisualizationVisibility() {
    this.setHidden(this.networkPanel, false);
    this.setHidden(this.networkGraphCard, !this.showNetwork);
  }

  syncControlsFromState() {
    if (this.pendingCommands === 0) {
      if (this.state.mode === "smart") this.smartContextActive = true;
      else if (this.state.mode === "ai") this.smartContextActive = false;
    }
    if (this.agentModeSelect) {
      if (!this.agentModeFocused && this.pendingCommands === 0) {
        const nextAgentMode = this.smartContextActive ? "smart" : this.state.agent_kind ?? "dqn";
        if (this.agentModeSelect.value !== nextAgentMode) this.agentModeSelect.value = nextAgentMode;
        const smartOption = this.agentModeSelect.querySelector('option[value="smart"]');
        if (smartOption) { smartOption.disabled = false; smartOption.textContent = "Zmey-smart"; }
        const hasSmartState = Boolean(this.state.smart_model);
        const smartLoaded = Boolean(this.state.smart_model?.loaded);
        this.agentModeSelect.title = smartLoaded ? this.state.smart_model?.name ?? "Zmey-smart" : hasSmartState ? this.state.smart_model?.error ?? "Zmey-smart модель недоступна" : "Если режим не сработает, перезапустите backend";
      }
    }
    this.syncSmartModelSelect();
    this.syncWeightFileControl();
    if (this.boardSizeSelect) { const nextBoardSize = String(this.state.game.size); if (this.boardSizeSelect.value !== nextBoardSize) this.boardSizeSelect.value = nextBoardSize; }
    if (this.speedRange && !this.speedDragging) {
      const nextSpeed = String(coerceSpeedPreset(this.state.speed));
      if (this.speedRange.value !== nextSpeed) this.speedRange.value = nextSpeed;
    }
    this.updateSpeedControlUi();
    const isSmartMode = this.smartContextActive;
    const isEvalRunning = Boolean(this.state.stats?.eval_running);
    const evalProg = this.state.stats?.eval_progress;
    const evalPct = Number(evalProg?.progress_pct ?? 0);
    const boardSize = Number(this.state.game?.size ?? 10);
    const evalEps = boardSize <= 20 ? 20 : 10;
    this.setText(this.runToggle, this.state.running ? "⏸ Пауза" : "▶ Старт");
    this.toggleClass(this.runToggle, "primary", Boolean(this.state.running));
    this.toggleClass(this.runToggle, "is-paused", !this.state.running);
    this.setText(this.trainToggle, "Обучение");
    if (this.trainToggle) { this.trainToggle.disabled = isSmartMode; this.trainToggle.title = isSmartMode ? "Zmey-smart не обучается в этом режиме" : (this.state.training ? "Выключить обучение" : "Включить обучение"); }
    if (this.evalGreedyButton) {
      const smartUnavailable = isSmartMode && !this.state.smart_model?.loaded;
      this.evalGreedyButton.disabled = isEvalRunning || smartUnavailable;
      this.setText(this.evalGreedyButton, isEvalRunning ? (evalPct > 0 ? `⏳ ${Math.round(evalPct)}%` : "⏳ Тест...") : `Тест (${evalEps})`);
      this.evalGreedyButton.title = smartUnavailable
        ? `Модель Zmey-smart не загружена: ${this.state.smart_model?.error ?? "нет .h5"}`
        : "Честная greedy-оценка текущей сети без влияния на обучение";
    }
    this.renderEvalResultBar();
    if (this.resetAgentButton) {
      this.resetAgentButton.disabled = false;
      this.resetAgentButton.title = isSmartMode ? "Сброс очистит JSON-статистику Zmey-smart (нажмите дважды)" : "Сбросить агента (нажмите дважды для подтверждения)";
      if (!this.resetConfirmArmed) {
        this.setText(this.resetAgentButton, "↺ Сброс");
        this.toggleClass(this.resetAgentButton, "is-confirm", false);
      }
    }
    this.toggleClass(this.aiModeButton, "is-active", ["ai", "smart"].includes(this.state.mode) && !this.state.training);
    this.toggleClass(this.trainToggle, "is-active", Boolean(this.state.training));
    this.updateVisualizationVisibility();
  }

  renderEvalResultBar() {
    const isRunning = Boolean(this.state?.stats?.eval_running);
    const prog = this.state?.stats?.eval_progress;
    const isSmartMode = this.state?.mode === "smart";
    const smartUnavailable = isSmartMode && !this.state?.smart_model?.loaded;
    const activeBoard = Number(this.state?.game?.size ?? 10);
    const evalEps = activeBoard <= 20 ? 20 : 10;
    if (this.evalGreedyButton) {
      const pctBtn = Number(prog?.progress_pct ?? 0);
      this.evalGreedyButton.disabled = isRunning || smartUnavailable;
      this.setText(
        this.evalGreedyButton,
        isRunning ? (pctBtn > 0 ? `⏳ ${Math.round(pctBtn)}%` : "⏳ Тест...") : `Тест (${evalEps})`
      );
    }
    if (!this.evalResultBar) return;
    const res = this.state?.stats?.last_eval_result;
    if (isRunning) {
      this.setHidden(this.evalResultBar, false);
      const bs = Number(prog?.board_size ?? activeBoard);
      const done = Number(prog?.completed_episodes ?? 0);
      const total = Math.max(1, Number(prog?.total_episodes ?? (bs <= 20 ? 20 : 10)));
      const wins = Number(prog?.victories ?? 0);
      const curScore = Number(prog?.current_score ?? 0);
      const maxV = Number(prog?.victory_score ?? (bs * bs - 3));
      const pct = Math.max(0, Math.min(100, Number(prog?.progress_pct ?? 0)));
      const elapsed = Number(prog?.elapsed_s ?? 0).toFixed(1);
      const batched = Boolean(prog?.batched);
      const scoreText = batched ? `~${curScore}/${maxV}` : `${curScore}/${maxV}`;
      const winsHint = done > 0 ? ` • побед ${wins}` : "";
      this.evalResultBar.title = `Тест ${bs}×${bs}: ${Math.round(pct)}% • игр ${done}/${total}${winsHint} • счёт ${scoreText} • ${elapsed}с`;
      this.setHtml(
        this.evalResultBar,
        `<div class="eval-bar-row"><span class="eval-bar-main">Тест ${bs}×${bs} • <strong>${Math.round(pct)}%</strong> (${done}/${total})</span><span class="eval-bar-meta">${scoreText} • ${elapsed}с</span></div><div class="eval-progress-track"><div class="eval-progress-fill" style="width:${pct.toFixed(1)}%"></div></div>`
      );
      return;
    }
    const activeKind = isSmartMode ? "smart" : String(this.state?.agent_kind ?? "");
    if (
      !res
      || typeof res !== "object"
      || (res.agent_kind && res.agent_kind !== activeKind)
      || (res.board_size && Number(res.board_size) !== activeBoard)
    ) {
      this.setHidden(this.evalResultBar, true);
      return;
    }
    const hasEvalEp = res.model_episode !== undefined && res.model_episode !== null;
    const evalEp = hasEvalEp ? Number(res.model_episode) : null;
    this.setHidden(this.evalResultBar, false);
    const bs = Number(res.board_size ?? 10);
    const eps = Number(res.episodes ?? 0);
    const winPct = Number(res.win_rate_pct ?? 0).toFixed(1);
    const avgScore = Number(res.avg_score ?? 0).toFixed(1);
    const maxV = Number(res.victory_score ?? (bs * bs - 3));
    const fillPct = Number(res.avg_fill_pct ?? 0).toFixed(1);
    const elapsedDone = res.elapsed_s !== undefined ? `${Number(res.elapsed_s).toFixed(1)}с` : "";
    const pureTag = res.pure_policy ? " • pure" : "";
    const epTag = !isSmartMode && evalEp !== null ? ` • эп. ${evalEp}` : "";
    const epShort = !isSmartMode && evalEp !== null ? ` • эп.${evalEp}` : "";
    this.evalResultBar.title = `Тест ${bs}×${bs} (${eps} игр${pureTag}${epTag}): ${winPct}% побед • ср. ${avgScore}/${maxV} (${fillPct}%)${elapsedDone ? ` • ${elapsedDone}` : ""}`;
    this.setHtml(
      this.evalResultBar,
      `<div class="eval-bar-row"><span class="eval-bar-main">Тест ${bs}×${bs} (${eps}): <strong>${winPct}%</strong></span><span class="eval-bar-meta">${avgScore}/${maxV} (${fillPct}%)${epShort}</span></div>`
    );
  }

  formatWeightFileCount(count) {
    const n = Math.abs(Math.trunc(Number(count) || 0));
    const mod100 = n % 100;
    const mod10 = n % 10;
    if (mod100 >= 11 && mod100 <= 14) return `${n} файлов`;
    if (mod10 === 1) return `${n} файл`;
    if (mod10 >= 2 && mod10 <= 4) return `${n} файла`;
    return `${n} файлов`;
  }

  formatWeightEpisodeCount(count) {
    const n = Math.max(0, Math.trunc(Number(count) || 0));
    return `Эпизод ${n.toLocaleString("ru-RU")}`;
  }

  formatWeightFilenamePreview(rawName) {
    const agentKind = this.state?.agent_kind === "dqn" ? "dqn" : "ppo";
    let slug = String(rawName ?? "").trim();
    if (slug.toLowerCase().endsWith(".pt")) {
      slug = slug.slice(0, -3).trim();
    }
    const prefix = `snake_${agentKind}_`;
    if (slug.toLowerCase().startsWith(prefix.toLowerCase())) {
      slug = slug.slice(prefix.length);
    }
    slug = slug.replace(/[^A-Za-z0-9А-Яа-яЁё._-]+/g, "_").replace(/^[._-]+|[._-]+$/g, "");
    if (slug.length > 40) {
      slug = slug.slice(0, 40).replace(/^[._-]+|[._-]+$/g, "");
    }
    if (!slug || ["default", "base", "базовые", ".", ".."].includes(slug.toLowerCase())) {
      return `snake_${agentKind}_....pt`;
    }
    return `snake_${agentKind}_${slug}.pt`;
  }

  toggleWeightPopover(forceState = null) {
    const nextOpen = forceState === null ? !this.weightPopoverOpen : Boolean(forceState);
    this.weightPopoverOpen = nextOpen;
    if (!nextOpen) {
      this.weightRenamingFile = null;
      this.weightRenderedRenameFile = null;
      this.weightCloningDraft = null;
      this.weightRenderedCloneSource = null;
      this.disarmWeightDeleteConfirm();
    }
    this.syncWeightFileControl();
    if (nextOpen && this.state) {
      this.refreshState({ forceDetails: false, forceNetwork: false, forceWeights: true });
    }
  }

  closeWeightPopover() {
    if (!this.weightPopoverOpen) return;
    this.toggleWeightPopover(false);
  }

  startWeightRename(filename) {
    this.disarmWeightDeleteConfirm();
    this.weightCloningDraft = null;
    this.weightRenderedCloneSource = null;
    this.weightRenamingFile = filename;
    this.weightRenderedRenameFile = null;
    this.syncWeightFileControl();
    const input = this.weightFileList?.querySelector(".weight-rename-input");
    if (input instanceof HTMLInputElement) {
      input.focus();
      input.select();
    }
  }

  cancelWeightRename() {
    this.weightRenamingFile = null;
    this.weightRenderedRenameFile = null;
    this.syncWeightFileControl();
  }

  startWeightClone(filename) {
    if (this.weightCloningDraft?.sourceFile === filename) {
      this.cancelWeightClone();
      return;
    }
    this.disarmWeightDeleteConfirm();
    this.weightRenamingFile = null;
    this.weightRenderedRenameFile = null;
    const files = Array.isArray(this.state?.weights?.files) ? this.state.weights.files : [];
    const src = files.find((item) => String(item.name ?? "") === filename);
    const baseLabel = src?.is_default ? "copy" : `${String(src?.label || "weights")}_copy`;
    const usedNames = new Set(files.map((item) => String(item.name ?? "").toLowerCase()));
    const agentKind = this.state?.agent_kind === "dqn" ? "dqn" : "ppo";
    let slug = baseLabel;
    let index = 2;
    while (usedNames.has(`snake_${agentKind}_${slug}.pt`.toLowerCase())) {
      slug = `${baseLabel}_${index++}`;
    }
    this.weightCloningDraft = { sourceFile: filename, defaultName: slug };
    this.weightRenderedCloneSource = null;
    this.syncWeightFileControl();
    const input = this.weightFileList?.querySelector(".weight-clone-input");
    if (input instanceof HTMLInputElement) {
      input.focus();
      input.select();
    }
  }

  cancelWeightClone() {
    this.weightCloningDraft = null;
    this.weightRenderedCloneSource = null;
    this.syncWeightFileControl();
  }

  armWeightDeleteConfirm(filename) {
    if (this.weightDeleteConfirmTimer) {
      window.clearTimeout(this.weightDeleteConfirmTimer);
      this.weightDeleteConfirmTimer = null;
    }
    this.weightCloningDraft = null;
    this.weightRenderedCloneSource = null;
    this.weightRenamingFile = null;
    this.weightRenderedRenameFile = null;
    this.weightDeleteConfirmFile = filename;
    this.syncWeightFileControl();
    this.weightDeleteConfirmTimer = window.setTimeout(() => this.disarmWeightDeleteConfirm(), 4500);
  }

  disarmWeightDeleteConfirm() {
    if (this.weightDeleteConfirmTimer) {
      window.clearTimeout(this.weightDeleteConfirmTimer);
      this.weightDeleteConfirmTimer = null;
    }
    if (this.weightDeleteConfirmFile !== null) {
      this.weightDeleteConfirmFile = null;
      this.syncWeightFileControl();
    }
  }

  syncWeightFileControl() {
    const isSmartMode = this.state?.mode === "smart" || this.agentModeSelect?.value === "smart";
    this.setHidden(this.weightHeaderDivider, false);
    this.setHidden(this.weightFileControl, isSmartMode);
    if (isSmartMode) {
      if (this.weightPopoverOpen) {
        this.weightPopoverOpen = false;
        this.weightRenamingFile = null;
        this.weightRenderedRenameFile = null;
        this.weightCloningDraft = null;
        this.weightRenderedCloneSource = null;
      }
      this.disarmWeightDeleteConfirm();
      this.setHidden(this.weightPopover, true);
      this.toggleClass(this.weightMenuTrigger, "is-open", false);
      return;
    }

    const weights = this.state?.weights;
    const files = Array.isArray(weights?.files) ? weights.files : [];
    const activeName = String(weights?.active ?? "");
    const activeLabel = String(weights?.label ?? "Базовые");
    const isPpoMode = this.state?.agent_kind === "ppo";
    const activeEntry = files.find((item) => String(item.name ?? "") === activeName);
    const activeMultiboard = Boolean(
      isPpoMode && (activeEntry ? activeEntry.multiboard !== false : this.state?.ppo_multiboard !== false)
    );

    this.setText(this.weightActiveLabel, activeLabel);
    this.setHidden(this.weightMultiboardTag, !isPpoMode);
    if (isPpoMode) {
      this.setText(this.weightMultiboardTag, activeMultiboard ? "Мульти" : "1 карта");
      this.toggleClass(this.weightMultiboardTag, "is-mb", activeMultiboard);
    }
    if (this.weightMenuTrigger) {
      this.weightMenuTrigger.title = activeName ? `Веса: ${activeName}` : "Управление файлами весов";
      this.weightMenuTrigger.setAttribute("aria-expanded", this.weightPopoverOpen ? "true" : "false");
    }
    this.toggleClass(this.weightMenuTrigger, "is-open", this.weightPopoverOpen);
    this.setHidden(this.weightPopover, !this.weightPopoverOpen);
    if (!this.weightPopoverOpen) return;

    this.setText(this.weightPopoverTitle, `Файлы весов (${isPpoMode ? "PPO" : "DQN"})`);
    this.setText(this.weightFileCount, this.formatWeightFileCount(files.length));
    this.setHidden(this.weightCreateMbBtn, !isPpoMode);
    if (this.weightCreateMbBtn) {
      const createMb = this.weightCreateMultiboard;
      this.setText(this.weightCreateMbText, createMb ? "Мульти" : "1 карта");
      this.toggleClass(this.weightCreateMbBtn, "is-on", createMb);
      this.weightCreateMbBtn.setAttribute("aria-checked", createMb ? "true" : "false");
      this.weightCreateMbBtn.title = createMb
        ? "Режим создаваемого файла: Мульти-поле (нажмите, чтобы выбрать 1 карту)"
        : "Режим создаваемого файла: 1 карта (нажмите, чтобы выбрать Мульти-поле)";
    }

    const cloningSource = this.weightCloningDraft?.sourceFile || null;
    const editingActive = Boolean(
      (
        this.weightRenamingFile
        && this.weightRenderedRenameFile === this.weightRenamingFile
        && this.weightFileList?.contains(document.activeElement)
      )
      || (
        cloningSource
        && this.weightRenderedCloneSource === cloningSource
        && this.weightFileList?.contains(document.activeElement)
      )
    );
    if (editingActive || !this.weightFileList) return;

    const signature = JSON.stringify({
      activeName,
      isPpoMode,
      renaming: this.weightRenamingFile,
      cloning: this.weightCloningDraft ? [cloningSource, this.weightCloningDraft.defaultName] : null,
      confirmDelete: this.weightDeleteConfirmFile,
      files: files.map((file) => [
        file.name,
        file.label,
        Boolean(file.is_default),
        Boolean(file.multiboard),
        String(file.name ?? "") === activeName
          ? Math.max(0, Number(this.state?.stats?.episode ?? file.episodes ?? 0))
          : Math.max(0, Number(file.episodes || 0)),
      ]),
    });
    if (signature === this.lastWeightListSignature) return;
    this.lastWeightListSignature = signature;
    this.weightRenderedRenameFile = this.weightRenamingFile;
    this.weightRenderedCloneSource = cloningSource;

    this.weightFileList.innerHTML = files.map((file) => {
      const name = String(file.name ?? "");
      const label = String(file.label ?? name);
      const isDefault = Boolean(file.is_default);
      const isActive = name === activeName;
      const isEditing = this.weightRenamingFile === name && !isDefault;
      const isCloningHere = cloningSource === name;
      const isConfirmDel = this.weightDeleteConfirmFile === name && !isDefault;
      const episodes = isActive
        ? Math.max(0, Number(this.state?.stats?.episode ?? file.episodes ?? 0))
        : Math.max(0, Number(file.episodes || 0));

      if (isEditing) {
        return `
          <form class="weight-rename-form" data-weight-file="${escapeText(name)}">
            <div class="weight-row-main">
              <div class="weight-row-top">
                <span class="weight-row-check${isActive ? "" : " is-off"}">✓</span>
                <input class="weight-rename-input" type="text" maxlength="40" autocomplete="off" value="${escapeText(label)}" />
              </div>
              <div class="weight-row-sub">
                <span class="weight-preview-filename is-ok">${escapeText(this.formatWeightFilenamePreview(label))}</span>
              </div>
            </div>
            <div class="weight-row-actions">
              <button type="submit" class="weight-icon-btn is-confirm-edit" aria-label="Сохранить">✓</button>
              <button type="button" class="weight-icon-btn" data-weight-action="cancel-rename" aria-label="Отмена">↩</button>
            </div>
          </form>
        `;
      }

      const isMb = file.multiboard !== false;
      const mbTitle = isMb
        ? "Мульти-поле включено (нажмите, чтобы переключить на 1 карту)"
        : "Обучение на 1 карте (нажмите, чтобы включить Мульти-поле)";
      const mbBadge = isPpoMode
        ? (isActive
          ? `<button type="button" class="weight-row-mb-switch${isMb ? " is-on" : ""}" data-weight-action="toggle-mb" role="switch" aria-checked="${isMb ? "true" : "false"}" title="${mbTitle}"><span class="weight-mini-slider" aria-hidden="true"></span><span>${isMb ? "Мульти" : "1 карта"}</span></button>`
          : `<span class="weight-row-badge${isMb ? " is-mb" : ""}">${isMb ? "Мульти" : "1 карта"}</span>`)
        : "";
      const epText = this.formatWeightEpisodeCount(episodes);
      const subHtml = isConfirmDel
        ? `<span class="weight-row-episodes is-delete-text">Удалить файл?</span><span class="weight-row-ep-muted">· ${escapeText(epText)}</span>`
        : `<span class="weight-row-episodes${episodes > 0 ? "" : " is-zero"}">${escapeText(epText)}</span>`;
      const actionsHtml = isCloningHere
        ? (isDefault
          ? `
            <button type="button" class="weight-icon-btn is-cloning-toggle" data-weight-action="clone" aria-label="Отменить копирование" aria-pressed="true">⧉</button>
            <span class="weight-lock-icon" title="Базовый файл нельзя переименовать или удалить" aria-label="Базовый файл защищён">🔒</span>
          `
          : `
            <button type="button" class="weight-icon-btn" data-weight-action="rename" aria-label="Переименовать" disabled>✎</button>
            <button type="button" class="weight-icon-btn is-cloning-toggle" data-weight-action="clone" aria-label="Отменить копирование" aria-pressed="true">⧉</button>
            <button type="button" class="weight-icon-btn is-delete" data-weight-action="delete" aria-label="Удалить файл весов" disabled>✕</button>
          `)
        : (isConfirmDel
          ? `
            <button type="button" class="weight-icon-btn is-delete is-confirm" data-weight-action="delete" aria-label="Подтвердить удаление">✓</button>
            <button type="button" class="weight-icon-btn" data-weight-action="cancel-delete" aria-label="Отмена">↩</button>
          `
          : (isDefault
            ? `
              <button type="button" class="weight-icon-btn" data-weight-action="clone" aria-label="Создать копию">⧉</button>
              <span class="weight-lock-icon" title="Базовый файл нельзя переименовать или удалить" aria-label="Базовый файл защищён">🔒</span>
            `
            : `
              <button type="button" class="weight-icon-btn" data-weight-action="rename" aria-label="Переименовать">✎</button>
              <button type="button" class="weight-icon-btn" data-weight-action="clone" aria-label="Создать копию">⧉</button>
              <button type="button" class="weight-icon-btn is-delete" data-weight-action="delete" aria-label="Удалить файл весов">✕</button>
            `));

      const rowHtml = `
        <div class="weight-row${isActive ? " is-active" : ""}${isConfirmDel ? " is-delete-confirm" : ""}${isCloningHere ? " is-clone-source" : ""}" data-weight-file="${escapeText(name)}">
          <div class="weight-row-main">
            <div class="weight-row-top">
              <span class="weight-row-check${isActive ? "" : " is-off"}">✓</span>
              <span class="weight-row-name">${escapeText(label)}</span>
              ${mbBadge}
            </div>
            <div class="weight-row-sub">
              ${subHtml}
            </div>
          </div>
          <div class="weight-row-actions">
            ${actionsHtml}
          </div>
        </div>
      `;
      if (!isCloningHere) return rowHtml;
      return `${rowHtml}
        <form class="weight-rename-form weight-clone-form" data-clone-source="${escapeText(name)}">
          <div class="weight-row-main">
            <div class="weight-row-top">
              <span class="weight-clone-prefix">⧉</span>
              <input class="weight-rename-input weight-clone-input" type="text" maxlength="40" autocomplete="off" value="${escapeText(this.weightCloningDraft.defaultName)}" placeholder="Имя копии" />
            </div>
            <div class="weight-row-sub">
              <span class="weight-preview-filename is-info">${escapeText(this.formatWeightFilenamePreview(this.weightCloningDraft.defaultName))}</span>
            </div>
          </div>
          <div class="weight-row-actions">
            <button type="submit" class="weight-icon-btn is-confirm-clone" aria-label="Создать копию">✓</button>
            <button type="button" class="weight-icon-btn" data-weight-action="cancel-clone" aria-label="Отмена">↩</button>
          </div>
        </form>
      `;
    }).join("");
  }

  toggleSmartModelPopover(forceState = null) {
    const nextOpen = forceState === null ? !this.smartModelPopoverOpen : Boolean(forceState);
    this.smartModelPopoverOpen = nextOpen;
    this.syncSmartModelSelect();
  }

  closeSmartModelPopover() {
    if (!this.smartModelPopoverOpen) return;
    this.toggleSmartModelPopover(false);
  }

  syncSmartModelSelect() {
    const isSmartMode = this.state?.mode === "smart" || this.agentModeSelect?.value === "smart";
    this.setHidden(this.smartModelControl, !isSmartMode);
    if (!isSmartMode) {
      if (this.smartModelPopoverOpen) this.smartModelPopoverOpen = false;
      this.setHidden(this.smartModelPopover, true);
      this.toggleClass(this.smartModelTrigger, "is-open", false);
      return;
    }

    const models = Array.isArray(this.state?.smart_model?.models) ? this.state.smart_model.models : [];
    const activeName = String(this.state?.smart_model?.name ?? "");
    const activeModel = models.find((model) => String(model.name ?? "") === activeName);
    const triggerLabel = activeModel ? String(activeModel.name || activeModel.label || activeName) : (activeName || "Нет .h5");

    this.setText(this.smartModelActiveLabel, triggerLabel);
    if (this.smartModelTrigger) {
      this.smartModelTrigger.disabled = !models.length;
      this.smartModelTrigger.title = this.state?.smart_model?.error || activeName || "Файлы .h5 из .runtime";
      this.smartModelTrigger.setAttribute("aria-expanded", this.smartModelPopoverOpen ? "true" : "false");
    }
    this.toggleClass(this.smartModelTrigger, "is-open", this.smartModelPopoverOpen);
    this.setHidden(this.smartModelPopover, !this.smartModelPopoverOpen);
    if (!this.smartModelPopoverOpen) return;

    this.setText(this.smartModelCount, this.formatWeightFileCount(models.length));
    if (!this.smartModelList) return;

    const signature = JSON.stringify({
      activeName,
      models: models.map((model) => [
        model.name,
        model.label,
        model.epoch ?? null,
        Number(model.size || 0),
        Boolean(model.active),
      ]),
    });
    if (signature === this.lastSmartModelSignature) return;
    this.lastSmartModelSignature = signature;

    if (!models.length) {
      this.smartModelList.innerHTML = `<div class="weight-empty-row">Файлы .h5 в .runtime не найдены</div>`;
      return;
    }

    this.smartModelList.innerHTML = models.map((model) => {
      const name = String(model.name ?? "");
      const label = String(model.name || model.label || model.epoch || "");
      const isActive = Boolean(activeName ? name === activeName : model.active);
      const sizeBytes = Number(model.size || 0);
      const sizeBadge = sizeBytes > 0
        ? `<span class="weight-row-badge">${escapeText((sizeBytes / (1024 * 1024)).toFixed(1))} МБ</span>`
        : "";
      const epochText = model.epoch !== null && model.epoch !== undefined ? `epoch ${model.epoch}` : "Zmey-smart .h5";
      return `
        <div class="weight-row${isActive ? " is-active" : ""}" data-smart-model="${escapeText(name)}">
          <div class="weight-row-main">
            <div class="weight-row-top">
              <span class="weight-row-check${isActive ? "" : " is-off"}">✓</span>
              <span class="weight-row-name">${escapeText(label)}</span>
              ${sizeBadge}
            </div>
            <div class="weight-row-sub">
              <span class="weight-row-filename">${escapeText(epochText)}</span>
            </div>
          </div>
        </div>
      `;
    }).join("");
  }

  captureStableHeroProfile() {
    if (!this.state) return;
    const signalCount = (this.state?.global_signals?.labels ?? []).length;
    const isSmartContext = this.smartContextActive || this.state.mode === "smart";
    const isPpo = !isSmartContext && this.state.agent_kind === "ppo";
    this.renderPpoPhaseBar(isPpo);
    const ppoMapSize = Number(this.state?.ppo_map_size ?? this.state?.network?.ego_map?.[0]?.length ?? 11);
    const inputLabel = isPpo ? `${signalCount} сигн. + ${ppoMapSize}×${ppoMapSize}` : `${signalCount} сигналов`;
    this.stableHeroProfile = {
      device: this.state.device_kind ?? "CPU",
      boardSize: this.state?.game?.size ?? 10,
      inputLabel,
      networkSource: isSmartContext ? "Zmey-smart" : this.state.network_source ?? "DQN policy",
    };
  }

  updateHeroBadges() {
    if (this.stateDetailsFresh || !this.stableHeroProfile) this.captureStableHeroProfile();
    const profile = this.stableHeroProfile;
    if (!profile) return;
    this.setText(this.deviceBadge, profile.device);
    this.setText(this.boardSizeBadge, `Карта ${profile.boardSize}x${profile.boardSize}`);
    this.setText(this.inputGridBadge, `Вход: ${profile.inputLabel}`);
    this.setText(this.networkSourceBadge, `Нейросеть: ${profile.networkSource}`);
  }

  renderDecisionSummary() {
    if (!this.decisionText) return;
    const clearDecisionPills = () => {
      this._decisionPillKey = "";
      this._decisionPillEls = null;
    };
    const clearDecisionMeta = () => {
      this._decisionMetaMode = "";
      this._decisionMetaStrong = null;
    };

    if (this.state?.restart_pending || Date.now() < this.restartPendingUntil) {
      clearDecisionMeta();
      clearDecisionPills();
      this.setHtml(this.decisionMeta, "");
      this.setText(this.decisionText, "Backend перезапускается. Состояние сохранено.");
      return;
    }
    const mode = this.state?.mode;
    const agentKind = this.state?.agent_kind;
    if (mode === "smart") {
      clearDecisionMeta();
      const smartLoaded = Boolean(this.state?.smart_model?.loaded);
      this.setHtml(this.decisionMeta, smartLoaded ? "<strong>Zmey-smart</strong>" : "не загружена");
      if (!smartLoaded) {
        clearDecisionPills();
        const err = this.state?.smart_model?.error || "файл .h5 не загружен";
        this.setText(this.decisionText, `Zmey-smart недоступен: ${err}`);
        return;
      }
    } else if (agentKind === "ppo") {
      const valueEst = Number(this.state?.stats?.value_estimate ?? 0);
      const valText = `${valueEst >= 0 ? "+" : ""}${valueEst.toFixed(2)}`;
      if (this.decisionMeta) {
        if (this._decisionMetaMode !== "ppo" || !this._decisionMetaStrong || !this.decisionMeta.contains(this._decisionMetaStrong)) {
          this.decisionMeta.textContent = "V(s) ";
          const strong = document.createElement("strong");
          strong.textContent = valText;
          this.decisionMeta.appendChild(strong);
          this._decisionMetaMode = "ppo";
          this._decisionMetaStrong = strong;
        } else if (this._decisionMetaStrong.textContent !== valText) {
          this._decisionMetaStrong.textContent = valText;
        }
      }
    } else {
      clearDecisionMeta();
      this.setHtml(this.decisionMeta, "Q-values");
    }

    const values = Array.isArray(this.state?.q_values) ? this.state.q_values : [];
    const chosen = Number.isInteger(this.state?.last_greedy_action) ? this.state.last_greedy_action : -1;
    const order = this.outputDisplayOrder();
    if (!values.length || !order.length) {
      clearDecisionPills();
      this.setText(this.decisionText, "Ожидание первого шага...");
      return;
    }

    const labels = this.outputLabels();
    const pillKey = order.map((idx) => `${idx}:${labels[idx] ?? ""}`).join("|");
    if (
      this._decisionPillKey !== pillKey
      || !this._decisionPillEls
      || !this.decisionText.firstElementChild?.classList.contains("decision-pills")
    ) {
      const wrap = document.createElement("div");
      wrap.className = "decision-pills";
      const pillEls = new Map();
      order.forEach((idx) => {
        const pill = document.createElement("span");
        pill.className = "decision-pill";
        pill.title = labels[idx] ?? "";
        const dirSpan = document.createElement("span");
        dirSpan.className = "dir";
        dirSpan.textContent = this.arrowForAction(idx);
        const valSpan = document.createElement("span");
        pill.appendChild(dirSpan);
        pill.appendChild(valSpan);
        wrap.appendChild(pill);
        pillEls.set(idx, { pill, valSpan });
      });
      this.decisionText.replaceChildren(wrap);
      this._decisionPillKey = pillKey;
      this._decisionPillEls = pillEls;
    }

    order.forEach((idx) => {
      const entry = this._decisionPillEls?.get(idx);
      if (!entry) return;
      const val = Number(values[idx]);
      const valText = Number.isFinite(val) ? val.toFixed(2) : "-";
      entry.pill.classList.toggle("is-chosen", idx === chosen);
      if (entry.valSpan.textContent !== valText) entry.valSpan.textContent = valText;
    });
  }

  buildDecisionText() {
    if (this.state?.restart_pending || Date.now() < this.restartPendingUntil) {
      return "Backend перезапускается. Состояние сохранено.";
    }
    return this.formatOrderedQValues() || "-";
  }

  getDeathSteps(snapshot) {
    const recentSteps = Array.isArray(snapshot?.recent_steps) ? snapshot.recent_steps : [];
    return recentSteps.length ? recentSteps : snapshot ? [snapshot] : [];
  }

  renderDeathRiskTable(selectedStep, snapshot = null) {
    if (!this.deathRiskTable) return;
    const risks = selectedStep?.move_risks ?? null;
    if (!risks) { this.setHtml(this.deathRiskTable, ""); return; }

    const rawScores = Array.isArray(selectedStep?.action_scores) ? selectedStep.action_scores : null;
    const scoreNums = rawScores && rawScores.length === 3 ? rawScores.map((v) => Number(v)) : null;
    const isProbScores = Boolean(
      scoreNums
      && (
        snapshot?.agent_kind === "ppo"
        || (scoreNums.every((v) => Number.isFinite(v) && v >= 0 && v <= 1) && Math.abs(scoreNums.reduce((a, b) => a + b, 0) - 1) <= 0.08)
      )
    );

    const formatScore = (actionIndex) => {
      if (!scoreNums) return '<span class="risk-ok">—</span>';
      const val = scoreNums[actionIndex];
      if (!Number.isFinite(val)) return '<span class="risk-ok">—</span>';
      return isProbScores ? `${Math.round(val * 100)}%` : val.toFixed(2);
    };

    const getRiskValues = (dirKey) => {
      const raw = risks?.[dirKey];
      if (raw && typeof raw === "object") {
        const dangerNum = Number(raw.danger ?? 0);
        const tailNum = Number(raw.tail_blocked ?? 0);
        const tightNum = Number(raw.space_tight ?? 0);
        const areaRaw = raw.area_ratio;
        const hasArea = areaRaw !== undefined && areaRaw !== null && Number.isFinite(Number(areaRaw));
        let areaHtml = '<span class="risk-ok">—</span>';
        if (hasArea) {
          const areaPct = dangerNum >= 0.5 ? 0 : Math.round(Number(areaRaw) * 100);
          if (dangerNum >= 0.5) areaHtml = `<span class="risk-bad">${areaPct}%</span>`;
          else if (tightNum >= 0.5) areaHtml = `<span class="risk-warn">${areaPct}%</span>`;
          else areaHtml = `${areaPct}%`;
        } else if (tightNum >= 0.5) {
          areaHtml = '<span class="risk-warn">Тесно</span>';
        }
        return {
          dangerHtml: dangerNum >= 0.5 ? '<span class="risk-bad">💀</span>' : '<span class="risk-ok">—</span>',
          tailHtml: tailNum >= 0.5 ? '<span class="risk-warn">⛔</span>' : '<span class="risk-ok">—</span>',
          areaHtml,
        };
      }
      const dangerNum = Number(raw ?? 0);
      return {
        dangerHtml: dangerNum >= 0.5 ? '<span class="risk-bad">💀</span>' : '<span class="risk-ok">—</span>',
        tailHtml: '<span class="risk-ok">—</span>',
        areaHtml: '<span class="risk-ok">—</span>',
      };
    };

    const rows = [
      { action: 0, key: "forward" },
      { action: 1, key: "left" },
      { action: 2, key: "right" }
    ].map(({ action, key }) => {
      const arrow = this.arrowForAction(action);
      const vals = getRiskValues(key);

      const isRandom = selectedStep && selectedStep.action_random === true;
      const isChosenAction = selectedStep && Number.isInteger(selectedStep.action) && action === Number(selectedStep.action);
      const isGreedyAction = selectedStep && Number.isInteger(selectedStep.greedy_action) && action === Number(selectedStep.greedy_action);

      let rowClass = "";
      let label = arrow;

      if (isRandom) {
        if (isChosenAction) {
          rowClass = ' class="is-selected-random"';
          const tooltip = isGreedyAction ? "Случайный ход (совпал с выбором сети)" : "Случайный ход (исследование)";
          label = `${arrow} <span style="cursor: help; margin-left: 4px; font-size: 0.85rem;" title="${tooltip}">🎲</span>`;
        } else if (isGreedyAction) {
          rowClass = ' class="is-greedy-choice"';
          label = `${arrow} <span style="cursor: help; margin-left: 4px; font-size: 0.85rem;" title="Выбор нейросети">🧠</span>`;
        }
      } else {
        if (isChosenAction) {
          rowClass = ' class="is-selected"';
        }
      }

      return [
        `<tr${rowClass}>`,
        `<td>${label}</td>`,
        `<td>${formatScore(action)}</td>`,
        `<td>${vals.dangerHtml}</td>`,
        `<td>${vals.tailHtml}</td>`,
        `<td>${vals.areaHtml}</td>`,
        "</tr>"
      ].join("");
    }).join("");

    this.setHtml(
      this.deathRiskTable,
      `<table class="death-risk-table"><thead><tr><th>ход</th><th>сеть</th><th>блок</th><th>хвост</th><th>поле</th></tr></thead><tbody>${rows}</tbody></table>`
    );
  }

  getSelectedDeathStep(snapshot) {
    const steps = this.getDeathSteps(snapshot);
    if (!steps.length) return { steps, selectedStep: null, selectedIndex: -1 };
    const maxIndex = steps.length - 1;
    const selectedIndex = this.selectedDeathStepIndex >= 0 ? Math.min(this.selectedDeathStepIndex, maxIndex) : maxIndex;
    return { steps, selectedStep: steps[selectedIndex], selectedIndex };
  }

  renderDeathStepTimeline(snapshot) {
    if (!this.deathStepTimeline) return;
    const { steps, selectedIndex } = this.getSelectedDeathStep(snapshot);
    if (!steps.length) { if (this.lastDeathTimelineMarkup) { this.lastDeathTimelineMarkup = ""; this.setHtml(this.deathStepTimeline, ""); } return; }
    const markup = steps.map((step, index) => {
      const offset = index - steps.length;
      const label = `${offset}`;
      const isActive = index === selectedIndex ? " is-active" : "";
      const stepCount = step?.step_count ?? "-";
      return `<button type="button" class="${isActive.trim()}" data-death-step="${index}" title="Шаг ${stepCount}">${label}</button>`;
    }).join("");
    if (markup !== this.lastDeathTimelineMarkup) { this.lastDeathTimelineMarkup = markup; this.setHtml(this.deathStepTimeline, markup); }
  }

  formatStatPercent(count, total) { if (!total) return "0%"; return `${((count / total) * 100).toFixed(0)}%`; }

  outcomeVisualMeta(key) {
    if (key === "victory") return { label: "Победа", color: "#5cd6ad" };
    if (key === "body_collision") return { label: "Тело", color: "#ff6b6b" };
    if (key === "wall_collision") return { label: "Стена", color: "#ff9b71" };
    if (key === "starvation") return { label: "Голод", color: "#ffb347" };
    return { label: formatReason(key), color: "#9eb6c0" };
  }

  renderDecisionStats() {
    if (!this.decisionStatsTable) return;
    const stats = this.state.decision_stats ?? {};
    const bucket = stats.deaths ?? {};
    const allCounts = bucket.all ?? {};
    const recentList = Array.isArray(bucket.recent) ? bucket.recent : [];
    const recentCounts = {};
    recentList.forEach((item) => { recentCounts[item] = (recentCounts[item] ?? 0) + 1; });
    const terminalReasonsOrdered = Array.from(TERMINAL_REASONS);
    const outcomeOrder = ["victory", "body_collision", "wall_collision", "starvation", ...terminalReasonsOrdered.filter((r) => !["victory", "body_collision", "wall_collision", "starvation"].includes(r))];
    const keys = [...Object.keys(allCounts)].filter((key) => Number(allCounts[key] ?? 0) > 0).sort((a, b) => {
      const left = outcomeOrder.includes(a) ? outcomeOrder.indexOf(a) : outcomeOrder.length;
      const right = outcomeOrder.includes(b) ? outcomeOrder.indexOf(b) : outcomeOrder.length;
      return left - right || a.localeCompare(b);
    });
    const allTotal = Object.values(allCounts).reduce((sum, value) => sum + Number(value || 0), 0);
    const recentTotal = recentList.length;
    const header = `<div class="ctrl-outcomes-head"><span>Итог</span><span>100 посл.</span><span>Все</span></div>`;
    if (!keys.length) {
      const emptyMarkup = `${header}<div class="ctrl-outcomes-empty">Еще нет данных о завершенных эпизодах.</div>`;
      if (emptyMarkup !== this.lastDecisionStatsMarkup) { this.lastDecisionStatsMarkup = emptyMarkup; this.setHtml(this.decisionStatsTable, emptyMarkup); }
      return;
    }
    const rows = keys.map((key) => {
      const allCount = Number(allCounts[key] ?? 0);
      const recentCount = Number(recentCounts[key] ?? 0);
      const recentPctNum = recentTotal ? Math.round((recentCount / recentTotal) * 100) : 0;
      const allPctText = this.formatStatPercent(allCount, allTotal);
      const meta = this.outcomeVisualMeta(key);
      const fullLabel = formatReason(key);
      return [
        `<div class="ctrl-outcome-row" title="${escapeText(fullLabel)}: ${recentCount}/${recentTotal || 0} за 100 посл., ${allCount}/${allTotal} всего">`,
        `<span class="ctrl-outcome-name"><span class="ctrl-outcome-dot" style="background:${meta.color}"></span>${escapeText(meta.label)}</span>`,
        `<span class="ctrl-outcome-recent"><span class="ctrl-outcome-bar"><span style="width:${recentPctNum}%;background:${meta.color}"></span></span><strong>${recentPctNum}%</strong></span>`,
        `<span class="ctrl-outcome-all">${allPctText} <small>(${allCount})</small></span>`,
        `</div>`,
      ].join("");
    });
    const markup = `${header}${rows.join("")}`;
    if (markup !== this.lastDecisionStatsMarkup) { this.lastDecisionStatsMarkup = markup; this.setHtml(this.decisionStatsTable, markup); }
  }

  renderLastDeathSnapshot() {
    if (!this.deathSnapshotCtx || !this.deathSnapshotCanvas || !this.state) return;

    const snapshot = this.state?.last_death_snapshot;
    const dim = this.canvasDimensions.get(this.deathSnapshotCanvas) || { width: this.deathSnapshotCanvas.width, height: this.deathSnapshotCanvas.height };
    const snapshotKey = snapshot ? `${snapshot.source ?? ""}:${snapshot.step_count ?? "-"}:${snapshot.score ?? "-"}:${snapshot.reason ?? "-"}` : "";
    const renderSignature = [dim.width, dim.height, snapshotKey, this.selectedDeathStepIndex].join("|");

    if (!dim.dirty && renderSignature === this.lastSnapshotRenderSignature) return;
    this.lastSnapshotRenderSignature = renderSignature;

    if (snapshotKey !== this.lastDeathSnapshotKey) { this.lastDeathSnapshotKey = snapshotKey; this.selectedDeathStepIndex = -1; }
    const { steps, selectedStep, selectedIndex } = this.getSelectedDeathStep(snapshot);
    const ctx = this.deathSnapshotCtx;
    if (!selectedStep || !Array.isArray(selectedStep.snake) || !selectedStep.food) {
      this.setHidden(this.deathEmptyState, false);
      this.setHidden(this.deathSnapshotCanvas, true);
      this.renderDeathStepTimeline(null);
      this.renderDeathRiskTable(null);
      this.setHidden(this.deathChoiceMeta, true);
      this.setText(this.deathChoiceMeta, "");
      this.setHtml(this.deathHeaderBadges, "");
      this.setHtml(this.deathSnapshotMeta, "");
      return;
    }

    this.setHidden(this.deathEmptyState, true);
    this.setHidden(this.deathSnapshotCanvas, false);
    const curDim = this.canvasDimensions.get(this.deathSnapshotCanvas);
    if (!curDim || curDim.width <= 2 || curDim.height <= 2) {
      const cw = Math.round(this.deathSnapshotCanvas.clientWidth || 260);
      const ch = Math.round(this.deathSnapshotCanvas.clientHeight || cw || 260);
      if (cw > 2 && ch > 2) this.canvasDimensions.set(this.deathSnapshotCanvas, { width: cw, height: ch, dirty: true });
    }
    const { width, height } = this.resizeCanvas(this.deathSnapshotCanvas, ctx);
    this.renderDeathStepTimeline(snapshot);
    this.renderDeathRiskTable(selectedStep, snapshot);
    const stepReason = selectedStep?.outcome_reason ?? selectedStep?.reason ?? snapshot?.reason;
    const finalReason = snapshot?.reason ?? stepReason;
    ctx.clearRect(0, 0, width, height);
    const size = Number(selectedStep.size ?? 0) || 1;
    const { boardX, boardY, boardSize, cell, snake, head } = SnakeRenderers.drawSnakeScene(ctx, width, height, { size, snake: selectedStep.snake ?? [], food: selectedStep.food, eatenFoodTrail: selectedStep.eaten_food_trail ?? [] }, { variant: "death", headOptions: { direction: selectedStep.direction } });
    const plannedTarget = selectedStep.planned_target;
    const hasPlannedTarget = plannedTarget && Number.isFinite(plannedTarget.x) && Number.isFinite(plannedTarget.y);
    const isLastStep = selectedIndex === steps.length - 1;
    if (head && hasPlannedTarget) {
      const startX = boardX + head.x * cell + cell / 2;
      const startY = boardY + head.y * cell + cell / 2;
      let endX = boardX + clamp(plannedTarget.x, 0, size - 1) * cell + cell / 2;
      let endY = boardY + clamp(plannedTarget.y, 0, size - 1) * cell + cell / 2;
      const edgeInset = Math.max(3, cell * 0.12);
      if (plannedTarget.x < 0) endX = boardX + edgeInset;
      else if (plannedTarget.x >= size) endX = boardX + boardSize - edgeInset;
      if (plannedTarget.y < 0) endY = boardY + edgeInset;
      else if (plannedTarget.y >= size) endY = boardY + boardSize - edgeInset;
      const angle = Math.atan2(endY - startY, endX - startX);
      const headLength = Math.max(7, cell * 0.24);
      let arrowColor = "rgba(168, 218, 240, 0.85)";
      if (isLastStep) {
        if (stepReason === "victory") arrowColor = "rgba(92, 214, 173, 0.95)";
        else if (stepReason === "starvation") arrowColor = "rgba(255, 179, 71, 0.95)";
        else arrowColor = "rgba(255, 104, 124, 0.95)";
      } else if (stepReason === "apple") {
        arrowColor = "rgba(92, 214, 173, 0.9)";
      }
      ctx.save();
      ctx.strokeStyle = arrowColor;
      ctx.fillStyle = arrowColor;
      ctx.lineWidth = Math.max(2, cell * 0.08);
      ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(startX, startY); ctx.lineTo(endX, endY); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(endX, endY); ctx.lineTo(endX - headLength * Math.cos(angle - Math.PI / 6), endY - headLength * Math.sin(angle - Math.PI / 6)); ctx.lineTo(endX - headLength * Math.cos(angle + Math.PI / 6), endY - headLength * Math.sin(angle + Math.PI / 6)); ctx.closePath(); ctx.fill();
      ctx.restore();
    }
    this.setText(this.deathChoiceMeta, "");
    this.setHidden(this.deathChoiceMeta, true);

    const outcomeMeta = this.outcomeVisualMeta(finalReason);
    const maxScore = Number(snapshot?.max_score ?? Math.max(1, size * size - 3));
    const finalScore = Number(snapshot?.score ?? selectedStep.score ?? 0);
    const stepNum = escapeText(selectedStep.step_count ?? 0);
    const stepTag = isLastStep
      ? `Шаг ${stepNum}`
      : `Шаг ${stepNum} · ${escapeText(formatReason(stepReason))}`;

    this.setHtml(
      this.deathHeaderBadges,
      [
        `<span class="death-step-tag">${stepTag}</span>`,
        `<span class="death-outcome-pill" style="--pill-color:${outcomeMeta.color}">${escapeText(outcomeMeta.label)} · ${finalScore}/${maxScore}</span>`,
      ].join("")
    );
    this.setHtml(this.deathSnapshotMeta, "");
  }

  renderRewardRules() {
    if (!this.rewardRulesBody) return;
    const rules = this.state?.reward_rules ?? {};
    const bonuses = Array.isArray(rules.bonuses) ? rules.bonuses : [];
    const penalties = Array.isArray(rules.penalties) ? rules.penalties : [];
    const renderItems = (items, toneClass) => items.map((item) => {
      const title = item.formula ? ` title="${escapeText(item.formula)}"` : "";
      const cls = item.polish ? `${toneClass} is-polish-rule` : toneClass;
      return `<span class="${cls}"${title}>${escapeText(item.label ?? "-")} <code>${escapeText(item.value ?? "")}</code></span>`;
    }).join("");
    const sections = [["Бонусы", bonuses, "is-good"], ["Штрафы", penalties, "is-bad"]].filter(([, items]) => items.length > 0);
    const noteText = String(rules.note ?? "").trim();
    const noteCls = rules.polish_mode ? "ctrl-reward-note is-polish-note" : "ctrl-reward-note";
    const noteHtml = noteText ? `<div class="${noteCls}">${escapeText(noteText)}</div>` : "";
    const markup = sections.map(([title, items, toneClass]) => `<div class="ctrl-reward-group"><span class="ctrl-reward-title">${title}</span><div class="reward-list">${renderItems(items, toneClass)}</div></div>`).join("") + noteHtml;
    if (markup !== this.lastRewardRulesMarkup) { this.lastRewardRulesMarkup = markup; this.setHtml(this.rewardRulesBody, markup); }
  }

  renderHungerStat() {
    if (!this.epsilonStat) return;
    const steps = Math.max(0, Number(this.state.stats?.hunger_steps ?? this.state.game?.steps_without_food ?? 0));
    const budget = Math.max(1, Number(this.state.stats?.hunger_budget ?? 1));
    const ratio = clamp(Number(this.state.stats?.hunger_ratio ?? steps / budget), 0, 1);
    const percentValue = Math.round(ratio * 100);
    // Синхронизировано с сигналами hunger_high (>= 0.65) и hunger_critical (>= 0.85)
    const toneClass = ratio >= 0.85 ? "is-danger" : ratio >= 0.65 ? "is-warn" : "";
    const text = `${Math.round(steps)}/${Math.round(budget)}`;
    const title = `Шагов без яблока: ${Math.round(steps)} из ${Math.round(budget)}`;

    if (!this._hungerEls || !this.epsilonStat.contains(this._hungerEls.root)) {
      const root = document.createElement("span");
      root.className = "ctrl-hunger";
      const label = document.createElement("span");
      label.className = "ctrl-hunger-label";
      label.textContent = "Голод";
      const track = document.createElement("span");
      track.className = "ctrl-hunger-track";
      const fill = document.createElement("span");
      fill.className = "ctrl-hunger-fill";
      track.appendChild(fill);
      const val = document.createElement("span");
      val.className = "ctrl-hunger-val";
      root.appendChild(label);
      root.appendChild(track);
      root.appendChild(val);
      this.epsilonStat.replaceChildren(root);
      this._hungerEls = { root, fill, val };
    }

    const { root, fill, val } = this._hungerEls;
    const nextClass = toneClass ? `ctrl-hunger ${toneClass}` : "ctrl-hunger";
    if (root.className !== nextClass) root.className = nextClass;
    if (root.title !== title) root.title = title;
    const widthVal = `${percentValue}%`;
    if (fill.style.getPropertyValue("--hunger-width") !== widthVal) {
      fill.style.setProperty("--hunger-width", widthVal);
    }
    if (val.textContent !== text) val.textContent = text;
  }

  updateStats() {
    const modeLabels = { ai: "ИИ", smart: "Zmey-smart" };
    const isSmart = this.state.mode === "smart";
    const isPpo = this.state.agent_kind === "ppo" && !isSmart;
    const isDqn = this.state.agent_kind === "dqn" && !isSmart;
    const modeText = this.state.training ? "Обучение" : modeLabels[this.state.mode] ?? "ИИ";
    this.setText(this.modeStat, modeText);
    this.setText(this.epochStat, String(this.state.stats.episode));
    this.setText(this.scoreStat, String(this.state.game.score));
    this.updateGameHeaderMeta();
    this.setText(this.bestScoreStat, String(this.state.stats.best_score));
    this.setText(this.avgScoreStat, Number(this.state.stats.average_score_100 ?? 0).toFixed(1));
    if (this.avgScoreStat) { const averageWindow = Number(this.state.stats.average_score_window ?? 0); this.avgScoreStat.title = averageWindow ? `Средний счет по ${averageWindow} эпизодам` : ""; }
    this.renderHungerStat();
    if (isSmart) {
      this.setText(this.updatesLabel, "Статус");
      this.setText(this.leaderStat, this.state.running ? "run" : "idle");
      this.setText(this.auxMetricLabel, "Модель");
      this.setText(this.auxMetricStat, this.state.smart_model?.loaded ? "ok" : "нет");
      if (this.auxMetricStat) this.auxMetricStat.title = this.state.smart_model?.name ?? "";
    } else if (isPpo) {
      this.setText(this.updatesLabel, "Updates");
      this.setText(this.leaderStat, String(this.state.stats.updates ?? 0));
      this.setText(this.auxMetricLabel, "Entropy");
      this.setText(this.auxMetricStat, Number(this.state.stats.entropy ?? 0).toFixed(3));
      if (this.auxMetricStat) this.auxMetricStat.title = "Энтропия политики PPO (мера исследования ходов)";
    } else {
      this.setText(this.updatesLabel, "Updates");
      this.setText(this.leaderStat, String(this.state.stats.updates ?? 0));
      this.setText(this.auxMetricLabel, "Epsilon");
      this.setText(this.auxMetricStat, Number(this.state.stats.epsilon ?? 0).toFixed(3));
      if (this.auxMetricStat) this.auxMetricStat.title = "Доля случайных ходов (exploration) DQN";
    }
    this.renderPpoPhaseBar(isPpo);
    const ppoMapSize = Number(this.state?.ppo_map_size ?? this.state?.network?.ego_map?.[0]?.length ?? 11);
    this.setText(this.chartMetricLabel, isSmart ? "Средний" : "Loss");
    this.setText(
      this.chartMetricDescription,
      isSmart
        ? "Скользящий средний счет по последним эпизодам выбранной модели Zmey-smart."
        : isPpo
          ? `Суммарный Loss (policy + value - entropy) при обновлении PPO с эгоцентричной картой ${ppoMapSize}×${ppoMapSize}.`
          : "Ошибка DQN при обновлении Q-сети: чем ниже значение, тем стабильнее прогнозы."
    );
    this.renderDecisionSummary();
    this.renderDecisionStats();
    this.renderRewardRules();
  }

  renderPpoPhaseBar(isPpo) {
    if (!this.ppoPhaseBar) return;
    if (!isPpo || !this.state?.stats) {
      this.ppoPhaseBar.hidden = true;
      return;
    }
    const st = this.state.stats;
    const updates = Math.max(0, Number(st.updates ?? 0));
    const trainingStage = String(st.training_stage || "ppo");
    const isSacStage = trainingStage === "sac";
    const isSacPolish = isSacStage && Boolean(st.sac_polish_mode);
    const polishMode = Boolean(st.polish_mode);
    const polishNo2a = Boolean(st.polish_no2a);
    const polishUpd = Math.max(0, Number(st.polish_updates ?? 0));
    const startUpd = Math.max(1, Number(st.polish_start_updates || (isSacStage ? 5000 : 7324)));
    const durUpd = Math.max(1, Number(st.polish_duration_updates || 1200));
    const minFill = Number(st.polish_min_fill || 0.85);
    const readinessFill = Math.max(0, Math.min(1, Number(st.polish_readiness_fill ?? st.global_best_fill ?? st.best_fill_ratio ?? 0)));
    const waitingBoard = Number(st.polish_waiting_board || 0);
    const lr = Number(st.ppo_lr ?? 0);
    const lrStr = lr > 0 ? lr.toExponential(1) : "—";

    this.ppoPhaseBar.hidden = false;
    this.ppoPhaseBar.classList.remove("is-base", "is-waiting", "is-polish", "is-done");

    if (polishMode) {
      if (this.ppoPhaseBaseFill) this.ppoPhaseBaseFill.style.width = "100%";
      const polTag = polishNo2a ? "PPO-Polish no2a" : "Polish";
      if (polishUpd >= durUpd) {
        const extra = polishUpd - durUpd;
        this.ppoPhaseBar.classList.add("is-done");
        this.setText(this.ppoPhaseBadge, "Polish ✓");
        if (this.ppoPhasePolishFill) this.ppoPhasePolishFill.style.width = "100%";
        this.setText(this.ppoPhaseMeta, extra > 0 ? `+${extra}` : "готов");
        this.ppoPhaseBar.title = `${polTag} пройден, дошлифовка · LR ${lrStr}`;
      } else {
        const pct = Math.max(0, Math.min(100, Math.round((polishUpd / durUpd) * 100)));
        this.ppoPhaseBar.classList.add("is-polish");
        this.setText(this.ppoPhaseBadge, "Polish");
        if (this.ppoPhasePolishFill) this.ppoPhasePolishFill.style.width = `${pct}%`;
        this.setText(this.ppoPhaseMeta, `${polishUpd}/${durUpd}`);
        this.ppoPhaseBar.title = `Фаза 2/2 (${polTag}): ${polishUpd}/${durUpd} upd · LR ${lrStr}`;
      }
    } else if (updates >= startUpd && readinessFill < minFill) {
      const fillPct = Math.round(readinessFill * 100);
      const targetPct = Math.round(minFill * 100);
      const basePct = Math.min(100, Math.round((readinessFill / Math.max(0.01, minFill)) * 100));
      const boardTag = waitingBoard > 0 ? `${waitingBoard}×${waitingBoard} ` : "fill ";
      this.ppoPhaseBar.classList.add("is-waiting");
      this.setText(this.ppoPhaseBadge, isSacStage ? "SAC-P" : "База");
      if (this.ppoPhaseBaseFill) this.ppoPhaseBaseFill.style.width = `${basePct}%`;
      if (this.ppoPhasePolishFill) this.ppoPhasePolishFill.style.width = "0%";
      this.setText(this.ppoPhaseMeta, `${boardTag}${fillPct}/${targetPct}%`);
      this.ppoPhaseBar.title = `Фаза 1/2 (${isSacStage ? "SAC-v3" : "База"}): ждёт ${boardTag}≥${targetPct}% (сейчас ${fillPct}%) · LR ${lrStr}`;
    } else {
      const pct = Math.max(0, Math.min(100, Math.round((updates / startUpd) * 100)));
      this.ppoPhaseBar.classList.add("is-base");
      const badge = isSacPolish ? "SAC-P" : (isSacStage ? "SAC" : "База");
      const phaseTitle = isSacPolish ? "SAC-Polish" : (isSacStage ? "SAC-v3" : "База");
      this.setText(this.ppoPhaseBadge, badge);
      if (this.ppoPhaseBaseFill) this.ppoPhaseBaseFill.style.width = `${pct}%`;
      if (this.ppoPhasePolishFill) this.ppoPhasePolishFill.style.width = "0%";
      this.setText(this.ppoPhaseMeta, `${updates}/${startUpd}`);
      this.ppoPhaseBar.title = `Фаза 1/2 (${phaseTitle}): до PPO-Polish ${Math.max(0, startUpd - updates)} upd · LR ${lrStr}`;
    }
  }

  // Оптимизированный 60 FPS рендеринг игры с субклеточной интерполяцией
  renderGame(now = performance.now()) {
    if (!this.gameCtx || !this.gameCanvas || !this.state?.game) return;
    const ctx = this.gameCtx;
    const game = this.currGameSnapshot ?? this.state.game;
    const size = Number(game.size ?? 0) || 10;

    const dim = this.canvasDimensions.get(this.gameCanvas) || { width: this.gameCanvas.width, height: this.gameCanvas.height };
    const preset = this.getCurrentSpeedPreset();
    const interpMode = this.state.training ? preset.trainInterp : preset.aiInterp;
    const canInterp = interpMode !== "off" && Boolean(this.state.running && this.canInterpolateSnake(this.prevGameSnapshot, game));
    const stepMs = Math.max(16, this.gameStepDurationMs || 125);
    const animMs = interpMode === "snappy" ? Math.min(130, stepMs) : stepMs;
    const t = canInterp ? clamp((now - this.gameTransitionStart) / animMs, 0, 1) : 1;

    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const frameId = this.state.frame_id ?? `${game.score}:${game.step_count}:${game.direction}`;
    const settledSignature = [dim.width, dim.height, dpr, size, frameId, game.step_count, game.score, this.state.training ? 1 : 0].join("|");
    if (!dim.dirty && dim.dpr === dpr && t >= 0.999 && settledSignature === this.lastSettledGameSignature) return;

    const { width, height } = this.resizeCanvas(this.gameCanvas, ctx);
    if (width <= 2 || height <= 2) return;

    this.boardLayout = SnakeRenderers.drawStaticBackground(ctx, width, height, size);

    const rawSnake = game.snake ?? [];
    const { snake, interpolated } = canInterp
      ? this.buildInterpolatedSnake(this.prevGameSnapshot, game, t)
      : { snake: rawSnake, interpolated: false };
    const food = game.food;
    const eatenFoodTrail = game.eaten_food_trail ?? [];
    const showTrail = !this.state.training && eatenFoodTrail.length > 0;
    const occupiedBody = showTrail ? new Set(rawSnake.slice(1).map((segment) => `${segment.x}:${segment.y}`)) : null;

    SnakeRenderers.drawSnakeScene(
      ctx,
      width,
      height,
      { size, snake, food, eatenFoodTrail },
      {
        boardPadding: 18,
        skipFrame: true,
        interpolated,
        showTrail,
        trailOptions: occupiedBody ? { guard: (marker) => occupiedBody.has(`${marker.x}:${marker.y}`) } : undefined,
        headOptions: { direction: game.direction }
      }
    );

    this.lastGameRenderTime = now;
    if (t >= 0.999) {
      this.lastSettledGameSignature = settledSignature;
    }
  }

  renderNetworkGraph() {
    if (!this.networkCtx || !this.networkCanvas || !this.state) return;

    const ctx = this.networkCtx;
    const { width, height, resized } = this.resizeCanvas(this.networkCanvas, ctx);
    if (width <= 2 || height <= 2) return;

    const frameId = this.state.frame_id ?? "";
    const netSig = this.state.network
      ? `${this.state.network.global_signals?.labels?.length ?? 0}:${this.state.network.hidden1?.length ?? 0}:${this.state.network.hidden2?.length ?? 0}:${this.state.network.ego_map ? 1 : 0}`
      : "0";
    const hoverSig = this.networkHoverState
      ? `${this.networkHoverState.layer}:${this.networkHoverState.index}:${Math.round(this.networkHoverState.anchorX)},${Math.round(this.networkHoverState.anchorY)}`
      : "";
    const renderSignature = [width, height, frameId, netSig, hoverSig].join("|");

    if (!resized && renderSignature === this.lastNetworkRenderSignature) return;
    this.lastNetworkRenderSignature = renderSignature;

    const labels = this.outputLabels();
    SnakeRenderers.drawNetworkGraph(
      ctx,
      width,
      height,
      this.state,
      labels,
      this.outputDisplayOrder(labels),
      this.networkHoverState,
      this.networkHitCache
    );
  }

  renderChart() {
    if (!this.chartCtx || !this.chartCanvas || !this.state) return;

    const ctx = this.chartCtx;
    const { width, height, resized } = this.resizeCanvas(this.chartCanvas, ctx);
    if (width <= 2 || height <= 2) return;

    const points = this.state.history ?? [];
    const isSmart = this.state.mode === "smart";
    const usesLossMetric = !isSmart;
    const lastEpisode = points.length ? points[points.length - 1].episode ?? "" : "";
    const renderSignature = [width, height, points.length, lastEpisode, isSmart, usesLossMetric].join("|");

    if (!resized && renderSignature === this.lastChartRenderSignature) return;
    this.lastChartRenderSignature = renderSignature;
    this.lastChartRenderedPointsCount = points.length;

    SnakeRenderers.drawTrainingChart(ctx, width, height, points, isSmart, usesLossMetric);
  }
}

new SnakeLabApp();
