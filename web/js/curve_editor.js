const { app } = window.comfyAPI.app;

const SUBSTEPS_PRESETS = {
    Paper: [
        [0.0, 0.0],
        [0.08, 0.0],
        [0.10, 1.0],
        [0.28, 1.0],
        [0.32, 0.34],
        [0.70, 0.34],
        [0.74, 0.0],
        [1.0, 0.0],
    ],
    Early: [
        [0.0, 1.0],
        [0.35, 1.0],
        [0.50, 0.0],
        [1.0, 0.0],
    ],
    Mid: [
        [0.0, 0.0],
        [0.15, 0.0],
        [0.35, 1.0],
        [0.65, 1.0],
        [0.85, 0.0],
        [1.0, 0.0],
    ],
    Flat: [
        [0.0, 0.5],
        [1.0, 0.5],
    ],
    Zero: [
        [0.0, 0.0],
        [1.0, 0.0],
    ],
};

const PERTURB_PRESETS = {
    Full: [
        [0.0, 1.0],
        [1.0, 1.0],
    ],
    Decay: [
        [0.0, 1.0],
        [0.4, 0.85],
        [0.8, 0.35],
        [1.0, 0.1],
    ],
    Bell: [
        [0.0, 0.2],
        [0.35, 1.0],
        [0.65, 1.0],
        [1.0, 0.15],
    ],
    Ramp: [
        [0.0, 0.2],
        [1.0, 1.0],
    ],
    Zero: [
        [0.0, 0.0],
        [1.0, 0.0],
    ],
};

function parseCurvePoints(str, fallback) {
    try {
        const parsed = JSON.parse(str);
        if (Array.isArray(parsed) && parsed.length >= 1) {
            // Support either [[x, y], ...] or flat [y0, y1, ...]
            if (typeof parsed[0] === "number") {
                const n = parsed.length;
                return parsed.map((y, i) => [
                    n > 1 ? i / (n - 1) : 0,
                    Math.max(0, Math.min(1, Number(y) || 0)),
                ]);
            }
            const pts = parsed
                .filter((p) => Array.isArray(p) && p.length >= 2)
                .map((p) => [
                    Math.max(0, Math.min(1, Number(p[0]) || 0)),
                    Math.max(0, Math.min(1, Number(p[1]) || 0)),
                ])
                .sort((a, b) => a[0] - b[0]);
            if (pts.length >= 1) return pts;
        }
    } catch {
        // fall through
    }
    return fallback.map((p) => [...p]);
}

function evalLinear(pts, t) {
    if (pts.length === 1) return pts[0][1];
    if (t <= pts[0][0]) return pts[0][1];
    if (t >= pts[pts.length - 1][0]) return pts[pts.length - 1][1];
    for (let i = 0; i < pts.length - 1; i++) {
        const [x0, y0] = pts[i];
        const [x1, y1] = pts[i + 1];
        if (x0 <= t && t <= x1) {
            const dx = x1 - x0;
            if (dx <= 1e-9) return y1;
            return y0 + ((t - x0) / dx) * (y1 - y0);
        }
    }
    return pts[pts.length - 1][1];
}

const MIN_STEPS = 1;
const MAX_STEPS = 1000;
const MAX_SUBSTEPS = 20;
const MAX_PERTURB_SCALE = 10.0;

function clampSteps(numSteps, fallback = 20) {
    const num = Number(numSteps);
    if (!Number.isFinite(num)) return fallback;
    return Math.max(MIN_STEPS, Math.min(MAX_STEPS, Math.round(num)));
}

function resampleToSteps(pts, numSteps, isInteger, scale) {
    const n = clampSteps(numSteps, 20);
    const denom = Math.max(1, n - 1);
    const safeScale = Number.isFinite(scale) && scale > 0 ? scale : 0;
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
        const t = n > 1 ? i / denom : 0;
        let y = Math.max(0, Math.min(1, evalLinear(pts, t)));
        if (isInteger && safeScale > 0) {
            y = Math.round(y * safeScale) / safeScale;
        }
        out[i] = y;
    }
    return out;
}

function serializeStepValues(values) {
    const n = values.length;
    const denom = Math.max(1, n - 1);
    const pts = values.map((y, i) => [
        Math.round((n > 1 ? i / denom : 0) * 10000) / 10000,
        Math.round(Math.max(0, Math.min(1, y)) * 10000) / 10000,
    ]);
    return JSON.stringify(pts);
}

function hideBackingWidget(widget) {
    if (!widget) return;
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};
    if (widget.inputEl) {
        widget.inputEl.style.display = "none";
    }
}

function attachStepEditor(node, config) {
    const {
        backingWidgetName,
        domWidgetName,
        title,
        color,
        barColor,
        barHoverColor,
        presets,
        defaultPoints,
        getSteps,
        getScale,
        isInteger,
        showSnapControl,
        showUnitRefLine,
    } = config;

    const backingWidget = node.widgets?.find((w) => w.name === backingWidgetName);
    if (!backingWidget) return null;

    hideBackingWidget(backingWidget);

    let currentSteps = clampSteps(getSteps(), 20);
    let values = resampleToSteps(
        parseCurvePoints(backingWidget.value, defaultPoints),
        currentSteps,
        isInteger,
        getScale()
    );
    let selectedStep = 0;
    let hoverStep = -1;
    let isPainting = false;
    let lastPaintStep = -1;
    let lastPaintVal = 0;
    let ySnapInterval = showSnapControl ? 0.05 : 0;

    // --- DOM structure ---
    const container = document.createElement("div");
    container.style.cssText = [
        "display: flex",
        "flex-direction: column",
        "width: 100%",
        "height: 100%",
        "min-height: 174px",
        "box-sizing: border-box",
        "overflow: hidden",
        "background: #1a1d24",
        "border: 1px solid #2e3440",
        "border-radius: 6px",
        "padding: 5px 6px 5px 6px",
        "user-select: none",
        "font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
    ].join(";");

    // Header: Title + Presets (buttons when wide, compact dropdown when narrow)
    const header = document.createElement("div");
    header.style.cssText = [
        "display: flex",
        "align-items: center",
        "justify-content: space-between",
        "gap: 4px",
        "margin-bottom: 4px",
        "font-size: 11px",
        "color: #d8dee9",
        "min-width: 0",
        "flex-shrink: 0",
    ].join(";");

    const titleEl = document.createElement("span");
    titleEl.textContent = title;
    titleEl.style.cssText = `font-weight: 600; color: ${color}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;`;

    const applyPreset = (presetPts) => {
        values = resampleToSteps(presetPts, currentSteps, isInteger, getScale());
        commit();
        syncInspector();
        draw();
    };

    const presetWrap = document.createElement("div");
    presetWrap.style.cssText = "display: flex; gap: 3px; flex-wrap: nowrap; margin-left: auto; flex-shrink: 0;";

    const presetSelect = document.createElement("select");
    presetSelect.style.cssText = [
        "display: none",
        "margin-left: auto",
        "flex-shrink: 0",
        "background: #272c36",
        "color: #cfd6e0",
        "border: 1px solid #3b4252",
        "border-radius: 3px",
        "padding: 1px 3px",
        "font-size: 10px",
        "font-family: inherit",
        "cursor: pointer",
    ].join(";");
    const presetPlaceholder = document.createElement("option");
    presetPlaceholder.value = "";
    presetPlaceholder.textContent = "Preset...";
    presetSelect.appendChild(presetPlaceholder);

    for (const [label, presetPts] of Object.entries(presets)) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = label;
        btn.style.cssText = [
            "background: #272c36",
            "color: #cfd6e0",
            "border: 1px solid #3b4252",
            "border-radius: 3px",
            "padding: 1px 5px",
            "font-size: 10px",
            "cursor: pointer",
            "line-height: 1.3",
        ].join(";");
        btn.addEventListener("mouseenter", () => { btn.style.background = "#353c4a"; });
        btn.addEventListener("mouseleave", () => { btn.style.background = "#272c36"; });
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            applyPreset(presetPts);
        });
        presetWrap.appendChild(btn);

        const opt = document.createElement("option");
        opt.value = label;
        opt.textContent = label;
        presetSelect.appendChild(opt);
    }

    presetSelect.addEventListener("pointerdown", (e) => e.stopPropagation());
    presetSelect.addEventListener("change", (e) => {
        e.stopPropagation();
        const chosen = presets[presetSelect.value];
        if (chosen) applyPreset(chosen);
        presetSelect.value = "";
    });

    header.appendChild(titleEl);
    header.appendChild(presetWrap);
    header.appendChild(presetSelect);

    // Canvas (wrapped in a flex-growing container so vertical node resizing scales the plot cleanly)
    const canvasWrap = document.createElement("div");
    canvasWrap.style.cssText = [
        "position: relative",
        "flex: 1 1 114px",
        "min-height: 114px",
        "width: 100%",
        "overflow: hidden",
        "border-radius: 4px",
        "background: #12151a",
    ].join(";");

    const canvas = document.createElement("canvas");
    canvas.style.cssText = [
        "position: absolute",
        "inset: 0",
        "width: 100%",
        "height: 100%",
        "display: block",
        "cursor: pointer",
        "touch-action: none",
    ].join(";");
    canvasWrap.appendChild(canvas);

    // Footer: Step inspector (type exact value) + optional Snap Y control
    const footer = document.createElement("div");
    footer.style.cssText = [
        "display: flex",
        "align-items: center",
        "gap: 4px",
        "margin-top: 4px",
        "font-size: 10px",
        "color: #aeb7c4",
        "min-width: 0",
        "flex-shrink: 0",
    ].join(";");

    const stepLabel = document.createElement("span");
    stepLabel.style.cssText = "white-space: nowrap; flex-shrink: 0;";

    const valInput = document.createElement("input");
    valInput.type = "number";
    valInput.style.cssText = [
        "width: 44px",
        "flex-shrink: 0",
        "background: #12151a",
        "color: #eceff4",
        "border: 1px solid #3b4252",
        "border-radius: 3px",
        "padding: 1px 3px",
        "font-size: 10px",
        "font-family: inherit",
    ].join(";");

    const hintEl = document.createElement("span");
    hintEl.style.cssText = "color: #7a8494; font-size: 9px; margin-left: auto; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;";
    hintEl.textContent = "Drag bars | Enter: next";

    footer.appendChild(stepLabel);
    footer.appendChild(valInput);

    let snapSelect = null;
    if (showSnapControl) {
        const snapLbl = document.createElement("span");
        snapLbl.textContent = "Snap:";
        snapLbl.style.cssText = "color: #8b95a5; margin-left: 2px; white-space: nowrap; flex-shrink: 0;";

        snapSelect = document.createElement("select");
        snapSelect.style.cssText = [
            "flex-shrink: 0",
            "background: #272c36",
            "color: #cfd6e0",
            "border: 1px solid #3b4252",
            "border-radius: 3px",
            "padding: 1px 2px",
            "font-size: 10px",
            "font-family: inherit",
            "cursor: pointer",
        ].join(";");
        for (const [lbl, val] of [["Off", "0"], ["0.05", "0.05"], ["0.1", "0.1"], ["0.25", "0.25"]]) {
            const opt = document.createElement("option");
            opt.value = val;
            opt.textContent = lbl;
            if (Number(val) === ySnapInterval) opt.selected = true;
            snapSelect.appendChild(opt);
        }
        snapSelect.addEventListener("change", (e) => {
            e.stopPropagation();
            ySnapInterval = Number(snapSelect.value) || 0;
            syncInspector();
            draw();
        });
        snapSelect.addEventListener("pointerdown", (e) => e.stopPropagation());
        footer.appendChild(snapLbl);
        footer.appendChild(snapSelect);
    }

    footer.appendChild(hintEl);

    container.appendChild(header);
    container.appendChild(canvasWrap);
    container.appendChild(footer);

    // --- Coordinate helpers (zoom-accurate!) ---
    const PAD = { left: 30, right: 8, top: 8, bottom: 18 };

    function getCssSize() {
        return [
            canvasWrap.clientWidth || canvas.clientWidth || 280,
            canvasWrap.clientHeight || canvas.clientHeight || 114,
        ];
    }

    function getPlotRect(w, h) {
        return {
            x: PAD.left,
            y: PAD.top,
            w: Math.max(10, w - PAD.left - PAD.right),
            h: Math.max(10, h - PAD.top - PAD.bottom),
        };
    }

    function getLocalMouse(e) {
        const bounds = canvas.getBoundingClientRect();
        const [cssW, cssH] = getCssSize();
        const scaleX = bounds.width > 0 ? cssW / bounds.width : 1;
        const scaleY = bounds.height > 0 ? cssH / bounds.height : 1;
        return [
            (e.clientX - bounds.left) * scaleX,
            (e.clientY - bounds.top) * scaleY,
        ];
    }

    function quantizeNormY(rawNormY) {
        const clamped = Math.max(0, Math.min(1, rawNormY));
        const scale = Math.max(0, getScale());
        if (scale <= 0) return 0;
        if (isInteger) {
            return Math.round(clamped * scale) / scale;
        }
        if (ySnapInterval > 0) {
            const snapped = Math.round((clamped * scale) / ySnapInterval) * ySnapInterval;
            return Math.max(0, Math.min(1, snapped / scale));
        }
        return clamped;
    }

    function formatValue(normY) {
        const scale = Math.max(0, getScale());
        const scaled = normY * scale;
        return isInteger ? String(Math.round(scaled)) : (Math.round(scaled * 100) / 100).toFixed(2);
    }

    function syncInspector() {
        selectedStep = Math.max(0, Math.min(values.length - 1, selectedStep));
        const scale = Math.max(0, getScale());
        const compact = (container.clientWidth || 320) < 280;
        stepLabel.textContent = compact
            ? `s${selectedStep}/${Math.max(0, values.length - 1)}:`
            : `Step ${selectedStep}/${Math.max(0, values.length - 1)}:`;
        valInput.min = "0";
        valInput.max = isInteger ? String(Math.round(scale)) : scale.toFixed(2);
        valInput.step = isInteger ? "1" : (ySnapInterval > 0 ? String(ySnapInterval) : "0.01");
        if (document.activeElement !== valInput) {
            valInput.value = formatValue(values[selectedStep] ?? 0);
        }
    }

    function applyTypedValue(advanceNext) {
        const scale = Math.max(0, getScale());
        const num = Number(valInput.value);
        if (!Number.isFinite(num)) return;
        let clampedScaled = Math.max(0, Math.min(scale, num));
        if (isInteger) clampedScaled = Math.round(clampedScaled);
        values[selectedStep] = scale > 0 ? clampedScaled / scale : 0;
        commit();
        if (advanceNext && selectedStep < values.length - 1) {
            selectedStep += 1;
        }
        valInput.value = formatValue(values[selectedStep] ?? 0);
        syncInspector();
        draw();
    }

    valInput.addEventListener("pointerdown", (e) => e.stopPropagation());
    valInput.addEventListener("change", (e) => {
        e.stopPropagation();
        applyTypedValue(false);
    });
    valInput.addEventListener("keydown", (e) => {
        e.stopPropagation();
        if (e.key === "Enter") {
            e.preventDefault();
            applyTypedValue(true);
            valInput.select();
        }
    });

    function commit() {
        backingWidget.value = serializeStepValues(values);
        if (backingWidget.callback) {
            backingWidget.callback(backingWidget.value);
        }
        app.graph?.setDirtyCanvas(true, false);
    }

    function draw() {
        const dpr = window.devicePixelRatio || 1;
        const [cssW, cssH] = getCssSize();
        if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
            canvas.width = Math.round(cssW * dpr);
            canvas.height = Math.round(cssH * dpr);
        }

        const ctx = canvas.getContext("2d");
        ctx.save();
        ctx.scale(dpr, dpr);
        ctx.clearRect(0, 0, cssW, cssH);

        const rect = getPlotRect(cssW, cssH);
        const n = values.length;
        const scale = Math.max(0, getScale());
        const colW = rect.w / Math.max(1, n);

        // Horizontal Y grid lines
        const yTicks = isInteger && scale > 0 && scale <= 12 ? scale : 4;
        ctx.strokeStyle = "#222731";
        ctx.lineWidth = 1;
        for (let g = 0; g <= yTicks; g++) {
            const gy = rect.y + (g / Math.max(1, yTicks)) * rect.h;
            ctx.beginPath();
            ctx.moveTo(rect.x, gy);
            ctx.lineTo(rect.x + rect.w, gy);
            ctx.stroke();
        }

        // Subtle vertical column dividers when <= 40 steps
        if (n <= 40) {
            ctx.strokeStyle = "#1b2029";
            for (let s = 0; s <= n; s++) {
                const gx = rect.x + s * colW;
                ctx.beginPath();
                ctx.moveTo(gx, rect.y);
                ctx.lineTo(gx, rect.y + rect.h);
                ctx.stroke();
            }
        }

        // Draw discrete per-step bars
        const gap = colW > 6 ? 1.5 : colW > 3 ? 0.8 : 0;
        for (let s = 0; s < n; s++) {
            const normY = Math.max(0, Math.min(1, values[s]));
            const barH = normY * rect.h;
            const bx = rect.x + s * colW + gap * 0.5;
            const bw = Math.max(1, colW - gap);
            const by = rect.y + rect.h - barH;

            const isSel = s === selectedStep;
            const isHov = s === hoverStep;

            // Column hover backdrop
            if (isHov || isSel) {
                ctx.fillStyle = isSel ? "rgba(255, 255, 255, 0.06)" : "rgba(255, 255, 255, 0.035)";
                ctx.fillRect(rect.x + s * colW, rect.y, colW, rect.h);
            }

            if (barH > 0.5) {
                ctx.fillStyle = isHov || isSel ? barHoverColor : barColor;
                ctx.fillRect(bx, by, bw, barH);
                // Top cap accent
                ctx.fillStyle = isSel ? "#ffffff" : color;
                ctx.fillRect(bx, by, bw, Math.min(2.5, barH));
            } else if (isSel) {
                // Zero-height selected indicator at baseline
                ctx.fillStyle = "#ffffff";
                ctx.fillRect(bx, rect.y + rect.h - 2, bw, 2);
            }

            // Crisp selection outline
            if (isSel) {
                ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
                ctx.lineWidth = 1;
                ctx.strokeRect(bx + 0.5, rect.y + 0.5, Math.max(1, bw - 1), rect.h - 1);
            }
        }

        // Connecting polyline for continuous perturb strength visual cue
        if (!isInteger && n > 1) {
            ctx.beginPath();
            for (let s = 0; s < n; s++) {
                const cx = rect.x + (s + 0.5) * colW;
                const cy = rect.y + (1 - Math.max(0, Math.min(1, values[s]))) * rect.h;
                if (s === 0) ctx.moveTo(cx, cy);
                else ctx.lineTo(cx, cy);
            }
            ctx.strokeStyle = color;
            ctx.lineWidth = 1.5;
            ctx.stroke();
        }

        // Dashed 1.0 reference line when perturb_strength_scale > 1.0
        if (showUnitRefLine && scale > 1.0 + 1e-4) {
            const refNorm = 1.0 / scale;
            const refY = rect.y + (1 - refNorm) * rect.h;
            ctx.strokeStyle = "rgba(231, 111, 81, 0.65)";
            ctx.lineWidth = 1;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(rect.x, refY);
            ctx.lineTo(rect.x + rect.w, refY);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = "#e76f51";
            ctx.font = "8px ui-monospace, monospace";
            ctx.textAlign = "right";
            ctx.textBaseline = "bottom";
            ctx.fillText("1.0 (boost above)", rect.x + rect.w - 2, refY - 2);
        }

        // Y-axis labels
        ctx.fillStyle = "#7a8494";
        ctx.font = "9px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const maxLabel = isInteger ? String(Math.round(scale)) : scale.toFixed(2);
        const midLabel = isInteger ? String(Math.round(scale * 0.5)) : (scale * 0.5).toFixed(2);
        ctx.fillText(maxLabel, rect.x - 4, rect.y + 3);
        ctx.fillText(midLabel, rect.x - 4, rect.y + rect.h * 0.5);
        ctx.fillText("0", rect.x - 4, rect.y + rect.h);

        // X-axis step labels aligned to column centers
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        const labelStride = n <= 12 ? 1 : n <= 24 ? 2 : n <= 50 ? 5 : Math.ceil(n / 10);
        for (let s = 0; s < n; s += labelStride) {
            const lx = rect.x + (s + 0.5) * colW;
            ctx.fillText(String(s), lx, rect.y + rect.h + 4);
        }
        if (n > 1 && (n - 1) % labelStride !== 0 && colW * ((n - 1) % labelStride) >= 14) {
            const lx = rect.x + (n - 0.5) * colW;
            ctx.fillText(String(n - 1), lx, rect.y + rect.h + 4);
        }

        // Hover value badge inside top-right of plot
        const displayStep = hoverStep !== -1 ? hoverStep : selectedStep;
        if (displayStep >= 0 && displayStep < n) {
            const badge = `s${displayStep}: ${formatValue(values[displayStep])}`;
            ctx.font = "9px ui-monospace, monospace";
            const tw = ctx.measureText(badge).width + 8;
            ctx.fillStyle = "rgba(18, 21, 26, 0.85)";
            ctx.fillRect(rect.x + rect.w - tw - 2, rect.y + 2, tw, 13);
            ctx.fillStyle = "#eceff4";
            ctx.textAlign = "right";
            ctx.textBaseline = "top";
            ctx.fillText(badge, rect.x + rect.w - 6, rect.y + 4);
        }

        ctx.restore();
    }

    function pointerToStepAndVal(e) {
        const [mx, my] = getLocalMouse(e);
        const [cssW, cssH] = getCssSize();
        const rect = getPlotRect(cssW, cssH);
        const n = values.length;
        const colW = rect.w / Math.max(1, n);
        const stepIdx = Math.max(0, Math.min(n - 1, Math.floor((mx - rect.x) / colW)));
        const rawNormY = 1 - (my - rect.y) / rect.h;
        return [stepIdx, quantizeNormY(rawNormY)];
    }

    function paintTo(stepIdx, normY) {
        if (lastPaintStep !== -1 && Math.abs(stepIdx - lastPaintStep) > 1) {
            const dir = stepIdx > lastPaintStep ? 1 : -1;
            const dist = Math.abs(stepIdx - lastPaintStep);
            for (let k = 1; k <= dist; k++) {
                const s = lastPaintStep + dir * k;
                const interp = lastPaintVal + (normY - lastPaintVal) * (k / dist);
                values[s] = quantizeNormY(interp);
            }
        } else {
            values[stepIdx] = normY;
        }
        lastPaintStep = stepIdx;
        lastPaintVal = normY;
        selectedStep = stepIdx;
        hoverStep = stepIdx;
        commit();
        syncInspector();
        draw();
    }

    canvas.addEventListener("pointerdown", (e) => {
        if (e.button === 2) return;
        e.stopPropagation();
        canvas.setPointerCapture(e.pointerId);
        isPainting = true;
        lastPaintStep = -1;
        const [stepIdx, normY] = pointerToStepAndVal(e);
        paintTo(stepIdx, normY);
    });

    canvas.addEventListener("pointermove", (e) => {
        const [stepIdx, normY] = pointerToStepAndVal(e);
        if (isPainting) {
            e.stopPropagation();
            paintTo(stepIdx, normY);
        } else if (hoverStep !== stepIdx) {
            hoverStep = stepIdx;
            draw();
        }
    });

    canvas.addEventListener("pointerup", (e) => {
        if (isPainting) {
            e.stopPropagation();
            isPainting = false;
            lastPaintStep = -1;
            draw();
        }
    });

    canvas.addEventListener("pointerleave", () => {
        if (!isPainting) {
            hoverStep = -1;
            draw();
        }
    });

    // Right-click a bar to zero it out quickly
    canvas.addEventListener("contextmenu", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const [stepIdx] = pointerToStepAndVal(e);
        values[stepIdx] = 0;
        selectedStep = stepIdx;
        commit();
        syncInspector();
        draw();
    });

    const domWidget = node.addDOMWidget(domWidgetName, "div", container, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 200,
    });
    domWidget.serialize = false;
    domWidget.computeSize = (width) => [Math.max(240, width || 240), 200];

    const backingIdx = node.widgets.indexOf(backingWidget);
    const domIdx = node.widgets.indexOf(domWidget);
    if (backingIdx !== -1 && domIdx !== -1 && domIdx !== backingIdx + 1) {
        node.widgets.splice(domIdx, 1);
        node.widgets.splice(backingIdx + 1, 0, domWidget);
    }

    function updateResponsiveLayout() {
        const w = container.clientWidth || 320;
        const narrowPresets = w < 315;
        presetWrap.style.display = narrowPresets ? "none" : "flex";
        presetSelect.style.display = narrowPresets ? "inline-block" : "none";
        hintEl.style.display = w < (showSnapControl ? 330 : 270) ? "none" : "inline";
        syncInspector();
    }

    const resizeObserver = new ResizeObserver(() => {
        updateResponsiveLayout();
        draw();
    });
    resizeObserver.observe(container);
    resizeObserver.observe(canvasWrap);
    updateResponsiveLayout();
    requestAnimationFrame(draw);

    return {
        syncFromWidget() {
            currentSteps = clampSteps(getSteps(), 20);
            values = resampleToSteps(
                parseCurvePoints(backingWidget.value, defaultPoints),
                currentSteps,
                isInteger,
                getScale()
            );
            syncInspector();
            draw();
        },
        onStepsOrScaleChanged() {
            const nextSteps = clampSteps(getSteps(), 20);
            if (nextSteps !== currentSteps) {
                const pts = parseCurvePoints(backingWidget.value, defaultPoints);
                currentSteps = nextSteps;
                values = resampleToSteps(pts, currentSteps, isInteger, getScale());
                commit();
            } else if (isInteger) {
                const scale = getScale();
                if (scale > 0) {
                    values = values.map((y) => Math.round(y * scale) / scale);
                    commit();
                }
            }
            syncInspector();
            draw();
        },
        redraw: draw,
        destroy() {
            resizeObserver.disconnect();
        },
    };
}

function getGraphLink(graph, linkId) {
    if (!graph || linkId == null) return null;
    if (typeof graph.getLink === "function") return graph.getLink(linkId) ?? null;
    if (!graph.links) return null;
    if (typeof graph.links.get === "function") return graph.links.get(linkId) ?? null;
    return graph.links[linkId] ?? null;
}

const _hookedUpstreamWidgets = new WeakMap();

function registerUpstreamListener(widget, listener) {
    if (!widget) return;
    let listeners = _hookedUpstreamWidgets.get(widget);
    if (!listeners) {
        listeners = new Set();
        _hookedUpstreamWidgets.set(widget, listeners);
        try {
            const origCb = widget.callback;
            widget.callback = function (...args) {
                const res = origCb ? origCb.apply(this, args) : undefined;
                for (const fn of listeners) fn();
                return res;
            };
        } catch {
            // Some views (e.g. PromotedWidgetView) may have read-only callback getters;
            // the periodic sync poll handles updates for those widgets.
        }
    }
    listeners.add(listener);
}

function findEnclosingSubgraphNode(targetGraph) {
    if (!targetGraph || targetGraph.isRootGraph !== false) return null;
    const root = targetGraph.rootGraph || app.graph;
    if (!root) return null;

    const stack = [root];
    const seen = new Set();
    while (stack.length > 0) {
        const g = stack.pop();
        if (!g || seen.has(g)) continue;
        seen.add(g);
        const nodes = g.nodes || g._nodes || [];
        for (const n of nodes) {
            if (!n) continue;
            const sub = n.subgraph;
            if (sub === targetGraph || (sub && targetGraph.id && sub.id === targetGraph.id)) {
                return { parentGraph: g, subgraphNode: n };
            }
            if (sub) {
                stack.push(sub);
            }
        }
    }
    return null;
}

function isNumericWidget(w) {
    return (
        w &&
        w.value !== undefined &&
        w.value !== null &&
        w.value !== "" &&
        typeof w.value !== "boolean" &&
        Number.isFinite(Number(w.value))
    );
}

function resolveUpstreamNumeric(node, inputName, fallback, onUpstreamChange) {
    const nodeGraph = node.graph || app.graph;
    let currentGraph = nodeGraph;
    const inp = node.inputs?.find((i) => i.name === inputName);
    const isSeedLike = (w) => inputName !== "seed" && typeof w?.name === "string" && /seed/i.test(w.name);

    if (inp && inp.link != null && currentGraph) {
        let link = getGraphLink(currentGraph, inp.link);
        const visited = new Set();
        for (let depth = 0; depth < 24 && link && currentGraph; depth++) {
            // Crossing out of a subgraph via its SubgraphInputNode (id === -10)
            if (currentGraph.inputNode && link.origin_id === currentGraph.inputNode.id) {
                const enclosing = findEnclosingSubgraphNode(currentGraph);
                if (!enclosing) break;
                const { parentGraph, subgraphNode } = enclosing;
                const innerSlot =
                    currentGraph.inputNode.slots?.[link.origin_slot] ||
                    currentGraph.inputs?.[link.origin_slot];
                const outerInput =
                    (innerSlot && subgraphNode.inputs?.find((i) => i._subgraphSlot === innerSlot)) ||
                    (innerSlot && subgraphNode.inputs?.find((i) => i.name === innerSlot.name)) ||
                    subgraphNode.inputs?.[link.origin_slot];

                if (outerInput && outerInput.link != null) {
                    currentGraph = parentGraph;
                    link = getGraphLink(parentGraph, outerInput.link);
                    continue;
                }

                // Not externally linked: check the bound slot widget or promoted widget on the outer SubgraphNode
                const boundW = outerInput?._widget || outerInput?.widget;
                if (isNumericWidget(boundW)) {
                    if (onUpstreamChange) registerUpstreamListener(boundW, onUpstreamChange);
                    return Number(boundW.value);
                }

                if (Array.isArray(subgraphNode.widgets)) {
                    const candidateNames = [
                        outerInput?.widget?.name,
                        outerInput?.name,
                        innerSlot?.name,
                        inputName,
                    ].filter(Boolean);
                    const outerW =
                        subgraphNode.widgets.find(
                            (w) =>
                                w &&
                                String(w.sourceNodeId) === String(node.id) &&
                                w.sourceWidgetName === inputName &&
                                isNumericWidget(w)
                        ) ||
                        subgraphNode.widgets.find((w) => candidateNames.includes(w.name) && isNumericWidget(w));
                    if (outerW) {
                        if (onUpstreamChange) registerUpstreamListener(outerW, onUpstreamChange);
                        return Number(outerW.value);
                    }
                }
                break;
            }

            const origin = currentGraph.getNodeById?.(link.origin_id);
            if (!origin || visited.has(origin)) break;
            visited.add(origin);

            // Follow pass-through / reroute nodes (no widgets, single connected input)
            const hasWidgets = Array.isArray(origin.widgets) && origin.widgets.length > 0;
            if (
                origin.type === "Reroute" ||
                (!hasWidgets && origin.inputs?.length === 1 && origin.inputs[0].link != null)
            ) {
                link = getGraphLink(currentGraph, origin.inputs[0].link);
                continue;
            }

            // Stepping into an upstream SubgraphNode's output
            if (origin.isSubgraphNode?.() && origin.subgraph) {
                const resolved = origin.resolveSubgraphOutputLink?.(link.origin_slot);
                if (resolved?.link) {
                    currentGraph = origin.subgraph;
                    link = resolved.link;
                    continue;
                }
            }

            if (hasWidgets) {
                let targetW =
                    origin.widgets.find((w) => w.name === inputName && isNumericWidget(w)) ||
                    origin.widgets.find(
                        (w) => ["value", "int", "float", "number", "Value", "Xi"].includes(w.name) && isNumericWidget(w)
                    );
                if (!targetW) {
                    const slotWidget = origin.widgets[link.origin_slot];
                    if (isNumericWidget(slotWidget) && !isSeedLike(slotWidget)) targetW = slotWidget;
                }
                if (!targetW) {
                    const numericWidgets = origin.widgets.filter((w) => isNumericWidget(w) && !isSeedLike(w));
                    if (numericWidgets.length === 1) targetW = numericWidgets[0];
                }
                if (targetW) {
                    if (onUpstreamChange) registerUpstreamListener(targetW, onUpstreamChange);
                    return Number(targetW.value);
                }
            }
            break;
        }
    }

    // If this node is inside a subgraph and its widget was promoted onto an enclosing SubgraphNode
    // without an internal link, check enclosing SubgraphNodes so exterior edits stay in sync.
    if (nodeGraph && nodeGraph.isRootGraph === false) {
        let g = nodeGraph;
        for (let depth = 0; depth < 12; depth++) {
            const enclosing = findEnclosingSubgraphNode(g);
            if (!enclosing) break;
            const { parentGraph, subgraphNode } = enclosing;
            if (Array.isArray(subgraphNode.widgets)) {
                const promotedW = subgraphNode.widgets.find(
                    (w) =>
                        w &&
                        String(w.sourceNodeId) === String(node.id) &&
                        w.sourceWidgetName === inputName &&
                        isNumericWidget(w)
                );
                if (promotedW) {
                    if (onUpstreamChange) registerUpstreamListener(promotedW, onUpstreamChange);
                    return Number(promotedW.value);
                }
            }
            g = parentGraph;
        }
    }

    const localW = node.widgets?.find((x) => x.name === inputName);
    if (isNumericWidget(localW)) {
        return Number(localW.value);
    }
    return fallback;
}

app.registerExtension({
    name: "SelfRefiningSamplerPlus.CurveEditor",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "SamplerSelfRefinePlus") return;

        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;

            const notifyUpstream = () => this._srpSyncUpstream?.();
            const getSteps = () => clampSteps(resolveUpstreamNumeric(this, "steps", 20, notifyUpstream), 20);
            const getMaxSubsteps = () => {
                const num = Number(resolveUpstreamNumeric(this, "max_substeps", 3, notifyUpstream));
                return Number.isFinite(num) ? Math.max(0, Math.min(MAX_SUBSTEPS, Math.round(num))) : 3;
            };
            const getPerturbScale = () => {
                const num = Number(resolveUpstreamNumeric(this, "perturb_strength_scale", 1.0, notifyUpstream));
                return Number.isFinite(num) ? Math.max(0, Math.min(MAX_PERTURB_SCALE, num)) : 1.0;
            };

            const subEditor = attachStepEditor(this, {
                backingWidgetName: "substeps_curve",
                domWidgetName: "substeps_curve_editor",
                title: "Substeps / Step",
                color: "#4ea8de",
                barColor: "rgba(78, 168, 222, 0.45)",
                barHoverColor: "rgba(78, 168, 222, 0.78)",
                presets: SUBSTEPS_PRESETS,
                defaultPoints: SUBSTEPS_PRESETS.Paper,
                getSteps,
                getScale: getMaxSubsteps,
                isInteger: true,
                showSnapControl: false,
                showUnitRefLine: false,
            });

            const perturbEditor = attachStepEditor(this, {
                backingWidgetName: "perturb_curve",
                domWidgetName: "perturb_curve_editor",
                title: "Perturb / Step",
                color: "#f4a261",
                barColor: "rgba(244, 162, 97, 0.35)",
                barHoverColor: "rgba(244, 162, 97, 0.68)",
                presets: PERTURB_PRESETS,
                defaultPoints: PERTURB_PRESETS.Full,
                getSteps,
                getScale: getPerturbScale,
                isInteger: false,
                showSnapControl: true,
                showUnitRefLine: true,
            });

            this._srpEditors = [subEditor, perturbEditor].filter(Boolean);
            this._srpLastResolved = {
                steps: getSteps(),
                maxSub: getMaxSubsteps(),
                perturbScale: getPerturbScale(),
            };

            this._srpSyncUpstream = () => {
                const s = getSteps();
                const m = getMaxSubsteps();
                const p = getPerturbScale();
                const prev = this._srpLastResolved;
                if (s !== prev.steps || m !== prev.maxSub || Math.abs(p - prev.perturbScale) > 1e-6) {
                    prev.steps = s;
                    prev.maxSub = m;
                    prev.perturbScale = p;
                    this._srpEditors?.forEach((ed) => ed.onStepsOrScaleChanged());
                }
            };

            for (const watchName of ["steps", "max_substeps", "perturb_strength_scale"]) {
                const w = this.widgets?.find((x) => x.name === watchName);
                if (w) {
                    const origCb = w.callback;
                    w.callback = (...args) => {
                        const res = origCb ? origCb.apply(w, args) : undefined;
                        this._srpSyncUpstream();
                        return res;
                    };
                }
            }

            this.setSize([Math.max(this.size[0], 380), Math.max(this.size[1], 720)]);

            // Lightweight sync poll so edits on outer SubgraphNodes, promoted widgets, or
            // exterior nodes update the editors even when this node's own onDrawForeground isn't running.
            if (this._srpPollTimer) clearInterval(this._srpPollTimer);
            this._srpPollTimer = setInterval(() => {
                if (!this.graph) return;
                try {
                    this._srpSyncUpstream?.();
                } catch {
                    // ignore transient graph states while editing/loading
                }
            }, 250);

            return r;
        };

        const origOnRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this._srpPollTimer) {
                clearInterval(this._srpPollTimer);
                this._srpPollTimer = null;
            }
            this._srpEditors?.forEach((ed) => ed.destroy?.());
            return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
        };

        const origOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
            try {
                this._srpEditors?.forEach((ed) => ed.syncFromWidget());
                this._srpSyncUpstream?.();
            } catch (err) {
                console.warn("[SelfRefiningSamplerPlus] Failed to sync editors on configure:", err);
            }
            return r;
        };

        const origOnConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const r = origOnConnectionsChange ? origOnConnectionsChange.apply(this, arguments) : undefined;
            this._srpSyncUpstream?.();
            return r;
        };

        const origOnDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function () {
            this._srpSyncUpstream?.();
            return origOnDrawForeground ? origOnDrawForeground.apply(this, arguments) : undefined;
        };
    },
});
