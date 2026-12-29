/* ==========================================================================
   GeoSentinel Ship-Spotter — Vanilla JavaScript Logic
   Zero dependencies. Open index.html directly in any browser to run.

   Beginner tip:
   - Edit SAMPLE_SHIPS below to move, resize, or add vessels in the harbor.
   - Edit LARGE_VESSEL_THRESHOLD_PX or CROWDING_THRESHOLDS to tune metrics.
   ========================================================================== */

(() => {
  "use strict";

  // Local Python FastAPI AI backend address (port 8002 — keeps port 8001 free for MedSentinel 3D).
  // Works both when served at http://127.0.0.1:8002 and when opened directly from Desktop (file://).
  const API_BASE =
    window.location.protocol === "http:" || window.location.protocol === "https:"
      ? window.location.origin
      : "http://127.0.0.1:8002";

  // Logical coordinate system used for the synthetic harbor scene.
  // The canvas automatically scales this crisply to fit any screen size.
  const SCENE_WIDTH = 1000;
  const SCENE_HEIGHT = 620;

  // Ship classification threshold: hull length >= 110 px counts as "Large".
  const LARGE_VESSEL_THRESHOLD_PX = 110;

  // Port crowding thresholds based on total detected ships.
  const CROWDING_THRESHOLDS = {
    lowMax: 3,      // 1–3 ships  -> Low
    moderateMax: 6, // 4–6 ships  -> Moderate
                    // 7+ ships   -> High
  };

  // Visual theme colors for canvas overlays.
  const COLORS = {
    small: "#22d3ee",
    smallGlow: "rgba(34, 211, 238, 0.72)",
    smallFill: "rgba(34, 211, 238, 0.12)",
    large: "#fbbf24",
    largeGlow: "rgba(251, 191, 36, 0.78)",
    largeFill: "rgba(251, 191, 36, 0.12)",
  };

  // --------------------------------------------------------------------------
  // 1. Sample Harbor Ship Definitions (6 vessels of varying sizes)
  // --------------------------------------------------------------------------
  // Each ship is drawn using these exact coordinates AND its detection box is
  // calculated from the same geometry so every glowing box hugs its hull.
  const SAMPLE_SHIPS = [
    {
      id: "SHP-01",
      name: "Container Ship",
      kind: "container",
      x: 435,
      y: 204,
      length: 232,
      width: 46,
      angle: 0, // radians (0 = pointing right)
      hullColor: "#1d3557",
      deckColor: "#284b63",
      confidence: 0.97,
      wake: false, // moored at the main north pier
      labelPos: "bottom",
    },
    {
      id: "SHP-02",
      name: "Bulk Tanker",
      kind: "tanker",
      x: 682,
      y: 422,
      length: 192,
      width: 38,
      angle: -0.3,
      hullColor: "#5c2529",
      deckColor: "#7a3339",
      confidence: 0.95,
      wake: true,
      labelPos: "top",
    },
    {
      id: "SHP-03",
      name: "Cargo Vessel",
      kind: "cargo",
      x: 248,
      y: 356,
      length: 162,
      width: 34,
      angle: Math.PI / 2, // pointing down alongside the west quay
      hullColor: "#274c5e",
      deckColor: "#39647a",
      confidence: 0.94,
      wake: false,
      labelPos: "bottom",
    },
    {
      id: "SHP-04",
      name: "Fishing Trawler",
      kind: "trawler",
      x: 424,
      y: 416,
      length: 76,
      width: 22,
      angle: 0.12,
      hullColor: "#2d5a4c",
      deckColor: "#3b7563",
      confidence: 0.89,
      wake: true,
      labelPos: "top",
    },
    {
      id: "SHP-05",
      name: "Patrol Boat",
      kind: "patrol",
      x: 866,
      y: 256,
      length: 66,
      width: 18,
      angle: 2.66, // entering the harbor mouth toward the left/down
      hullColor: "#4b5a6b",
      deckColor: "#64748b",
      confidence: 0.91,
      wake: true,
      labelPos: "top",
    },
    {
      id: "SHP-06",
      name: "Harbor Tug",
      kind: "tug",
      x: 626,
      y: 232,
      length: 48,
      width: 22,
      angle: -2.85, // pushing near the container ship's bow
      hullColor: "#9a3412",
      deckColor: "#c2410c",
      confidence: 0.86,
      wake: true,
      labelPos: "bottom",
    },
  ];

  // Demo scan presets for uploaded satellite photos.
  // Clicking "Run Demo Scan" repeatedly cycles High -> Low -> Moderate so
  // beginners can preview all three Port Crowding badge states right away.
  const DEMO_PHOTO_PRESETS = [
    [
      { name: "Container Vessel", size: "large", rx: 0.14, ry: 0.24, rw: 0.20, rh: 0.08, conf: 0.96 },
      { name: "Oil Tanker",       size: "large", rx: 0.56, ry: 0.18, rw: 0.19, rh: 0.075, conf: 0.93 },
      { name: "Cargo Ship",       size: "large", rx: 0.37, ry: 0.55, rw: 0.17, rh: 0.07, conf: 0.91 },
      { name: "Ro-Ro Freighter",  size: "large", rx: 0.72, ry: 0.52, rw: 0.18, rh: 0.08, conf: 0.90 },
      { name: "Patrol Cutter",    size: "small", rx: 0.11, ry: 0.64, rw: 0.09, rh: 0.048, conf: 0.87 },
      { name: "Pilot Boat",       size: "small", rx: 0.44, ry: 0.34, rw: 0.08, rh: 0.045, conf: 0.85 },
      { name: "Tugboat",          size: "small", rx: 0.62, ry: 0.74, rw: 0.075, rh: 0.046, conf: 0.84 },
      { name: "Fishing Boat",     size: "small", rx: 0.25, ry: 0.79, rw: 0.085, rh: 0.05, conf: 0.82 },
    ],
    [
      { name: "Cargo Ship",       size: "large", rx: 0.24, ry: 0.38, rw: 0.20, rh: 0.085, conf: 0.94 },
      { name: "Coastal Patrol",   size: "small", rx: 0.65, ry: 0.30, rw: 0.09, rh: 0.05, conf: 0.88 },
      { name: "Harbor Tug",       size: "small", rx: 0.52, ry: 0.66, rw: 0.08, rh: 0.048, conf: 0.84 },
    ],
    [
      { name: "Bulk Carrier",     size: "large", rx: 0.16, ry: 0.32, rw: 0.21, rh: 0.085, conf: 0.95 },
      { name: "Container Vessel", size: "large", rx: 0.58, ry: 0.48, rw: 0.20, rh: 0.08, conf: 0.92 },
      { name: "Fishing Trawler",  size: "small", rx: 0.36, ry: 0.69, rw: 0.09, rh: 0.05, conf: 0.87 },
      { name: "Service Launch",   size: "small", rx: 0.72, ry: 0.22, rw: 0.085, rh: 0.048, conf: 0.85 },
      { name: "Pilot Craft",      size: "small", rx: 0.18, ry: 0.66, rw: 0.075, rh: 0.046, conf: 0.83 },
    ],
  ];

  // --------------------------------------------------------------------------
  // 2. Application State & DOM References
  // --------------------------------------------------------------------------
  const state = {
    mode: "empty",            // "empty" | "sample" | "photo"
    aiOnline: false,          // true when /health reports ready model
    aiDisplayName: "Starter Satellite Model",
    aiActiveModel: "",
    uploadedImage: null,      // HTMLImageElement when user uploads a JPG/PNG
    uploadedFile: null,       // Raw File sent to POST /analyze in Live AI mode
    uploadedFileName: "",
    imageDrawRect: { x: 0, y: 0, w: SCENE_WIDTH, h: SCENE_HEIGHT },
    detections: [],           // Current active detection boxes/polygons
    analysisSource: "none",   // "none" | "sample" | "demo" | "ai"
    sizeThresholdPx: LARGE_VESSEL_THRESHOLD_PX,
    lastGeoJson: null,        // GeoJSON FeatureCollection from last AI scan
    crowdingOverride: null,   // Backend crowding object for AI scans (handles 0 ships cleanly)
    hoveredId: null,          // ID of vessel currently hovered (canvas or list)
    demoPresetIndex: 0,
    // Animation state
    animFrameId: null,
    waitingForAi: false,
    waitPhase: 0,
    isScanning: false,
    scanProgress: 0,          // 0 -> 1 over the full scan animation
    scanStartTime: 0,
    scanDurationMs: 1850,
    pulsePhase: 0,
    pulseFrameId: null,
    // Display metrics
    revealedCount: 0,
  };

  // Cache DOM nodes once at startup.
  const dom = {
    canvas: document.getElementById("harborCanvas"),
    canvasStage: document.getElementById("canvasStage"),
    emptyState: document.getElementById("emptyState"),
    dropOverlay: document.getElementById("dropOverlay"),
    uploadError: document.getElementById("uploadError"),

    btnLoadSample: document.getElementById("btnLoadSample"),
    btnUploadPhoto: document.getElementById("btnUploadPhoto"),
    btnRunDemoScan: document.getElementById("btnRunDemoScan"),
    scanBtnLabel: document.getElementById("scanBtnLabel"),
    btnExportGeoJson: document.getElementById("btnExportGeoJson"),
    fileInput: document.getElementById("fileInput"),

    engineStatusPill: document.getElementById("engineStatusPill"),
    engineStatusText: document.getElementById("engineStatusText"),
    headerModeBadge: document.getElementById("headerModeBadge"),
    statusPill: document.getElementById("statusPill"),
    statusText: document.getElementById("statusText"),
    sceneLabel: document.getElementById("sceneLabel"),
    modeBadge: document.getElementById("modeBadge"),
    canvasDims: document.getElementById("canvasDims"),
    coordReadout: document.getElementById("coordReadout"),
    scanHint: document.getElementById("scanHint"),

    totalShipsCount: document.getElementById("totalShipsCount"),
    totalShipsDelta: document.getElementById("totalShipsDelta"),
    totalShipsNote: document.getElementById("totalShipsNote"),
    smallVesselsCount: document.getElementById("smallVesselsCount"),
    largeVesselsCount: document.getElementById("largeVesselsCount"),
    smallRatioFill: document.getElementById("smallRatioFill"),
    largeRatioFill: document.getElementById("largeRatioFill"),
    sizeRuleNote: document.getElementById("sizeRuleNote"),
    crowdingBadge: document.getElementById("crowdingBadge"),
    crowdingLabel: document.getElementById("crowdingLabel"),
    crowdingNote: document.getElementById("crowdingNote"),
    segLow: document.getElementById("segLow"),
    segModerate: document.getElementById("segModerate"),
    segHigh: document.getElementById("segHigh"),
    demoNotice: document.getElementById("demoNotice"),
    manifestCount: document.getElementById("manifestCount"),
    vesselList: document.getElementById("vesselList"),

    // Airbus resumable downloader controls
    dlStatusPill: document.getElementById("dlStatusPill"),
    dlStatusLine: document.getElementById("dlStatusLine"),
    dlErrorBanner: document.getElementById("dlErrorBanner"),
    dlProgressBar: document.getElementById("dlProgressBar"),
    dlGbText: document.getElementById("dlGbText"),
    dlFreeText: document.getElementById("dlFreeText"),
    dlImagesCount: document.getElementById("dlImagesCount"),
    dlRate: document.getElementById("dlRate"),
    dlEta: document.getElementById("dlEta"),
    dlCorruptCount: document.getElementById("dlCorruptCount"),
    btnDlStart: document.getElementById("btnDlStart"),
    btnDlPause: document.getElementById("btnDlPause"),

    // Crash-safe local CPU training controls
    trStatusPill: document.getElementById("trStatusPill"),
    trShaPill: document.getElementById("trShaPill"),
    trRecoveryBanner: document.getElementById("trRecoveryBanner"),
    trStatusLine: document.getElementById("trStatusLine"),
    trEpoch: document.getElementById("trEpoch"),
    trCursor: document.getElementById("trCursor"),
    trLoss: document.getElementById("trLoss"),
    trValF2: document.getElementById("trValF2"),
    trCursorBar: document.getElementById("trCursorBar"),
    trCursorPct: document.getElementById("trCursorPct"),
    trShaMeta: document.getElementById("trShaMeta"),
    trCadence: document.getElementById("trCadence"),
    lossSparkline: document.getElementById("lossSparkline"),
    btnTrStart: document.getElementById("btnTrStart"),
    btnTrPause: document.getElementById("btnTrPause"),
    btnTrSaveNow: document.getElementById("btnTrSaveNow"),
  };

  const ctx = dom.canvas.getContext("2d");

  // Offscreen cache for the static harbor background so animations stay silky 60fps.
  const harborCache = document.createElement("canvas");
  harborCache.width = SCENE_WIDTH;
  harborCache.height = SCENE_HEIGHT;
  const harborCtx = harborCache.getContext("2d");
  let harborCached = false;

  // --------------------------------------------------------------------------
  // 3. Small Deterministic Helper Utilities
  // --------------------------------------------------------------------------
  // Seeded pseudo-random generator keeps waves/containers consistent on every redraw.
  function createRng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function easeOutCubic(t) {
    return 1 - Math.pow(1 - t, 3);
  }

  // Computes an accurate axis-aligned bounding box around a rotated ship hull.
  function getShipBoundingBox(ship, padding = 7) {
    const cos = Math.cos(ship.angle);
    const sin = Math.sin(ship.angle);
    const halfL = ship.length / 2;
    const halfW = ship.width / 2;

    // Half-extents of a rotated rectangle projected onto the X and Y axes.
    const extentX = Math.abs(halfL * cos) + Math.abs(halfW * sin);
    const extentY = Math.abs(halfL * sin) + Math.abs(halfW * cos);

    const x = clamp(ship.x - extentX - padding, 6, SCENE_WIDTH - 12);
    const y = clamp(ship.y - extentY - padding, 6, SCENE_HEIGHT - 12);
    const w = Math.min(extentX * 2 + padding * 2, SCENE_WIDTH - x - 6);
    const h = Math.min(extentY * 2 + padding * 2, SCENE_HEIGHT - y - 6);

    return { x, y, w, h };
  }

  // Ray-casting point-in-polygon check for hovering rotated AI OBB boxes.
  function isPointInPolygon(px, py, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0], yi = poly[i][1];
      const xj = poly[j][0], yj = poly[j][1];
      const intersect =
        yi > py !== yj > py &&
        px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  // Maps original-image pixel coordinates into the fitted canvas display rect.
  function mapImagePointToCanvas(pt, imgW, imgH) {
    const r = state.imageDrawRect;
    return [
      r.x + (pt[0] / Math.max(1, imgW)) * r.w,
      r.y + (pt[1] / Math.max(1, imgH)) * r.h,
    ];
  }

  // Converts logical scene coordinates into high-DPI canvas drawing scale.
  function syncCanvasResolution() {
    const rect = dom.canvasStage.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.max(1, Math.round(rect.width * dpr));
    const targetH = Math.max(1, Math.round(rect.height * dpr));

    if (dom.canvas.width !== targetW || dom.canvas.height !== targetH) {
      dom.canvas.width = targetW;
      dom.canvas.height = targetH;
    }

    const scaleX = targetW / SCENE_WIDTH;
    const scaleY = targetH / SCENE_HEIGHT;
    ctx.setTransform(scaleX, 0, 0, scaleY, 0, 0);
  }

  // --------------------------------------------------------------------------
  // 4. Synthetic Top-Down Satellite Harbor Drawing
  // --------------------------------------------------------------------------
  function ensureHarborCache() {
    if (harborCached) return;
    drawHarborBackground(harborCtx);
    SAMPLE_SHIPS.forEach((ship) => drawShip(harborCtx, ship));
    harborCached = true;
  }

  function drawHarborBackground(g) {
    const rng = createRng(42071);

    // 4a. Deep ocean bathymetry gradient
    const oceanGrad = g.createLinearGradient(0, 150, SCENE_WIDTH, SCENE_HEIGHT);
    oceanGrad.addColorStop(0, "#0b2e52");
    oceanGrad.addColorStop(0.45, "#072240");
    oceanGrad.addColorStop(1, "#041428");
    g.fillStyle = oceanGrad;
    g.fillRect(0, 0, SCENE_WIDTH, SCENE_HEIGHT);

    // Subtle deeper navigation channel band running toward harbor entrance
    const channelGrad = g.createRadialGradient(780, 390, 40, 740, 380, 460);
    channelGrad.addColorStop(0, "rgba(2, 13, 28, 0.58)");
    channelGrad.addColorStop(1, "rgba(10, 48, 86, 0)");
    g.fillStyle = channelGrad;
    g.fillRect(0, 0, SCENE_WIDTH, SCENE_HEIGHT);

    // Soft water texture ripples & glint lines
    g.save();
    for (let i = 0; i < 240; i++) {
      const rx = rng() * SCENE_WIDTH;
      const ry = rng() * SCENE_HEIGHT;
      const rw = 14 + rng() * 34;
      const alpha = 0.025 + rng() * 0.045;
      g.strokeStyle = `rgba(125, 211, 252, ${alpha.toFixed(3)})`;
      g.lineWidth = 0.8 + rng() * 0.8;
      g.beginPath();
      g.moveTo(rx, ry);
      g.quadraticCurveTo(rx + rw * 0.5, ry - 1.8 + rng() * 3.6, rx + rw, ry);
      g.stroke();
    }
    g.restore();

    // Very subtle satellite latitude/longitude grid lines over water
    g.save();
    g.strokeStyle = "rgba(148, 197, 255, 0.05)";
    g.lineWidth = 1;
    for (let x = 100; x < SCENE_WIDTH; x += 100) {
      g.beginPath();
      g.moveTo(x, 0);
      g.lineTo(x, SCENE_HEIGHT);
      g.stroke();
    }
    for (let y = 100; y < SCENE_HEIGHT; y += 100) {
      g.beginPath();
      g.moveTo(0, y);
      g.lineTo(SCENE_WIDTH, y);
      g.stroke();
    }
    g.restore();

    // 4b. Shallow water glow right next to concrete seawalls
    g.fillStyle = "rgba(34, 130, 175, 0.16)";
    g.fillRect(0, 148, 768, 22);
    g.fillRect(194, 148, 20, 472);

    // 4c. Drop shadows cast into the water by the concrete piers
    g.fillStyle = "rgba(2, 8, 18, 0.55)";
    g.fillRect(0, 155, 764, 12);
    g.fillRect(202, 155, 12, 465);

    // 4d. L-Shaped Concrete Pier / Container Terminal (North + West quay)
    g.save();
    g.beginPath();
    g.moveTo(0, 0);
    g.lineTo(760, 0);
    g.lineTo(760, 155);
    g.lineTo(202, 155);
    g.lineTo(202, 620);
    g.lineTo(0, 620);
    g.closePath();
    g.clip();

    // Base weathered concrete surface
    const concreteGrad = g.createLinearGradient(0, 0, 760, 620);
    concreteGrad.addColorStop(0, "#4b5563");
    concreteGrad.addColorStop(0.5, "#3f4956");
    concreteGrad.addColorStop(1, "#353f4b");
    g.fillStyle = concreteGrad;
    g.fillRect(0, 0, 760, 620);

    // Concrete slab grid seams
    g.strokeStyle = "rgba(20, 27, 36, 0.34)";
    g.lineWidth = 1;
    for (let x = 0; x <= 760; x += 38) {
      g.beginPath();
      g.moveTo(x, 0);
      g.lineTo(x, 620);
      g.stroke();
    }
    for (let y = 0; y <= 620; y += 38) {
      g.beginPath();
      g.moveTo(0, y);
      g.lineTo(760, y);
      g.stroke();
    }

    // Subtle dark asphalt access road running along the terminal
    g.fillStyle = "#262f3b";
    g.fillRect(0, 96, 750, 26);
    g.fillRect(132, 96, 26, 524);

    // Dashed road lane markings
    g.save();
    g.strokeStyle = "rgba(226, 232, 240, 0.36)";
    g.lineWidth = 1.5;
    g.setLineDash([10, 10]);
    g.beginPath();
    g.moveTo(10, 109);
    g.lineTo(740, 109);
    g.moveTo(145, 118);
    g.lineTo(145, 610);
    g.stroke();
    g.restore();

    // Port Warehouse & Control Shed on top-left corner
    drawBuilding(g, 22, 16, 130, 62, "#596575", "#434f5e");
    drawBuilding(g, 168, 22, 74, 52, "#4e5b6c", "#3a4554");

    // Helipad / Radar Circle near the west corner
    g.save();
    g.fillStyle = "#334155";
    g.beginPath();
    g.arc(62, 540, 28, 0, Math.PI * 2);
    g.fill();
    g.strokeStyle = "rgba(251, 191, 36, 0.55)";
    g.lineWidth = 2;
    g.beginPath();
    g.arc(62, 540, 21, 0, Math.PI * 2);
    g.stroke();
    g.strokeStyle = "rgba(241, 245, 249, 0.65)";
    g.lineWidth = 2.5;
    g.beginPath();
    g.moveTo(55, 531); g.lineTo(55, 549);
    g.moveTo(69, 531); g.lineTo(69, 549);
    g.moveTo(55, 540); g.lineTo(69, 540);
    g.stroke();
    g.restore();

    // Stacked shipping container yards along the North & West terminals
    drawContainerYard(g, 270, 18, 12, 3, 24, 11, rng);
    drawContainerYard(g, 588, 20, 6, 3, 22, 11, rng);
    drawContainerYard(g, 24, 160, 4, 11, 20, 12, rng);
    drawContainerYard(g, 24, 340, 4, 9, 20, 12, rng);

    // Crane steel rails along the main berth edge
    g.strokeStyle = "rgba(15, 23, 42, 0.65)";
    g.lineWidth = 2;
    g.beginPath();
    g.moveTo(260, 130); g.lineTo(735, 130);
    g.moveTo(260, 144); g.lineTo(735, 144);
    g.stroke();

    // Painted yellow safety curb striping along both pier edges
    g.fillStyle = "rgba(234, 179, 8, 0.72)";
    g.fillRect(202, 151, 558, 4);
    g.fillRect(198, 151, 4, 469);

    // Concrete seawall edge bevel
    g.strokeStyle = "#94a3b8";
    g.lineWidth = 1.5;
    g.beginPath();
    g.moveTo(760, 0);
    g.lineTo(760, 155);
    g.lineTo(202, 155);
    g.lineTo(202, 620);
    g.stroke();

    g.restore();

    // Mooring bollards along both piers
    g.fillStyle = "#111827";
    for (let x = 230; x <= 740; x += 48) {
      g.beginPath(); g.arc(x, 151, 2.7, 0, Math.PI * 2); g.fill();
    }
    for (let y = 185; y <= 595; y += 50) {
      g.beginPath(); g.arc(198, y, 2.7, 0, Math.PI * 2); g.fill();
    }

    // Two gantry cranes overhanging the north berth above SHP-01
    drawGantryCrane(g, 368, 126, "#dc2626");
    drawGantryCrane(g, 496, 126, "#d97706");

    // 4e. Breakwater stone jetty on lower-right harbor mouth
    g.save();
    g.fillStyle = "rgba(2, 8, 18, 0.5)";
    g.beginPath();
    g.roundRect(828, 520, 184, 34, 16);
    g.fill();

    g.fillStyle = "#3f4a58";
    g.beginPath();
    g.roundRect(826, 514, 184, 30, 15);
    g.fill();

    // Rip-rap stone circles along breakwater
    for (let i = 0; i < 42; i++) {
      const bx = 834 + rng() * 166;
      const by = 518 + rng() * 22;
      const br = 3 + rng() * 4;
      g.fillStyle = rng() > 0.5 ? "#5b6778" : "#2f3844";
      g.beginPath();
      g.arc(bx, by, br, 0, Math.PI * 2);
      g.fill();
    }

    // Subtle green harbor-entrance beacon light at tip of breakwater
    const beaconGlow = g.createRadialGradient(840, 529, 1, 840, 529, 18);
    beaconGlow.addColorStop(0, "rgba(16, 185, 129, 0.9)");
    beaconGlow.addColorStop(1, "rgba(16, 185, 129, 0)");
    g.fillStyle = beaconGlow;
    g.beginPath();
    g.arc(840, 529, 18, 0, Math.PI * 2);
    g.fill();
    g.fillStyle = "#a7f3d0";
    g.beginPath();
    g.arc(840, 529, 3, 0, Math.PI * 2);
    g.fill();
    g.restore();

    // Subtle red navigation buoy marking the opposite channel side
    const redBuoyGlow = g.createRadialGradient(805, 148, 1, 805, 148, 14);
    redBuoyGlow.addColorStop(0, "rgba(239, 68, 68, 0.85)");
    redBuoyGlow.addColorStop(1, "rgba(239, 68, 68, 0)");
    g.fillStyle = redBuoyGlow;
    g.beginPath();
    g.arc(805, 148, 14, 0, Math.PI * 2);
    g.fill();
    g.fillStyle = "#fecaca";
    g.beginPath();
    g.arc(805, 148, 2.5, 0, Math.PI * 2);
    g.fill();
  }

  function drawBuilding(g, x, y, w, h, roofColor, edgeColor) {
    g.fillStyle = "rgba(0, 0, 0, 0.34)";
    g.fillRect(x + 4, y + 5, w, h);
    g.fillStyle = roofColor;
    g.fillRect(x, y, w, h);
    g.strokeStyle = edgeColor;
    g.lineWidth = 2;
    g.strokeRect(x, y, w, h);
    // Roof ridge line
    g.strokeStyle = "rgba(255, 255, 255, 0.12)";
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(x, y + h / 2);
    g.lineTo(x + w, y + h / 2);
    g.stroke();
  }

  function drawContainerYard(g, startX, startY, cols, rows, cw, ch, rng) {
    const palette = ["#9b2c2c", "#1e4e79", "#2c6e63", "#b45309", "#475569", "#7c2d12", "#2b4f7c"];
    const gap = 3;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (rng() < 0.1) continue; // occasional empty slot looks authentic
        const cx = startX + c * (cw + gap);
        const cy = startY + r * (ch + gap);
        g.fillStyle = "rgba(0, 0, 0, 0.28)";
        g.fillRect(cx + 2, cy + 2, cw, ch);
        g.fillStyle = palette[Math.floor(rng() * palette.length)];
        g.fillRect(cx, cy, cw, ch);
        // Subtle corrugated rib highlight
        g.fillStyle = "rgba(255, 255, 255, 0.12)";
        g.fillRect(cx + 1, cy + 1, cw - 2, 2);
      }
    }
  }

  function drawGantryCrane(g, x, y, accentColor) {
    g.save();
    // Shadow cast slightly onto the berth
    g.fillStyle = "rgba(0, 0, 0, 0.3)";
    g.fillRect(x - 10, y - 6, 26, 62);
    // Steel crane legs on rails
    g.fillStyle = accentColor;
    g.fillRect(x - 11, y, 22, 6);
    g.fillRect(x - 11, y + 16, 22, 6);
    // Overhanging boom extending south over the moored container ship
    g.fillStyle = "#e2e8f0";
    g.fillRect(x - 4, y - 14, 8, 72);
    g.fillStyle = accentColor;
    g.fillRect(x - 3, y + 22, 6, 36);
    // Operator trolley cab
    g.fillStyle = "#1e293b";
    g.fillRect(x - 6, y + 36, 12, 8);
    g.restore();
  }

  // Draws one top-down ship centered at (ship.x, ship.y) and rotated by ship.angle.
  function drawShip(g, ship) {
    const L = ship.length;
    const W = ship.width;
    const halfL = L / 2;
    const halfW = W / 2;

    g.save();
    g.translate(ship.x, ship.y);
    g.rotate(ship.angle);

    // Subtle foamy V-wake trailing behind moving ships
    if (ship.wake) {
      const wakeGrad = g.createLinearGradient(-halfL, 0, -halfL - L * 0.72, 0);
      wakeGrad.addColorStop(0, "rgba(186, 230, 253, 0.34)");
      wakeGrad.addColorStop(1, "rgba(186, 230, 253, 0)");
      g.fillStyle = wakeGrad;
      g.beginPath();
      g.moveTo(-halfL + 4, -halfW * 0.55);
      g.lineTo(-halfL - L * 0.72, -halfW * 1.45);
      g.lineTo(-halfL - L * 0.72, halfW * 1.45);
      g.lineTo(-halfL + 4, halfW * 0.55);
      g.closePath();
      g.fill();
    }

    // Soft underwater hull shadow
    g.save();
    g.translate(3, 5);
    traceHullPath(g, L, W, ship.kind);
    g.fillStyle = "rgba(0, 6, 16, 0.52)";
    g.fill();
    g.restore();

    // Outer hull shell
    traceHullPath(g, L, W, ship.kind);
    g.fillStyle = ship.hullColor;
    g.fill();
    g.strokeStyle = "rgba(226, 232, 240, 0.28)";
    g.lineWidth = 1.2;
    g.stroke();

    // Inner deck recess
    g.save();
    traceHullPath(g, L - 8, W - 7, ship.kind);
    g.fillStyle = ship.deckColor;
    g.fill();
    g.restore();

    // Ship-type specific rooftop details
    if (ship.kind === "container") {
      const containerColors = ["#b91c1c", "#0284c7", "#0f766e", "#d97706", "#334155", "#be123c"];
      const cols = 8;
      const rows = 3;
      const startX = -halfL + 46;
      const cw = 18;
      const ch = (W - 18) / rows;
      for (let c = 0; c < cols; c++) {
        for (let r = 0; r < rows; r++) {
          const idx = (c * 3 + r * 5) % containerColors.length;
          g.fillStyle = containerColors[idx];
          g.fillRect(startX + c * (cw + 2), -halfW + 7 + r * (ch + 2), cw, ch);
        }
      }
      // White aft bridge house
      drawBridgeHouse(g, -halfL + 16, -halfW + 6, 22, W - 12);
    } else if (ship.kind === "tanker") {
      // Deck hatches & central pipe spine
      g.fillStyle = "#4b5563";
      g.fillRect(-halfL + 38, -2.2, L - 78, 4.4);
      g.strokeStyle = "rgba(255, 255, 255, 0.16)";
      g.lineWidth = 1;
      for (let hx = -halfL + 48; hx < halfL - 36; hx += 24) {
        g.fillStyle = "#6b7280";
        g.fillRect(hx, -halfW + 8, 16, W - 16);
        g.strokeRect(hx, -halfW + 8, 16, W - 16);
      }
      drawBridgeHouse(g, -halfL + 14, -halfW + 5, 20, W - 10);
    } else if (ship.kind === "cargo") {
      // Three steel cargo holds + deck crane dots
      for (let i = 0; i < 3; i++) {
        const hx = -halfL + 40 + i * 32;
        g.fillStyle = "#52606d";
        g.fillRect(hx, -halfW + 7, 25, W - 14);
        g.strokeStyle = "rgba(226, 232, 240, 0.2)";
        g.strokeRect(hx, -halfW + 7, 25, W - 14);
      }
      g.fillStyle = "#f59e0b";
      g.beginPath(); g.arc(4, 0, 3.2, 0, Math.PI * 2); g.fill();
      g.beginPath(); g.arc(36, 0, 3.2, 0, Math.PI * 2); g.fill();
      drawBridgeHouse(g, -halfL + 14, -halfW + 5, 19, W - 10);
    } else if (ship.kind === "trawler") {
      // Cozy cream wheelhouse + open net deck
      drawBridgeHouse(g, 2, -halfW + 5, 16, W - 10);
      g.strokeStyle = "rgba(253, 224, 71, 0.55)";
      g.lineWidth = 1.6;
      g.beginPath();
      g.moveTo(-halfL + 10, -halfW + 6);
      g.lineTo(-4, halfW - 6);
      g.stroke();
    } else if (ship.kind === "patrol") {
      // Sleek gray superstructure + dark cockpit glass strip
      g.fillStyle = "#cbd5e1";
      g.fillRect(-10, -halfW + 4, 24, W - 8);
      g.fillStyle = "#0f172a";
      g.fillRect(8, -halfW + 5, 5, W - 10);
      g.fillStyle = "#ef4444";
      g.beginPath(); g.arc(-2, 0, 2, 0, Math.PI * 2); g.fill();
    } else if (ship.kind === "tug") {
      // Rounded orange cabin + dark rubber fender bow
      drawBridgeHouse(g, -6, -halfW + 5, 17, W - 10);
      g.strokeStyle = "#111827";
      g.lineWidth = 2.6;
      g.beginPath();
      g.arc(halfL - 10, 0, halfW - 2, -Math.PI * 0.48, Math.PI * 0.48);
      g.stroke();
    }

    g.restore();
  }

  function traceHullPath(g, L, W, kind) {
    const hL = L / 2;
    const hW = W / 2;
    g.beginPath();
    if (kind === "tug") {
      // Compact chunky rounded tug hull
      g.roundRect(-hL, -hW, L, W, [6, hW, hW, 6]);
      return;
    }
    const bowStart = kind === "patrol" ? hL * 0.3 : hL * 0.56;
    const sternRound = 4;
    g.moveTo(-hL + sternRound, -hW);
    g.lineTo(bowStart, -hW);
    g.quadraticCurveTo(hL * 0.92, -hW * 0.72, hL, 0);
    g.quadraticCurveTo(hL * 0.92, hW * 0.72, bowStart, hW);
    g.lineTo(-hL + sternRound, hW);
    g.quadraticCurveTo(-hL, hW, -hL, hW - sternRound);
    g.lineTo(-hL, -hW + sternRound);
    g.quadraticCurveTo(-hL, -hW, -hL + sternRound, -hW);
    g.closePath();
  }

  function drawBridgeHouse(g, x, y, w, h) {
    g.fillStyle = "#e2e8f0";
    g.fillRect(x, y, w, h);
    g.fillStyle = "#1e293b";
    g.fillRect(x + w - 5, y + 2, 3, h - 4);
    g.fillStyle = "#475569";
    g.fillRect(x + 3, y + h / 2 - 3, 6, 6);
  }

  // Subtle radar background grid shown before any image/harbor is loaded.
  function drawEmptyBackdrop() {
    const bg = ctx.createRadialGradient(SCENE_WIDTH / 2, SCENE_HEIGHT / 2, 40, SCENE_WIDTH / 2, SCENE_HEIGHT / 2, 620);
    bg.addColorStop(0, "#0b1930");
    bg.addColorStop(1, "#040a14");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, SCENE_WIDTH, SCENE_HEIGHT);

    // Coordinate grid
    ctx.strokeStyle = "rgba(34, 211, 238, 0.065)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= SCENE_WIDTH; x += 50) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, SCENE_HEIGHT); ctx.stroke();
    }
    for (let y = 0; y <= SCENE_HEIGHT; y += 50) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(SCENE_WIDTH, y); ctx.stroke();
    }

    // Concentric range rings
    ctx.strokeStyle = "rgba(34, 211, 238, 0.08)";
    [120, 220, 320].forEach((r) => {
      ctx.beginPath();
      ctx.arc(SCENE_WIDTH / 2, SCENE_HEIGHT / 2, r, 0, Math.PI * 2);
      ctx.stroke();
    });
  }

  // Draws the uploaded JPG/PNG fitted nicely inside the canvas (preserving aspect ratio).
  function drawUploadedPhoto() {
    ctx.fillStyle = "#040a14";
    ctx.fillRect(0, 0, SCENE_WIDTH, SCENE_HEIGHT);
    if (!state.uploadedImage) return;

    const img = state.uploadedImage;
    const imgRatio = img.naturalWidth / img.naturalHeight;
    const canvasRatio = SCENE_WIDTH / SCENE_HEIGHT;

    let drawW, drawH, drawX, drawY;
    if (imgRatio > canvasRatio) {
      drawW = SCENE_WIDTH;
      drawH = SCENE_WIDTH / imgRatio;
      drawX = 0;
      drawY = (SCENE_HEIGHT - drawH) / 2;
    } else {
      drawH = SCENE_HEIGHT;
      drawW = SCENE_HEIGHT * imgRatio;
      drawX = (SCENE_WIDTH - drawW) / 2;
      drawY = 0;
    }

    state.imageDrawRect = { x: drawX, y: drawY, w: drawW, h: drawH };
    ctx.drawImage(img, drawX, drawY, drawW, drawH);

    // Light vignette tint so glowing detection boxes pop nicely on bright imagery
    ctx.fillStyle = "rgba(3, 10, 22, 0.14)";
    ctx.fillRect(drawX, drawY, drawW, drawH);
  }

  // --------------------------------------------------------------------------
  // 5. Detection Box Rendering & Radar Scan Animation
  // --------------------------------------------------------------------------
  function drawFrame() {
    syncCanvasResolution();

    if (state.mode === "empty") {
      drawEmptyBackdrop();
      return;
    }

    if (state.mode === "sample") {
      ensureHarborCache();
      ctx.drawImage(harborCache, 0, 0);
    } else if (state.mode === "photo") {
      drawUploadedPhoto();
    }

    // Subtle sweeping radar scan line during active scan or live AI inference
    if (state.waitingForAi) {
      drawScanSweep(state.waitPhase);
    } else if (state.isScanning) {
      drawScanSweep(state.scanProgress);
    }

    // Draw each detection box / oriented polygon with staggered lock-on progress
    state.detections.forEach((det, index) => {
      const revealStart = Math.min(index * 0.08, 0.55);
      const revealSpan = 0.28;
      const rawLocal = (state.scanProgress - revealStart) / revealSpan;
      const localProgress = state.isScanning ? clamp(rawLocal, 0, 1) : 1;

      if (localProgress <= 0) return;

      const isHovered = state.hoveredId === det.id;
      if (det.polygon && det.polygon.length >= 3) {
        drawOrientedDetection(det, easeOutCubic(localProgress), isHovered);
      } else {
        drawDetectionBox(det, easeOutCubic(localProgress), isHovered);
      }
    });

    // Draw subtle bottom-left watermark badge for uploaded photo mode
    if (state.mode === "photo" && state.analysisSource === "demo" && state.detections.length > 0 && state.scanProgress > 0.15) {
      ctx.save();
      ctx.fillStyle = "rgba(6, 13, 24, 0.82)";
      ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(16, SCENE_HEIGHT - 40, 246, 24, 6);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#fde68a";
      ctx.font = "700 10.5px Consolas, 'Cascadia Code', monospace";
      ctx.textBaseline = "middle";
      ctx.fillText("DEMO PREVIEW \u00B7 SIMULATED BOXES", 26, SCENE_HEIGHT - 28);
      ctx.restore();
    } else if (state.mode === "photo" && state.analysisSource === "ai" && !state.waitingForAi && state.scanProgress > 0.15) {
      ctx.save();
      ctx.fillStyle = "rgba(6, 13, 24, 0.84)";
      ctx.strokeStyle = "rgba(16, 185, 129, 0.62)";
      ctx.lineWidth = 1;
      const badgeText = `AI DETECTION \u00B7 ${state.aiActiveModel || "OBB"}`;
      ctx.font = "700 10.5px Consolas, 'Cascadia Code', monospace";
      const bw = ctx.measureText(badgeText).width + 22;
      ctx.beginPath();
      ctx.roundRect(16, SCENE_HEIGHT - 40, bw, 24, 6);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#6ee7b7";
      ctx.textBaseline = "middle";
      ctx.fillText(badgeText, 27, SCENE_HEIGHT - 28);
      ctx.restore();
    }
  }

  function drawScanSweep(progress) {
    const scanX = progress * (SCENE_WIDTH + 160) - 80;
    const grad = ctx.createLinearGradient(scanX - 95, 0, scanX + 4, 0);
    grad.addColorStop(0, "rgba(34, 211, 238, 0)");
    grad.addColorStop(0.85, "rgba(34, 211, 238, 0.16)");
    grad.addColorStop(1, "rgba(34, 211, 238, 0.65)");
    ctx.fillStyle = grad;
    ctx.fillRect(scanX - 95, 0, 99, SCENE_HEIGHT);

    ctx.strokeStyle = "rgba(165, 243, 252, 0.9)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(scanX, 0);
    ctx.lineTo(scanX, SCENE_HEIGHT);
    ctx.stroke();
  }

  function drawDetectionBox(det, progress, isHovered) {
    const isLarge = det.sizeClass === "large";
    const strokeColor = isLarge ? COLORS.large : COLORS.small;
    const glowColor = isLarge ? COLORS.largeGlow : COLORS.smallGlow;
    const fillTint = isLarge ? COLORS.largeFill : COLORS.smallFill;

    // Gentle expanding lock-in animation when first appearing
    const expand = (1 - progress) * 18;
    const x = det.box.x - expand;
    const y = det.box.y - expand;
    const w = det.box.w + expand * 2;
    const h = det.box.h + expand * 2;

    // Subtle breathing glow once locked on
    const breathe = 0.5 + 0.5 * Math.sin(state.pulsePhase + det.phaseOffset);
    const glowBlur = isHovered ? 22 : 9 + breathe * 7;

    ctx.save();
    ctx.globalAlpha = clamp(progress * 1.15, 0, 1);

    // Translucent interior tint
    ctx.fillStyle = isHovered
      ? (isLarge ? "rgba(251, 191, 36, 0.22)" : "rgba(34, 211, 238, 0.22)")
      : fillTint;
    ctx.fillRect(x, y, w, h);

    // Dashed inner outline
    ctx.strokeStyle = strokeColor;
    ctx.globalAlpha = clamp(progress * (isHovered ? 0.95 : 0.42), 0, 1);
    ctx.lineWidth = isHovered ? 1.8 : 1.1;
    ctx.setLineDash(isHovered ? [] : [5, 4]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);

    // Glowing corner brackets (iconic satellite-target look)
    const cornerLen = clamp(Math.min(w, h) * 0.28, 9, 18);
    ctx.globalAlpha = clamp(progress, 0, 1);
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = isHovered ? 3.2 : 2.5;
    ctx.shadowColor = glowColor;
    ctx.shadowBlur = glowBlur;
    ctx.lineCap = "square";

    ctx.beginPath();
    // Top-left
    ctx.moveTo(x, y + cornerLen); ctx.lineTo(x, y); ctx.lineTo(x + cornerLen, y);
    // Top-right
    ctx.moveTo(x + w - cornerLen, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + cornerLen);
    // Bottom-right
    ctx.moveTo(x + w, y + h - cornerLen); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - cornerLen, y + h);
    // Bottom-left
    ctx.moveTo(x + cornerLen, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - cornerLen);
    ctx.stroke();

    // Crisp pill tag label once box is mostly locked in
    if (progress > 0.55) {
      const labelAlpha = clamp((progress - 0.55) / 0.45, 0, 1);
      ctx.shadowBlur = 0;
      ctx.globalAlpha = labelAlpha;

      const sizeWord = isLarge ? "LARGE" : "SMALL";
      const pct = `${Math.round(det.confidence * 100)}%`;
      const text = isHovered
        ? `${det.id} \u00B7 ${det.name} \u00B7 ${pct}`
        : `${det.id} \u00B7 ${sizeWord} \u00B7 ${pct}`;

      ctx.font = "700 10.5px Consolas, 'Cascadia Code', monospace";
      const textW = ctx.measureText(text).width;
      const tagW = textW + 14;
      const tagH = 19;

      // Place tag above or below based on preference & available space
      let tagY = det.labelPos === "bottom" ? y + h + 5 : y - tagH - 5;
      if (tagY < 6) tagY = y + h + 5;
      if (tagY + tagH > SCENE_HEIGHT - 6) tagY = y - tagH - 5;
      const tagX = clamp(x, 6, SCENE_WIDTH - tagW - 6);

      ctx.fillStyle = "rgba(6, 12, 23, 0.9)";
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = isHovered ? 1.6 : 1.1;
      ctx.beginPath();
      ctx.roundRect(tagX, tagY, tagW, tagH, 4);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = strokeColor;
      ctx.textBaseline = "middle";
      ctx.fillText(text, tagX + 7, tagY + tagH / 2 + 0.5);
    }

    ctx.restore();
  }

  // Draws real rotated / Oriented Bounding Box (OBB) polygons returned by FastAPI.
  function drawOrientedDetection(det, progress, isHovered) {
    const isLarge = det.sizeClass === "large";
    const isHarbor = det.className === "harbor";
    const strokeColor = isHarbor ? "#34d399" : isLarge ? COLORS.large : COLORS.small;
    const glowColor = isHarbor
      ? "rgba(52, 211, 153, 0.72)"
      : isLarge
        ? COLORS.largeGlow
        : COLORS.smallGlow;
    const fillTint = isHarbor
      ? "rgba(52, 211, 153, 0.14)"
      : isLarge
        ? COLORS.largeFill
        : COLORS.smallFill;

    // Re-project points from image space using current fitted draw rect
    const rawPts = det.polygon.map((p) =>
      mapImagePointToCanvas(p, det.imgW, det.imgH)
    );
    const cx = rawPts.reduce((acc, p) => acc + p[0], 0) / rawPts.length;
    const cy = rawPts.reduce((acc, p) => acc + p[1], 0) / rawPts.length;
    const scale = 1 + (1 - progress) * 0.25;
    const pts = rawPts.map((p) => [
      cx + (p[0] - cx) * scale,
      cy + (p[1] - cy) * scale,
    ]);

    const breathe = 0.5 + 0.5 * Math.sin(state.pulsePhase + det.phaseOffset);
    const glowBlur = isHovered ? 22 : 8 + breathe * 6;

    ctx.save();
    ctx.globalAlpha = clamp(progress * 1.15, 0, 1);

    // Polygon trace
    ctx.beginPath();
    pts.forEach((p, idx) => {
      if (idx === 0) ctx.moveTo(p[0], p[1]);
      else ctx.lineTo(p[0], p[1]);
    });
    ctx.closePath();

    // Translucent interior tint
    ctx.fillStyle = isHovered
      ? (isHarbor ? "rgba(52, 211, 153, 0.25)" : isLarge ? "rgba(251, 191, 36, 0.24)" : "rgba(34, 211, 238, 0.24)")
      : fillTint;
    ctx.fill();

    // Glowing oriented box border
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = isHovered ? 3.0 : 2.1;
    ctx.shadowColor = glowColor;
    ctx.shadowBlur = glowBlur;
    ctx.stroke();

    // Crisp corner dots
    ctx.shadowBlur = 0;
    ctx.fillStyle = "#ffffff";
    pts.forEach((p) => {
      ctx.beginPath();
      ctx.arc(p[0], p[1], isHovered ? 2.8 : 2.0, 0, Math.PI * 2);
      ctx.fill();
    });

    // Pill tag anchored near the top edge of the polygon
    if (progress > 0.5) {
      const labelAlpha = clamp((progress - 0.5) / 0.5, 0, 1);
      ctx.globalAlpha = labelAlpha;

      const pct = `${Math.round(det.confidence * 100)}%`;
      const clsWord = (det.className || "ship").toUpperCase();
      const dimTxt =
        det.lengthPx && det.widthPx
          ? ` ${Math.round(det.lengthPx)}\u00D7${Math.round(det.widthPx)}px`
          : "";
      const text = isHovered
        ? `${det.id} \u00B7 ${clsWord}${dimTxt} \u00B7 ${pct}`
        : `${det.id} \u00B7 ${clsWord} \u00B7 ${pct}`;

      ctx.font = "700 10px Consolas, 'Cascadia Code', monospace";
      const tagW = ctx.measureText(text).width + 12;
      const tagH = 18;

      const minX = Math.min(...pts.map((p) => p[0]));
      const minY = Math.min(...pts.map((p) => p[1]));
      const maxY = Math.max(...pts.map((p) => p[1]));

      let tagY = minY - tagH - 4;
      if (tagY < 6) tagY = maxY + 4;
      const tagX = clamp(minX, 6, SCENE_WIDTH - tagW - 6);

      ctx.fillStyle = "rgba(6, 12, 23, 0.92)";
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = isHovered ? 1.5 : 1.05;
      ctx.beginPath();
      ctx.roundRect(tagX, tagY, tagW, tagH, 4);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = strokeColor;
      ctx.textBaseline = "middle";
      ctx.fillText(text, tagX + 6, tagY + tagH / 2 + 0.5);
    }

    ctx.restore();
  }

  // Loops a radar sweep across the image while waiting for FastAPI inference.
  function startWaitingSweep() {
    stopAnimations();
    state.waitingForAi = true;
    state.waitPhase = 0;
    const start = performance.now();

    function sweep(now) {
      if (!state.waitingForAi) return;
      state.waitPhase = ((now - start) % 1400) / 1400;
      drawFrame();
      state.animFrameId = requestAnimationFrame(sweep);
    }

    state.animFrameId = requestAnimationFrame(sweep);
  }

  function startScanAnimation() {
    cancelAnimationFrame(state.animFrameId);
    cancelAnimationFrame(state.pulseFrameId);

    state.waitingForAi = false;
    state.isScanning = true;
    state.scanProgress = 0;
    state.revealedCount = 0;
    state.scanStartTime = performance.now();

    setStatus("scanning", state.analysisSource === "ai" ? "Locking AI Targets\u2026" : "Scanning\u2026");
    // Reset live count before animated count-up begins.
    updateSummaryNumbers(0, 0, 0, true);

    function tick(now) {
      const elapsed = now - state.scanStartTime;
      state.scanProgress = clamp(elapsed / state.scanDurationMs, 0, 1);

      // Update summary counts progressively as each box locks in.
      const lockedCount = state.detections.filter((_, idx) => {
        const revealDone = Math.min(idx * 0.08, 0.55) + 0.16;
        return state.scanProgress >= revealDone;
      }).length;

      if (lockedCount !== state.revealedCount) {
        state.revealedCount = lockedCount;
        const subset = state.detections.slice(0, lockedCount);
        const smallN = subset.filter((d) => d.sizeClass === "small").length;
        const largeN = subset.filter((d) => d.sizeClass === "large").length;
        updateSummaryNumbers(lockedCount, smallN, largeN, true);
      }

      drawFrame();

      if (state.scanProgress < 1) {
        state.animFrameId = requestAnimationFrame(tick);
      } else {
        state.isScanning = false;
        state.revealedCount = state.detections.length;
        updateSummaryPanel();
        setStatus("active", state.analysisSource === "ai" ? "AI Scan Complete" : "Scan Complete");
        startIdlePulseLoop();
      }
    }

    state.animFrameId = requestAnimationFrame(tick);
  }

  // Gentle breathing glow after scan completes.
  function startIdlePulseLoop() {
    cancelAnimationFrame(state.pulseFrameId);
    if (state.detections.length === 0) return;

    function pulse() {
      if (state.isScanning || state.detections.length === 0) return;
      state.pulsePhase += 0.045;
      drawFrame();
      state.pulseFrameId = requestAnimationFrame(pulse);
    }

    state.pulseFrameId = requestAnimationFrame(pulse);
  }

  function stopAnimations() {
    cancelAnimationFrame(state.animFrameId);
    cancelAnimationFrame(state.pulseFrameId);
    state.waitingForAi = false;
    state.isScanning = false;
  }

  // --------------------------------------------------------------------------
  // 5b. Local Python AI Backend Connection (/health, /analyze, GeoJSON export)
  // --------------------------------------------------------------------------
  function syncScanButtonLabel() {
    if (state.mode === "sample") {
      dom.scanBtnLabel.textContent = "Replay Harbor Scan";
      dom.btnRunDemoScan.title = "Replay the synthetic harbor scan animation";
      return;
    }
    if (state.aiOnline) {
      dom.scanBtnLabel.textContent = "Scan with AI";
      dom.btnRunDemoScan.title =
        state.mode === "photo"
          ? "Analyze this photo with the local Python AI engine"
          : "Upload a satellite photo first, then click Scan with AI";
    } else {
      dom.scanBtnLabel.textContent = "Run Demo Scan";
      dom.btnRunDemoScan.title =
        state.mode === "photo"
          ? "Preview simulated detection boxes (offline demo mode)"
          : "Load a sample harbor or upload a satellite photo first";
    }
  }

  async function checkBackendHealth() {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 2500);

    try {
      const response = await fetch(`${API_BASE}/health`, {
        method: "GET",
        signal: controller.signal,
        cache: "no-store",
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();

      if (data && data.ready) {
        state.aiOnline = true;
        state.aiDisplayName = data.display_name || "Starter Satellite Model";
        state.aiActiveModel = data.active_model || "";
        dom.engineStatusPill.className = "engine-pill engine-live";
        dom.engineStatusText.textContent = `AI Engine: Live (${state.aiDisplayName})`;
        dom.engineStatusPill.title = `Connected on port ${data.port || 8002}: ${data.active_model} (${(data.device || "cpu").toUpperCase()}) — click to refresh`;
        if (dom.headerModeBadge) {
          dom.headerModeBadge.textContent =
            data.engine_mode === "geosentinel_custom" ? "CUSTOM MODEL LIVE" : "PORT 8002 \u00B7 LIVE";
        }
        pollPipelineStatus();
      } else {
        state.aiOnline = false;
        dom.engineStatusPill.className = "engine-pill engine-offline";
        dom.engineStatusText.textContent = "Offline Demo Mode";
        dom.engineStatusPill.title = (data && data.error) || "AI model is still loading — click to retry";
        if (dom.headerModeBadge) dom.headerModeBadge.textContent = "OFFLINE STARTER";
      }
    } catch (_err) {
      state.aiOnline = false;
      dom.engineStatusPill.className = "engine-pill engine-offline";
      dom.engineStatusText.textContent = "Offline Demo Mode";
      dom.engineStatusPill.title = "Python AI server not reachable at http://127.0.0.1:8002 — click to retry";
      if (dom.headerModeBadge) dom.headerModeBadge.textContent = "OFFLINE STARTER";
      disablePipelineButtons();
    } finally {
      clearTimeout(timer);
      syncScanButtonLabel();
    }
  }

  // --------------------------------------------------------------------------
  // 5c. Local Airbus Downloader & Crash-Safe Training Telemetry (Port 8002)
  // --------------------------------------------------------------------------
  function disablePipelineButtons() {
    if (dom.btnDlStart) dom.btnDlStart.disabled = true;
    if (dom.btnDlPause) dom.btnDlPause.disabled = true;
    if (dom.btnTrStart) dom.btnTrStart.disabled = true;
    if (dom.btnTrPause) dom.btnTrPause.disabled = true;
    if (dom.btnTrSaveNow) dom.btnTrSaveNow.disabled = true;
  }

  function applyPipePill(el, statusStr) {
    if (!el) return;
    const s = String(statusStr || "idle").toLowerCase();
    let cls = "pipe-idle";
    let label = s.toUpperCase();
    if (s === "running") cls = "pipe-running";
    else if (s === "paused") cls = "pipe-paused";
    else if (s === "completed" || s === "ready") {
      cls = "pipe-ready";
      label = s === "completed" ? "READY" : label;
    } else if (s === "error") cls = "pipe-error";
    el.className = `pipe-pill ${cls}`;
    el.textContent = label;
  }

  function formatEta(etaMin) {
    if (etaMin === null || etaMin === undefined || Number.isNaN(Number(etaMin))) return "--";
    const m = Number(etaMin);
    if (m <= 0) return "Done";
    if (m < 60) return `${m.toFixed(1)}m`;
    const h = Math.floor(m / 60);
    const rem = Math.round(m % 60);
    return `${h}h ${rem}m`;
  }

  function renderLossSparkline(history) {
    const canvas = dom.lossSparkline;
    if (!canvas) return;
    const g = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    g.clearRect(0, 0, w, h);

    // Subtle baseline grid
    g.strokeStyle = "rgba(100, 123, 153, 0.2)";
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(0, h - 1);
    g.lineTo(w, h - 1);
    g.moveTo(0, h * 0.5);
    g.lineTo(w, h * 0.5);
    g.stroke();

    const vals = (history || [])
      .map((entry) => Number(entry && typeof entry === "object" ? entry.loss : entry))
      .filter((v) => Number.isFinite(v));

    if (vals.length === 0) {
      g.fillStyle = "rgba(100, 123, 153, 0.7)";
      g.font = "11px monospace";
      g.fillText("No loss points recorded yet", 8, h / 2 + 4);
      return;
    }

    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const span = Math.max(1e-4, maxV - minV);
    const padX = 8;
    const padY = 8;

    g.strokeStyle = "#22d3ee";
    g.lineWidth = 2;
    g.beginPath();
    vals.forEach((v, i) => {
      const x = vals.length === 1 ? w / 2 : padX + (i / (vals.length - 1)) * (w - padX * 2);
      const y = padY + (1 - (v - minV) / span) * (h - padY * 2);
      if (i === 0) g.moveTo(x, y);
      else g.lineTo(x, y);
    });
    g.stroke();

    // Latest point dot
    const lastV = vals[vals.length - 1];
    const lx = vals.length === 1 ? w / 2 : w - padX;
    const ly = padY + (1 - (lastV - minV) / span) * (h - padY * 2);
    g.fillStyle = "#34d399";
    g.beginPath();
    g.arc(lx, ly, 3.2, 0, Math.PI * 2);
    g.fill();
  }

  function renderDownloadStatus(d) {
    if (!d || !dom.dlStatusPill) return;
    applyPipePill(dom.dlStatusPill, d.status);
    dom.dlStatusLine.textContent = d.status_message || "Ready.";
    if (d.error_message) {
      dom.dlErrorBanner.textContent = d.error_message;
      dom.dlErrorBanner.hidden = false;
    } else {
      dom.dlErrorBanner.hidden = true;
    }

    const dlGb = Number(d.downloaded_gb || 0);
    const totalGb = Number(d.total_target_gb || 30);
    const pct = totalGb > 0 ? clamp((dlGb / totalGb) * 100, 0, 100) : 0;
    dom.dlProgressBar.style.width = `${d.dataset_ready && d.status === "completed" ? 100 : pct.toFixed(1)}%`;
    dom.dlGbText.textContent = `${dlGb.toFixed(2)} / ${totalGb.toFixed(1)} GB`;
    dom.dlFreeText.textContent = `Disk Free ${Number(d.free_disk_gb_c || 0).toFixed(1)} GB`;
    dom.dlImagesCount.textContent = Number(d.extracted_images_count || 0).toLocaleString();
    dom.dlRate.textContent = `${Number(d.download_rate_mbps || 0).toFixed(1)} MB/s`;
    dom.dlEta.textContent = formatEta(d.eta_minutes);
    dom.dlCorruptCount.textContent = String(d.corrupt_skipped_count || 0);

    const running = Boolean(d.is_running);
    dom.btnDlStart.disabled = running;
    dom.btnDlPause.disabled = !running;
  }

  function renderTrainingStatus(t) {
    if (!t || !dom.trStatusPill) return;
    applyPipePill(dom.trStatusPill, t.status);
    dom.trStatusLine.textContent = t.message || "Ready.";

    if (t.recovery_notice) {
      dom.trRecoveryBanner.textContent = t.recovery_notice;
      dom.trRecoveryBanner.hidden = false;
    } else {
      dom.trRecoveryBanner.hidden = true;
    }

    const cur = Number(t.exact_cursor ?? -1);
    const total = Number(t.total_tiles_in_epoch || 0);
    const doneCount = cur >= 0 ? cur + 1 : 0;
    const pct = total > 0 ? clamp((doneCount / total) * 100, 0, 100) : 0;

    dom.trEpoch.textContent = `${t.epoch ?? 0} / ${t.total_epochs ?? 5}`;
    dom.trCursor.textContent = total > 0 ? `${doneCount} / ${total}` : `${doneCount} / 0`;
    dom.trLoss.textContent = t.loss !== null && t.loss !== undefined ? Number(t.loss).toFixed(4) : "--";

    const f2Display =
      t.last_val_f2 !== null && t.last_val_f2 !== undefined
        ? Number(t.last_val_f2)
        : t.best_f2 !== null && t.best_f2 !== undefined && Number(t.best_f2) >= 0
        ? Number(t.best_f2)
        : null;
    dom.trValF2.textContent = f2Display !== null ? f2Display.toFixed(4) : "--";

    dom.trCursorBar.style.width = `${pct.toFixed(1)}%`;
    dom.trCursorPct.textContent = `${pct.toFixed(1)}% of epoch \u00B7 step ${t.global_step ?? 0}`;

    // SHA-256 Verification Badge
    if (t.sha256_verified === true && t.sha256_short) {
      dom.trShaPill.className = "sha-pill sha-verified";
      dom.trShaPill.textContent = "SHA-256 VERIFIED";
    } else if (t.sha256_verified === false) {
      dom.trShaPill.className = "sha-pill sha-failed";
      dom.trShaPill.textContent = "SHA MISMATCH";
    } else {
      dom.trShaPill.className = "sha-pill sha-none";
      dom.trShaPill.textContent = "NO CKPT";
    }

    const shaLabel = t.sha256_short ? t.sha256_short : "--";
    const backupLabel = t.backup_exists ? "OK" : "none";
    dom.trShaMeta.textContent = `SHA: ${shaLabel} \u00B7 Backup: ${backupLabel}`;
    dom.trCadence.textContent = `Auto-save: ${t.checkpoint_cadence || "25 tiles / 5m"} \u00B7 SIGINT safe`;

    renderLossSparkline(t.loss_history || []);

    const running = Boolean(t.is_running);
    dom.btnTrStart.disabled = running || !t.dataset_ready;
    dom.btnTrStart.title = t.dataset_ready
      ? "Start or resume crash-safe local CPU training from exact_cursor + 1"
      : "Download Airbus dataset first before starting training";
    dom.btnTrPause.disabled = !running;
    dom.btnTrSaveNow.disabled = !running;
  }

  let pipelinePollInFlight = false;
  async function pollPipelineStatus() {
    if (!state.aiOnline || pipelinePollInFlight) return;
    pipelinePollInFlight = true;
    try {
      const [dlRes, trRes] = await Promise.all([
        fetch(`${API_BASE}/api/download/status`, { cache: "no-store" }),
        fetch(`${API_BASE}/api/training/status`, { cache: "no-store" }),
      ]);
      if (dlRes.ok) renderDownloadStatus(await dlRes.json());
      if (trRes.ok) renderTrainingStatus(await trRes.json());
    } catch (_err) {
      // Ignore transient poll hiccups
    } finally {
      pipelinePollInFlight = false;
    }
  }

  async function postPipelineAction(path, label) {
    try {
      const res = await fetch(`${API_BASE}${path}`, { method: "POST" });
      if (!res.ok) {
        let msg = `${label} failed (HTTP ${res.status})`;
        try {
          const j = await res.json();
          if (j && j.detail) msg = j.detail;
        } catch (_e) {
          // ignore
        }
        dom.trStatusLine.textContent = msg;
      }
    } catch (err) {
      dom.trStatusLine.textContent = `${label} error: ${err.message}`;
    } finally {
      await pollPipelineStatus();
    }
  }

  function exportGeoJsonReport() {
    if (!state.lastGeoJson) return;
    const baseName = (state.uploadedFileName || "satellite-image")
      .replace(/\.[^.]+$/, "")
      .replace(/[^a-zA-Z0-9_-]+/g, "-")
      .replace(/^-+|-+$/g, "") || "scene";

    const blob = new Blob([JSON.stringify(state.lastGeoJson, null, 2)], {
      type: "application/geo+json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `geosentinel-${baseName}.geojson`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  // --------------------------------------------------------------------------
  // 6. Detection Data Builders
  // --------------------------------------------------------------------------
  function buildSampleDetections() {
    return SAMPLE_SHIPS.map((ship, index) => ({
      id: ship.id,
      name: ship.name,
      sizeClass: ship.length >= LARGE_VESSEL_THRESHOLD_PX ? "large" : "small",
      confidence: ship.confidence,
      box: getShipBoundingBox(ship, 7),
      labelPos: ship.labelPos || "top",
      phaseOffset: index * 1.1,
    }));
  }

  function buildDemoPhotoDetections() {
    const preset = DEMO_PHOTO_PRESETS[state.demoPresetIndex % DEMO_PHOTO_PRESETS.length];
    state.demoPresetIndex += 1;

    const r = state.imageDrawRect;
    return preset.map((item, idx) => ({
      id: `DM-${String(idx + 1).padStart(2, "0")}`,
      name: item.name,
      sizeClass: item.size,
      confidence: item.conf,
      box: {
        x: r.x + item.rx * r.w,
        y: r.y + item.ry * r.h,
        w: item.rw * r.w,
        h: item.rh * r.h,
      },
      labelPos: item.ry < 0.16 ? "bottom" : "top",
      phaseOffset: idx * 0.9,
    }));
  }

  // --------------------------------------------------------------------------
  // 7. Summary Panel & Status Updates
  // --------------------------------------------------------------------------
  function getCrowdingLevel(totalCount) {
    if (totalCount <= 0) return { key: "standby", label: "Standby" };
    if (totalCount <= CROWDING_THRESHOLDS.lowMax) return { key: "low", label: "Low" };
    if (totalCount <= CROWDING_THRESHOLDS.moderateMax) return { key: "moderate", label: "Moderate" };
    return { key: "high", label: "High" };
  }

  function setStatus(kind, label) {
    dom.statusPill.className = `status-pill status-${kind}`;
    dom.statusText.textContent = label;
  }

  function updateSummaryNumbers(total, small, large, isScanningNow) {
    dom.totalShipsCount.textContent = String(total);
    dom.smallVesselsCount.textContent = String(small);
    dom.largeVesselsCount.textContent = String(large);

    const smallPct = total > 0 ? Math.round((small / total) * 100) : 0;
    const largePct = total > 0 ? 100 - smallPct : 0;
    dom.smallRatioFill.style.width = `${smallPct}%`;
    dom.largeRatioFill.style.width = `${largePct}%`;

    if (total === 0) {
      if (isScanningNow) {
        dom.totalShipsDelta.textContent = state.analysisSource === "ai" ? "Running AI model\u2026" : "Scanning harbor\u2026";
      } else if (state.analysisSource === "ai") {
        dom.totalShipsDelta.textContent = "0 maritime targets found";
      } else {
        dom.totalShipsDelta.textContent = "No scan run yet";
      }
    } else if (state.analysisSource === "ai") {
      dom.totalShipsDelta.textContent = isScanningNow ? "Locking AI detections\u2026" : `AI model (${state.aiActiveModel || "OBB"})`;
    } else if (state.mode === "photo") {
      dom.totalShipsDelta.textContent = isScanningNow ? "Previewing targets\u2026" : "Demo preview targets";
    } else {
      dom.totalShipsDelta.textContent = isScanningNow ? "Locking targets\u2026" : "Harbor targets locked";
    }

    const level =
      total === 0 && state.analysisSource === "ai" && !isScanningNow
        ? { key: "low", label: "Low" }
        : getCrowdingLevel(total);
    dom.crowdingBadge.className = `crowding-badge crowding-${level.key}`;
    dom.crowdingLabel.textContent = level.label;

    dom.segLow.className = `meter-seg${level.key === "low" ? " active-low" : ""}`;
    dom.segModerate.className = `meter-seg${level.key === "moderate" ? " active-moderate" : ""}`;
    dom.segHigh.className = `meter-seg${level.key === "high" ? " active-high" : ""}`;
  }

  function updateSummaryPanel() {
    const total = state.detections.length;
    const small = state.detections.filter((d) => d.sizeClass === "small").length;
    const large = state.detections.filter((d) => d.sizeClass === "large").length;

    updateSummaryNumbers(total, small, large, false);

    // Update threshold rule text to match active mode
    const thresh = Math.round(state.sizeThresholdPx || LARGE_VESSEL_THRESHOLD_PX);
    dom.sizeRuleNote.innerHTML =
      `Classification rule: <code>&lt; ${thresh} px</code> hull = Small &middot; <code>&ge; ${thresh} px</code> hull = Large.`;

    if (state.analysisSource === "ai") {
      dom.totalShipsNote.textContent =
        total === 0
          ? "Real AI scan completed with 0 ships/harbors detected above threshold."
          : `Detected by local Python AI engine (${state.aiActiveModel}). Ready to export GeoJSON.`;
      dom.crowdingNote.textContent =
        (state.crowdingOverride && state.crowdingOverride.note) ||
        "Thresholds: 1–3 Low · 4–6 Moderate · 7+ High.";
    } else if (total === 0) {
      dom.totalShipsNote.textContent =
        state.mode === "photo"
          ? state.aiOnline
            ? "Photo loaded. Click Scan with AI above to run real vessel detection."
            : "Photo loaded. Click Run Demo Scan above to preview sample detection boxes."
          : "Load the sample harbor or upload a photo to populate vessel targets.";
      dom.crowdingNote.innerHTML =
        "Thresholds: <strong>1&ndash;3</strong> Low &middot; <strong>4&ndash;6</strong> Moderate &middot; <strong>7+</strong> High.";
    } else {
      const level = getCrowdingLevel(total);
      const summaryLine = {
        low: "Open berth capacity with light vessel traffic.",
        moderate: "Balanced port activity across berths and channel.",
        high: "Heavy vessel concentration — monitor approach lanes.",
      }[level.key];
      dom.totalShipsNote.textContent =
        state.mode === "photo"
          ? "Simulated demo detections shown over your uploaded satellite photo."
          : "All 6 synthetic harbor vessels detected with aligned bounding boxes.";
      dom.crowdingNote.textContent = summaryLine;
    }

    // Enable Export GeoJSON Report whenever a real AI report is available
    dom.btnExportGeoJson.disabled = !state.lastGeoJson;
    dom.btnExportGeoJson.title = state.lastGeoJson
      ? "Download GeoJSON FeatureCollection of the latest AI detections"
      : "Run Scan with AI on an uploaded satellite photo to enable export";

    // Toggle demo notice banner only when showing simulated boxes on an uploaded photo
    dom.demoNotice.hidden = !(state.mode === "photo" && state.analysisSource === "demo" && total > 0);
    dom.manifestCount.textContent = `${total} ${total === 1 ? "ITEM" : "ITEMS"}`;

    renderVesselManifest();
  }

  function renderVesselManifest() {
    dom.vesselList.innerHTML = "";

    if (state.detections.length === 0) {
      const emptyLi = document.createElement("li");
      emptyLi.className = "vessel-empty";
      if (state.analysisSource === "ai") {
        emptyLi.textContent = "AI scan finished — no ships detected in this image.";
      } else if (state.mode === "photo") {
        emptyLi.textContent = state.aiOnline
          ? "Ready — click Scan with AI to detect real vessels."
          : "Ready — click Run Demo Scan to preview sample vessels.";
      } else {
        emptyLi.textContent = "No vessels detected yet.";
      }
      dom.vesselList.appendChild(emptyLi);
      return;
    }

    state.detections.forEach((det) => {
      const li = document.createElement("li");
      li.className = `vessel-row${det.sizeClass === "large" ? " is-large" : ""}`;
      li.dataset.vesselId = det.id;

      const left = document.createElement("div");
      left.className = "vessel-row-left";

      const name = document.createElement("span");
      name.className = "vessel-name";
      const idSpan = document.createElement("span");
      idSpan.className = "vessel-id";
      idSpan.textContent = det.id;
      name.appendChild(idSpan);
      name.appendChild(document.createTextNode(det.name));
      left.appendChild(name);

      if (det.lengthPx && det.widthPx) {
        const sub = document.createElement("span");
        sub.className = "vessel-sub";
        sub.textContent = `${Math.round(det.lengthPx)} \u00D7 ${Math.round(det.widthPx)} px \u00B7 ${(det.className || "ship").toUpperCase()}`;
        left.appendChild(sub);
      }

      const right = document.createElement("div");
      right.className = "vessel-row-right";

      const tag = document.createElement("span");
      tag.className = `size-tag ${det.sizeClass === "large" ? "tag-large" : "tag-small"}`;
      tag.textContent = det.sizeClass.toUpperCase();

      const conf = document.createElement("span");
      conf.className = "conf-score";
      conf.textContent = `${Math.round(det.confidence * 100)}%`;

      right.appendChild(tag);
      right.appendChild(conf);

      li.appendChild(left);
      li.appendChild(right);

      li.addEventListener("mouseenter", () => setHoveredVessel(det.id));
      li.addEventListener("mouseleave", () => setHoveredVessel(null));
      li.addEventListener("click", () => {
        setHoveredVessel(state.hoveredId === det.id ? null : det.id);
      });

      dom.vesselList.appendChild(li);
    });
  }

  function setHoveredVessel(id) {
    if (state.hoveredId === id) return;
    state.hoveredId = id;

    const rows = dom.vesselList.querySelectorAll(".vessel-row");
    rows.forEach((row) => {
      row.classList.toggle("is-active", row.dataset.vesselId === id);
    });

    if (!state.isScanning && state.mode !== "empty") {
      drawFrame();
    }
  }

  function showUploadError(message) {
    dom.uploadError.textContent = message;
    dom.uploadError.hidden = false;
    if (state.mode !== "empty") {
      dom.statusPill.className = "status-pill status-ready";
      dom.statusText.textContent = message;
    }
  }

  function clearUploadError() {
    dom.uploadError.hidden = true;
    dom.uploadError.textContent = "";
  }

  // --------------------------------------------------------------------------
  // 8. Core User Actions
  // --------------------------------------------------------------------------
  function loadSampleHarbor() {
    clearUploadError();
    stopAnimations();

    state.mode = "sample";
    state.analysisSource = "sample";
    state.sizeThresholdPx = LARGE_VESSEL_THRESHOLD_PX;
    state.lastGeoJson = null;
    state.crowdingOverride = null;
    state.hoveredId = null;
    state.detections = buildSampleDetections();

    dom.emptyState.hidden = true;
    dom.btnRunDemoScan.disabled = false;
    dom.btnRunDemoScan.classList.remove("btn-ready-pulse");
    dom.btnExportGeoJson.disabled = true;
    syncScanButtonLabel();

    dom.sceneLabel.textContent = "Sample Harbor \u00B7 Synthetic Ortho";
    dom.modeBadge.className = "mode-badge mode-sample";
    dom.modeBadge.textContent = "SYNTHETIC SAMPLE";
    dom.canvasDims.textContent = `${SCENE_WIDTH} \u00D7 ${SCENE_HEIGHT} px`;
    dom.scanHint.textContent = "Tip: Hover any ship box or manifest row to inspect it.";
    dom.demoNotice.hidden = true;

    renderVesselManifest();
    startScanAnimation();
  }

  function handleImageFile(file) {
    if (!file) return;

    const isValidType =
      file.type === "image/jpeg" ||
      file.type === "image/png" ||
      file.type === "image/webp" ||
      /\.(jpe?g|png|webp)$/i.test(file.name);

    if (!isValidType) {
      showUploadError("Please choose a JPG, PNG, or WEBP image file.");
      return;
    }

    const reader = new FileReader();
    reader.onload = (event) => {
      const img = new Image();
      img.onload = () => {
        clearUploadError();
        stopAnimations();

        state.mode = "photo";
        state.analysisSource = "none";
        state.uploadedImage = img;
        state.uploadedFile = file;
        state.uploadedFileName = file.name;
        state.lastGeoJson = null;
        state.crowdingOverride = null;
        state.hoveredId = null;
        state.detections = [];
        state.scanProgress = 0;

        dom.emptyState.hidden = true;
        dom.btnRunDemoScan.disabled = false;
        dom.btnRunDemoScan.classList.add("btn-ready-pulse");
        dom.btnExportGeoJson.disabled = true;
        syncScanButtonLabel();

        dom.sceneLabel.textContent = file.name;
        dom.modeBadge.className = "mode-badge mode-photo";
        dom.modeBadge.textContent = "UPLOADED PHOTO";
        dom.canvasDims.textContent = `${img.naturalWidth} \u00D7 ${img.naturalHeight} px`;
        dom.scanHint.textContent = state.aiOnline
          ? "Click Scan with AI to run real ship detection and enable GeoJSON export."
          : "Click Run Demo Scan again to cycle Low / Moderate / High presets.";

        setStatus("ready", "Photo Ready");
        drawFrame();
        updateSummaryPanel();
      };
      img.onerror = () => {
        showUploadError("Could not load that image. Please try a different JPG or PNG.");
      };
      img.src = event.target.result;
    };
    reader.onerror = () => {
      showUploadError("Unable to read the selected file.");
    };
    reader.readAsDataURL(file);
  }

  async function runAiScanOnPhoto() {
    if (!state.uploadedFile) return;

    dom.btnRunDemoScan.disabled = true;
    dom.btnRunDemoScan.classList.remove("btn-ready-pulse");
    dom.btnExportGeoJson.disabled = true;
    state.hoveredId = null;
    state.detections = [];
    state.lastGeoJson = null;
    state.crowdingOverride = null;
    state.analysisSource = "ai";

    setStatus("scanning", "Analyzing with AI\u2026");
    dom.modeBadge.className = "mode-badge mode-ai";
    dom.modeBadge.textContent = "AI ANALYZING";
    updateSummaryNumbers(0, 0, 0, true);
    renderVesselManifest();
    startWaitingSweep();

    const formData = new FormData();
    formData.append("file", state.uploadedFile, state.uploadedFileName || "satellite.png");

    try {
      const response = await fetch(`${API_BASE}/analyze`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        let errDetail = `Server returned HTTP ${response.status}`;
        try {
          const errJson = await response.json();
          if (errJson && errJson.detail) errDetail = errJson.detail;
        } catch (_e) {
          // ignore JSON parse errors
        }
        throw new Error(errDetail);
      }

      const data = await response.json();
      state.aiActiveModel = data.active_model || state.aiActiveModel;
      state.sizeThresholdPx = data.size_threshold_px || LARGE_VESSEL_THRESHOLD_PX;
      state.crowdingOverride = data.crowding || null;
      state.lastGeoJson = data.geojson || null;

      // Convert backend JSON detections into drawable canvas items
      const imgW = data.image_width || (state.uploadedImage ? state.uploadedImage.naturalWidth : SCENE_WIDTH);
      const imgH = data.image_height || (state.uploadedImage ? state.uploadedImage.naturalHeight : SCENE_HEIGHT);

      state.detections = (data.detections || []).map((det, idx) => ({
        id: det.id || `AI-${String(idx + 1).padStart(2, "0")}`,
        name: det.name || "Detected Ship",
        className: det.class_name || "ship",
        sizeClass: det.size_class || "small",
        confidence: det.confidence || 0,
        lengthPx: det.length_px || 0,
        widthPx: det.width_px || 0,
        polygon: det.polygon || null,
        imgW,
        imgH,
        box: det.bbox
          ? {
              x: state.imageDrawRect.x + (det.bbox.x / Math.max(1, imgW)) * state.imageDrawRect.w,
              y: state.imageDrawRect.y + (det.bbox.y / Math.max(1, imgH)) * state.imageDrawRect.h,
              w: (det.bbox.w / Math.max(1, imgW)) * state.imageDrawRect.w,
              h: (det.bbox.h / Math.max(1, imgH)) * state.imageDrawRect.h,
            }
          : { x: 0, y: 0, w: 0, h: 0 },
        phaseOffset: idx * 0.75,
      }));

      dom.modeBadge.className = "mode-badge mode-ai";
      dom.modeBadge.textContent = `AI LIVE \u00B7 ${(data.active_model || "OBB").toUpperCase()}`;
      dom.scanHint.textContent = "Hover any rotated detection box or manifest row to inspect vessel size.";
      renderVesselManifest();

      if (state.detections.length === 0) {
        stopAnimations();
        state.scanProgress = 1;
        drawFrame();
        updateSummaryPanel();
        setStatus("active", "AI Scan Complete (0)");
      } else {
        startScanAnimation();
      }
    } catch (err) {
      stopAnimations();
      state.analysisSource = "none";
      state.detections = [];
      state.lastGeoJson = null;
      dom.modeBadge.className = "mode-badge mode-photo";
      dom.modeBadge.textContent = "UPLOADED PHOTO";
      setStatus("ready", `AI Error: ${err.message}`);
      drawFrame();
      updateSummaryPanel();
      // Re-check backend health in case the Python server stopped
      checkBackendHealth();
    } finally {
      dom.btnRunDemoScan.disabled = false;
      syncScanButtonLabel();
    }
  }

  function runDemoScan() {
    if (state.mode === "empty") return;

    dom.btnRunDemoScan.classList.remove("btn-ready-pulse");
    state.hoveredId = null;

    if (state.mode === "sample") {
      state.analysisSource = "sample";
      state.sizeThresholdPx = LARGE_VESSEL_THRESHOLD_PX;
      state.lastGeoJson = null;
      state.crowdingOverride = null;
      state.detections = buildSampleDetections();
      renderVesselManifest();
      startScanAnimation();
      return;
    }

    // If the local Python AI server is Live, run real inference!
    if (state.aiOnline) {
      runAiScanOnPhoto();
      return;
    }

    // Offline Demo fallback: place simulated boxes over the uploaded image.
    state.analysisSource = "demo";
    state.sizeThresholdPx = LARGE_VESSEL_THRESHOLD_PX;
    state.lastGeoJson = null;
    state.crowdingOverride = null;
    drawFrame();
    state.detections = buildDemoPhotoDetections();
    dom.modeBadge.className = "mode-badge mode-photo";
    dom.modeBadge.textContent = "DEMO PREVIEW";
    renderVesselManifest();
    startScanAnimation();
  }

  // --------------------------------------------------------------------------
  // 9. Event Listeners & Interactive Hover
  // --------------------------------------------------------------------------
  dom.btnLoadSample.addEventListener("click", loadSampleHarbor);

  dom.btnUploadPhoto.addEventListener("click", () => {
    dom.fileInput.value = ""; // allow re-selecting the same file if needed
    dom.fileInput.click();
  });

  dom.fileInput.addEventListener("change", (event) => {
    const file = event.target.files && event.target.files[0];
    handleImageFile(file);
  });

  dom.btnRunDemoScan.addEventListener("click", runDemoScan);
  dom.btnExportGeoJson.addEventListener("click", exportGeoJsonReport);
  dom.engineStatusPill.addEventListener("click", checkBackendHealth);

  if (dom.btnDlStart) dom.btnDlStart.addEventListener("click", () => postPipelineAction("/api/download/start", "Download start"));
  if (dom.btnDlPause) dom.btnDlPause.addEventListener("click", () => postPipelineAction("/api/download/pause", "Download pause"));
  if (dom.btnTrStart) dom.btnTrStart.addEventListener("click", () => postPipelineAction("/api/training/start", "Training start"));
  if (dom.btnTrPause) dom.btnTrPause.addEventListener("click", () => postPipelineAction("/api/training/pause", "Training pause"));
  if (dom.btnTrSaveNow) dom.btnTrSaveNow.addEventListener("click", () => postPipelineAction("/api/training/force-checkpoint", "Save checkpoint"));

  // Canvas mouse hover detection & live cursor coordinate readout
  dom.canvas.addEventListener("mousemove", (event) => {
    const rect = dom.canvas.getBoundingClientRect();
    const sx = ((event.clientX - rect.left) / rect.width) * SCENE_WIDTH;
    const sy = ((event.clientY - rect.top) / rect.height) * SCENE_HEIGHT;

    if (state.mode === "sample") {
      // Display realistic harbor-area lat/lon interpolated from cursor position.
      const lat = (37.812 - (sy / SCENE_HEIGHT) * 0.016).toFixed(4);
      const lon = (122.286 - (sx / SCENE_WIDTH) * 0.026).toFixed(4);
      dom.coordReadout.textContent = `${lat}\u00B0 N, ${lon}\u00B0 W`;
    } else if (state.mode === "photo" && state.uploadedImage) {
      dom.coordReadout.textContent = `X ${Math.round(sx)} \u00B7 Y ${Math.round(sy)}`;
    }

    if (state.detections.length === 0 || state.isScanning || state.waitingForAi) return;

    const hit = state.detections.find((d) => {
      if (d.polygon && d.polygon.length >= 3) {
        const mapped = d.polygon.map((p) => mapImagePointToCanvas(p, d.imgW, d.imgH));
        return isPointInPolygon(sx, sy, mapped);
      }
      return (
        sx >= d.box.x &&
        sx <= d.box.x + d.box.w &&
        sy >= d.box.y &&
        sy <= d.box.y + d.box.h
      );
    });
    setHoveredVessel(hit ? hit.id : null);
  });

  dom.canvas.addEventListener("mouseleave", () => {
    setHoveredVessel(null);
  });

  // Bonus: Drag-and-drop JPG/PNG support directly onto the canvas viewport
  ["dragenter", "dragover"].forEach((evtName) => {
    dom.canvasStage.addEventListener(evtName, (event) => {
      event.preventDefault();
      dom.dropOverlay.hidden = false;
    });
  });

  ["dragleave", "drop"].forEach((evtName) => {
    dom.canvasStage.addEventListener(evtName, (event) => {
      event.preventDefault();
      if (evtName === "dragleave" && dom.canvasStage.contains(event.relatedTarget)) {
        return;
      }
      dom.dropOverlay.hidden = true;
    });
  });

  dom.canvasStage.addEventListener("drop", (event) => {
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    handleImageFile(file);
  });

  // Keep canvas crisp on window resize
  window.addEventListener("resize", () => {
    drawFrame();
  });

  // Initial draw & backend status check on page load
  drawFrame();
  updateSummaryPanel();
  renderLossSparkline([]);
  checkBackendHealth();

  // Gently re-poll when offline so the pill turns green automatically once the server starts
  setInterval(() => {
    if (!state.aiOnline && !state.waitingForAi) {
      checkBackendHealth();
    }
  }, 15000);

  // Live 2.5-second telemetry polling for Airbus download & crash-safe training when online
  setInterval(() => {
    if (state.aiOnline && !state.waitingForAi) {
      pollPipelineStatus();
    }
  }, 2500);
})();
