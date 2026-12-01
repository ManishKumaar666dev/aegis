"use strict";

const COLOURS = {
  person: "#ef4444",
  vehicle: "#f97316",
  building: "#eab308",
  boat: "#7c3aed",
};

const AGENT_LABELS = {
  plan: "Plan",
  scene: "Scene",
  damage: "Damage",
  spatial: "Access",
  priority: "Priority",
};

function clearNode(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

async function loadJson(path) {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`${path} (${response.status})`);
  }
  return response.json();
}

async function loadOptionalJson(path) {
  try {
    const response = await fetch(path);
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

function riskBadgeClass(score) {
  if (score >= 50) return "badge high";
  if (score >= 25) return "badge medium";
  return "badge ok";
}

function formatFactorName(key) {
  return key.replace(/_/g, " ");
}

function buildRoutes(zones, plan, facilities, resources) {
  const zoneMap = new Map();
  for (const f of zones.features || []) {
    const [lon, lat] = f.geometry.coordinates;
    zoneMap.set(f.properties.zone_id, { lat, lon, props: f.properties });
  }
  const facMap = new Map((facilities || []).map((f) => [f.facility_id, f]));
  const resMap = new Map((resources || []).map((r) => [r.resource_id, r]));

  const routes = [];
  for (const a of plan.assignments || []) {
    const res = resMap.get(a.resource_id);
    const zone = zoneMap.get(a.zone_id);
    if (!res || !zone) continue;
    const isBoat = a.resource_kind === "rescue_boat";
    routes.push({
      id: `${a.resource_id}-${a.zone_id}`,
      title: `${a.resource_id} → ${a.zone_id}`,
      kindLabel: isBoat ? "Water Rescue" : "Medical Dispatch",
      variant: isBoat ? "boat" : "medical",
      color: isBoat ? "#7c3aed" : "#dc2626",
      distanceM: Math.round(a.distance_m),
      status: "Active Dispatch",
      badgeClass: isBoat ? "badge info" : "badge high",
      detail: `${a.resource_kind.replace(/_/g, " ")} · ${a.reason}`,
      points: [
        [res.latitude_deg, res.longitude_deg],
        [zone.lat, zone.lon],
      ],
    });
  }

  for (const zone of zoneMap.values()) {
    const hosp = zone.props.nearest_hospital_id
      ? facMap.get(zone.props.nearest_hospital_id)
      : null;
    if (!hosp) continue;
    routes.push({
      id: `${zone.props.zone_id}-${hosp.facility_id}`,
      title: `${zone.props.zone_id} → ${hosp.name}`,
      kindLabel: "Hospital Evacuation",
      variant: "evac",
      color: zone.props.route_accessible ? "#059669" : "#dc2626",
      distanceM: Math.round(zone.props.distance_to_hospital_m || 0),
      status: zone.props.route_accessible ? "Route Clear" : "Flood Blocked",
      badgeClass: zone.props.route_accessible ? "badge ok" : "badge high",
      detail: `Primary medical corridor to ${hosp.facility_id} (${hosp.name})`,
      points: [
        [zone.lat, zone.lon],
        [hosp.latitude_deg, hosp.longitude_deg],
      ],
    });
  }
  return routes;
}

function renderKPIs(detections, zones, routes) {
  const counts = { person: 0, vehicle: 0, building: 0, boat: 0 };
  for (const feature of detections.features || []) {
    const cls = feature.properties.class_name;
    counts[cls] = (counts[cls] || 0) + 1;
  }
  const peakRisk = zones.features.length
    ? Math.max(...zones.features.map((z) => z.properties.risk_score))
    : 0;

  document.getElementById("kpi-objects").textContent = String(detections.features.length);
  document.getElementById("kpi-people").textContent = String(counts.person);
  document.getElementById("kpi-vehicles").textContent = String(counts.vehicle);
  document.getElementById("kpi-buildings").textContent = String(counts.building);
  document.getElementById("kpi-risk").textContent = peakRisk.toFixed(1);
  document.getElementById("kpi-routes").textContent = String(routes.length);

  const filterLabels = {
    all: `All Objects (${detections.features.length})`,
    person: `People (${counts.person})`,
    vehicle: `Vehicles (${counts.vehicle})`,
    building: `Buildings (${counts.building})`,
  };
  for (const btn of document.querySelectorAll("#map-toolbar [data-filter]")) {
    const key = btn.dataset.filter;
    if (filterLabels[key]) {
      btn.textContent = filterLabels[key];
    }
  }
}

function renderRoutes(routes, onRouteSelect) {
  const container = document.getElementById("routes-list");
  clearNode(container);
  document.getElementById("routes-count-badge").textContent =
    `${routes.length} route${routes.length === 1 ? "" : "s"}`;

  if (!routes.length) {
    container.appendChild(el("div", "zone-meta", "No active routes computed."));
    return;
  }

  for (const route of routes) {
    const card = el("div", `route-item ${route.variant}`);
    card.addEventListener("click", () => {
      for (const n of container.querySelectorAll(".route-item")) {
        n.classList.toggle("active", n === card);
      }
      onRouteSelect(route);
    });

    const head = el("div", "route-head");
    head.appendChild(el("span", "", route.title));
    head.appendChild(el("span", route.badgeClass, `${route.distanceM} m · ${route.status}`));
    card.appendChild(head);
    card.appendChild(el("div", "route-meta", `${route.kindLabel} — ${route.detail}`));
    container.appendChild(card);
  }
}

function renderZones(zones, onZoneSelect) {
  const container = document.getElementById("zones-list");
  clearNode(container);
  document.getElementById("zone-count-badge").textContent =
    `${zones.features.length} zone${zones.features.length === 1 ? "" : "s"}`;

  for (const feature of zones.features) {
    const p = feature.properties;
    const [lon, lat] = feature.geometry.coordinates;
    const item = el("div", "zone-item");
    item.addEventListener("click", () => onZoneSelect(lat, lon));

    const top = el("div", "zone-top");
    top.appendChild(el("span", "zone-name", `Zone ${p.zone_id}`));
    top.appendChild(el("span", riskBadgeClass(p.risk_score), `Risk ${p.risk_score.toFixed(1)}`));
    item.appendChild(top);

    const accessText = p.route_accessible
      ? `Route open · ${Math.round(p.distance_to_hospital_m || 0)} m to ${p.nearest_hospital_id || "hospital"}`
      : `Route blocked · ${Math.round(p.distance_to_hospital_m || 0)} m straight-line`;
    const metaText = `${p.person_count} people · ${p.vehicle_count} vehicles · ${p.building_count} buildings (${Math.round(p.flooded_fraction * 100)}% flooded) · ${accessText}`;
    item.appendChild(el("div", "zone-meta", metaText));

    const grid = el("div", "factor-grid");
    for (const [key, value] of Object.entries(p.risk_factors || {})) {
      const row = el("div", "factor-row");
      const label = el("div", "factor-label");
      label.appendChild(el("span", "", formatFactorName(key)));
      label.appendChild(el("span", "", `${Math.round(value * 100)}%`));
      const track = el("div", "bar-track");
      const fill = el("div", "bar-fill");
      fill.style.width = `${Math.min(Math.max(value * 100, 0), 100)}%`;
      track.appendChild(fill);
      row.appendChild(label);
      row.appendChild(track);
      grid.appendChild(row);
    }
    item.appendChild(grid);
    container.appendChild(item);
  }
}

function renderAssignments(assignments) {
  const container = document.getElementById("assignments-list");
  clearNode(container);
  document.getElementById("assignment-count-badge").textContent =
    `${assignments.length} unit${assignments.length === 1 ? "" : "s"}`;

  if (!assignments.length) {
    container.appendChild(el("div", "zone-meta", "No resource deployments triggered."));
    return;
  }

  for (const a of assignments) {
    const card = el("div", "assignment-item");
    const head = el("div", "assignment-head");
    const title = `${a.resource_id} (${a.resource_kind.replace(/_/g, " ")})`;
    head.appendChild(el("span", "", title));
    head.appendChild(el("span", "badge ok", `${a.zone_id} · ${Math.round(a.distance_m)} m`));
    card.appendChild(head);
    card.appendChild(el("p", "assignment-reason", a.reason));
    container.appendChild(card);
  }
}

function renderAgentTabs(agentReports) {
  const tabsEl = document.getElementById("agent-tabs");
  const headlineEl = document.getElementById("headline");
  const findingsEl = document.getElementById("findings");
  clearNode(tabsEl);

  const keys = Object.keys(AGENT_LABELS).filter((k) => agentReports[k]);
  let activeKey = keys[0] || "";

  function showReport(key) {
    activeKey = key;
    for (const btn of tabsEl.querySelectorAll("button")) {
      btn.classList.toggle("active", btn.dataset.agent === key);
    }
    const report = agentReports[key];
    clearNode(findingsEl);
    if (!report) {
      headlineEl.textContent = "No briefing available.";
      return;
    }
    headlineEl.textContent = report.headline;
    for (const line of report.findings || []) {
      findingsEl.appendChild(el("li", "", line));
    }
    for (const note of report.zone_notes || []) {
      findingsEl.appendChild(el("li", "", `${note.zone_id}: ${note.note}`));
    }
    if (!findingsEl.children.length) {
      findingsEl.appendChild(el("li", "", "No additional items reported."));
    }
  }

  for (const key of keys) {
    const btn = el("button", "tab-btn", AGENT_LABELS[key]);
    btn.type = "button";
    btn.dataset.agent = key;
    btn.addEventListener("click", () => showReport(key));
    tabsEl.appendChild(btn);
  }
  if (activeKey) {
    showReport(activeKey);
  }
}

function makePinIcon(className, label, width, height) {
  const node = el("div", `aegis-pin ${className}`, label);
  return L.divIcon({
    html: node,
    className: "",
    iconSize: [width, height],
    iconAnchor: [width / 2, height / 2],
  });
}

function convexHullLatLng(points) {
  if (points.length < 3) return points;
  const sorted = [...points].sort((a, b) => (a[1] === b[1] ? a[0] - b[0] : a[1] - b[1]));
  const cross = (o, a, b) => (a[1] - o[1]) * (b[0] - o[0]) - (a[0] - o[0]) * (b[1] - o[1]);
  const lower = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function buildFallbackPlot(mapNode, detections, zones, routes, floodGeojson) {
  clearNode(mapNode);
  const pts = detections.features.map((f) => f.geometry.coordinates);
  if (!pts.length) {
    return { focusOn: () => {}, focusRoute: () => {}, toggleRoutes: () => true, fit: () => {}, setFilter: () => {} };
  }

  const allLons = pts.map((c) => c[0]);
  const allLats = pts.map((c) => c[1]);
  for (const r of routes) {
    for (const [lat, lon] of r.points) {
      allLats.push(lat);
      allLons.push(lon);
    }
  }
  const minLon = Math.min(...allLons) - 0.0005;
  const maxLon = Math.max(...allLons) + 0.0005;
  const minLat = Math.min(...allLats) - 0.0005;
  const maxLat = Math.max(...allLats) + 0.0005;

  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", "0 0 1000 700");
  svg.setAttribute("class", "fallback-svg");

  const project = (lon, lat) => [
    ((lon - minLon) / (maxLon - minLon || 1e-6)) * 900 + 50,
    650 - ((lat - minLat) / (maxLat - minLat || 1e-6)) * 600,
  ];

  if (floodGeojson && floodGeojson.features) {
    for (const f of floodGeojson.features) {
      if (f.geometry && f.geometry.type === "Polygon") {
        const ring = f.geometry.coordinates[0]
          .map(([lon, lat]) => project(lon, lat).join(","))
          .join(" ");
        const poly = document.createElementNS(svgNS, "polygon");
        poly.setAttribute("points", ring);
        poly.setAttribute("fill", "rgba(14, 165, 233, 0.2)");
        poly.setAttribute("stroke", "#0284c7");
        poly.setAttribute("stroke-width", "2");
        svg.appendChild(poly);
      }
    }
  }

  const routeLines = [];
  for (const r of routes) {
    const [a, b] = r.points;
    const [x1, y1] = project(a[1], a[0]);
    const [x2, y2] = project(b[1], b[0]);
    const line = document.createElementNS(svgNS, "line");
    line.setAttribute("x1", String(x1));
    line.setAttribute("y1", String(y1));
    line.setAttribute("x2", String(x2));
    line.setAttribute("y2", String(y2));
    line.setAttribute("stroke", r.color);
    line.setAttribute("stroke-width", "3.5");
    line.setAttribute("stroke-dasharray", "8 6");
    svg.appendChild(line);
    routeLines.push(line);
  }

  const markerEls = [];
  for (const d of detections.features) {
    const [lon, lat] = d.geometry.coordinates;
    const [cx, cy] = project(lon, lat);
    const circle = document.createElementNS(svgNS, "circle");
    circle.setAttribute("cx", String(cx));
    circle.setAttribute("cy", String(cy));
    circle.setAttribute("r", "7");
    circle.setAttribute("fill", COLOURS[d.properties.class_name] || "#fff");
    circle.setAttribute("stroke", "#ffffff");
    circle.setAttribute("stroke-width", "2");
    const title = document.createElementNS(svgNS, "title");
    title.textContent = `${d.properties.detection_id} (${d.properties.class_name}) conf ${d.properties.confidence}`;
    circle.appendChild(title);
    svg.appendChild(circle);
    markerEls.push({ cls: d.properties.class_name, node: circle });
  }

  mapNode.appendChild(svg);
  let showRoutes = true;
  return {
    focusOn: () => {},
    focusRoute: () => {},
    toggleRoutes: () => {
      showRoutes = !showRoutes;
      for (const n of routeLines) {
        n.style.display = showRoutes ? "" : "none";
      }
      return showRoutes;
    },
    fit: () => {},
    setFilter: (cls) => {
      for (const m of markerEls) {
        m.node.style.display = cls === "all" || m.cls === cls ? "" : "none";
      }
    },
  };
}

function initLeafletMap(detections, zones, routes, floodGeojson, facilities, resources) {
  const firstCoord =
    (detections.features && detections.features[0] && detections.features[0].geometry.coordinates) ||
    (zones.features && zones.features[0] && zones.features[0].geometry.coordinates);
  const initLat = firstCoord ? firstCoord[1] : 13.0827;
  const initLon = firstCoord ? firstCoord[0] : 80.2707;

  // Set initial map view before adding vector layers so Leaflet's SVG renderer has valid pixel bounds.
  const map = L.map("map", { zoomControl: true }).setView([initLat, initLon], 16);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap",
  }).addTo(map);

  const boundsPoints = [];
  const detectionCoords = [];
  for (const f of detections.features || []) {
    const [lon, lat] = f.geometry.coordinates;
    boundsPoints.push([lat, lon]);
    detectionCoords.push([lat, lon]);
  }

  if (floodGeojson && floodGeojson.features) {
    L.geoJSON(floodGeojson, {
      style: {
        color: "#0284c7",
        weight: 2,
        dashArray: "6 4",
        fillColor: "#0ea5e9",
        fillOpacity: 0.22,
      },
      onEachFeature: (_f, layer) => layer.bindTooltip("SAR Flood Extent"),
    }).addTo(map);
  }

  const hullPoints = convexHullLatLng(detectionCoords);
  for (const f of zones.features || []) {
    const p = f.properties;
    const [lon, lat] = f.geometry.coordinates;
    const zoneColor = p.risk_score >= 50 ? "#dc2626" : "#d97706";
    if (hullPoints.length >= 3 && (zones.features || []).length === 1) {
      L.polygon(hullPoints, {
        color: zoneColor,
        weight: 2,
        dashArray: "5 5",
        fillColor: zoneColor,
        fillOpacity: 0.1,
      })
        .bindTooltip(`Zone ${p.zone_id}: risk ${p.risk_score} (${p.person_count} people)`)
        .addTo(map);
    }
    L.marker([lat, lon], {
      icon: makePinIcon("zone-badge", `${p.zone_id} · Risk ${p.risk_score}`, 92, 24),
    })
      .bindTooltip(`Zone ${p.zone_id}: ${p.person_count} people, ${Math.round(p.flooded_fraction * 100)}% flooded`)
      .addTo(map);
  }

  if (Array.isArray(facilities)) {
    for (const fac of facilities) {
      boundsPoints.push([fac.latitude_deg, fac.longitude_deg]);
      L.marker([fac.latitude_deg, fac.longitude_deg], {
        icon: makePinIcon("hospital", "H", 28, 28),
      })
        .bindTooltip(`${fac.name} (${fac.kind})`)
        .addTo(map);
    }
  }

  const resourceCode = { rescue_boat: "B", ambulance: "A", relief_truck: "T", medical_team: "M" };
  if (Array.isArray(resources)) {
    for (const res of resources) {
      boundsPoints.push([res.latitude_deg, res.longitude_deg]);
      L.marker([res.latitude_deg, res.longitude_deg], {
        icon: makePinIcon(`resource ${res.kind}`, resourceCode[res.kind] || "R", 26, 26),
      })
        .bindTooltip(`${res.resource_id} (${res.kind.replace(/_/g, " ")})`)
        .addTo(map);
    }
  }

  const routesGroup = L.layerGroup().addTo(map);
  const routeLinesById = new Map();
  for (const r of routes) {
    const casing = L.polyline(r.points, {
      color: "#ffffff",
      weight: 7,
      opacity: 0.85,
    }).addTo(routesGroup);
    const line = L.polyline(r.points, {
      color: r.color,
      weight: 4,
      dashArray: r.variant === "evac" ? "10 6" : undefined,
      opacity: 0.95,
    })
      .bindPopup(`${r.title} (${r.distanceM} m) — ${r.detail}`)
      .addTo(routesGroup);
    const midLat = (r.points[0][0] + r.points[1][0]) / 2;
    const midLon = (r.points[0][1] + r.points[1][1]) / 2;
    L.marker([midLat, midLon], {
      icon: makePinIcon("route-label", `${r.distanceM} m`, 56, 20),
    })
      .bindTooltip(`${r.title} · ${r.kindLabel}`)
      .addTo(routesGroup);
    routeLinesById.set(r.id, { casing, line, points: r.points });
  }

  let currentFilter = "all";
  let detectionLayer = null;

  function drawDetections(filterClass) {
    currentFilter = filterClass;
    if (detectionLayer) {
      map.removeLayer(detectionLayer);
    }
    const filtered = {
      type: "FeatureCollection",
      features: (detections.features || []).filter(
        (f) => filterClass === "all" || f.properties.class_name === filterClass
      ),
    };
    detectionLayer = L.geoJSON(filtered, {
      pointToLayer: (f, latlng) =>
        L.circleMarker(latlng, {
          radius: 6,
          color: "#ffffff",
          weight: 2,
          fillColor: COLOURS[f.properties.class_name] || "#334155",
          fillOpacity: 0.95,
        }),
      onEachFeature: (f, layer) => {
        const p = f.properties;
        const box = el("div");
        const title = el("strong", "", `${p.detection_id} · ${p.class_name}`);
        const details = el(
          "div",
          "",
          `Confidence: ${p.confidence} · Damage: ${p.damage_level}`
        );
        const timing = el(
          "div",
          "",
          `Tracked ${p.first_seen_s.toFixed(1)}s – ${p.last_seen_s.toFixed(1)}s`
        );
        box.appendChild(title);
        box.appendChild(details);
        box.appendChild(timing);
        layer.bindPopup(box);
      },
    }).addTo(map);
    return detectionLayer;
  }

  const initialLayer = drawDetections("all");
  if (boundsPoints.length > 0) {
    map.fitBounds(L.latLngBounds(boundsPoints).pad(0.18));
  } else if ((detections.features || []).length > 0) {
    const bounds = initialLayer.getBounds();
    if (bounds && bounds.isValid()) {
      map.fitBounds(bounds.pad(0.25));
    }
  }

  map.on("mousemove", (e) => {
    document.getElementById("map-readout").textContent =
      `Chennai, Tamil Nadu (WGS-84): ${e.latlng.lat.toFixed(6)}, ${e.latlng.lng.toFixed(6)} · Filter: ${currentFilter}`;
  });

  let routesVisible = true;
  return {
    focusOn: (lat, lon) => map.setView([lat, lon], 18, { animate: true }),
    focusRoute: (route) => {
      if (!routesVisible) {
        routesGroup.addTo(map);
        routesVisible = true;
      }
      const entry = routeLinesById.get(route.id);
      map.fitBounds(L.latLngBounds(route.points).pad(0.35), { animate: true });
      if (entry) {
        entry.line.openPopup();
      }
    },
    toggleRoutes: () => {
      routesVisible = !routesVisible;
      if (routesVisible) {
        routesGroup.addTo(map);
      } else {
        map.removeLayer(routesGroup);
      }
      return routesVisible;
    },
    fit: () => {
      if (boundsPoints.length > 0) {
        map.fitBounds(L.latLngBounds(boundsPoints).pad(0.18));
      } else {
        const b = detectionLayer ? detectionLayer.getBounds() : null;
        if (b && b.isValid()) {
          map.fitBounds(b.pad(0.25));
        }
      }
    },
    setFilter: (cls) => drawDetections(cls),
  };
}

(async () => {
  const [detections, zones, plan, floodGeojson, facilities, resources] = await Promise.all([
    loadJson("../outputs/detections.geojson"),
    loadJson("../outputs/zones.geojson"),
    loadJson("../outputs/plan.json"),
    loadOptionalJson("../demo/flood.geojson"),
    loadOptionalJson("../demo/facilities.json"),
    loadOptionalJson("../demo/resources.json"),
  ]);

  const routes = buildRoutes(zones, plan, facilities, resources);
  renderKPIs(detections, zones, routes);
  renderAssignments(plan.assignments || []);
  renderAgentTabs(plan.agent_reports || {});

  const mapController =
    typeof window.L !== "undefined"
      ? initLeafletMap(detections, zones, routes, floodGeojson, facilities, resources)
      : buildFallbackPlot(document.getElementById("map"), detections, zones, routes, floodGeojson);

  renderRoutes(routes, (route) => mapController.focusRoute(route));
  renderZones(zones, (lat, lon) => mapController.focusOn(lat, lon));

  const toolbar = document.getElementById("map-toolbar");
  for (const btn of toolbar.querySelectorAll("[data-filter]")) {
    btn.addEventListener("click", () => {
      for (const b of toolbar.querySelectorAll("[data-filter]")) {
        b.classList.toggle("active", b === btn);
      }
      mapController.setFilter(btn.dataset.filter);
    });
  }

  document.getElementById("fit-bounds").addEventListener("click", () => {
    mapController.fit();
  });

  const routesBtn = document.getElementById("toggle-routes");
  routesBtn.addEventListener("click", () => {
    const visible = mapController.toggleRoutes();
    routesBtn.classList.toggle("active", visible);
    routesBtn.textContent = visible ? "Routes On" : "Routes Off";
  });

  document.getElementById("mission-status").textContent =
    `Chennai, Tamil Nadu · ${detections.features.length} objects · ${zones.features.length} zones · ${routes.length} routes`;
})().catch((error) => {
  document.getElementById("status-dot").classList.add("error");
  document.getElementById("mission-status").textContent =
    "Could not load outputs: " + error.message;
  document.getElementById("headline").textContent =
    "Could not load outputs: " + error.message;
});
