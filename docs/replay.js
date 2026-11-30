"use strict";

const byId = (id) => document.getElementById(id);
const svgNamespace = "http://www.w3.org/2000/svg";
const mapScale = 109;
const stepDurationMs = 210;

function mapPoint(pose) {
  return { x: 289 + pose.x * mapScale, y: 125 - pose.z * mapScale };
}

function translate(point) {
  return `translate(${point.x.toFixed(2)} ${point.y.toFixed(2)})`;
}

function svgChild(parent, tag, attributes, content) {
  const node = document.createElementNS(svgNamespace, tag);
  for (const [name, value] of Object.entries(attributes)) {
    node.setAttribute(name, value);
  }
  if (content !== undefined) node.textContent = content;
  parent.appendChild(node);
  return node;
}

function drawMap(data) {
  const grid = byId("grid");
  const interval = mapScale * .25;
  for (let x = 289 % interval; x < 600; x += interval) {
    svgChild(grid, "line", { x1: x, y1: 0, x2: x, y2: 332, class: "map-grid" });
  }
  for (let y = 125 % interval; y < 332; y += interval) {
    svgChild(grid, "line", { x1: 0, y1: y, x2: 600, y2: y, class: "map-grid" });
  }
  const tiles = byId("anchors");
  const tileSize = interval - 1.9;
  for (const [x, z] of data.anchors) {
    const point = mapPoint({ x, z });
    svgChild(tiles, "rect", {
      x: point.x - tileSize / 2, y: point.y - tileSize / 2,
      width: tileSize, height: tileSize, rx: 1.3, class: "anchor-cell"
    });
  }

  const destinations = byId("destinations");
  const assigned = svgChild(destinations, "g", { transform: translate(mapPoint(data.goal)) });
  svgChild(assigned, "path", { d: "M0 -8 8 0 0 8 -8 0Z", fill: "#c5eed5", stroke: "#123b33", "stroke-width": 2 });
  svgChild(assigned, "text", { x: 0, y: 25, "text-anchor": "middle", class: "map-label target-label" }, "Goal " + data.goal.id);
  for (const target of data.trainingGoals.filter((item) => data.finalTrainingGoalIds.includes(item.id))) {
    const group = svgChild(destinations, "g", { transform: translate(mapPoint(target)) });
    svgChild(group, "circle", { r: 6, fill: "#263b3a", stroke: "#edb58f", "stroke-width": 2.5 });
    svgChild(group, "title", {}, "Trained goal " + target.id);
  }

  const landmarks = byId("landmarks");
  const start = svgChild(landmarks, "g", { transform: translate(mapPoint(data.frames[0])) });
  svgChild(start, "circle", { r: 4.3, fill: "#f2ebd9", stroke: "#1c3933", "stroke-width": 1.5 });
  svgChild(start, "text", { x: 12, y: 4, class: "map-label" }, "Start");
  const scale = svgChild(landmarks, "g", { transform: "translate(506 24)" });
  svgChild(scale, "path", { d: `M0 -3V3 M0 0H${mapScale / 2} M${mapScale / 2} -3V3`, fill: "none", stroke: "#d1dbce", "stroke-width": 1.4 });
  svgChild(scale, "text", { x: mapScale / 4, y: 18, "text-anchor": "middle", class: "small-map-label map-label" }, "0.5 m");
}

function successEvents(data) {
  const eligible = (frame) =>
    frame.distance <= data.scoring.maxDistance && frame.headingError < data.scoring.maxHeadingError;
  const stopAction = data.actionNames.indexOf("STOP");
  const arrival = data.frames.findIndex(eligible);
  const stop = data.frames.findIndex((frame) => frame.action === stopAction);
  const correctStop = stop >= 0 && eligible(data.frames[stop]);
  if (arrival !== data.scoring.firstArrivalStep || stop !== data.scoring.stopStep ||
      correctStop !== data.scoring.correctStop) {
    throw new Error("The recorded scoring events disagree with the poses.");
  }
  return { arrival, stop, correctStop };
}

function evaluate(data, events, rule, step) {
  const finalStep = data.frames.length - 1;
  if (rule === "arrival" && events.arrival >= 0 && step >= events.arrival) {
    const frame = data.frames[events.arrival];
    return {
      status: "success", evidence: events.arrival,
      text: `The robot first reached ${frame.distance.toFixed(2)} m with ${frame.headingError}° of heading error. That visit earns arrival credit.`
    };
  }
  if (rule === "stop" && events.stop >= 0 && step >= events.stop) {
    const frame = data.frames[events.stop];
    const reference = data.finalTrainingGoalIds.join(" and ");
    return {
      status: events.correctStop ? "success" : "failure", evidence: events.stop,
      text: events.correctStop
        ? "The robot issued STOP at a qualifying pose for its assigned goal."
        : `At STOP the goal was ${frame.distance.toFixed(2)} m away. This pose qualified for trained goals ${reference}.`
    };
  }
  if (step === finalStep) {
    return {
      status: "failure", evidence: finalStep,
      text: rule === "arrival" ? "The trajectory ended before a qualifying visit." : "The trajectory ended without a correct STOP."
    };
  }
  return {
    status: "pending", evidence: null, text: rule === "arrival"
      ? "So far, no recorded pose meets both the distance and heading criteria."
      : "The robot is still moving. A correct stop requires issuing STOP at a qualifying pose."
  };
}

function startReplay(data) {
  const events = successEvents(data);
  const frames = data.frames;
  const points = frames.map(mapPoint);
  let step = frames.length - 1;
  let rule = "arrival";
  let timer = null;
  let previousVerdict = "";
  const slider = byId("step");
  const playButton = byId("play");
  slider.max = step;
  byId("step-total").textContent = step;
  byId("trial-label").textContent = `Goal ${data.goal.id} / Trial ${data.trial}`;
  byId("jump-arrival").textContent = `(${events.arrival})`;
  byId("jump-stop").textContent = `(${events.stop})`;
  byId("archive-link").href = data.source.archive;
  byId("scoring-link").href = data.source.scoring;
  drawMap(data);

  function updateVerdict() {
    const result = evaluate(data, events, rule, step);
    const key = [rule, result.status, result.evidence].join("/");
    if (key === previousVerdict) return;
    previousVerdict = key;
    const { maxDistance, maxHeadingError } = data.scoring;
    const criterion = `within ${maxDistance} m by navigable distance with heading error below ${maxHeadingError}°`;
    byId("rule-description").textContent = rule === "arrival"
      ? `Count a visit ${criterion} at any step.`
      : `Count a STOP issued ${criterion}.`;
    byId("verdict").dataset.status = result.status;
    const titles = { pending: "Pending", success: "Success", failure: "Failure" };
    const icons = { pending: "·", success: "✓", failure: "×" };
    byId("verdict-text").textContent = titles[result.status];
    byId("verdict-icon").textContent = icons[result.status];
    byId("evidence-text").textContent = result.text;
    const label = byId("evidence-step");
    const marker = byId("evidence-marker");
    const hasEvidence = result.evidence !== null;
    label.dataset.step = hasEvidence ? String(result.evidence) : "";
    label.textContent = hasEvidence ? `Step ${result.evidence}` : "Awaiting evidence";
    marker.dataset.step = label.dataset.step;
    marker.dataset.rule = rule;
    marker.setAttribute("visibility", hasEvidence ? "visible" : "hidden");
    if (hasEvidence) {
      marker.setAttribute("transform", translate(points[result.evidence]));
      byId("evidence-leader").setAttribute("d", "M11 -10 25 -25 H34");
      const caption = byId("map-evidence-label");
      caption.setAttribute("x", 38);
      caption.setAttribute("y", -21);
      caption.textContent = rule === "arrival" ? "First arrival" : "STOP";
    }
  }

  function updatePlayer() {
    const label = timer !== null ? "Pause" : step === frames.length - 1 ? "Replay" : "Play";
    playButton.setAttribute("aria-label", label + " trajectory");
    byId("play-label").textContent = label;
    byId("play-icon").setAttribute("d", timer === null ? "M6 3.5 16 10 6 16.5Z" : "M4 3h4v14H4z M12 3h4v14h-4z");
  }

  function render() {
    const frame = frames[step];
    const pointList = points.slice(0, step + 1).map((p) => `${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(" ");
    byId("trail").setAttribute("points", pointList);
    byId("trail-outline").setAttribute("points", pointList);
    byId("robot").setAttribute("transform", translate(points[step]) + ` rotate(${frame.yaw})`);
    byId("step-number").textContent = step;
    const action = frame.action === null ? "Start" : data.actionNames[frame.action];
    byId("action").textContent = action;
    byId("distance").textContent = frame.distance.toFixed(2) + " m";
    byId("heading").textContent = frame.headingError + "°";
    slider.value = step;
    slider.setAttribute("aria-valuetext", `Step ${step} of ${frames.length - 1}, ${action}`);
    slider.style.setProperty("--played", 100 * step / (frames.length - 1) + "%");
    updateVerdict();
    updatePlayer();
  }

  function pause() {
    clearInterval(timer);
    timer = null;
    updatePlayer();
  }
  function seek(next) {
    pause();
    step = next;
    render();
  }

  playButton.addEventListener("click", () => {
    if (timer !== null) { pause(); return; }
    if (step === frames.length - 1) step = 0;
    timer = setInterval(() => {
      step += 1;
      if (step === frames.length - 1) pause();
      render();
    }, stepDurationMs);
    render();
  });
  slider.addEventListener("input", () => seek(Number(slider.value)));
  for (const radio of document.querySelectorAll("input[name=rule]")) {
    radio.addEventListener("change", () => { rule = radio.value; updateVerdict(); });
  }
  for (const button of document.querySelectorAll("[data-seek]")) {
    button.addEventListener("click", () => seek(events[button.dataset.seek]));
  }
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  render();
  byId("load-message").hidden = true;
  byId("experiment").hidden = false;
}

async function loadReplay() {
  try {
    const response = await fetch("./trial.json");
    if (!response.ok) throw new Error("Trajectory data unavailable");
    startReplay(await response.json());
  } catch (error) {
    byId("load-message").textContent = "The trajectory could not be loaded. Reload the page or open the archived data below.";
    console.error(error);
  }
}

loadReplay();
