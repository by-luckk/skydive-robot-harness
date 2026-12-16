"use strict";
const $ = id => document.getElementById(id);
const video = $("video");
const canvas = $("frames");
const ctx = canvas.getContext("2d");
const player = $("player");
const repo = "https://github.com/by-luckk/skydive-robot-harness/blob/main/";
const tasks = gallery.tasks;
const seconds = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
const trace = key => repo + "latest/commands/" + key + ".csv";
const result = t => t.passed ? '<span class="pass">Passed</span>' : '<span class="fail">Failed</span>';
let current;
let speed = 1;
const episodes = Object.values(tasks);
const passes = episodes.filter(t => t.passed).length;
$("tasks").textContent = episodes.length;
$("solved").textContent = passes;
$("failed").textContent = episodes.length - passes;
$("submissions").textContent = episodes.reduce((sum,t) => sum + t.submits, 0).toLocaleString("en-US");

for (const key of gallery.playlist) {
  const task = tasks[key];
  const button = document.createElement("button");
  button.className = "item";
  button.dataset.key = key;
  button.innerHTML = '<img alt="" src="media/' + key + '.jpg?run=' + task.run + '"><span><strong>' + task.title +
    '</strong><small>' + task.version + ' · ' + seconds(task.elapsed_ms / 1000) + ' · ' + result(task) + '</small></span>';
  button.onclick = () => {
    if (current !== task) load(key);
    history.replaceState(null, "", "#" + key);
    $("player").scrollIntoView({block:"nearest"});
    start();
  };
  $("playlist").append(button);
}
function filter() {
  const query = $("find").value.trim().toLowerCase();
  let visible = 0;
  for (const b of $("playlist").children) {
    const t = tasks[b.dataset.key];
    b.hidden = !!($("outcome").value && (t.passed ? "pass" : "fail") !== $("outcome").value) ||
      ![t.title, t.task, t.run, t.version].some(x => x.toLowerCase().includes(query));
    if (!b.hidden) visible++;
  }
  $("count").textContent = visible + " / " + gallery.playlist.length;
  $("empty").hidden = visible !== 0;
  $("playlist").scrollTop = 0;
}
$("find").oninput = $("outcome").onchange = filter;
filter();
for (const t of Object.values(tasks)) {
  const row = $("records").insertRow();
  const button = document.createElement("button");
  button.textContent = t.title;
  button.onclick = () => {
    $("find").value = $("outcome").value = "";
    filter();
    const entry = $("playlist").querySelector('[data-key="' + t.task + '"]');
    $("playlist").scrollTop = entry.offsetTop;
    entry.click();
    $("player").scrollIntoView({block:"center"});
  };
  row.insertCell().append(button);
  row.insertCell().textContent = t.version;
  row.insertCell().innerHTML = result(t);
  row.insertCell().textContent = t.points;
  row.insertCell().textContent = (t.elapsed_ms / 1000).toFixed(3);
  row.insertCell().innerHTML = '<a href="' + trace(t.task) + '">' + t.submits + ' ↗</a>';
}

// Source rectangles for the station layouts, in encoded pixels.
const views = {
  legacy: [[318,182,730,546],[1250,162,352,264],[1250,464,352,264]],
  station: [[180,154,610,456],[966,138,292,218],[966,392,292,218]],
  row: [[20,148,456,342],[492,148,456,342],[962,148,456,342]],
};
function draw() {
  if (video.readyState < 2) return;
  const [head, left, right] = views[current.view];
  ctx.drawImage(video,...head,0,0,732,552);
  ctx.drawImage(video,...left,736,0,368,274);
  ctx.drawImage(video,...right,736,278,368,274);
}
function update() {
  const t = video.currentTime || 0;
  const wait = current.waits.find(([start, stop]) => start <= Math.round(t * 1000) && Math.round(t * 1000) < stop);
  $("skip").hidden = !wait;
  $("skip").onclick = wait ? () => { video.currentTime = wait[1] / 1000; update(); } : null;
  $("clock").textContent = seconds(t);
  $("seek").value = t;
  $("seek").style.setProperty("--played", (100000 * t / current.elapsed_ms) + "%");
  const turns = current.turns;
  let count = turns.findIndex(([ms]) => ms > Math.round(t * 1000));
  if (count === -1) count = turns.length;
  $("turn").textContent = count + " / " + turns.length;
  $("cmd").textContent = count ? turns[count - 1][1] : "Waiting for input";
  $("back").disabled = count === 0 && !t;
  $("next").disabled = count === turns.length;
  draw();
}
function load(key) {
  video.pause();
  current = tasks[key];
  $("error").hidden = true;
  $("title").textContent = current.title;
  $("byline").textContent = [current.operator, current.version, "Seed " + current.seed,
    "Layout " + current.layout, current.points + "/100", current.passed ? "Passed" : "Failed"].join("  ·  ");
  $("goal").textContent = current.goal + (current.waits.length ?
    " Elapsed time includes a desktop lock. You can skip the wait during playback." : "");
  $("trace").href = trace(key);
  $("length").textContent = seconds(current.elapsed_ms / 1000);
  $("seek").max = current.elapsed_ms / 1000;
  for (const b of $("playlist").children) b.setAttribute("aria-current", b.dataset.key === key);
  ctx.clearRect(0,0,canvas.width,canvas.height);
  video.src = $("fallback").href = "media/" + key + ".mp4?run=" + current.run;
  video.preload = "auto";
  video.defaultPlaybackRate = speed;
  video.playbackRate = speed;
  video.load();
  update();
}
function start() {
  video.play().catch(err => {
    if (err.name !== "AbortError") $("error").hidden = false;
  });
}
function toggle() {
  if (video.paused) start();
  else video.pause();
}
function playing() {
  player.classList.toggle("playing", !video.paused);
  const action = video.paused ? "Play" : "Pause";
  $("play").setAttribute("aria-label", action);
  $("surface").setAttribute("aria-label", action + " replay");
}
function step(direction) {
  video.pause();
  const now = Math.round(video.currentTime * 1000);
  const times = [0, ...current.turns.map(t => t[0])];
  const target = direction > 0 ? times.find(t => t > now) : times.reverse().find(t => t < now);
  if (target !== undefined) video.currentTime = target / 1000;
  update();
}
$("back").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("surface").onclick = $("play").onclick = toggle;
$("seek").oninput = e => {video.currentTime = Number(e.target.value); update();};
$("mode").onclick = () => {
  $("mode").textContent = player.classList.toggle("desktop") ? "Cameras" : "Desktop";
};
$("speed").onclick = () => {
  speed = speed === 8 ? 1 : speed * 2;
  video.playbackRate = speed;
  $("speed").textContent = speed + "×";
};
$("full").onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else if (player.requestFullscreen) player.requestFullscreen();
  else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
};
if (!player.requestFullscreen && !video.webkitEnterFullscreen) $("full").remove();
video.onerror = () => { $("error").hidden = false; };
video.onplay = video.onpause = playing;
video.onloadeddata = video.ontimeupdate = video.onseeked = video.onended = update;
if (video.requestVideoFrameCallback) {
  const render = () => { update(); video.requestVideoFrameCallback(render); };
  video.requestVideoFrameCallback(render);
}
const entry = location.hash.slice(1);
load(gallery.playlist.includes(entry) ? entry : gallery.playlist[0]);
$("playlist").scrollTop = $("playlist").querySelector('[aria-current="true"]').offsetTop;
