"use strict";
const $ = id => document.getElementById(id);
const video = $("movie");
const names = {
  drawer: ["Drawers", "抽屉"], door: ["Doors", "柜门"], shirt: ["Shirts", "衣物"]
};
const styles = [
  ["Classic tee", "标准短袖"], ["Alternate cut", "独立裁片短袖"],
  ["Wide crop", "宽短款"], ["Fitted long tee", "修身长款"], ["Longer sleeves", "加长袖款"]
];
const starts = {
  flat: ["Flat", "平铺"], turned: ["Offset & rotated", "偏转平移"],
  drop: ["Free fall", "自然下落"], negative: ["Negative yaw", "负偏角"],
  positive: ["Positive yaw", "正偏角"], straight: ["Head-on", "正放"]
};
const lookup = id => trials.find(t => t.id === id.toUpperCase());
let zh = navigator.language.startsWith("zh");
try { zh = (localStorage.getItem("tabletopLang") || (zh ? "zh" : "en")) === "zh"; } catch {}
const tr = (en, cn) => zh ? cn : en;
const startOf = t => t.task === "shirt" ?
  (t.seed > 1 ? "drop" : t.seed ? "turned" : "flat") :
  (t.yaw > 0 ? "positive" : t.yaw < 0 ? "negative" : "straight");
const first = {drawer:"D06",door:"H02",shirt:"C07",all:"C07"};
let current = lookup(location.hash.slice(1)) || lookup("C07");
let task = current.task, matches = [], speed = 1;
function title(t) {
  if (t.task === "shirt") return tr(...styles[t.layout]);
  return tr(t.task === "door" ? "Cabinet door" : "Drawer", t.task === "door" ? "柜门" : "抽屉") + " · " + t.asset;
}
function initial(t) {
  if (t.task !== "shirt") return (t.yaw > 0 ? "+" : "") + t.yaw + "°";
  return tr(...starts[startOf(t)]) + (t.seed >= 2 ? t.seed === 2 ? " A" : " B" : "");
}
function label(t) {
  return t.pass ? tr("Passed", "通过") : tr("Failed", "未通过");
}
function details(t) {
  const measure = t.task === "shirt" ? t.extent_mm.replaceAll("x", " × ") + " mm" :
    t.task === "door" ? t.opening + "°" : t.opening + " mm (" + (100*t.fraction).toFixed(2) + "%)";
  return [initial(t), t.seconds.toFixed(2) + " s", tr("Final", "末帧") + " " + measure].join(" · ");
}
function explain(t) {
  if (t.task === "shirt") {
    if (t.pass) return tr("Both hands carried cloth through all three folds. The bundle stayed compact after release.", "三折均有双手带起布料的证据，撤手后保持紧凑稳定。");
    if (t.id === "C19") return tr("The last fold was interrupted before the grippers released.", "末折中断，双爪未能卸载。");
    if (t.retracted === "0") return tr("The arms did not complete the grasp and withdrawal sequence.", "未完成抓取和撤手。");
    return tr("The final bundle is compact, but the trajectory does not establish three ordered folds.", "末帧紧凑，但轨迹无法证实按顺序完成三折。");
  }
  if (t.released === "0") return tr("The drawer reached full travel, but the hand was still touching the handle.", "抽屉拉到了底，但夹爪仍接触把手。");
  if (!t.pass) return t.task === "door" ? tr("The door ended below the 30° threshold.", "撤手后未达到 30°。") :
    tr("The drawer ended below 90% of its available travel.", "撤手后开度未达到总行程的 90%。");
  if (t.simultaneous) return tr("Both hands gripped the handle simultaneously in " + t.simultaneous + " samples. Both released.", "双手同时夹持 " + t.simultaneous + " 个采样点，最后均已松开。");
  return t.left >= 3 ? tr("The left hand held and released the handle.", "左手夹持把手并松开。") :
    tr("The right hand held and released the handle.", "右手夹持把手并松开。");
}
function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function drawList() {
  const box = $("playlist");
  box.replaceChildren();
  $("count").textContent = matches.length + " / " + trials.length;
  $("empty").hidden = !!matches.length;
  for (const t of matches) {
    const b = node("button", "", "item"), img = node("img");
    img.alt = ""; img.loading = "lazy"; img.src = "media/" + t.id + ".jpg";
    b.dataset.id = t.id;
    const meta = node("span"), sub = node("small", initial(t) + " · " + t.seconds.toFixed(1) + " s · ");
    sub.append(node("span", label(t), t.pass ? "pass" : "fail"));
    meta.append(node("strong", t.id + "　" + title(t)), sub);
    b.append(img, meta);
    b.onclick = () => select(t, true);
    box.append(b);
  }
}
function select(t, play = false) {
  const changed = current !== t || !video.getAttribute("src");
  current = t;
  $("name").textContent = title(t);
  $("code").textContent = t.id;
  $("status").textContent = label(t);
  $("status").className = t.pass ? "pass" : "fail";
  $("details").textContent = details(t);
  $("why").textContent = explain(t);
  const list = $("playlist");
  for (const b of list.children) {
    const active = b.dataset.id === t.id;
    b.setAttribute("aria-current", String(active));
    if (active && (b.offsetTop < list.scrollTop || b.offsetTop + b.offsetHeight > list.scrollTop + list.clientHeight))
      list.scrollTop = Math.max(0, b.offsetTop - 8);
  }
  const i = matches.indexOf(t);
  $("prev").disabled = i <= 0;
  $("next").disabled = i < 0 || i === matches.length-1;
  if (changed) {
    video.pause();
    $("start").hidden = false;
    video.src = $("mp4").href = "media/" + t.id + ".mp4";
    video.defaultPlaybackRate = video.playbackRate = speed;
    video.load();
  }
  if (location.hash !== "#" + t.id) history.replaceState(null, "", "#" + t.id);
  if (play) {
    video.play().catch(() => {});
    if ($("workspace").getBoundingClientRect().top < -60) $("workspace").scrollIntoView();
  }
}
function refresh(preferred) {
  const condition = $("initial").value, outcome = $("outcome").value;
  matches = trials.filter(t => (task === "all" || t.task === task)
      && (!condition || startOf(t) === condition)
      && (!outcome || t.pass === (outcome === "pass")));
  drawList();
  select(matches.includes(preferred) ? preferred : matches[0] || current);
}
function setTask(k, t = lookup(first[k]), reset = true) {
  task = k;
  for (const b of $("tasks").children) b.setAttribute("aria-pressed", String(b.dataset.task === k));
  const menu = $("initial"), prev = menu.value;
  menu.replaceChildren(new Option(tr("All starts","所有初态"),""));
  for (const [key, text] of Object.entries(starts))
    if (trials.some(x => (k==="all" || x.task===k) && startOf(x)===key)) menu.add(new Option(tr(...text),key));
  if (reset) $("outcome").value = "";
  else menu.value = prev;
  refresh(t);
}
function draw() {
  document.documentElement.lang = zh ? "zh-CN" : "en";
  for (const el of document.querySelectorAll("[data-zh]")) {
    el.dataset.en ??= el.textContent;
    el.textContent = tr(el.dataset.en, el.dataset.zh);
  }
  $("language").textContent = tr("中文","EN");
  $("language").lang = tr("zh-CN","en");
  $("tasks").replaceChildren();
  for (const k of ["all", ...Object.keys(names)]) {
    const b = node("button", k === "all" ? tr("All","全部") : tr(...names[k]));
    b.dataset.task = k; b.onclick = () => setTask(k);
    $("tasks").append(b);
  }
  setTask(task,current,false);
  const results = $("breakdown");
  results.replaceChildren();
  for (const [k, text, samples] of [
    ["drawer", tr("26/32 passed in each yaw direction. Two runs reached full travel but failed to release.", "正负偏角各通过 26/32，另有两轮拉到底仍未松开。"), [["D06","Oblique","斜放"],["D03","Near miss","临界失败"],["D54","Stuck","未松开"]]],
    ["door", tr("Four designs and three starts each. One door stopped at 27.05°.", "四款各测三个初态，一轮撤手后仅打开 27.05°。"), [["H02","Open","拉开"],["H11","Short","开度不足"]]],
    ["shirt", tr("Flat 5/5, offset 5/5, free fall 6/10. Compare two drops of the same cut.", "平铺 5/5，偏转平移 5/5，自然下落 6/10。可对比同款的两次下落。"), [["C07","Spread","展开"],["C11","Drop A","下落 A"],["C12","Drop B","下落 B"]]]
  ]) {
    const sub = trials.filter(t=>t.task===k), good = sub.filter(t=>t.pass).length;
    const card = node("article"), links = node("div","","markers");
    card.append(node("h3",tr(...names[k])),node("strong",good+" / "+sub.length),
      node("small",(100*good/sub.length).toFixed(1)+"%"),node("p",text),links);
    for(const [id,en,cn] of samples) {
      const b = node("button", id+" · "+tr(en,cn));
      b.onclick=()=>{setTask(k,lookup(id));$("workspace").scrollIntoView();};
      links.append(b);
    }
    results.append(card);
  }
}
$("initial").onchange = $("outcome").onchange = () => refresh(current);
$("language").onclick = () => {
  zh = !zh;
  try {localStorage.setItem("tabletopLang", zh ? "zh":"en");} catch {}
  draw();
};
$("start").onclick = () => video.play().catch(()=>{});
video.onplay = () => $("start").hidden = true;
$("prev").onclick = () => select(matches[matches.indexOf(current)-1], true);
$("next").onclick = () => select(matches[matches.indexOf(current)+1], true);
function seek(last) {
  video.pause();
  $("start").hidden = true;
  video.currentTime = last ? Math.max(0,video.duration-0.02) : 0;
}
$("first").onclick = () => seek(false);
$("last").onclick = () => seek(true);
video.onloadstart = () => $("last").disabled = true;
video.onloadedmetadata = () => $("last").disabled = false;
$("rate").onclick = () => {
  speed = speed === 4 ? .5 : speed*2;
  video.playbackRate = speed;
  $("rate").textContent = speed+"×";
};
window.onhashchange = () => {
  const t = lookup(location.hash.slice(1));
  if (t) setTask(t.task, t);
};
draw();
