"use strict";

// Original illustrations. Every scene and candidate is predefined for this static demo.
const samples = [
  { id: "A-01", camera: "CAM-02", scene: 1, coat: "#b35c36", shade: "#82422f", bag: "#ecddbd" },
  { id: "A-02", camera: "CAM-01", scene: 2, coat: "#a96940", shade: "#7d4f37", bag: "#374d47" },
  { id: "A-03", camera: "CAM-03", scene: 3, coat: "#4c6664", shade: "#344e50", bag: "#d1bb93" }
];
const reviews = new Map();

function polygon(ctx, color, points) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(points[0][0], points[0][1]);
  for (const [x, y] of points.slice(1)) ctx.lineTo(x, y);
  ctx.closePath();
  ctx.fill();
}

function drawScene(canvas, sample) {
  const ctx = canvas.getContext("2d");
  const { scene } = sample;
  ctx.save();
  ctx.scale(canvas.width / 240, canvas.height / 246);

  function rect(color, x, y, w, h) {
    ctx.fillStyle = color;
    ctx.fillRect(x, y, w, h);
  }
  function line(color, x1, y1, x2, y2, thickness = 1) {
    ctx.strokeStyle = color;
    ctx.lineWidth = thickness;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }
  function ellipse(color, x, y, rx, ry) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
  }
  const poly = (color, points) => polygon(ctx, color, points);

  if (scene === 0 || scene === 2) {
    rect(scene === 0 ? "#c9d2bb" : "#c7d4d1", 0, 0, 240, 246);
    for (let x = -115; x < 255; x += 45) {
      poly("#ffffff25", [[x,0],[x+25,0],[x+122,155],[x+97,155]]);
    }
    for (let x = 10; x < 240; x += 74) rect("#87998a", x, 0, 3, 162);
    for (let y = 30; y < 160; y += 56) rect("#9fac9c", 0, y, 240, 2);
    rect("#9fae9e", 0, 155, 240, 5);
    rect("#abb6a5", 0, 160, 240, 86);
    for (let x = -250; x < 600; x += 95) line("#8c9d90", 132+(x-132)*.22, 160, x, 246, .7);
    for (const y of [171,196,232]) line("#8c9d90", 0, y, 240, y, .7);
    if (scene === 2) {
      rect("#657e79", 176, 104, 64, 10);
      rect("#7a8c86", 183, 114, 4, 50);
      rect("#7a8c86", 225, 114, 4, 50);
    }
  } else if (scene === 1) {
    rect("#d4c9ac", 0, 0, 240, 246);
    for (let x = 1; x < 240; x += 55) line("#bbba9e", x, 0, x, 158, .8);
    poly("#c2b599", [[0,66],[116,0],[209,0],[0,134]]);
    rect("#b2ad94", 0, 149, 240, 97);
    for (let i = 0; i < 9; i++) {
      const y = 195 - i * 11;
      rect("#aaa78e", i*22-40, y, 282-i*22, 5);
      rect("#d9cfad", i*22-40, y-2, 282-i*22, 3);
    }
    line("#747e70", -5, 164, 240, 36, 3);
    for (let x = 5; x < 240; x += 78) line("#808a78", x, 159-x*.52, x, 194-x*.36, 2);
  } else {
    rect("#b1c3b9", 0, 0, 240, 246);
    for (let x = -5; x < 240; x += 25) {
      rect("#ced5c2", x, 0, 17, 146);
      rect("#a3b4a6", x+17, 0, 2, 146);
    }
    rect("#839888", 0, 141, 240, 8);
    rect("#b7bfae", 0, 149, 240, 97);
    poly("#cbd0bb", [[0,205],[216,149],[240,149],[240,167],[0,235]]);
    rect("#8f9e8c", 12, 79, 50, 73);
    rect("#667e70", 17, 86, 40, 60);
    for (let y=94; y<144; y+=7) rect("#7f9888",19,y,36,1);
  }

  ctx.save();
  ctx.translate([0,-4,6,4][scene], 0);
  if (scene === 2) { ctx.translate(240,0); ctx.scale(-1,1); }
  // Block-colour mannequin with layerable jacket, bag and trousers.
  ellipse("#4d5c4a36", 132, 222, 36, 5);
  poly("#344348", [[105,130],[128,130],[126,159],[113,184],[101,214],[91,212],[100,176]]);
  poly("#25393c", [[126,130],[139,129],[139,168],[145,207],[135,212],[123,175],[117,153]]);
  poly("#56605a", [[110,140],[118,143],[108,175],[98,203],[104,174]]);
  poly("#56605a", [[133,139],[136,166],[140,191],[134,178],[130,150]]);
  poly("#ddd8c3", [[92,208],[102,210],[101,216],[92,216]]);
  poly("#e1dcc8", [[135,207],[145,204],[146,210],[137,215]]);
  poly("#373f3c", [[91,212],[102,214],[104,220],[100,222],[80,221],[82,217]]);
  poly("#3a4541", [[135,212],[145,207],[150,213],[159,216],[159,220],[141,221],[135,218]]);
  line("#d9d0b5",81,221,102,222,2);
  line("#d9d0b5",141,221,159,220,2);
  poly("#be9071", [[113,53],[131,52],[131,66],[136,70],[120,80],[109,69],[114,62]]);
  poly(sample.shade, [[105,68],[118,64],[131,63],[143,69],[149,86],[151,116],[144,133],[103,136],[96,126],[96,89]]);
  poly(sample.coat, [[106,68],[117,64],[125,70],[132,64],[140,68],[140,90],[135,111],[139,130],[118,134],[103,129],[105,107],[100,91]]);
  poly("#ffffff21", [[103,79],[113,70],[118,71],[112,91],[108,112],[103,114]]);
  poly(sample.shade, [[116,64],[125,70],[120,78],[112,71]]);
  poly(sample.shade, [[131,63],[137,66],[130,78],[125,70]]);
  line(sample.shade,125,71,122,129,1);
  poly(sample.coat, [[100,75],[107,83],[104,101],[98,117],[96,132],[87,132],[86,117],[92,91]]);
  poly(sample.shade, [[88,119],[98,113],[95,131],[87,134]]);
  poly("#c79d7d", [[87,130],[96,130],[96,138],[92,143],[87,139]]);
  poly("#9e755c", [[117,33],[133,36],[134,45],[137,49],[133,51],[131,59],[121,59],[114,53],[111,42]]);
  poly("#d5ad89", [[117,32],[133,37],[133,44],[136,49],[132,50],[131,56],[123,57],[117,51],[114,43]]);
  poly("#383e39", [[111,44],[107,39],[109,29],[115,24],[125,22],[135,28],[136,35],[130,37],[121,35],[119,44],[116,41],[113,43],[115,49],[111,47]]);
  poly("#515349", [[111,31],[117,25],[125,24],[132,28],[122,28]]);
  line("#3b423b",137,66,103,110,3.5);
  poly("#565847", [[99,102],[109,101],[119,120],[112,129],[94,123],[92,112]]);
  poly(sample.bag, [[98,102],[108,101],[117,118],[110,126],[92,120],[91,111]]);
  line("#817760",94,111,111,117,1);
  poly(sample.coat, [[139,70],[145,75],[149,96],[146,108],[128,118],[124,111],[139,100],[137,90]]);
  poly(sample.shade, [[147,100],[145,109],[128,119],[125,114],[137,108]]);
  poly("#d0a481", [[125,110],[130,117],[124,121],[118,118],[117,114]]);
  ctx.restore();
  // Viewfinder corners identify the illustrated subject in the scene.
  ctx.strokeStyle = "#f5f8db"; ctx.lineWidth = 1.2;
  for (const [x,y,dx,dy] of [[73,17,1,1],[166,17,-1,1],[73,228,1,-1],[166,228,-1,-1]]) {
    ctx.beginPath(); ctx.moveTo(x+dx*9,y); ctx.lineTo(x,y); ctx.lineTo(x,y+dy*9); ctx.stroke();
  }
  ctx.restore();
}

function renderCandidates() {
  const camera = document.getElementById("camera").value;
  const container = document.getElementById("candidates");
  const visible = samples.filter(sample => camera === "all" || camera === sample.camera);
  container.replaceChildren();
  document.getElementById("count").textContent = visible.length + " 个合成候选";
  document.getElementById("message").textContent = "";
  visible.forEach(sample => {
    const card = document.createElement("article");
    card.className = "candidate";
    const rank = samples.indexOf(sample) + 1;
    card.innerHTML = `<div class="frame"><canvas width="480" height="492" role="img" aria-label="候选 ${sample.id} 的合成行人插画"></canvas>
        <span class="rank">#0${rank}</span><span class="cam-tag">${sample.camera}</span></div>
      <div class="candidate-meta"><strong>候选 ${sample.id}</strong>
      <select aria-label="候选 ${sample.id} 的人工复核状态"><option>待复核</option><option>继续复核</option><option>确认候选</option><option>排除候选</option></select></div>`;
    const review = card.querySelector("select");
    review.value = reviews.get(sample.id) || "待复核";
    card.dataset.status = review.value;
    review.addEventListener("change", () => {
      reviews.set(sample.id, review.value);
      card.dataset.status = review.value;
      document.getElementById("message").textContent = "已更新候选 " + sample.id + " 的演示状态为“" + review.value + "”。";
    });
    container.append(card);
    drawScene(card.querySelector("canvas"), sample);
  });
}

drawScene(document.getElementById("query"), { ...samples[0], scene: 0 });
document.getElementById("camera").addEventListener("change", renderCandidates);
renderCandidates();
