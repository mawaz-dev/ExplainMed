"use strict";
const byId = id => document.getElementById(id);
const text = (id, value) => { byId(id).textContent = value; };
const number = n => n == null ? "Undefined" : n.toFixed(4);
async function get(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error("Request failed (" + response.status + ")");
  return response.json();
}
let request = 0;
async function showRecord() {
  const current = ++request;
  text("status", "Loading explanation…");
  try {
    const data = await get("/api/record/" + encodeURIComponent(byId("record").value));
    if (current !== request) return;
    text("record-summary", data.record_id + " · cohort " + data.cohort +
      " · model score " + number(data.model_score) + " · fictional flag " + data.review_flag);
    byId("terms").replaceChildren(...data.terms.map(term => {
      const row = document.createElement("tr");
      for (const value of [term.feature, number(term.value), number(term.logit_contribution)]) {
        const cell = document.createElement("td"); cell.textContent = value; row.append(cell);
      }
      return row;
    }));
    renderContributions(data.terms);
    text("fidelity", "Reference score: " + number(data.reference_score) +
      " · reconstructed score: " + number(data.reconstructed_score) +
      " · absolute error: " + data.score_absolute_error.toExponential(2));
    text("status", "Verified synthetic dataset · held-out model explanation");
  } catch (error) {
    if (current !== request) return;
    byId("terms").replaceChildren(); byId("contributions").replaceChildren(); text("record-summary", ""); text("fidelity", "");
    text("status", error.message);
  }
}
function renderContributions(terms) {
  const scale = Math.max(...terms.map(t => Math.abs(t.logit_contribution)), 1e-9);
  byId("contributions").replaceChildren(...terms.map(term => {
    const line = document.createElement("div"); line.className = "contribution";
    const label = document.createElement("span"); label.textContent = term.feature;
    const bar = document.createElement("progress"); bar.max = scale;
    bar.value = Math.abs(term.logit_contribution);
    bar.className = term.logit_contribution < 0 ? "negative" : "positive";
    bar.setAttribute("aria-label", term.feature + " signed logit contribution");
    const value = document.createElement("span"); value.textContent = (term.logit_contribution >= 0 ? "+" : "") + number(term.logit_contribution);
    line.append(label, bar, value); return line;
  }));
}
function renderThresholds(rows) {
  const select = byId("threshold");
  for (const row of rows) select.append(new Option(row.threshold.toFixed(1), String(row.threshold)));
  function update() {
    const r = rows.find(row => String(row.threshold) === select.value);
    byId("threshold-metrics").replaceChildren(...[["Accuracy", r.accuracy], ["Precision", r.precision], ["Recall", r.recall], ["False positive rate", r.false_positive_rate]].map(([label, value]) => {
      const box = document.createElement("div"); box.className = "metric";
      const strong = document.createElement("strong"); strong.textContent = number(value);
      box.append(strong, document.createTextNode(label)); return box;
    }));
    text("confusion", "TP " + r.tp + " · FP " + r.fp + " · TN " + r.tn + " · FN " + r.fn);
  }
  select.value = "0.5"; select.disabled = false; select.addEventListener("change", update); update();
}
function renderReliability(report) {
  text("reliability", "Weighted calibration error " + number(report.ece) + " · Brier loss " + number(report.brier));
  byId("bins").replaceChildren(...report.bins.map(bin => {
    const row = document.createElement("tr");
    for (const value of [bin.lower.toFixed(1) + "–" + bin.upper.toFixed(1), bin.count, number(bin.mean_score), number(bin.observed_rate)]) {
      const cell = document.createElement("td"); cell.textContent = value; row.append(cell);
    }
    return row;
  }));
}
async function start() {
  try {
    const data = await get("/api/summary");
    for (const [label, value] of [["Training rows", data.train_rows], ["Held-out rows", data.test_rows],
      ["Logistic ROC AUC", number(data.logistic.roc_auc)], ["Baseline ROC AUC", number(data.prevalence_baseline.roc_auc)]]) {
      const box = document.createElement("div"); box.className = "metric";
      const strong = document.createElement("strong"); strong.textContent = value;
      box.append(strong, document.createTextNode(label)); byId("metrics").append(box);
    }
    renderThresholds(data.thresholds); renderReliability(data.reliability);
    text("provenance", "Split seed " + data.split_seed + " · SHA-256 " + data.dataset_sha256);
    for (const id of data.record_ids) byId("record").append(new Option(id, id));
    byId("record").disabled = false; byId("record").addEventListener("change", showRecord);
    await showRecord();
  } catch (error) { text("status", error.message); }
}
start();
