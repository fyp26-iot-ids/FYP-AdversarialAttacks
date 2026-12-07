'use strict';

const $ = id => document.getElementById(id);
const MAX_FILE_SIZE = 64 * 1024 * 1024;
const PREVIEW_LIMIT = 100;
const PAGE_SIZE = 10;

const service = { local: false, ready: false, mlpReady: false, running: false, trainingReady: false };
const detectionState = { data: null, page: 1 };
const comparisonState = { data: null, rows: [], page: 1, request: 0, loading: false };
let polling = null;

const isFiniteNumber = value => typeof value === 'number' && Number.isFinite(value);
const numberValue = value => {
  if (isFiniteNumber(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const converted = Number(value);
    return Number.isFinite(converted) ? converted : null;
  }
  return null;
};
const booleanValue = value => {
  if (value === true || value === 1 || value === '1') return true;
  if (value === false || value === 0 || value === '0') return false;
  if (typeof value === 'string') {
    if (['true', 'yes', 'attack'].includes(value.toLowerCase())) return true;
    if (['false', 'no', 'normal', ''].includes(value.toLowerCase())) return false;
  }
  return Boolean(value);
};
const pick = (...values) => values.find(value => value !== undefined && value !== null);
const count = value => {
  const numeric = numberValue(value);
  return numeric === null ? '—' : Math.round(numeric).toLocaleString('en-US');
};
const percent = (value, digits = 1) => {
  const numeric = numberValue(value);
  return numeric === null ? '—' : `${(numeric * 100).toFixed(digits)}%`;
};
const precisePercent = value => percent(value, 3);
const formatAttackScore = value => {
  const numeric = numberValue(value);
  return numeric === null ? '—' : numeric.toFixed(6);
};
const clamp = (value, minimum, maximum) => Math.min(maximum, Math.max(minimum, value));
const element = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};
const formatBytes = bytes => {
  if (!Number.isFinite(bytes) || bytes < 0) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
};
const setStatus = (node, message, type = '') => {
  node.textContent = message;
  node.classList.remove('error', 'success');
  if (type) node.classList.add(type);
};
const setNotice = (message, type = 'info') => {
  const notice = $('notice');
  notice.className = `notice ${type}`;
  const text = notice.querySelector('span');
  text.textContent = message;
};
const validMatrix = value => (
  Array.isArray(value) && value.length === 2 && value.every(row => (
    Array.isArray(row) && row.length === 2 && row.every(cell => numberValue(cell) !== null)
  )) ? value.map(row => row.map(cell => Number(cell))) : null
);
const matrixTotal = matrix => matrix ? matrix.flat().reduce((sum, value) => sum + value, 0) : null;
const renderEmptyRow = (body, columns, message) => {
  const row = element('tr');
  const cell = element('td', 'table-empty-row', message);
  cell.colSpan = columns;
  row.appendChild(cell);
  body.appendChild(row);
};

function fileProblem(file) {
  if (!file) return 'No file selected.';
  if (!file.name.toLowerCase().endsWith('.csv')) return 'Select a CSV file.';
  if (file.size <= 0) return 'The selected CSV is empty.';
  if (file.size > MAX_FILE_SIZE) return 'The selected CSV exceeds 64 MiB.';
  return '';
}

function updateFileDisplay(inputId, infoId, dropzoneId) {
  const input = $(inputId);
  const file = input.files[0];
  const dropzone = $(dropzoneId);
  dropzone.classList.toggle('has-file', Boolean(file) && !fileProblem(file));
  $(infoId).textContent = file ? `${file.name} · ${formatBytes(file.size)}` : 'No file selected';
  updateButtons();
}

function updateButtons() {
  const traffic = $('traffic-file').files[0];
  const original = $('original-file').files[0];
  const adversarial = $('adversarial-file').files[0];
  const detectionModel = $('detect-model').value;
  const detectionReady = detectionModel === 'mlp' ? service.mlpReady : service.ready;
  const comparisonModel = $('comparison-model').value;
  const comparisonReady = comparisonModel === 'mlp' ? service.mlpReady : service.ready;
  $('analyze').disabled = !service.local || !detectionReady || service.running || Boolean(fileProblem(traffic));
  $('compare').disabled = !service.local || !comparisonReady || service.running || comparisonState.loading || Boolean(fileProblem(original)) || Boolean(fileProblem(adversarial));
  $('comparison-model').disabled = !service.local || comparisonState.loading;
  $('download').disabled = !detectionState.data;
  $('run').disabled = true;
  $('result-search').disabled = !detectionState.data;
  $('result-filter').disabled = !detectionState.data;
}

function bindDropzone(inputId, dropzoneId, infoId) {
  const input = $(inputId);
  const zone = $(dropzoneId);
  input.addEventListener('change', () => updateFileDisplay(inputId, infoId, dropzoneId));
  for (const eventName of ['dragenter', 'dragover']) {
    zone.addEventListener(eventName, event => {
      event.preventDefault();
      if (service.local && service.ready && !service.running) zone.classList.add('dragging');
    });
  }
  for (const eventName of ['dragleave', 'drop']) {
    zone.addEventListener(eventName, () => zone.classList.remove('dragging'));
  }
  zone.addEventListener('drop', event => {
    event.preventDefault();
    if (!service.local || !service.ready || service.running) return;
    const file = event.dataTransfer.files[0];
    if (!file) return;
    const transfer = new DataTransfer();
    transfer.items.add(file);
    input.files = transfer.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  });
}

function renderMatrix(container, matrix) {
  container.replaceChildren();
  if (!matrix) {
    container.appendChild(element('p', 'table-note', 'Confusion matrix unavailable.'));
    return;
  }
  const labels = ['True negative', 'False positive', 'False negative', 'True positive'];
  matrix.flat().forEach((value, index) => {
    const correct = index === 0 || index === 3;
    const cell = element('div', `matrix-cell ${correct ? 'correct' : 'error'}`);
    cell.append(element('strong', '', count(value)), element('span', '', labels[index]));
    container.appendChild(cell);
  });
}

async function refresh() {
  try {
    const response = await fetch('/api/status', { cache: 'no-store' });
    if (!response.ok) throw new Error('Status request failed.');
    const data = await response.json();
    service.local = true;
    service.running = Boolean(data.running);
    service.ready = Boolean(data.detector_ready);
    service.mlpReady = Boolean(data.detectors && data.detectors.mlp);
    service.trainingReady = data.training_ready === true;
    $('connection').className = 'connection-tag online';
    $('connection').innerHTML = '<span class="status-dot"></span>LOCAL SERVICE CONNECTED';
    if (service.ready) {
      setNotice(`LightGBM ready. MLP upload detection ${service.mlpReady ? 'ready' : 'unavailable'}. Verified saved experiments never start PGD when selected.`, 'success');
    } else {
      setNotice('Detector bundle not found. Prediction and comparison are unavailable until the verified detector.joblib is placed in model_results/Raw_DATASET/.', 'warning');
    }
    setStatus($('run-status'), 'Training is locked for this ToN_IoT presentation. Use the verified detector; no training process will start from this page.');
    $('logs').hidden = !data.log;
    $('logs').textContent = data.log || '';
    if (!experimentState.loaded && !experimentState.loading) loadExperimentCatalog();
    updateButtons();
    if (service.running) {
      clearTimeout(polling);
      polling = setTimeout(refresh, 3000);
    }
  } catch (error) {
    service.local = false;
    service.ready = false;
    service.mlpReady = false;
    service.running = false;
    $('connection').className = 'connection-tag offline';
    $('connection').innerHTML = '<span class="status-dot"></span>SERVICE OFFLINE';
    setNotice('The local Python detection service is offline. Start dashboard/server.py to enable prediction and comparison. Saved evaluation results remain separate from uploaded-file results.', 'error');
    handleExperimentOffline();
    updateButtons();
  }
}

function endpoint(row, ipKey, portKey) {
  const ip = pick(row[ipKey], '');
  const port = pick(row[portKey], '');
  const joined = [ip, port].filter(value => value !== '' && value !== undefined && value !== null).join(':');
  return joined || '?';
}

function detectionPreviewRows() {
  if (!detectionState.data || !Array.isArray(detectionState.data.rows)) return [];
  return detectionState.data.rows.slice(0, PREVIEW_LIMIT);
}

function filteredDetectionRows() {
  const query = $('result-search').value.trim().toLowerCase();
  const prediction = $('result-filter').value;
  return detectionPreviewRows().filter(row => {
    if (prediction !== 'all' && String(row.prediction) !== prediction) return false;
    if (!query) return true;
    const searchable = `${endpoint(row, 'src_ip', 'src_port')} ${endpoint(row, 'dst_ip', 'dst_port')} ${pick(row.row, '')}`.toLowerCase();
    return searchable.includes(query);
  });
}

function pageSlice(rows, requestedPage) {
  const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  const page = clamp(requestedPage, 1, pages);
  const start = (page - 1) * PAGE_SIZE;
  return { rows: rows.slice(start, start + PAGE_SIZE), page, pages, start };
}

function renderDetectionTable() {
  const result = detectionState.data;
  const body = $('result-rows');
  body.replaceChildren();
  if (!result) return;
  const filtered = filteredDetectionRows();
  const page = pageSlice(filtered, detectionState.page);
  detectionState.page = page.page;
  for (const row of page.rows) {
    const tableRow = element('tr');
    const values = [
      pick(row.row, '—'),
      endpoint(row, 'src_ip', 'src_port'),
      endpoint(row, 'dst_ip', 'dst_port'),
      pick(row.proto, '?'),
      pick(row.prediction, '?'),
      percent(row.attack_probability),
    ];
    values.forEach((value, index) => {
      const cell = element('td', index === 5 ? 'score-cell' : '', String(value));
      if (index === 4) cell.className = row.prediction === 'Attack' ? 'prediction-attack' : 'prediction-normal';
      if (index === 1 || index === 2) cell.title = String(value);
      tableRow.appendChild(cell);
    });
    body.appendChild(tableRow);
  }
  if (!page.rows.length) renderEmptyRow(body, 6, 'No preview rows match these filters.');
  const end = page.start + page.rows.length;
  $('result-page-info').textContent = filtered.length
    ? `Page ${page.page} of ${page.pages} · ${page.start + 1}–${end} of ${filtered.length} filtered preview rows`
    : `Page 1 of 1 · 0 preview rows`;
  $('result-prev').disabled = page.page <= 1;
  $('result-next').disabled = page.page >= page.pages;
}

function showResults(result) {
  detectionState.data = result;
  detectionState.page = 1;
  $('result-search').value = '';
  $('result-filter').value = 'all';
  $('total').textContent = count(result.total);
  $('attacks').textContent = count(result.attacks);
  $('normal').textContent = count(result.normal);
  $('rate').textContent = result.total ? percent(result.attacks / result.total) : '—';
  const previewCount = detectionPreviewRows().length;
  $('results-note').textContent = `${result.detector_name || modelName(result.model)} scored all ${count(result.total)} flows on the server. Only the first ${count(previewCount)} rows were returned; search and filters apply only to this preview. Attack threshold: 50%. Predictions are not accuracy metrics.`;
  $('results-empty').hidden = true;
  $('results-table-content').hidden = false;
  renderDetectionTable();
  updateButtons();
}

function metricValue(metrics, ...names) {
  return pick(...names.map(name => metrics ? metrics[name] : undefined));
}

function normalizeComparison(data) {
  const comparison = data.comparison && typeof data.comparison === 'object' ? data.comparison : {};
  const summary = data.summary && typeof data.summary === 'object' ? data.summary : comparison;
  const beforeContainer = pick(data.before, data.original, data.original_metrics, data.baseline, {});
  const afterContainer = pick(data.after, data.adversarial, data.adversarial_metrics, data.perturbed, {});
  const before = beforeContainer.metrics && typeof beforeContainer.metrics === 'object' ? beforeContainer.metrics : beforeContainer;
  const after = afterContainer.metrics && typeof afterContainer.metrics === 'object' ? afterContainer.metrics : afterContainer;
  const beforeMatrix = validMatrix(pick(beforeContainer.confusion_matrix, beforeContainer.matrix, before.confusion_matrix, data.before_confusion_matrix, data.original_confusion_matrix));
  const afterMatrix = validMatrix(pick(afterContainer.confusion_matrix, afterContainer.matrix, after.confusion_matrix, data.after_confusion_matrix, data.adversarial_confusion_matrix));
  const preview = Array.isArray(data.rows) ? data.rows
    : Array.isArray(data.preview) ? data.preview
      : Array.isArray(data.preview_rows) ? data.preview_rows
        : data.preview && Array.isArray(data.preview.rows) ? data.preview.rows : [];
  const beforeTP = beforeMatrix ? beforeMatrix[1][1] : numberValue(pick(before.true_positive, before.tp));
  const beforeFN = beforeMatrix ? beforeMatrix[1][0] : numberValue(pick(before.false_negative, before.fn));
  const beforeTN = beforeMatrix ? beforeMatrix[0][0] : numberValue(pick(before.true_negative, before.tn));
  const beforeFP = beforeMatrix ? beforeMatrix[0][1] : numberValue(pick(before.false_positive, before.fp));
  const attackCount = beforeTP !== null && beforeFN !== null ? beforeTP + beforeFN : null;
  const normalCount = beforeTN !== null && beforeFP !== null ? beforeTN + beforeFP : null;
  let scope = String(pick(data.scope, data.evaluation_scope, before.scope, summary.scope, '')).toLowerCase();
  if (!scope) {
    if (normalCount === 0 && attackCount > 0) scope = 'attack-only';
    else if (attackCount === 0 && normalCount > 0) scope = 'normal-only';
    else if (normalCount > 0 && attackCount > 0) scope = 'mixed';
    else scope = 'unknown';
  }
  const total = numberValue(pick(data.total, data.matched_rows, data.row_count, summary.total, before.total, before.rows, matrixTotal(beforeMatrix), preview.length));
  const beforeAttackRecall = numberValue(pick(
    metricValue(before, 'attack_recall', 'recall', 'tpr'),
    beforeTP !== null && attackCount ? beforeTP / attackCount : null,
  ));
  const afterAttackRecall = numberValue(pick(metricValue(after, 'attack_recall', 'recall', 'tpr'), null));
  const beforeNormalRecall = numberValue(metricValue(before, 'normal_recall', 'tnr', 'specificity'));
  const afterNormalRecall = numberValue(metricValue(after, 'normal_recall', 'tnr', 'specificity'));
  const evasionValue = pick(data.evasions, data.successful_evasions, data.evasion_successes, summary.evasions, summary.successful_evasions, data.evasion && data.evasion.count);
  let newDetectionValue = pick(data.new_detections, data.new_attack_detections, summary.new_detections, summary.new_attack_detections, data.new_detections_after_pgd);
  if (newDetectionValue === undefined && total !== null && preview.length === total) {
    newDetectionValue = preview.filter(row => Boolean(pick(row.new_detection, row.new_attack_detection, false))).length;
  }
  const newDetections = numberValue(newDetectionValue);
  let evasions = numberValue(evasionValue);
  if (evasions === null && beforeTP !== null && afterMatrix && newDetections !== null) {
    evasions = beforeTP + newDetections - afterMatrix[1][1];
  }
  let evasionRate = numberValue(pick(data.evasion_rate, data.successful_evasion_rate, summary.evasion_rate, data.evasion && data.evasion.rate));
  if (evasionRate === null && evasions !== null && beforeTP) evasionRate = evasions / beforeTP;
  const beforeAccuracy = numberValue(metricValue(before, 'accuracy'));
  const afterAccuracy = numberValue(metricValue(after, 'accuracy'));
  const model = data.model === 'mlp' ? 'mlp' : 'lightgbm';
  return {
    raw: data,
    model,
    detectorName: typeof data.detector_name === 'string' ? data.detector_name : modelName(model),
    before,
    after,
    beforeMatrix,
    afterMatrix,
    preview: preview.slice(0, PREVIEW_LIMIT),
    total,
    scope,
    attackCount,
    normalCount,
    beforeTP,
    afterTP: afterMatrix ? afterMatrix[1][1] : numberValue(pick(after.true_positive, after.tp)),
    beforeAttackRecall,
    afterAttackRecall,
    beforeNormalRecall,
    afterNormalRecall,
    beforeAccuracy,
    afterAccuracy,
    evasions,
    newDetections,
    evasionRate,
  };
}

function normalizeLabel(value) {
  if (value === 1 || value === '1' || String(value).toLowerCase() === 'attack') return 'Attack';
  if (value === 0 || value === '0' || String(value).toLowerCase() === 'normal') return 'Normal';
  return value === undefined || value === null ? '?' : String(value);
}

function normalizePrediction(value, score) {
  if (value === true || value === 1 || value === '1') return 'Attack';
  if (value === false || value === 0 || value === '0') return 'Normal';
  if (typeof value === 'string') {
    const normalized = value.toLowerCase();
    if (['attack', 'detected', 'yes', 'true'].includes(normalized)) return 'Attack';
    if (['normal', 'not detected', 'no', 'false'].includes(normalized)) return 'Normal';
  }
  const numericScore = numberValue(score);
  return numericScore === null ? '?' : numericScore >= 0.5 ? 'Attack' : 'Normal';
}

function normalizeComparisonRow(row, index) {
  const original = row.original && typeof row.original === 'object' ? row.original : {};
  const adversarial = row.adversarial && typeof row.adversarial === 'object' ? row.adversarial : {};
  const trueLabel = pick(row.true_label, row.label, row.actual_label, row.true_class);
  const beforeScore = pick(row.original_score, row.before_score, row.original_attack_probability, row.original_probability, row.before_probability, original.score, original.probability);
  const afterScore = pick(row.adversarial_score, row.after_score, row.adversarial_attack_probability, row.adversarial_probability, row.after_probability, adversarial.score, adversarial.probability);
  const beforeValue = pick(row.original_prediction, row.before_prediction, row.original_detected, row.before_detected, original.prediction, original.detected);
  const afterValue = pick(row.adversarial_prediction, row.after_prediction, row.adversarial_detected, row.after_detected, adversarial.prediction, adversarial.detected);
  const before = normalizePrediction(beforeValue, beforeScore);
  const after = normalizePrediction(afterValue, afterScore);
  const label = normalizeLabel(trueLabel);
  const computedEvasion = label === 'Attack' && before === 'Attack' && after === 'Normal';
  const computedNew = label === 'Attack' && before === 'Normal' && after === 'Attack';
  return {
    sample: pick(row.sample_id, row.sample, row.row, row.id, index),
    label,
    before,
    after,
    beforeScore: numberValue(beforeScore),
    afterScore: numberValue(afterScore),
    evasion: booleanValue(pick(row.evasion, row.evasion_success, row.successful_evasion, computedEvasion)),
    newDetection: booleanValue(pick(row.new_detection, row.new_attack_detection, computedNew)),
  };
}

function primaryResult(result, side) {
  const prefix = side === 'before' ? 'before' : 'after';
  const mixed = result.scope.includes('mixed');
  if (mixed) {
    return { label: `${side === 'before' ? 'Before' : 'After'} PGD accuracy`, value: result[`${prefix}Accuracy`] };
  }
  if (result.scope.includes('normal')) {
    return { label: `${side === 'before' ? 'Before' : 'After'} PGD normal recall`, value: result[`${prefix}NormalRecall`] };
  }
  return { label: `${side === 'before' ? 'Before' : 'After'} PGD attack recall`, value: result[`${prefix}AttackRecall`] };
}

function renderMetricList(container, metrics, attackRecall, normalRecall) {
  const rows = [
    ['Accuracy', metricValue(metrics, 'accuracy')],
    ['Balanced accuracy', metricValue(metrics, 'balanced_accuracy')],
    ['Precision', metricValue(metrics, 'precision')],
    ['Attack recall', attackRecall],
    ['Normal recall', normalRecall],
    ['F1 score', metricValue(metrics, 'f1')],
    ['Macro F1', metricValue(metrics, 'macro_f1')],
  ];
  container.replaceChildren();
  for (const [name, value] of rows) {
    const numeric = numberValue(value);
    const row = element('div', 'metric-list-row');
    row.appendChild(element('span', '', name));
    row.appendChild(element('strong', numeric === null ? 'unavailable' : '', numeric === null ? 'Not applicable' : precisePercent(numeric)));
    container.appendChild(row);
  }
}

function scopeName(scope) {
  if (scope.includes('mixed')) return 'Mixed normal-and-attack sample';
  if (scope.includes('normal')) return 'Normal-only sample';
  if (scope.includes('attack')) return 'Attack-only sample';
  return 'Matched sample';
}

function filteredComparisonRows() {
  const query = $('comparison-search').value.trim().toLowerCase();
  const filter = $('comparison-filter').value;
  return comparisonState.rows.filter(row => {
    if (filter === 'evasion' && !row.evasion) return false;
    if (filter === 'detected' && row.after !== 'Attack') return false;
    if (filter === 'new' && !row.newDetection) return false;
    return !query || String(row.sample).toLowerCase().includes(query);
  });
}

function renderComparisonTable() {
  const body = $('comparison-rows');
  body.replaceChildren();
  const filtered = filteredComparisonRows();
  const page = pageSlice(filtered, comparisonState.page);
  comparisonState.page = page.page;
  for (const row of page.rows) {
    const tableRow = element('tr');
    const values = [row.sample, row.label, row.before, formatAttackScore(row.beforeScore), row.after, formatAttackScore(row.afterScore), row.evasion ? 'Yes' : 'No'];
    values.forEach((value, index) => {
      let className = '';
      if (index === 2) className = row.before === 'Attack' ? 'prediction-attack' : 'prediction-normal';
      if (index === 4) className = row.after === 'Attack' ? 'prediction-attack' : 'prediction-normal';
      if (index === 6) className = row.evasion ? 'evasion-yes' : 'evasion-no';
      if (index === 3 || index === 5) className = 'score-cell';
      const cell = element('td', className, String(value));
      if (index === 0) cell.title = String(value);
      tableRow.appendChild(cell);
    });
    body.appendChild(tableRow);
  }
  if (!page.rows.length) renderEmptyRow(body, 7, 'No preview rows match these filters.');
  const end = page.start + page.rows.length;
  $('comparison-page-info').textContent = filtered.length
    ? `Page ${page.page} of ${page.pages} · ${page.start + 1}–${end} of ${filtered.length} filtered preview rows`
    : 'Page 1 of 1 · 0 preview rows';
  $('comparison-prev').disabled = page.page <= 1;
  $('comparison-next').disabled = page.page >= page.pages;
}

function clearComparisonResults() {
  comparisonState.data = null;
  comparisonState.rows = [];
  comparisonState.page = 1;
  $('comparison-results').hidden = true;
  $('comparison-empty').hidden = false;
  $('comparison-rows').replaceChildren();
}

function showComparison(rawData) {
  const result = normalizeComparison(rawData);
  comparisonState.data = result;
  comparisonState.rows = result.preview.map(normalizeComparisonRow);
  comparisonState.page = 1;
  $('comparison-search').value = '';
  $('comparison-filter').value = 'all';
  const beforePrimary = primaryResult(result, 'before');
  const afterPrimary = primaryResult(result, 'after');
  $('before-primary-label').textContent = beforePrimary.label;
  $('after-primary-label').textContent = afterPrimary.label;
  $('before-primary').textContent = precisePercent(beforePrimary.value);
  $('after-primary').textContent = precisePercent(afterPrimary.value);
  const mixedScope = result.scope.includes('mixed');
  const attackOnlyScope = !mixedScope && result.scope.includes('attack');
  const normalOnlyScope = !mixedScope && result.scope.includes('normal');
  if (attackOnlyScope && result.attackCount !== null) {
    $('before-primary-note').textContent = `${count(result.beforeTP)} of ${count(result.attackCount)} true attacks detected`;
    $('after-primary-note').textContent = `${count(result.afterTP)} of ${count(result.attackCount)} true attacks still detected`;
  } else {
    $('before-primary-note').textContent = 'Calculated from all matched labelled rows';
    $('after-primary-note').textContent = 'Calculated from the same matched labelled rows';
  }
  $('evasion-total').textContent = count(result.evasions);
  $('evasion-percent').textContent = precisePercent(result.evasionRate);
  $('comparison-scope').textContent = scopeName(result.scope);
  $('comparison-result-title').textContent = `${result.detectorName} PGD comparison results`;
  const evasionSentence = `${count(result.evasions)} of ${count(result.beforeTP)} attacks detected before PGD became predicted normal. New attack detections after PGD: ${count(result.newDetections)}.`;
  const limitation = attackOnlyScope
    ? ' This attack-only sample does not measure general accuracy, balanced accuracy, or normal recall.'
    : normalOnlyScope
      ? ' This normal-only sample does not measure attack recall or evasion.'
      : ' General metrics use the matched labelled rows; evasion rate still uses only attacks detected before PGD.';
  $('comparison-note').textContent = `${evasionSentence}${limitation} Detector: ${result.detectorName}. The uploaded pair does not independently verify its attack epsilon.`;
  renderMatrix($('before-matrix'), result.beforeMatrix);
  renderMatrix($('after-matrix'), result.afterMatrix);
  renderMetricList($('before-metrics'), result.before, result.beforeAttackRecall, result.beforeNormalRecall);
  renderMetricList($('after-metrics'), result.after, result.afterAttackRecall, result.afterNormalRecall);
  $('comparison-table-note').textContent = `All ${count(result.total)} matched flows were evaluated on the server. Only the first ${count(result.preview.length)} rows were returned; search and filters apply only to this preview.`;
  $('comparison-empty').hidden = true;
  $('comparison-results').hidden = false;
  renderComparisonTable();
  setStatus($('compare-status'), `${result.detectorName} comparison complete: ${count(result.total)} matched flows evaluated.`, 'success');
}

async function responseJson(response) {
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error(`The server returned an unreadable response (HTTP ${response.status}).`);
  }
  if (!response.ok) throw new Error(data.error || `Request failed (HTTP ${response.status}).`);
  return data;
}

$('detect-form').addEventListener('submit', async event => {
  event.preventDefault();
  const file = $('traffic-file').files[0];
  const problem = fileProblem(file);
  if (problem) {
    setStatus($('detect-status'), problem, 'error');
    return;
  }
  const selectedModel = $('detect-model').value;
  const selectedReady = selectedModel === 'mlp' ? service.mlpReady : service.ready;
  if (!service.local || !selectedReady || service.running) return;
  $('analyze').disabled = true;
  setStatus($('detect-status'), `Analyzing ${file.name} with ${modelName(selectedModel)}. All rows are being scored on the local server…`);
  try {
    const response = await fetch(`/api/detect?model=${encodeURIComponent(selectedModel)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'text/csv' },
      body: file,
    });
    const data = await responseJson(response);
    showResults(data);
    setStatus($('detect-status'), `${modelName(selectedModel)} analysis complete: ${count(data.total)} flows processed.`, 'success');
  } catch (error) {
    setStatus($('detect-status'), error.message, 'error');
  } finally {
    updateButtons();
  }
});

$('compare-form').addEventListener('submit', async event => {
  event.preventDefault();
  const original = $('original-file').files[0];
  const adversarial = $('adversarial-file').files[0];
  const selectedModel = $('comparison-model').value;
  const problem = fileProblem(original) || fileProblem(adversarial);
  if (problem) {
    setStatus($('compare-status'), problem, 'error');
    return;
  }
  const selectedReady = selectedModel === 'mlp' ? service.mlpReady : service.ready;
  if (!service.local || !selectedReady || service.running || comparisonState.loading) return;
  const request = ++comparisonState.request;
  comparisonState.loading = true;
  clearComparisonResults();
  const form = new FormData();
  form.append('original', original);
  form.append('adversarial', adversarial);
  setStatus($('compare-status'), `Validating and evaluating the matched pair with ${modelName(selectedModel)}. Larger files can take a little while…`);
  updateButtons();
  try {
    const response = await fetch(`/api/compare?model=${encodeURIComponent(selectedModel)}`, { method: 'POST', body: form });
    const data = await responseJson(response);
    if (data.model !== selectedModel) throw new Error('The server returned results for a different detector.');
    if (request !== comparisonState.request) return;
    showComparison(data);
  } catch (error) {
    if (request === comparisonState.request) setStatus($('compare-status'), error.message, 'error');
  } finally {
    if (request === comparisonState.request) {
      comparisonState.loading = false;
      updateButtons();
    }
  }
});

$('comparison-model').addEventListener('change', () => {
  comparisonState.request += 1;
  clearComparisonResults();
  const selectedModel = $('comparison-model').value;
  setStatus($('compare-status'), `${modelName(selectedModel)} selected. Previous custom results cleared; choose one matched CSV pair.`);
  updateButtons();
});

$('traffic-file').addEventListener('change', () => {
  const file = $('traffic-file').files[0];
  const problem = file ? fileProblem(file) : '';
  setStatus($('detect-status'), problem || (file ? `Ready to analyze ${file.name}.` : 'Select a CSV file to begin.'), problem ? 'error' : '');
});
for (const inputId of ['original-file', 'adversarial-file']) {
  $(inputId).addEventListener('change', () => {
    const original = $('original-file').files[0];
    const adversarial = $('adversarial-file').files[0];
    const problem = (original && fileProblem(original)) || (adversarial && fileProblem(adversarial));
    setStatus($('compare-status'), problem || (original && adversarial ? 'Both files selected. Ready to compare.' : 'Select both matched CSV files.'), problem ? 'error' : '');
  });
}

bindDropzone('traffic-file', 'traffic-dropzone', 'traffic-file-info');
bindDropzone('original-file', 'original-dropzone', 'original-file-info');
bindDropzone('adversarial-file', 'adversarial-dropzone', 'adversarial-file-info');

$('result-search').addEventListener('input', () => { detectionState.page = 1; renderDetectionTable(); });
$('result-filter').addEventListener('change', () => { detectionState.page = 1; renderDetectionTable(); });
$('result-prev').addEventListener('click', () => { detectionState.page -= 1; renderDetectionTable(); });
$('result-next').addEventListener('click', () => { detectionState.page += 1; renderDetectionTable(); });
$('comparison-search').addEventListener('input', () => { comparisonState.page = 1; renderComparisonTable(); });
$('comparison-filter').addEventListener('change', () => { comparisonState.page = 1; renderComparisonTable(); });
$('comparison-prev').addEventListener('click', () => { comparisonState.page -= 1; renderComparisonTable(); });
$('comparison-next').addEventListener('click', () => { comparisonState.page += 1; renderComparisonTable(); });

$('download').addEventListener('click', () => {
  const result = detectionState.data;
  if (!result) return;
  const identifierColumns = Array.isArray(result.columns) ? result.columns : [];
  const columns = ['row', ...identifierColumns, 'prediction', 'attack_probability'];
  const quote = value => {
    let text = String(value ?? '');
    if (/^[\s]*[=+@\-\t\r]/.test(text)) text = `'${text}`;
    return `"${text.replaceAll('"', '""')}"`;
  };
  const rows = detectionPreviewRows();
  const csv = [columns.map(quote).join(','), ...rows.map(row => columns.map(key => quote(row[key])).join(','))].join('\r\n');
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = `traffic-predictions-${result.model || 'lightgbm'}-preview.csv`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});


const experimentState = {
  catalog: [], loaded: false, loading: false, request: 0, displayed: [],
};
const chartColors = { lightgbm: '#0064e6', mlp: '#16865c' };

function modelName(target) {
  return target === 'mlp' ? 'MLP' : 'LightGBM';
}

function experimentName(experiment) {
  return experiment === 'mixed_100k'
    ? 'Mixed 100,000-row sample'
    : 'Fresh shared 1,000-row attack sample';
}

function clearDetectionResults() {
  detectionState.data = null;
  detectionState.page = 1;
  for (const id of ['total', 'attacks', 'normal', 'rate']) $(id).textContent = '—';
  $('result-rows').replaceChildren();
  $('results-empty').hidden = false;
  $('results-table-content').hidden = true;
  $('results-note').textContent = 'Run an analysis to see predictions. Predictions are not confirmed incidents.';
  updateButtons();
}

function setExperimentControls(disabled) {
  for (const id of ['experiment-model', 'experiment-kind', 'experiment-epsilon']) {
    $(id).disabled = disabled;
  }
}

function showExperimentEmpty(title, message) {
  $('experiment-results').hidden = true;
  $('experiment-empty').hidden = false;
  const empty = $('experiment-empty');
  empty.querySelector('strong').textContent = title;
  empty.querySelector('span').textContent = message;
  $('experiment-download').disabled = true;
}

function populateExperimentEpsilons() {
  const experiment = $('experiment-kind').value;
  const select = $('experiment-epsilon');
  const previous = select.value;
  const epsilons = [...new Set(experimentState.catalog
    .filter(item => item.experiment === experiment)
    .map(item => Number(item.epsilon)))].sort((a, b) => a - b);
  select.replaceChildren();
  for (const epsilon of epsilons) {
    const option = document.createElement('option');
    option.value = epsilon.toFixed(2);
    option.textContent = `ε ${epsilon.toFixed(2)}`;
    select.appendChild(option);
  }
  if (epsilons.some(value => value.toFixed(2) === previous)) select.value = previous;
  else if (epsilons.includes(0.50)) select.value = '0.50';
  else if (epsilons.length) select.value = epsilons[0].toFixed(2);
}

async function loadExperimentCatalog() {
  if (experimentState.loading || experimentState.loaded) return;
  experimentState.loading = true;
  setExperimentControls(true);
  try {
    const response = await fetch('/api/experiments', { cache: 'no-store' });
    const data = await responseJson(response);
    if (!data.ready || !Array.isArray(data.experiments) || !data.experiments.length) {
      throw new Error('No independently verified saved experiments are available.');
    }
    experimentState.catalog = data.experiments;
    experimentState.loaded = true;
    populateExperimentEpsilons();
    setExperimentControls(false);
    await loadExperimentSelection();
  } catch (error) {
    experimentState.catalog = [];
    experimentState.loaded = false;
    setExperimentControls(true);
    setStatus($('experiment-status'), error.message, 'error');
    showExperimentEmpty('Saved experiments unavailable', error.message);
  } finally {
    experimentState.loading = false;
  }
}

function handleExperimentOffline() {
  experimentState.request += 1;
  experimentState.catalog = [];
  experimentState.loaded = false;
  experimentState.loading = false;
  experimentState.displayed = [];
  setExperimentControls(true);
  setStatus($('experiment-status'), 'The local server is offline.', 'error');
  showExperimentEmpty('Local server offline', 'Start dashboard/server.py to load verified saved results.');
}

async function loadExperimentSelection() {
  if (!experimentState.loaded) return;
  const request = ++experimentState.request;
  const experiment = $('experiment-kind').value;
  const modelView = $('experiment-model').value;
  const epsilon = $('experiment-epsilon').value;
  const targets = modelView === 'compare' ? ['lightgbm', 'mlp'] : [modelView];
  experimentState.displayed = [];
  $('experiment-results').classList.add('refreshing');
  $('experiment-download').disabled = true;
  setStatus($('experiment-status'), 'Loading the selected saved result. No PGD is running.');
  try {
    const details = await Promise.all(targets.map(async target => {
      const query = new URLSearchParams({ experiment, target, epsilon });
      const response = await fetch(`/api/experiment?${query}`, { cache: 'no-store' });
      const detail = await responseJson(response);
      const expectedKey = `${experiment}:${target}:${epsilon}`;
      if (detail.key !== expectedKey) throw new Error('The server returned a different experiment selection.');
      return detail;
    }));
    if (request !== experimentState.request) return;
    experimentState.displayed = details;
    renderExperimentSelection(details, modelView);
    $('experiment-results').hidden = false;
    $('experiment-empty').hidden = true;
    $('experiment-download').disabled = false;
    setStatus(
      $('experiment-status'),
      `Loaded ${details.length} verified result${details.length === 1 ? '' : 's'} at epsilon ${Number(epsilon).toFixed(2)}.`,
      'success',
    );
  } catch (error) {
    if (request !== experimentState.request) return;
    experimentState.displayed = [];
    showExperimentEmpty('Could not load this selection', error.message);
    setStatus($('experiment-status'), error.message, 'error');
  } finally {
    if (request === experimentState.request) {
      $('experiment-results').classList.remove('refreshing');
    }
  }
}

function renderDataTable(container, columns, rows) {
  const table = document.createElement('table');
  const head = document.createElement('thead');
  const headerRow = document.createElement('tr');
  for (const column of columns) headerRow.appendChild(element('th', '', column.label));
  head.appendChild(headerRow);
  const body = document.createElement('tbody');
  for (const item of rows) {
    const row = document.createElement('tr');
    for (const column of columns) {
      const raw = typeof column.value === 'function' ? column.value(item) : item[column.value];
      const text = column.format ? column.format(raw, item) : String(raw ?? '—');
      row.appendChild(element('td', '', text));
    }
    body.appendChild(row);
  }
  if (!rows.length) {
    const row = document.createElement('tr');
    const cell = element('td', 'table-empty-row', 'No rows available.');
    cell.colSpan = columns.length;
    row.appendChild(cell);
    body.appendChild(row);
  }
  table.append(head, body);
  container.replaceChildren(table);
}

function svgNode(tag, attributes = {}, text = null) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
  if (text !== null) node.textContent = text;
  return node;
}

function chartLegend(series) {
  const legend = element('div', 'chart-legend');
  for (const item of series) {
    const label = element('span');
    const swatch = element('i');
    swatch.style.background = item.color;
    label.append(swatch, document.createTextNode(item.name));
    legend.appendChild(label);
  }
  return legend;
}

function renderLineChart(container, series, options = {}) {
  container.replaceChildren();
  const width = 640, height = 250;
  const margin = { left: 58, right: 18, top: 18, bottom: 48 };
  const allPoints = series.flatMap(item => item.points);
  if (!allPoints.length) {
    container.appendChild(element('div', 'chart-unavailable', options.empty || 'No chart data available.'));
    return;
  }
  const xValues = [...new Set(allPoints.map(point => Number(point.x)))].sort((a, b) => a - b);
  let xMinimum = numberValue(options.xMinimum);
  let xMaximum = numberValue(options.xMaximum);
  if (xMinimum === null) xMinimum = Math.min(...xValues);
  if (xMaximum === null) xMaximum = Math.max(...xValues);
  if (xMinimum === xMaximum) { xMinimum -= 0.5; xMaximum += 0.5; }
  const yMinimum = 0, yMaximum = 1;
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const x = value => margin.left + (Number(value) - xMinimum) / (xMaximum - xMinimum) * plotWidth;
  const y = value => margin.top + (1 - Number(value)) * plotHeight;
  const svg = svgNode('svg', {
    class: 'chart', viewBox: `0 0 ${width} ${height}`, role: 'img',
    'aria-label': options.label || 'Line chart',
  });
  for (let tick = 0; tick <= 4; tick += 1) {
    const value = tick / 4;
    const yPosition = y(value);
    svg.appendChild(svgNode('line', { x1: margin.left, x2: width - margin.right, y1: yPosition, y2: yPosition, class: 'grid-line' }));
    svg.appendChild(svgNode('text', { x: margin.left - 9, y: yPosition + 4, 'text-anchor': 'end' }, `${value * 100}%`));
  }
  svg.appendChild(svgNode('line', { x1: margin.left, x2: margin.left, y1: margin.top, y2: height - margin.bottom, class: 'axis' }));
  svg.appendChild(svgNode('line', { x1: margin.left, x2: width - margin.right, y1: height - margin.bottom, y2: height - margin.bottom, class: 'axis' }));
  let tickValues = xValues;
  if (tickValues.length > 7) {
    tickValues = [...new Set([0, 5, 10, 15, 20].filter(value => value >= xMinimum && value <= xMaximum))];
  }
  for (const value of tickValues) {
    const label = options.xFormat ? options.xFormat(value) : String(value);
    svg.appendChild(svgNode('text', { x: x(value), y: height - 24, 'text-anchor': 'middle' }, label));
  }
  svg.appendChild(svgNode('text', { x: margin.left + plotWidth / 2, y: height - 5, 'text-anchor': 'middle' }, options.xTitle || ''));
  for (const item of series) {
    const points = item.points.map(point => `${x(point.x)},${y(point.y)}`).join(' ');
    svg.appendChild(svgNode('polyline', { points, class: 'series-line', stroke: item.color }));
    for (const point of item.points) {
      const circle = svgNode('circle', { cx: x(point.x), cy: y(point.y), r: 4, fill: item.color, class: 'series-point' });
      circle.appendChild(svgNode('title', {}, `${item.name}: x=${point.x}, y=${precisePercent(point.y)}`));
      svg.appendChild(circle);
    }
  }
  container.append(chartLegend(series), svg);
}

function renderMixedMetrics(container, metrics) {
  const rows = [
    ['Accuracy', metrics.accuracy],
    ['Balanced accuracy', metrics.balanced_accuracy],
    ['Normal precision', metrics.normal_precision],
    ['Normal recall', metrics.normal_recall],
    ['Normal F1', metrics.normal_f1],
    ['Attack precision', metrics.attack_precision],
    ['Attack recall', metrics.attack_recall],
    ['Attack F1', metrics.attack_f1],
    ['Macro F1', metrics.macro_f1],
    ['ROC-AUC', metrics.roc_auc],
    ['PR-AUC', metrics.pr_auc],
    ['False positive rate', metrics.false_positive_rate],
    ['False negative rate', metrics.false_negative_rate],
  ];
  renderDataTable(container, [
    { label: 'Metric', value: 'name' },
    { label: 'Value', value: 'value', format: value => precisePercent(value) },
  ], rows.map(([name, value]) => ({ name, value })));
}

function renderGeneralResults(container, detail) {
  container.replaceChildren();
  if (detail.scope !== 'mixed') {
    const note = element('p', 'scope-limitation');
    note.textContent = 'This attack-only sample supports candidate attack recall, evasion, and TP/FN analysis. General accuracy, balanced accuracy, normal recall, FPR, ROC-AUC, and PR-AUC are not applicable.';
    container.appendChild(note);
    return;
  }
  const pair = element('div', 'evaluation-pair');
  for (const side of ['before', 'after']) {
    const metrics = detail[`mixed_metrics_${side}`];
    const panel = element('article', 'panel');
    const heading = element('div', 'evaluation-title');
    const headingText = element('div');
    headingText.append(
      element('span', 'eyebrow', side === 'before' ? 'ORIGINAL FLOWS' : 'RECONSTRUCTED RAW FLOWS'),
      element('h3', '', side === 'before' ? 'Before PGD' : 'After PGD'),
    );
    heading.append(headingText, element('span', 'state-label', side === 'before' ? 'Baseline' : `ε ${detail.epsilon.toFixed(2)}`));
    const matrix = element('div', 'matrix');
    renderMatrix(matrix, validMatrix(metrics.confusion_matrix));
    const metricTable = element('div', 'metric-list');
    renderMixedMetrics(metricTable, metrics);
    panel.append(heading, matrix, metricTable);
    pair.appendChild(panel);
  }
  container.appendChild(pair);
}

function renderModelExperiment(detail) {
  const attack = detail.attack_results;
  const result = element('article', 'model-result');
  result.innerHTML = `
    <div class="model-result-header"><div><span class="eyebrow">VERIFIED SAVED RESULT</span><h3 data-role="model-title"></h3><p data-role="guide"></p></div></div>
    <p class="scope-limitation" data-role="scope-note"></p>
    <div class="general-results" data-role="general"></div>
    <div class="evaluation-pair" data-role="curves" hidden></div>
    <details class="limitations"><summary>Experiment limitations</summary><ul data-role="limitations"></ul></details>
  `;
  result.querySelector('[data-role="model-title"]').textContent = `${modelName(detail.target)} · ε ${detail.epsilon.toFixed(2)}`;
  const guide = detail.gradient_guide || (detail.target === 'mlp' ? 'Direct white-box MLP' : 'Separate surrogate-guided transfer PGD');
  result.querySelector('[data-role="guide"]').textContent = `${experimentName(detail.experiment)}. Gradient guide: ${guide}.`;
  result.querySelector('[data-role="scope-note"]').textContent = detail.scope === 'mixed'
    ? `All ${count(detail.rows)} rows contain both normal and attack traffic: ${count(detail.normal_rows)} normal and ${count(detail.attack_rows)} attack. General metrics describe this 100,000-row sample, not the complete held-out test set. Evasion uses only this model's ${count(attack.candidate_attacks)} original true-positive attacks.`
    : `All ${count(detail.rows)} rows are selected attacks originally detected by both models. The shared comparison uses the same rows and configuration, but it does not establish a universal robustness ranking. New detections: ${count(attack.new_detections)}.`;
  renderGeneralResults(result.querySelector('[data-role="general"]'), detail);

  const curveContainer = result.querySelector('[data-role="curves"]');
  if (detail.curves.available) {
    curveContainer.hidden = false;
    const chartDefinitions = [
      { key: 'roc', title: 'ROC curves', xTitle: 'False positive rate', beforeAuc: detail.mixed_metrics_before.roc_auc, afterAuc: detail.mixed_metrics_after.roc_auc },
      { key: 'pr', title: 'Precision-recall curves', xTitle: 'Attack recall', beforeAuc: detail.mixed_metrics_before.pr_auc, afterAuc: detail.mixed_metrics_after.pr_auc },
    ];
    for (const definition of chartDefinitions) {
      const panel = element('article', 'panel');
      const heading = element('div', 'panel-heading simple');
      const text = element('div');
      text.append(element('span', 'eyebrow', 'MIXED SAMPLE ONLY'), element('h3', '', definition.title));
      heading.appendChild(text);
      const chart = element('div', 'chart-container');
      panel.append(heading, chart);
      curveContainer.appendChild(panel);
      renderLineChart(chart, [
        { name: `Before · AUC ${precisePercent(definition.beforeAuc)}`, color: '#0064e6', points: detail.curves.before[definition.key] },
        { name: `After · AUC ${precisePercent(definition.afterAuc)}`, color: '#c74848', points: detail.curves.after[definition.key] },
      ], {
        xMinimum: 0, xMaximum: 1, xTitle: definition.xTitle,
        xFormat: value => Number(value).toFixed(2), label: `${definition.title} before and after PGD`,
      });
    }
  }

  const limitations = result.querySelector('[data-role="limitations"]');
  for (const limitation of detail.limitations) limitations.appendChild(element('li', '', limitation));
  return result;
}

function renderExperimentSelection(details, modelView) {
  const first = details[0];
  $('experiment-result-title').textContent = modelView === 'compare'
    ? `Compare Models · ${experimentName(first.experiment)} · ε ${first.epsilon.toFixed(2)}`
    : `${modelName(first.target)} · ${experimentName(first.experiment)}`;
  $('experiment-scope').textContent = first.scope === 'mixed' ? 'Mixed sample metrics' : 'Attack-only metrics';
  const trendSeries = details.map(detail => {
    const points = experimentState.catalog
      .filter(item => item.experiment === first.experiment && item.target === detail.target)
      .sort((a, b) => a.epsilon - b.epsilon)
      .map(item => ({ x: item.epsilon, y: item.candidate_evasion_rate }));
    return { name: modelName(detail.target), color: chartColors[detail.target], points };
  });
  renderLineChart($('epsilon-chart'), trendSeries, {
    xMinimum: 0, xMaximum: 0.5, xTitle: 'Epsilon in prepared units',
    xFormat: value => Number(value).toFixed(2), label: 'Candidate evasion rate at each independently saved epsilon',
  });
  const trendRows = [];
  for (const detail of details) {
    const rows = experimentState.catalog
      .filter(item => item.experiment === first.experiment && item.target === detail.target)
      .sort((a, b) => a.epsilon - b.epsilon);
    for (const row of rows) trendRows.push({ ...row, model: modelName(row.target) });
  }
  renderDataTable($('epsilon-table'), [
    { label: 'Model', value: 'model' },
    { label: 'Epsilon', value: 'epsilon', format: value => Number(value).toFixed(2) },
    { label: 'Evasions', value: 'evasions', format: count },
    { label: 'Candidates', value: 'candidate_attacks', format: count },
    { label: 'Evasion rate', value: 'candidate_evasion_rate', format: precisePercent },
    { label: 'Accuracy after', value: 'accuracy_after', format: value => value === null ? 'Not applicable' : precisePercent(value) },
    { label: 'Violations', value: 'constraint_violations', format: count },
  ], trendRows);
  const modelContainer = $('experiment-models');
  modelContainer.replaceChildren();
  for (const detail of details) modelContainer.appendChild(renderModelExperiment(detail));
}

$('experiment-model').addEventListener('change', loadExperimentSelection);
$('experiment-kind').addEventListener('change', () => {
  populateExperimentEpsilons();
  loadExperimentSelection();
});
$('experiment-epsilon').addEventListener('change', loadExperimentSelection);

$('detect-model').addEventListener('change', () => {
  const target = $('detect-model').value;
  $('detector-scope').textContent = modelName(target);
  clearDetectionResults();
  setStatus($('detect-status'), `${modelName(target)} selected. Existing upload results were cleared. Select or analyze a CSV.`);
});

$('experiment-download').addEventListener('click', () => {
  if (!experimentState.displayed.length) return;
  const payload = {
    description: 'Verified aggregated GuardBreaker experiment results displayed in the dashboard.',
    selection: {
      experiment: $('experiment-kind').value,
      model_view: $('experiment-model').value,
      epsilon: $('experiment-epsilon').value,
    },
    experiments: experimentState.displayed,
  };
  const url = URL.createObjectURL(new Blob(
    [JSON.stringify(payload, null, 2)], { type: 'application/json;charset=utf-8' },
  ));
  const link = document.createElement('a');
  link.href = url;
  link.download = `guardbreaker-${$('experiment-kind').value}-${$('experiment-model').value}-eps-${$('experiment-epsilon').value.replace('.', 'p')}.json`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

const observedSections = [...document.querySelectorAll('.section-block[id]')];
const navigationLinks = [...document.querySelectorAll('.nav')];
if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver(entries => {
    const visible = entries.filter(entry => entry.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
    if (!visible) return;
    for (const link of navigationLinks) {
      link.classList.toggle('active', link.getAttribute('href') === `#${visible.target.id}`);
    }
  }, { rootMargin: '-12% 0px -60% 0px', threshold: [0, 0.1, 0.25] });
  observedSections.forEach(section => observer.observe(section));
}

updateButtons();
refresh();
