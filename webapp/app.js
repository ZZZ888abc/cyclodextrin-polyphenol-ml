'use strict';
const $ = id => document.getElementById(id);
let token = '', chosenFile = null, jobId = null, busy = false, generation = 0;
const fmt = number => Number(number).toLocaleString('zh-CN', {maximumFractionDigits: 3});

function message(id, text, kind = '') {
  $(id).textContent = text;
  $(id).className = `message ${kind}`;
}
function lock(value) {
  busy = value;
  $('sdf-file').disabled = value || !token;
  $('browse').disabled = value || !token;
  $('example').disabled = value || !token;
  $('prepare').disabled = value || !chosenFile || !token;
  $('predict').disabled = value || !jobId || !token;
}
function steps(stage) {
  [1, 2, 3].forEach(n => {
    $(`step${n}`).className = n === stage ? 'current' : n < stage ? 'done' : '';
    $(`step${n}`).removeAttribute('aria-current');
    if (n === stage) $(`step${n}`).setAttribute('aria-current', 'step');
  });
}
function resetOutputs() {
  jobId = null;
  $('molecule').hidden = true;
  $('results').hidden = true;
  $('empty-result').hidden = false;
  $('download-csv').removeAttribute('href');
  $('download-bundle').removeAttribute('href');
  message('input-message', '');
  message('prediction-message', '');
  $('predict').textContent = '开始预测';
  steps(1);
}
function selectFile(file) {
  if (busy) return;
  generation++;
  chosenFile = null;
  resetOutputs();
  if (file) {
    if (!/\.sdf$/i.test(file.name)) message('input-message', '请选择 .sdf 格式的分子结构文件。', 'error');
    else if (file.size === 0 || file.size > 2 * 1024 * 1024) message('input-message', '文件不能为空，且不能超过 2 MB。', 'error');
    else chosenFile = file;
  }
  $('filename').textContent = chosenFile ? `${chosenFile.name} · ${fmt(chosenFile.size / 1024)} KB` : '尚未选择有效文件';
  lock(false);
}
async function request(url, options = {}) {
  const response = await fetch(url, options);
  let data;
  try { data = await response.json(); } catch { throw new Error('未收到有效响应，请确认启动窗口仍在运行。'); }
  if (!response.ok) throw new Error(data.error || '操作失败，请重试。');
  return data;
}
function addCell(row, text, tag = 'td') {
  const cell = document.createElement(tag); cell.textContent = text; row.appendChild(cell);
}
function showFeatures(data) {
  const tbody = $('feature-rows'); tbody.replaceChildren();
  let outside = 0;
  for (const f of data.feature_ranges) {
    const row = document.createElement('tr');
    if (!f.within_range) { row.className = 'outside'; outside++; }
    addCell(row, f.label); addCell(row, fmt(f.value)); addCell(row, `${fmt(f.training_min)} – ${fmt(f.training_max)}`);
    tbody.appendChild(row);
  }
  $('molecule').hidden = false;
  const structure = new Image(250, 190);
  structure.alt = '上传分子的二维结构';
  structure.src = `/api/download/${jobId}/molecule.svg`;
  $('molecule-image-slot').replaceChildren(structure);
  $('formula').textContent = data.formula || '—';
  $('identity').textContent = data.inchikey || data.guest_id;
  $('identity-note').textContent = data.known_identity?.matched ? `结构匹配：${data.known_identity.name || data.known_identity.training_guest_id}` : `结构编号：${data.guest_id}`;
  $('range-status').textContent = outside ? `${outside} 项数值超出训练范围，详见特征表。` : '8 项数值均在训练范围内。';
  $('range-status').className = `range-status${outside ? ' warning' : ''}`;
  steps(2);
}

$('sdf-file').addEventListener('change', event => selectFile(event.target.files[0]));
$('browse').addEventListener('click', () => $('sdf-file').click());
const drop = $('dropzone');
drop.addEventListener('dragover', event => { event.preventDefault(); if (!busy) drop.classList.add('dragging'); });
drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
drop.addEventListener('drop', event => {
  event.preventDefault(); drop.classList.remove('dragging');
  if (busy) return;
  if (event.dataTransfer.files.length !== 1) { resetOutputs(); chosenFile = null; $('sdf-file').value = ''; $('filename').textContent = '尚未选择有效文件'; message('input-message', '每次请选择一个 SDF 文件。', 'error'); lock(false); return; }
  $('sdf-file').value = ''; selectFile(event.dataTransfer.files[0]);
});
$('example').addEventListener('click', async () => {
  lock(true);
  try {
    const res = await fetch('/example.sdf');
    if (!res.ok) throw new Error('示例文件不存在，请检查提交包是否完整。');
    const file = new File([await res.arrayBuffer()], 'morin.sdf', {type:'chemical/x-mdl-sdfile'});
    lock(false); $('sdf-file').value = ''; selectFile(file);
  } catch (err) { message('input-message', err.message, 'error'); lock(false); }
});
$('prepare').addEventListener('click', async () => {
  if (!chosenFile || busy) return;
  resetOutputs(); lock(true); steps(2);
  $('prepare').textContent = '正在生成特征…';
  message('input-message', '正在解析结构、核对身份并计算描述符与分子指纹…');
  try {
    const data = await request(`/api/prepare?filename=${encodeURIComponent(chosenFile.name)}`, {method:'POST', headers:{'Content-Type':'application/octet-stream','X-Session-Token':token}, body:chosenFile});
    jobId = data.job_id; showFeatures(data);
    message('input-message', '特征已生成，可以开始预测。', 'success');
  } catch (err) { message('input-message', err.message, 'error'); steps(1); }
  finally { $('prepare').textContent = '重新生成特征'; lock(false); }
});
$('predict').addEventListener('click', async () => {
  if (!jobId || busy) return;
  lock(true); steps(3); $('predict').textContent = '正在预测…';
  message('prediction-message', '正在核验模型并计算三类原环糊精组合的分数…');
  $('results').hidden = true;
  try {
    const data = await request('/api/predict', {method:'POST', headers:{'Content-Type':'application/json','X-Session-Token':token}, body:JSON.stringify({job_id:jobId})});
    const tbody = $('result-rows'); tbody.replaceChildren();
    const names = {alpha:'α-CD',beta:'β-CD',gamma:'γ-CD'};
    for (const result of data.predictions) {
      const row = document.createElement('tr');
      addCell(row, result.rank_by_predicted_score);
      addCell(row, names[result.composition.split('-CD')[0]] || result.composition);
      addCell(row, Number(result.predicted_value).toFixed(3)); tbody.appendChild(row);
    }
    $('download-csv').href = `/api/download/${jobId}/predictions.csv`;
    $('download-bundle').href = `/api/download/${jobId}/bundle.zip`;
    $('empty-result').hidden = true; $('results').hidden = false;
    message('prediction-message', '预测完成 · 3 个组合，结果已保存。', 'success');
  } catch (err) { message('prediction-message', err.message, 'error'); }
  finally { $('predict').textContent = '重新预测'; lock(false); }
});
request('/api/info').then(data => {
  token = data.token; $('environment').textContent = '本机模型已就绪';
  $('model-version').textContent = `模型版本：${data.model_version} · RDKit ${data.rdkit_version}`; lock(false);
}).catch(err => { $('environment').textContent = '尚未连接模型'; message('input-message', `${err.message} 请使用 start_web.bat 启动，勿直接双击 HTML。`, 'error'); });
