/* CerebroAI — App Logic */

const APP = {
  currentView: 'upload',
  mriFile: null,
  classificationMode: 'binary',
  patientInfo: { id: '', age: '', sex: 'Unspecified' },
  lastResult: null,
};

/* === NAVIGATION === */
function navigateTo(view) {
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.getElementById('view-' + view)?.classList.add('active');
  document.querySelectorAll('.nav-links a').forEach(a => {
    a.classList.toggle('active', a.dataset.view === view);
  });
  APP.currentView = view;
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

/* === UPLOAD HANDLING === */
function initUpload() {
  const fileInput = document.getElementById('mri-file-input');
  fileInput.addEventListener('change', e => { if (e.target.files[0]) handleMRIFile(e.target.files[0]); });

  // Radio options
  document.querySelectorAll('.radio-option').forEach(opt => {
    opt.addEventListener('click', () => {
      document.querySelectorAll('.radio-option').forEach(o => o.classList.remove('selected'));
      opt.classList.add('selected');
      APP.classificationMode = opt.dataset.mode;
    });
  });
}

function handleMRIFile(file) {
  const name = file.name.toLowerCase();
  if (!name.endsWith('.nii') && !name.endsWith('.nii.gz') && !name.endsWith('.npz')) {
    alert('Unsupported format. Please upload .nii, .nii.gz, or .npz files.');
    return;
  }
  APP.mriFile = file;
  document.getElementById('upload-filename').textContent = file.name;
  document.getElementById('upload-filesize').textContent = (file.size / 1024 / 1024).toFixed(1) + ' MB';
  document.getElementById('upload-success').style.display = 'block';
  document.getElementById('btn-start-screening').disabled = false;
  document.getElementById('awaiting-text').textContent = 'READY TO PROCESS';

  autoPopulateMetadata(file.name);
}

async function autoPopulateMetadata(filename) {
  const patterns = filename.match(/(\d{3}_S_\d{4})/i);
  const searchTerm = patterns ? patterns[1] : filename.replace(/\.(nii|nii\.gz|npz)$/i, '');
  try {
    const resp = await fetch('/metadata?q=' + encodeURIComponent(searchTerm));
    const data = await resp.json();
    if (data.results && data.results.length > 0) {
      const match = data.results[0];
      if (match.Subject) document.getElementById('patient-id').value = match.Subject;
      if (match.Age) document.getElementById('patient-age').value = match.Age;
      if (match.Sex) {
        document.getElementById('patient-sex').value = match.Sex === 'M' ? 'Male' : match.Sex === 'F' ? 'Female' : 'Unspecified';
      }
    }
  } catch (e) {
    console.log('Metadata auto-populate skipped:', e.message);
  }
}

/* === START SCREENING === */
async function startScreening() {
  APP.patientInfo.id = document.getElementById('patient-id')?.value || 'ANON_' + Date.now().toString(36).toUpperCase();
  APP.patientInfo.age = document.getElementById('patient-age')?.value || '—';
  APP.patientInfo.sex = document.getElementById('patient-sex')?.value || 'Unspecified';

  navigateTo('processing');
  resetSteps();

  const formData = new FormData();
  formData.append('file', APP.mriFile);
  formData.append('mode', APP.classificationMode);

  try {
    // Step 1: Preprocessing
    updateStep(1, 'running');
    await delay(800);
    updateStep(1, 'completed');

    // Step 2: Slice extraction
    updateStep(2, 'running');
    await delay(600);
    updateStep(2, 'completed');

    // Step 3: Inference (actual API call)
    updateStep(3, 'running');
    const response = await fetch('/predict', { method: 'POST', body: formData });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || 'Server error');
    }

    const result = await response.json();
    updateStep(3, 'completed');

    // Step 4: GradCAM + Summary
    updateStep(4, 'running');
    await delay(500);
    updateStep(4, 'completed');
    APP.lastResult = result;

    await delay(600);
    showResults(result);
  } catch (err) {
    alert('Analysis failed: ' + err.message);
    navigateTo('upload');
  }
}

function delay(ms) { return new Promise(r => setTimeout(r, ms)); }

function updateStep(num, status) {
  const step = document.getElementById('step-' + num);
  if (!step) return;
  const numEl = step.querySelector('.step-num');
  const statusEl = step.querySelector('.step-status');
  const progressFill = step.querySelector('.step-progress-fill');

  numEl.className = 'step-num ' + status;

  if (status === 'completed') {
    numEl.innerHTML = '✓';
    statusEl.textContent = 'COMPLETED';
    statusEl.className = 'step-status completed';
    if (progressFill) progressFill.style.width = '100%';
  } else if (status === 'running') {
    numEl.innerHTML = '<div class="spinner" style="width:16px;height:16px;border-width:2px"></div>';
    statusEl.textContent = 'RUNNING...';
    statusEl.className = 'step-status running';
    if (progressFill) { progressFill.style.width = '0%'; setTimeout(() => progressFill.style.width = '70%', 100); }
  }
}

function resetSteps() {
  [1, 2, 3, 4].forEach(n => {
    const step = document.getElementById('step-' + n);
    if (!step) return;
    const numEl = step.querySelector('.step-num');
    numEl.className = 'step-num queued';
    numEl.textContent = n;
    const statusEl = step.querySelector('.step-status');
    statusEl.textContent = 'QUEUED';
    statusEl.className = 'step-status queued';
    const pf = step.querySelector('.step-progress-fill');
    if (pf) pf.style.width = '0%';
  });
}

/* === SHOW RESULTS === */
function showResults(result) {
  navigateTo('results');

  const isBinary = APP.classificationMode === 'binary';
  const data = isBinary ? result.binary : result.multiclass;
  const prediction = data?.prediction || 'Unknown';
  const confidence = data?.confidence || 0;

  document.getElementById('res-prediction').textContent = prediction;
  document.getElementById('res-confidence').innerHTML = confidence.toFixed(1) + '<span style="font-size:1rem;font-weight:400;color:var(--text-muted)">%</span>';

  const chipEl = document.getElementById('res-risk-chip');
  if (prediction.includes('Alzheimer')) {
    chipEl.className = 'risk-chip high';
    chipEl.innerHTML = '● High Risk';
  } else if (prediction.includes('Mild')) {
    chipEl.className = 'risk-chip moderate';
    chipEl.innerHTML = '● Moderate Risk';
  } else {
    chipEl.className = 'risk-chip low';
    chipEl.innerHTML = '● Low Risk';
  }

  const gcImg = document.getElementById('res-gradcam');
  if (result.gradcam_image) {
    gcImg.src = 'data:image/png;base64,' + result.gradcam_image;
    gcImg.style.display = 'block';
  }

  const mp = result.multiclass?.probabilities || {};
  setProbBar('prob-ad', mp.AD || 0);
  setProbBar('prob-mci', mp.MCI || 0);
  setProbBar('prob-cn', mp.CN || 0);

  document.getElementById('res-summary').textContent = result.summary || 'No summary available.';
  document.getElementById('res-patient-age').textContent = (APP.patientInfo.age || '—') + ' / ' + (APP.patientInfo.sex || '—');
  document.getElementById('res-patient-id').textContent = APP.patientInfo.id || '—';

  const modeEl = document.getElementById('res-mode');
  if (modeEl) modeEl.textContent = isBinary ? 'Binary (CN vs AD)' : 'Multi-class (CN/MCI/AD)';
}

function setProbBar(id, value) {
  const bar = document.getElementById(id);
  const label = document.getElementById(id + '-val');
  if (bar) setTimeout(() => bar.style.width = value + '%', 200);
  if (label) label.textContent = value.toFixed(1) + '%';
}

/* === NEW SCREENING === */
function newScreening() {
  APP.mriFile = null;
  APP.lastResult = null;
  document.getElementById('upload-success').style.display = 'none';
  document.getElementById('btn-start-screening').disabled = true;
  document.getElementById('awaiting-text').textContent = 'AWAITING SCAN UPLOAD';
  document.getElementById('patient-id').value = '';
  document.getElementById('patient-age').value = '';
  document.getElementById('patient-sex').value = 'Unspecified';
  document.getElementById('mri-file-input').value = '';
  navigateTo('upload');
}

function printReport() { window.print(); }

/* === INIT === */
document.addEventListener('DOMContentLoaded', () => {
  initUpload();

  document.querySelectorAll('[data-view]').forEach(el => {
    el.addEventListener('click', e => {
      e.preventDefault();
      navigateTo(el.dataset.view);
    });
  });

  document.getElementById('btn-start-screening')?.addEventListener('click', startScreening);
  document.querySelectorAll('.btn-new-screening').forEach(b => b.addEventListener('click', newScreening));
});
