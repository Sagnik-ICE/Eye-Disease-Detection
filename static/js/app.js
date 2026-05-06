/* ─── IriScan — Frontend Logic ─────────────────────────────────────────────── */

let probChart = null;

/* ── DOM refs ──────────────────────────────────────────────────────────────── */
const fileInput      = document.getElementById('fileInput');
const uploadZone     = document.getElementById('uploadZone');
const uploadInner    = document.getElementById('uploadInner');
const uploadPreview  = document.getElementById('uploadPreview');
const previewImg     = document.getElementById('previewImg');
const changeImageBtn = document.getElementById('changeImageBtn');
const fileInfo       = document.getElementById('fileInfo');
const fileName       = document.getElementById('fileName');
const fileSize       = document.getElementById('fileSize');
const analyzeBtn     = document.getElementById('analyzeBtn');

const resultIdle     = document.getElementById('resultIdle');
const resultLoading  = document.getElementById('resultLoading');
const resultContent  = document.getElementById('resultContent');
const resultError    = document.getElementById('resultError');
const errorMessage   = document.getElementById('errorMessage');
const retryBtn       = document.getElementById('retryBtn');
const resetBtn       = document.getElementById('resetBtn');
const xaiSection     = document.getElementById('xaiSection');
const xaiCards = [
  { card: document.getElementById('activationHeatmapCard'), image: document.getElementById('activationHeatmapImage'), key: 'activation_heatmap' },
  { card: document.getElementById('activationOverlayCard'), image: document.getElementById('activationOverlayImage'), key: 'activation_overlay' },
  { card: document.getElementById('gradcamHeatmapCard'), image: document.getElementById('gradcamHeatmapImage'), key: 'gradcam_heatmap' },
  { card: document.getElementById('gradcamCard'), image: document.getElementById('gradcamImage'), key: 'gradcam_overlay' },
  { card: document.getElementById('limeCard'), image: document.getElementById('limeImage'), key: 'lime_image' },
  { card: document.getElementById('limePositiveCard'), image: document.getElementById('limePositiveImage'), key: 'lime_positive_regions' },
  { card: document.getElementById('limeSegmentationCard'), image: document.getElementById('limeSegmentationImage'), key: 'lime_segmentation' },
  { card: document.getElementById('saliencyMapCard'), image: document.getElementById('saliencyMapImage'), key: 'saliency_map' },
  { card: document.getElementById('saliencyOverlayCard'), image: document.getElementById('saliencyOverlayImage'), key: 'saliency_overlay' },
];

/* ── Navbar scroll effect ──────────────────────────────────────────────────── */
const navbar = document.getElementById('navbar');
window.addEventListener('scroll', () => {
  navbar.classList.toggle('scrolled', window.scrollY > 20);
});

/* ── Active nav link on scroll ─────────────────────────────────────────────── */
const sections  = document.querySelectorAll('section[id]');
const navLinks  = document.querySelectorAll('.nav-link');
const observer  = new IntersectionObserver(
  entries => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        navLinks.forEach(l => l.classList.remove('active'));
        const active = document.querySelector(`.nav-link[href="#${entry.target.id}"]`);
        if (active) active.classList.add('active');
      }
    });
  },
  { threshold: 0.45 }
);
sections.forEach(s => observer.observe(s));

/* ── Scroll-reveal animations ──────────────────────────────────────────────── */
const revealObserver = new IntersectionObserver(
  entries => entries.forEach(e => { if (e.isIntersecting) e.target.classList.add('visible'); }),
  { threshold: 0.1 }
);
document.querySelectorAll('.disease-card, .step-card, .model-stat, .hero-stats .stat-item')
  .forEach(el => { el.classList.add('fade-in-up'); revealObserver.observe(el); });

/* ── File selection helpers ────────────────────────────────────────────────── */
function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function showPreview(file) {
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    uploadInner.style.display  = 'none';
    uploadPreview.style.display = 'block';
  };
  reader.readAsDataURL(file);

  fileName.textContent = file.name;
  fileSize.textContent = formatBytes(file.size);
  fileInfo.style.display = 'flex';
  analyzeBtn.disabled = false;
}

function resetUpload() {
  fileInput.value = '';
  previewImg.src = '';
  uploadPreview.style.display = 'none';
  uploadInner.style.display   = 'flex';
  fileInfo.style.display      = 'none';
  analyzeBtn.disabled         = true;
  document.getElementById('confidenceBar').style.width = '0';
  xaiCards.forEach(({ card, image }) => {
    image.removeAttribute('src');
    card.style.display = 'block';
  });
  xaiSection.style.display = 'none';
  showState('idle');
}

async function wait(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function pollAnalysis(jobId) {
  for (let attempt = 0; attempt < 180; attempt += 1) {
    const res = await fetch(`/predict/${jobId}`);
    const data = await res.json();

    if (res.ok && data.status === 'completed') {
      return data;
    }

    if (!res.ok || data.status === 'error') {
      throw new Error(data.error || 'Analysis failed. Please try again.');
    }

    await wait(700);
  }

  throw new Error('Analysis timed out. Please try again.');
}

/* ── File input change ─────────────────────────────────────────────────────── */
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) showPreview(fileInput.files[0]);
});

/* ── Change image button ───────────────────────────────────────────────────── */
changeImageBtn.addEventListener('click', () => {
  fileInput.click();
});

/* ── Drag & Drop ───────────────────────────────────────────────────────────── */
['dragenter', 'dragover'].forEach(evt =>
  uploadZone.addEventListener(evt, e => { e.preventDefault(); uploadZone.classList.add('drag-over'); })
);
['dragleave', 'drop'].forEach(evt =>
  uploadZone.addEventListener(evt, e => { e.preventDefault(); uploadZone.classList.remove('drag-over'); })
);
uploadZone.addEventListener('drop', e => {
  const file = e.dataTransfer.files[0];
  if (file && /\.(png|jpe?g|bmp|webp)$/i.test(file.name)) {
    showPreview(file);
    // sync hidden input via DataTransfer
    const dt = new DataTransfer();
    dt.items.add(file);
    fileInput.files = dt.files;
  }
});

/* ── Result state machine ──────────────────────────────────────────────────── */
function showState(state) {
  resultIdle.style.display    = state === 'idle'    ? 'flex' : 'none';
  resultLoading.style.display = state === 'loading' ? 'flex' : 'none';
  resultContent.style.display = state === 'result'  ? 'flex' : 'none';
  resultError.style.display   = state === 'error'   ? 'flex' : 'none';
}

/* ── Analyse ───────────────────────────────────────────────────────────────── */
analyzeBtn.addEventListener('click', runAnalysis);

async function runAnalysis() {
  if (!fileInput.files.length) return;

  analyzeBtn.disabled = true;
  showState('loading');

  const formData = new FormData();
  formData.append('file', fileInput.files[0]);

  try {
    const startRes = await fetch('/predict', { method: 'POST', body: formData });
    const startData = await startRes.json();

    if (!startRes.ok || startData.error || !startData.job_id) {
      showError(startData.error || 'Prediction failed. Please try again.');
      return;
    }

    const result = await pollAnalysis(startData.job_id);
    renderResult(result);
  } catch (error) {
    showError(error.message || 'Network error. Make sure the server is running.');
  } finally {
    analyzeBtn.disabled = false;
  }
}

function showError(msg) {
  errorMessage.textContent = msg;
  showState('error');
}

retryBtn.addEventListener('click', () => { showState('idle'); });
resetBtn.addEventListener('click', resetUpload);

/* ── Render result ─────────────────────────────────────────────────────────── */
function renderResult(data) {
  const color = data.color || '#4f8ef7';

  // Header
  const iconWrap = document.getElementById('resultIconWrap');
  iconWrap.style.background = `${color}22`;
  iconWrap.style.color      = color;
  const icon = document.getElementById('resultIcon');
  icon.className = `fa-solid ${data.icon}`;

  document.getElementById('resultDisease').textContent = data.display_name;
  const sev = document.getElementById('resultSeverity');
  sev.textContent       = data.severity;
  sev.style.background  = `${color}22`;
  sev.style.color       = color;

  const resultHeader = document.getElementById('resultHeader');
  resultHeader.style.background   = `${color}08`;
  resultHeader.style.borderColor  = `${color}33`;

  // Confidence
  document.getElementById('confidenceValue').textContent = `${data.confidence}%`;
  document.getElementById('confidenceValue').style.color = color;
  setTimeout(() => {
    document.getElementById('confidenceBar').style.width = `${data.confidence}%`;
  }, 100);

  // Description & recommendation
  document.getElementById('resultDescription').textContent    = data.description;
  document.getElementById('resultRecommendation').textContent = data.recommendation;

  // Explainability images
  let hasXaiOutput = false;
  xaiCards.forEach(({ card, image, key }) => {
    if (data[key]) {
      image.src = data[key];
      card.style.display = 'block';
      hasXaiOutput = true;
    } else {
      image.removeAttribute('src');
      card.style.display = 'none';
    }
  });

  xaiSection.style.display = hasXaiOutput ? 'block' : 'none';

  // Chart
  buildChart(data.all_probabilities, color);

  showState('result');

  // Scroll result into view on mobile
  document.getElementById('resultCard').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/* ── Chart ─────────────────────────────────────────────────────────────────── */
const LABEL_MAP = {
  diabetic_retinopathy: 'Diabetic\nRetinopathy',
  glaucoma:             'Glaucoma',
  healthy:              'Healthy',
  pterygium:            'Pterygium',
  retinal_detachment:   'Retinal\nDetachment',
};

const CLASS_COLORS = {
  diabetic_retinopathy: '#e74c3c',
  glaucoma:             '#e67e22',
  healthy:              '#27ae60',
  pterygium:            '#f39c12',
  retinal_detachment:   '#c0392b',
};

function buildChart(probs, highlightColor) {
  const labels = Object.keys(probs).map(k => LABEL_MAP[k] || k);
  const values = Object.values(probs);
  const colors = Object.keys(probs).map(k => CLASS_COLORS[k] || '#4f8ef7');

  if (probChart) { probChart.destroy(); probChart = null; }

  const ctx = document.getElementById('probChart').getContext('2d');
  probChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: colors.map(c => c + '99'),
        borderColor:     colors,
        borderWidth: 2,
        borderRadius: 6,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.parsed.y.toFixed(2)}%`,
          },
        },
      },
      scales: {
        y: {
          beginAtZero: true,
          max: 100,
          ticks: {
            color: '#8499b8',
            font: { size: 11 },
            callback: v => `${v}%`,
          },
          grid: { color: 'rgba(79,142,247,0.08)' },
        },
        x: {
          ticks: {
            color: '#8499b8',
            font: { size: 10 },
          },
          grid: { display: false },
        },
      },
    },
  });
}
