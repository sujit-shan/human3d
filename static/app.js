let currentMode = 'photo';
let selectedFile = null;
let selectedSideFile = null;
let currentMeasurements = null;
let currentUnitSystem = 'cm'; // 'cm' (default standard from Body Measurements Dataset) or 'in'
let currentGroundTruth = null;
let currentSubjectId = null;
let datasetSubjectsCache = [];

// ---- 3D Isoline Ring Visualization ----
let isolineRings3D = [];        // THREE.LineLoop objects currently in scene
let isolineLabelsData = [];     // { key, name, color, centroid, el } per ring label
let meshCenterOffset = { x: 0, y: 0, z: 0 };  // AABB center subtracted during geometry.center()


// Tab Switch
function switchMode(mode) {
  currentMode = mode;
  document.getElementById('tabPhoto').classList.toggle('active', mode === 'photo');
  document.getElementById('tabVideo').classList.toggle('active', mode === 'video');
  
  const hint = document.getElementById('inputHint');
  const input = document.getElementById('fileInput');
  const uploadIcon = document.getElementById('uploadIcon');
  const sideContainer = document.getElementById('sideDropzoneContainer');

  if (mode === 'photo') {
    hint.textContent = 'JPG, PNG, WebP Supported';
    input.setAttribute('accept', 'image/*');
    uploadIcon.setAttribute('data-lucide', 'image-plus');
    if (sideContainer) sideContainer.style.display = 'block';
  } else {
    hint.textContent = 'MP4, AVI, MOV Supported';
    input.setAttribute('accept', 'video/*');
    uploadIcon.setAttribute('data-lucide', 'video');
    if (sideContainer) sideContainer.style.display = 'none';
    clearSideFile();
  }
  lucide.createIcons();
  clearFile();
}

// Backend Health Check
async function checkHealth() {
  const statusText = document.getElementById('statusText');
  if (!statusText) return;
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    if (data.status === 'healthy') {
      if (data.model_loaded) {
        statusText.textContent = 'Unified AI Engine Ready';
      } else {
        statusText.textContent = 'Initializing Unified Models...';
      }
    }
  } catch (err) {
    statusText.textContent = 'Connecting to Backend...';
  }
}

document.addEventListener('DOMContentLoaded', async () => {
  checkHealth();
  setInterval(checkHealth, 8000);
  initSideDropzone();
  await populateDatasetSelector();

  // Support direct loading via query parameter e.g. /?subject=0
  try {
    const urlParams = new URLSearchParams(window.location.search);
    const subParam = urlParams.get('subject');
    if (subParam !== null && subParam !== '') {
      await loadBenchmarkPreset(subParam);
    }
  } catch (err) {
    console.warn('[URLParam] Subject autoload failed:', err);
  }
});

// Drag & Drop for Main (Front) Input
const dropzone = document.getElementById('dropzone');

dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.classList.add('dragover');
});

dropzone.addEventListener('dragleave', () => {
  dropzone.classList.remove('dragover');
});

dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  if (e.dataTransfer.files.length > 0) {
    handleFile(e.dataTransfer.files[0]);
  }
});

function handleFileSelect(e) {
  if (e.target.files.length > 0) {
    handleFile(e.target.files[0]);
  }
}

function handleFile(file) {
  selectedFile = file;
  const content = document.getElementById('dropzoneContent');
  const previewContainer = document.getElementById('previewContainer');
  const imgPreview = document.getElementById('filePreviewImg');
  const videoPreview = document.getElementById('filePreviewVideo');
  const btnAnalyze = document.getElementById('btnAnalyze');

  content.classList.add('hidden');
  previewContainer.classList.remove('hidden');

  if (file.type.startsWith('image/')) {
    imgPreview.src = URL.createObjectURL(file);
    imgPreview.classList.remove('hidden');
    videoPreview.classList.add('hidden');
  } else if (file.type.startsWith('video/')) {
    videoPreview.src = URL.createObjectURL(file);
    videoPreview.classList.remove('hidden');
    imgPreview.classList.add('hidden');
  }

  btnAnalyze.disabled = false;
}

function clearFile(e) {
  if (e) e.stopPropagation();
  selectedFile = null;
  document.getElementById('fileInput').value = '';
  document.getElementById('dropzoneContent').classList.remove('hidden');
  document.getElementById('previewContainer').classList.add('hidden');
  document.getElementById('filePreviewImg').src = '';
  document.getElementById('filePreviewVideo').src = '';
  document.getElementById('btnAnalyze').disabled = true;
}

// Drag & Drop for Side Profile (Dual-View Slicing)
function initSideDropzone() {
  const sideDrop = document.getElementById('sideDropzone');
  if (!sideDrop) return;
  sideDrop.addEventListener('dragover', (e) => {
    e.preventDefault();
    sideDrop.classList.add('dragover');
  });
  sideDrop.addEventListener('dragleave', () => {
    sideDrop.classList.remove('dragover');
  });
  sideDrop.addEventListener('drop', (e) => {
    e.preventDefault();
    sideDrop.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
      handleSideFile(e.dataTransfer.files[0]);
    }
  });
}

function handleSideFileSelect(e) {
  if (e.target.files.length > 0) {
    handleSideFile(e.target.files[0]);
  }
}

function handleSideFile(file) {
  selectedSideFile = file;
  const content = document.getElementById('sideDropzoneContent');
  const previewContainer = document.getElementById('sidePreviewContainer');
  const imgPreview = document.getElementById('sidePreviewImg');
  const statusBadge = document.getElementById('sideStatusBadge');

  if (content) content.classList.add('hidden');
  if (previewContainer) previewContainer.classList.remove('hidden');
  if (imgPreview) {
    imgPreview.src = URL.createObjectURL(file);
    imgPreview.classList.remove('hidden');
  }
  if (statusBadge) {
    statusBadge.textContent = 'Dual-View Loaded';
    statusBadge.style.color = '#10b981';
    statusBadge.style.borderColor = 'rgba(16, 185, 129, 0.4)';
  }
}

function clearSideFile(e) {
  if (e) e.stopPropagation();
  selectedSideFile = null;
  const sideInput = document.getElementById('sideFileInput');
  if (sideInput) sideInput.value = '';
  const content = document.getElementById('sideDropzoneContent');
  if (content) content.classList.remove('hidden');
  const previewContainer = document.getElementById('sidePreviewContainer');
  if (previewContainer) previewContainer.classList.add('hidden');
  const imgPreview = document.getElementById('sidePreviewImg');
  if (imgPreview) imgPreview.src = '';
  const statusBadge = document.getElementById('sideStatusBadge');
  if (statusBadge) {
    statusBadge.textContent = 'Ramanujan 2nd Ellipse';
    statusBadge.style.color = '#38bdf8';
    statusBadge.style.borderColor = 'rgba(56, 189, 248, 0.3)';
  }
}


// Run Analysis API Call
async function runAnalysis() {
  if (!selectedFile) return;

  const loader = document.getElementById('loader');
  const loaderStatus = document.getElementById('loaderStatus');
  const loaderSub = document.getElementById('loaderSub');
  const progressPercent = document.getElementById('progressPercent');
  const progressBarFill = document.getElementById('progressBarFill');
  const btnAnalyze = document.getElementById('btnAnalyze');

  loader.classList.remove('hidden');
  btnAnalyze.disabled = true;

  let currentProgress = 0;
  progressPercent.textContent = '0%';
  progressBarFill.style.width = '0%';

  const stages = [
    { pct: 15, text: 'Preprocessing Human Subject...', sub: 'YOLOv8 Detection & High-Res Crop' },
    { pct: 35, text: 'SAM 3D Body Parametric Reconstruction...', sub: 'Extracting 18,439 3D Mesh Vertices & MHR Rig' },
    { pct: 55, text: 'SHAPY Anatomical Landmark Slicing...', sub: 'Barycentric Coordinates & Exact Cross-Sections' },
    { pct: 75, text: 'Dual-View Orthogonal Slicing & ANSUR II MAP...', sub: 'Ramanujan 2nd Ellipse + Bayesian Prior Fusion' },
    { pct: 95, text: 'Rendering 3D Interactive WebGL Mesh...', sub: 'Generating 3D Avatar & Metric Sizing' },
  ];
  let stageIdx = 0;

  let elapsedSeconds = 0;
  const progressInterval = setInterval(() => {
    elapsedSeconds++;
    if (currentProgress < 98) {
      const increment = currentProgress < 30 ? 5 : currentProgress < 70 ? 3 : currentProgress < 90 ? 1 : 0.2;
      currentProgress = Math.min(currentProgress + increment, 98);
      
      progressPercent.textContent = `${Math.round(currentProgress)}%`;
      progressBarFill.style.width = `${currentProgress}%`;

      while (stageIdx < stages.length - 1 && currentProgress >= stages[stageIdx + 1].pct) {
        stageIdx++;
      }
      loaderStatus.textContent = stages[stageIdx].text;
    }

    // Always update the elapsed seconds counter so the user sees live progress
    if (currentProgress >= 90) {
      loaderStatus.textContent = 'Dual-View Orthogonal Slicing & ANSUR II MAP...';
      loaderSub.textContent = `Extracting 3D manifold mesh on CPU... (${elapsedSeconds}s)`;
    } else {
      loaderSub.textContent = `${stages[stageIdx].sub} (${elapsedSeconds}s)`;
    }
  }, 1000);

  const formData = new FormData();
  formData.append('file', selectedFile);
  if (selectedSideFile && currentMode === 'photo') {
    formData.append('side_file', selectedSideFile);
  }

  const knownHeightVal = document.getElementById('knownHeightInput')?.value;
  if (knownHeightVal && parseFloat(knownHeightVal) > 0) {
    let hVal = parseFloat(knownHeightVal);
    if (typeof currentUnitSystem !== 'undefined' && currentUnitSystem === 'in') hVal = hVal / 0.393701;
    formData.append('known_height', hVal);
  }
  const knownWeightVal = document.getElementById('knownWeightInput')?.value;
  if (knownWeightVal && parseFloat(knownWeightVal) > 0) {
    let wVal = parseFloat(knownWeightVal);
    if (typeof currentUnitSystem !== 'undefined' && currentUnitSystem === 'in') wVal = wVal / 2.20462;
    formData.append('weight', wVal);
  }
  const clothingVal = document.getElementById('clothingSelect')?.value;
  if (clothingVal) {
    formData.append('clothing_type', clothingVal);
  }
  const genderVal = document.getElementById('genderSelect')?.value;
  if (genderVal && genderVal !== 'auto') {
    formData.append('gender', genderVal);
  }
  const detectRefVal = document.getElementById('detectRefCheckbox')?.checked;
  if (detectRefVal !== undefined) {
    formData.append('detect_ref', detectRefVal ? 'true' : 'false');
  }

  const endpoint = currentMode === 'photo' ? '/api/measure/photo' : '/api/measure/video';

  // 6-minute timeout for CPU deep model inference
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 360000);

  try {
    const response = await fetch(endpoint, {
      method: 'POST',
      body: formData,
      signal: controller.signal
    });
    clearTimeout(timeoutId);

    const data = await response.json();
    clearInterval(progressInterval);

    if (!data.success) {
      alert(data.message || 'No human body detected in the file.');
      loader.classList.add('hidden');
      btnAnalyze.disabled = false;
      return;
    }

    // Complete to 100%
    currentProgress = 100;
    progressPercent.textContent = '100%';
    progressBarFill.style.width = '100%';
    loaderStatus.textContent = '✅ 3D Body Sizing Complete!';
    loaderSub.textContent = `All measurements extracted in ${elapsedSeconds}s`;

    setTimeout(() => {
      loader.classList.add('hidden');
      btnAnalyze.disabled = false;
      displayResults(data);
    }, 600);

  } catch (err) {
    clearInterval(progressInterval);
    clearTimeout(timeoutId);
    console.error(err);
    if (err.name === 'AbortError') {
      alert('Request timed out. Please try a smaller image crop or check server logs.');
    } else {
      alert('Server Error: Failed to process file. Ensure backend is running.');
    }
    loader.classList.add('hidden');
    btnAnalyze.disabled = false;
  }
}

// Three.js Interactive 3D Viewer Variables
let scene3D, camera3D, renderer3D, controls3D, bodyMesh3D;
let isWireframe = false;

function init3DViewer() {
  const canvas = document.getElementById('webglCanvas');
  if (!canvas || scene3D) return;

  const container = canvas.parentElement;
  const width = container.clientWidth || 400;
  const height = container.clientHeight || 320;

  scene3D = new THREE.Scene();
  scene3D.background = new THREE.Color(0x0c111c);

  camera3D = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
  camera3D.position.set(0, 0, 2.5);

  renderer3D = new THREE.WebGLRenderer({ canvas: canvas, antialias: true });
  renderer3D.setSize(width, height);
  renderer3D.setPixelRatio(Math.min(window.devicePixelRatio, 2));

  // OrbitControls for Rotate, Zoom, Pan
  if (typeof THREE.OrbitControls !== 'undefined') {
    controls3D = new THREE.OrbitControls(camera3D, renderer3D.domElement);
  } else if (typeof OrbitControls !== 'undefined') {
    controls3D = new OrbitControls(camera3D, renderer3D.domElement);
  }
  
  if (controls3D) {
    controls3D.enableDamping = true;
    controls3D.dampingFactor = 0.05;
    controls3D.screenSpacePanning = true;
    controls3D.minDistance = 0.5;
    controls3D.maxDistance = 6.0;
  }

  // Lighting
  const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
  scene3D.add(ambientLight);

  const dirLight1 = new THREE.DirectionalLight(0x00f2fe, 1.2);
  dirLight1.position.set(2, 4, 3);
  scene3D.add(dirLight1);

  const dirLight2 = new THREE.DirectionalLight(0x7f00ff, 0.8);
  dirLight2.position.set(-2, -2, -3);
  scene3D.add(dirLight2);

  // Grid helper
  const gridHelper = new THREE.GridHelper(4, 20, 0x00f2fe, 0x1f293d);
  gridHelper.position.y = -1.0;
  scene3D.add(gridHelper);

  // Resize listener
  window.addEventListener('resize', () => {
    if (!renderer3D || !container) return;
    const w = container.clientWidth;
    const h = container.clientHeight;
    camera3D.aspect = w / h;
    camera3D.updateProjectionMatrix();
    renderer3D.setSize(w, h);
  });

  function animateLoop() {
    requestAnimationFrame(animateLoop);
    if (controls3D) controls3D.update();
    renderer3D.render(scene3D, camera3D);
    if (typeof updateBodyLabelPositions === 'function') updateBodyLabelPositions();
  }
  animateLoop();
}

function render3DMesh(vertices, faces) {
  init3DViewer();
  if (!scene3D || !vertices || vertices.length === 0) return;

  if (bodyMesh3D) {
    scene3D.remove(bodyMesh3D);
    bodyMesh3D.geometry.dispose();
    bodyMesh3D.material.dispose();
    bodyMesh3D = null;
  }

  const geometry = new THREE.BufferGeometry();
  
  // Flatten vertices with standard Three.js Upright Orientation (Head UP, Feet DOWN)
  const flatVerts = new Float32Array(vertices.length * 3);
  for (let i = 0; i < vertices.length; i++) {
    flatVerts[i * 3] = vertices[i][0];
    flatVerts[i * 3 + 1] = -vertices[i][1]; // Invert Y so head is at +Y (top) and feet at -Y (bottom)
    flatVerts[i * 3 + 2] = -vertices[i][2]; // Face camera
  }
  geometry.setAttribute('position', new THREE.BufferAttribute(flatVerts, 3));

  if (faces && faces.length > 0) {
    const flatFaces = new Uint32Array(faces.length * 3);
    for (let i = 0; i < faces.length; i++) {
      flatFaces[i * 3] = faces[i][0];
      flatFaces[i * 3 + 1] = faces[i][1];
      flatFaces[i * 3 + 2] = faces[i][2];
    }
    geometry.setIndex(new THREE.BufferAttribute(flatFaces, 1));
  }

  geometry.computeVertexNormals();

  // Capture AABB center before centering — ring points use the same raw coordinate space
  geometry.computeBoundingBox();
  const _bbCenter = new THREE.Vector3();
  geometry.boundingBox.getCenter(_bbCenter);
  meshCenterOffset = { x: _bbCenter.x, y: _bbCenter.y, z: _bbCenter.z };

  geometry.center();
  applyThermalHeatmapColors(geometry);

  const material = new THREE.MeshStandardMaterial({
    color: isHeatmap3D ? 0xffffff : 0x00e5ff,
    vertexColors: isHeatmap3D,
    roughness: 0.35,
    metalness: 0.2,
    wireframe: isWireframe,
    side: THREE.DoubleSide
  });

  bodyMesh3D = new THREE.Mesh(geometry, material);
  scene3D.add(bodyMesh3D);

  resetCamera3D();
}

// ====================================================================
// ISOLINE RING VISUALIZATION — Colored 3D Measurement Rings + Labels
// ====================================================================

function clearIsolineRings() {
  // Remove Three.js line objects from scene
  isolineRings3D.forEach(obj => {
    if (scene3D) scene3D.remove(obj);
    obj.geometry.dispose();
    obj.material.dispose();
  });
  isolineRings3D = [];

  // Remove HTML label elements
  isolineLabelsData.forEach(d => { if (d.el && d.el.parentNode) d.el.parentNode.removeChild(d.el); });
  isolineLabelsData = [];
}

function renderIsolineRings(rings) {
  if (!scene3D || !rings || rings.length === 0) return;
  clearIsolineRings();

  // Get or create the overlay container that sits on top of the canvas
  let labelContainer = document.getElementById('body-label-container');
  if (!labelContainer) {
    const canvasParent = document.getElementById('webglCanvas')?.parentElement;
    if (canvasParent) {
      labelContainer = document.createElement('div');
      labelContainer.id = 'body-label-container';
      canvasParent.appendChild(labelContainer);
    }
  }

  const cx = meshCenterOffset.x;
  const cy = meshCenterOffset.y;
  const cz = meshCenterOffset.z;

  rings.forEach(ring => {
    const pts = ring.points;
    if (!pts || pts.length < 3) return;

    const positions = new Float32Array(pts.length * 3);
    let sumX = 0, sumY = 0, sumZ = 0;

    for (let i = 0; i < pts.length; i++) {
      // Apply same transform as mesh vertices: invert Y and Z, then subtract AABB center
      const tx = pts[i][0] - cx;
      const ty = (-pts[i][1]) - cy;
      const tz = (-pts[i][2]) - cz;
      positions[i * 3]     = tx;
      positions[i * 3 + 1] = ty;
      positions[i * 3 + 2] = tz;
      sumX += tx; sumY += ty; sumZ += tz;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));

    const col = new THREE.Color(ring.color);

    // Main ring line
    const mat = new THREE.LineBasicMaterial({ color: col, depthTest: true });
    const loop = new THREE.LineLoop(geo, mat);
    loop.userData.ringKey = ring.key;
    scene3D.add(loop);
    isolineRings3D.push(loop);

    // Glow duplicate (slightly thicker via additive blending)
    const matGlow = new THREE.LineBasicMaterial({
      color: col,
      transparent: true,
      opacity: 0.35,
      blending: THREE.AdditiveBlending,
      depthTest: false
    });
    const loopGlow = new THREE.LineLoop(geo, matGlow);
    scene3D.add(loopGlow);
    isolineRings3D.push(loopGlow);

    // HTML label element
    const centroid = new THREE.Vector3(sumX / pts.length, sumY / pts.length, sumZ / pts.length);
    if (labelContainer) {
      const el = document.createElement('div');
      el.className = 'body-label-overlay';
      el.dataset.key = ring.key;
      el.innerHTML =
        `<span class="bl-dot" style="background:${ring.color};box-shadow:0 0 6px ${ring.color}"></span>` +
        `<span class="bl-text">${ring.name}</span>`;
      el.style.borderColor = ring.color;
      el.style.opacity = '0';
      el.style.transition = 'opacity 0.4s';
      labelContainer.appendChild(el);

      // Fade in after a short delay
      setTimeout(() => { if (el.parentNode) el.style.opacity = '1'; }, 200);

      isolineLabelsData.push({ key: ring.key, name: ring.name, color: ring.color, centroid, el });
    }
  });
}

/**
 * Projects each ring centroid from 3D world space to 2D canvas coordinates
 * and repositions the corresponding HTML label element. Called every frame.
 */
function updateBodyLabelPositions() {
  if (!camera3D || !renderer3D || isolineLabelsData.length === 0) return;
  const canvas = renderer3D.domElement;
  const rect = canvas.getBoundingClientRect();
  const container = document.getElementById('body-label-container');
  if (!container) return;

  // Temporary vector for projection
  const tempV = new THREE.Vector3();

  isolineLabelsData.forEach(d => {
    if (!d.el || !d.centroid) return;
    tempV.copy(d.centroid);
    tempV.project(camera3D);  // NDC: [-1..1, -1..1]

    // Map NDC to container-relative pixel coords
    const x = (tempV.x * 0.5 + 0.5) * rect.width;
    const y = (-tempV.y * 0.5 + 0.5) * rect.height;

    // Hide if behind the camera
    if (tempV.z > 1.0) {
      d.el.style.display = 'none';
      return;
    }
    d.el.style.display = '';
    // Offset label to the right of the centroid with a small horizontal margin
    d.el.style.left = (x + 12) + 'px';
    d.el.style.top  = (y - 12) + 'px';
  });
}

function zoomIn3D() {
  if (camera3D) {
    camera3D.position.multiplyScalar(0.85);
  }
}

function zoomOut3D() {
  if (camera3D) {
    camera3D.position.multiplyScalar(1.18);
  }
}

function resetCamera3D() {
  if (camera3D && controls3D) {
    camera3D.position.set(0, 0, 2.5);
    controls3D.target.set(0, 0, 0);
    controls3D.update();
  }
}

function flipOrientation3D() {
  if (bodyMesh3D && bodyMesh3D.geometry) {
    const pos = bodyMesh3D.geometry.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      pos.setY(i, -pos.getY(i));
    }
    pos.needsUpdate = true;
    bodyMesh3D.geometry.computeVertexNormals();
  }
}

function toggleWireframe3D() {
  isWireframe = !isWireframe;
  const btn = document.getElementById('btnWireframe');
  if (btn) btn.classList.toggle('active', isWireframe);
  if (bodyMesh3D && bodyMesh3D.material) {
    bodyMesh3D.material.wireframe = isWireframe;
  }
}

let isHeatmap3D = false;

function getThermalColor(t) {
  // Scientific Turbo/Thermal color ramp for 3D body surface:
  // t: 0.0 (feet) to 1.0 (head)
  let r = 0, g = 0, b = 0;
  if (t < 0.25) {
    const s = t / 0.25;
    r = 0.05 + 0.1 * s;
    g = 0.2 + 0.7 * s;
    b = 0.95;
  } else if (t < 0.50) {
    const s = (t - 0.25) / 0.25;
    r = 0.15 + 0.25 * s;
    g = 0.9 + 0.1 * s;
    b = 0.95 * (1.0 - s);
  } else if (t < 0.75) {
    const s = (t - 0.50) / 0.25;
    r = 0.40 + 0.60 * s;
    g = 1.0 - 0.15 * s;
    b = 0.05;
  } else {
    const s = (t - 0.75) / 0.25;
    r = 1.0;
    g = 0.85 * (1.0 - s);
    b = 0.1 + 0.3 * (1.0 - s);
  }
  return { r, g, b };
}

function applyThermalHeatmapColors(geometry) {
  const pos = geometry.attributes.position;
  const count = pos.count;
  const colors = new Float32Array(count * 3);
  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < count; i++) {
    const y = pos.getY(i);
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const rangeY = Math.max(0.0001, maxY - minY);
  for (let i = 0; i < count; i++) {
    const t = Math.max(0, Math.min(1, (pos.getY(i) - minY) / rangeY));
    const c = getThermalColor(t);
    colors[i * 3] = c.r;
    colors[i * 3 + 1] = c.g;
    colors[i * 3 + 2] = c.b;
  }
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
}

function toggleHeatmap3D() {
  if (!bodyMesh3D) return;
  isHeatmap3D = !isHeatmap3D;
  const btn = document.getElementById('btnHeatmap3D');
  if (btn) btn.classList.toggle('active', isHeatmap3D);
  
  if (isHeatmap3D) {
    if (!bodyMesh3D.geometry.attributes.color) {
      applyThermalHeatmapColors(bodyMesh3D.geometry);
    }
    bodyMesh3D.material.vertexColors = true;
    bodyMesh3D.material.color.setHex(0xffffff);
    bodyMesh3D.material.needsUpdate = true;
  } else {
    bodyMesh3D.material.vertexColors = false;
    bodyMesh3D.material.color.setHex(0x00e5ff);
    bodyMesh3D.material.needsUpdate = true;
  }
}

// Display Results
let currentValidation = null;
let currentBodyComp = null;

function displayResults(data) {
  currentMeasurements = data.measurements;
  currentValidation = data.validation;
  currentBodyComp = data.body_composition;

  // Debug: log what the server actually returned
  console.log('[Human3D] measurements received:', JSON.stringify(data.measurements, null, 2));
  console.log('[Human3D] measurement keys:', Object.keys(data.measurements || {}));

  document.getElementById('emptyState').classList.add('hidden');
  document.getElementById('resultsContent').classList.remove('hidden');
  document.getElementById('btnExport').disabled = false;

  const renderBox = document.getElementById('renderBox');
  renderBox.classList.remove('hidden');

  // Render Interactive 3D Model Mesh
  if (data.mesh_3d && data.mesh_3d.vertices) {
    render3DMesh(data.mesh_3d.vertices, data.mesh_3d.faces);
  }

  // Render Colored 3D Isoline Rings + Floating Labels
  if (data.isoline_rings && data.isoline_rings.length > 0) {
    renderIsolineRings(data.isoline_rings);
  } else {
    clearIsolineRings();
  }

  // Update Cross-Validation Engine Status
  if (data.validation) {
    const valBox = document.getElementById('validationStatusBox');
    if (valBox) valBox.classList.remove('hidden');

    const anchorEl = document.getElementById('valAnchorText');
    if (anchorEl) {
      const srcName = data.validation.calibration_source || 'Camera Geometry';
      const prettySrc = srcName.replace(/_/g, ' ').toUpperCase();
      anchorEl.textContent = `Anchor: ${prettySrc}`;
    }

    const dualPill = document.getElementById('valDualViewPill');
    const dualText = document.getElementById('valDualViewText');
    const dualBox = document.getElementById('dualViewSummaryBox');
    const dualValues = document.getElementById('dualViewDepthValues');
    
    if (data.validation.dual_view_applied) {
      if (dualPill) {
        dualPill.classList.remove('hidden');
        dualPill.className = 'val-pill';
        dualPill.style.borderColor = 'rgba(56, 189, 248, 0.5)';
        dualPill.style.color = '#38bdf8';
      }
      if (dualText) dualText.textContent = 'Dual-View: Ramanujan Slicing Active';
      if (dualBox) dualBox.classList.remove('hidden');
      if (dualValues && data.validation.dual_view_optical_depths) {
        const d = data.validation.dual_view_optical_depths;
        dualValues.innerHTML = `
          <span>Chest D: <strong style="color:#38bdf8;">${d.chest ? d.chest + ' cm' : '--'}</strong></span>
          <span>Waist D: <strong style="color:#38bdf8;">${d.waist ? d.waist + ' cm' : '--'}</strong></span>
          <span>Pelvis D: <strong style="color:#38bdf8;">${d.pelvis ? d.pelvis + ' cm' : '--'}</strong></span>
        `;
      }
    } else {
      if (dualPill) {
        dualPill.classList.remove('hidden');
        dualPill.className = 'val-pill';
        dualPill.style.borderColor = '';
        dualPill.style.color = '';
      }
      if (dualText) dualText.textContent = 'Single-View: 3D Mesh Slicing';
      if (dualBox) dualBox.classList.add('hidden');
    }

    const shapyPill = document.getElementById('valShapyPill');
    const shapyText = document.getElementById('valShapyText');
    if (shapyPill && shapyText) {
      shapyPill.classList.remove('hidden');
      shapyText.textContent = 'SHAPY: 3D Landmarks Verified';
    }

    const gateEl = document.getElementById('valGatekeeperText');
    const gatePill = document.getElementById('valGatekeeperPill');
    if (gateEl) {
      if (data.validation.gatekeeper_status === 'ALL_PASSED') {
        gateEl.textContent = 'Gatekeeper: 100% ISO 7250 Compliant';
        if (gatePill) gatePill.className = 'val-pill';
      } else {
        gateEl.textContent = `Gatekeeper: Auto-Corrected (${data.validation.corrections_applied?.length || 1} slices adjusted)`;
        if (gatePill) gatePill.className = 'val-pill corrected';
      }
    }

    // Populate Per-Metric Badges
    const report = data.validation.detailed_report || {};
    const badgeMap = {
      'height': 'badgeHeight',
      'chest_circumference_cm': 'badgeChest',
      'under_chest_circumference_cm': 'badgeUnderChest',
      'waist_circumference_cm': 'badgeWaist',
      'hips_circumference_cm': 'badgeHips',
      'pelvis_circumference_cm': 'badgePelvis',
      'shoulder_width_cm': 'badgeShoulders',
      'front_build_cm': 'badgeFrontBuild',
      'neck_waist_length_front_cm': 'badgeNeckWaist',
      'arm_length_cm': 'badgeArm',
      'leg_length_cm': 'badgeLegLength',
      'thigh_circumference_cm': 'badgeThigh',
      'neck_circumference_cm': 'badgeNeck'
    };

    for (const [metricKey, badgeId] of Object.entries(badgeMap)) {
      const badgeEl = document.getElementById(badgeId);
      if (!badgeEl) continue;
      const item = report[metricKey];
      if (item && item.status === 'AUTO_CORRECTED') {
        badgeEl.className = 'metric-badge corrected';
        badgeEl.innerHTML = '<span class="badge-dot yellow"></span> Corrected';
        badgeEl.title = item.reason || 'Auto-corrected by Biometric Gatekeeper';
      } else {
        badgeEl.className = 'metric-badge verified';
        badgeEl.innerHTML = '<span class="badge-dot green"></span> Verified';
        badgeEl.title = 'Validated by ISO 7250 Biometric Gatekeeper';
      }
    }
  }

  // Display Clinical 3D Segmental Body Composition & InBody DEXA Metrics
  const comp = data.body_composition;
  if (comp && Object.keys(comp).length > 0) {
    const compBox = document.getElementById('bodyCompositionCard');
    if (compBox) compBox.classList.remove('hidden');

    if (comp.body_fat_pct !== undefined) animateValue('compBodyFat', comp.body_fat_pct, '%');
    if (comp.lean_muscle_kg !== undefined) animateValue('compLeanMass', comp.lean_muscle_kg, 'kg');
    if (comp.mesh_volume_liters !== undefined) animateValue('compMeshVol', comp.mesh_volume_liters, 'L');
    if (comp.bmi !== undefined) animateValue('compBmi', comp.bmi, '');
    if (comp.weight_kg !== undefined) animateValue('compWeight', comp.weight_kg, 'kg');

    const fatCatEl = document.getElementById('compFatCategory');
    if (fatCatEl && comp.body_fat_pct !== undefined) {
      const bf = comp.body_fat_pct;
      if (bf < 14) fatCatEl.textContent = 'Athletic / Essential';
      else if (bf < 24) fatCatEl.textContent = 'Fitness / Optimal';
      else if (bf < 32) fatCatEl.textContent = 'Clinical Normative';
      else fatCatEl.textContent = 'Elevated Adiposity';
    }

    const bmiCatEl = document.getElementById('compBmiCategory');
    if (bmiCatEl && comp.bmi !== undefined) {
      const b = comp.bmi;
      if (b < 18.5) bmiCatEl.textContent = 'Underweight (kg/m²)';
      else if (b < 25) bmiCatEl.textContent = 'Normal Range (kg/m²)';
      else if (b < 30) bmiCatEl.textContent = 'Overweight (kg/m²)';
      else bmiCatEl.textContent = 'Obese Class (kg/m²)';
    }
  }

  if (typeof lucide !== 'undefined') lucide.createIcons();

  refreshMetricDisplays();

  if (currentGroundTruth) {
    renderDatasetEvaluationTable();
  }
}

// === Measurement Unit Standard System (cm vs inches) ===
function setUnitSystem(unit) {
  if (currentUnitSystem === unit) return;
  currentUnitSystem = unit;

  // Standardized strictly to metric dataset units (cm / kg)

  // Update input unit labels
  const heightTag = document.querySelector('#knownHeightInput + .unit-tag');
  const weightTag = document.querySelector('#knownWeightInput + .unit-tag');
  if (heightTag) heightTag.textContent = unit === 'cm' ? 'cm' : 'in';
  if (weightTag) weightTag.textContent = unit === 'cm' ? 'kg' : 'lbs';

  // Convert input values if user has entered them
  const hInput = document.getElementById('knownHeightInput');
  const wInput = document.getElementById('knownWeightInput');
  if (hInput && hInput.value) {
    const val = parseFloat(hInput.value);
    if (!isNaN(val) && val > 0) {
      hInput.value = unit === 'in' ? (val * 0.393701).toFixed(1) : (val / 0.393701).toFixed(1);
    }
  }
  if (wInput && wInput.value) {
    const val = parseFloat(wInput.value);
    if (!isNaN(val) && val > 0) {
      wInput.value = unit === 'in' ? (val * 2.20462).toFixed(1) : (val / 2.20462).toFixed(1);
    }
  }

  // Update .unit-text labels in cards
  document.querySelectorAll('.unit-text').forEach(el => {
    el.textContent = unit;
  });

  // Re-render metric cards with converted numbers
  if (currentMeasurements) {
    refreshMetricDisplays();
  }

  // Re-render dataset evaluation table
  if (currentGroundTruth && currentMeasurements) {
    renderDatasetEvaluationTable();
  }
}

function refreshMetricDisplays() {
  if (!currentMeasurements) return;
  const m = currentMeasurements;
  const u = 'cm'; // Standardized strictly to dataset metric unit

  animateValue('mHeight',     m['height'] || m['stature_cm'],           u);
  animateValue('mChest',      m['chest_circumference_cm'],              u);
  animateValue('mUnderChest', m['under_chest_circumference_cm'],        u);
  animateValue('mWaist',      m['waist_circumference_cm'],              u);
  animateValue('mHips',       m['hips_circumference_cm'],               u);
  animateValue('mPelvis',     m['pelvis_circumference_cm'],             u);
  animateValue('mShoulders',  m['shoulder_width_cm'],                   u);
  animateValue('mFrontBuild', m['front_build_cm'],                      u);
  animateValue('mNeckWaist',  m['neck_waist_length_front_cm'],          u);
  animateValue('mArm',        m['arm_length_cm'],                       u);
  animateValue('mLegLength',  m['leg_length_cm'],                       u);
  animateValue('mThigh',      m['thigh_circumference_cm'],              u);
  animateValue('mNeck',       m['neck_circumference_cm'],               u);
}

function animateValue(id, targetValCm, unit = 'cm') {
  const el = document.getElementById(id);
  if (!el) return;
  if (targetValCm === undefined || targetValCm === null) {
    el.innerHTML = `-- <small class="unit-text">${unit}</small>`;
    return;
  }
  const isImperial = currentUnitSystem === 'in';
  const targetVal = isImperial ? targetValCm * 0.393701 : targetValCm;
  const targetUnit = isImperial ? 'in' : 'cm';

  let startVal = 0;
  const duration = 600;
  const stepTime = 20;
  const steps = duration / stepTime;
  const increment = (targetVal || 0) / steps;

  const timer = setInterval(() => {
    startVal += increment;
    if (startVal >= targetVal) {
      startVal = targetVal;
      clearInterval(timer);
    }
    const unitHtml = `<small class="unit-text">${targetUnit}</small>`;
    el.innerHTML = `${startVal.toFixed(1)} ${unitHtml}`;
  }, stepTime);
}

// === Body Measurements Dataset Integration (21 Subjects) ===
async function populateDatasetSelector() {
  const selectEl = document.getElementById('datasetSubjectSelect');
  const stripEl = document.getElementById('datasetThumbnailStrip');
  try {
    const res = await fetch('/api/dataset/subjects?format=json', {
      headers: { 'Accept': 'application/json' }
    });
    const data = await res.json();
    if (data.subjects && data.subjects.length > 0) {
      datasetSubjectsCache = data.subjects;
      
      // Populate select dropdown
      if (selectEl) {
        selectEl.innerHTML = '<option value="">-- Select Subject from Dataset (0 to 20) --</option>';
        data.subjects.forEach(s => {
          const opt = document.createElement('option');
          opt.value = s.id;
          const icon = s.gender === 'female' ? '♀' : '♂';
          opt.textContent = `Subject ${s.id} (${icon} ${s.gender}, ${s.height_cm}cm, ${s.weight_kg}kg, ${s.age}y - ${s.race})`;
          selectEl.appendChild(opt);
        });
      }

      // Populate visual photo thumbnail strip
      if (stripEl) {
        stripEl.innerHTML = '';
        data.subjects.forEach(s => {
          const isFem = s.gender.toLowerCase() === 'female';
          const card = document.createElement('div');
          card.className = 'dataset-thumb-card';
          card.id = `thumbCard_${s.id}`;
          card.title = `Subject ${s.id} (${s.gender}, ${s.height_cm}cm, ${s.weight_kg}kg, ${s.age}y - ${s.race})`;
          card.onclick = () => loadBenchmarkPreset(s.id);
          card.innerHTML = `
            <img src="${s.front_img_url}" alt="Sub ${s.id}" class="thumb-img" onerror="this.src='/static/samples/sujit_dataset/0/front_img.jpg'" />
            <div class="thumb-info">
              <span class="thumb-id">#${s.id} <small class="${isFem ? 'fem' : 'mal'}">${isFem ? '♀' : '♂'}</small></span>
              <span class="thumb-dims">${s.height_cm}cm</span>
            </div>
          `;
          stripEl.appendChild(card);
        });
      }
    }
  } catch (err) {
    console.warn('[Dataset] Falling back to default list:', err);
    if (selectEl) {
      selectEl.innerHTML = `
        <option value="">-- Select Subject from Dataset (0 to 20) --</option>
        <option value="0">Subject 0 (♀ female, 159.0cm, 49.0kg, 34y - latino)</option>
        <option value="1">Subject 1 (♀ female, 157.0cm, 64.0kg, 33y - latino)</option>
        <option value="2">Subject 2 (♂ male, 165.0cm, 78.0kg)</option>
        <option value="3">Subject 3 (♂ male, 152.0cm, 43.0kg, 19y - indian)</option>
        <option value="4">Subject 4 (♂ male, 176.0cm, 83.0kg, 23y - caucasian)</option>
        <option value="5">Subject 5 (♀ female, 159.0cm, 89.0kg)</option>
        <option value="6">Subject 6 (♀ female, 155.0cm, 54.0kg)</option>
        <option value="16">Subject 16 (♂ male, 175.0cm, 80.0kg)</option>
      `;
    }
  }
}

function onPresetSelectChange(e) {
  const val = e.target.value;
  if (val !== "") {
    loadBenchmarkPreset(val);
  }
}

async function loadSelectedDatasetSubject() {
  const selectEl = document.getElementById('datasetSubjectSelect');
  if (!selectEl || !selectEl.value) {
    alert("Please select a subject from the dataset dropdown first.");
    return;
  }
  await loadBenchmarkPreset(selectEl.value);
}

async function loadBenchmarkPreset(subId) {
  const sId = String(subId);
  const selectEl = document.getElementById('datasetSubjectSelect');
  if (selectEl) selectEl.value = sId;

  // Highlight active chip
  const chips = document.querySelectorAll('.chip-btn');
  chips.forEach(c => {
    if (c.getAttribute('onclick')?.includes(`(${sId})`)) {
      c.classList.add('active');
    } else {
      c.classList.remove('active');
    }
  });

  // Highlight active thumb card in carousel strip
  document.querySelectorAll('.dataset-thumb-card').forEach(c => {
    if (c.id === `thumbCard_${sId}`) {
      c.classList.add('active');
      c.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
    } else {
      c.classList.remove('active');
    }
  });

  try {
    // 1. Fetch Subject Ground Truth Measurements
    let subData = null;
    try {
      const res = await fetch(`/api/dataset/subject/${sId}`);
      if (res.ok) subData = await res.json();
    } catch (_) {}

    if (!subData) {
      const res = await fetch(`/static/samples/sujit_dataset/${sId}/measurements.json`);
      const rawMeas = await res.json();
      const cleaned = {};
      for (const [k, v] of Object.entries(rawMeas)) {
        cleaned[k] = typeof v === 'string' ? v.replace('_tbr', '').trim() : v;
      }
      subData = {
        id: sId,
        front_img_url: `/static/samples/sujit_dataset/${sId}/front_img.jpg`,
        side_img_url: `/static/samples/sujit_dataset/${sId}/side_img.jpg`,
        selfie_img_url: `/static/samples/sujit_dataset/${sId}/selfie_img.jpg`,
        measurements_unit: "cm",
        weight_unit: "kg",
        measurements: cleaned
      };
    }

    currentGroundTruth = subData.measurements;
    currentSubjectId = sId;

    // 2. Update Dataset Subject Banner
    const banner = document.getElementById('datasetSubjectBanner');
    const titleEl = document.getElementById('bannerSubTitle');
    const metaEl = document.getElementById('bannerSubMeta');
    if (banner && titleEl && metaEl) {
      banner.classList.remove('hidden');
      titleEl.textContent = `Subject ${sId} Loaded (Ground Truth Linked)`;
      const m = subData.measurements;
      metaEl.textContent = `${m.gender || 'Unknown'} · ${m.age || '--'}y · ${m.height || '--'} cm · ${m.weight || '--'} kg · ${m.race || ''} · ${m.profession || ''}`;
    }

    // 3. Load Front Image into selectedFile & Preview
    try {
      const fRes = await fetch(`/static/samples/sujit_dataset/${sId}/front_img.jpg`);
      const fB = await fRes.blob();
      selectedFile = new File([fB], `subject_${sId}_front.jpg`, { type: 'image/jpeg' });
      const fImg = document.getElementById('filePreviewImg');
      fImg.src = URL.createObjectURL(fB);
      fImg.classList.remove('hidden');
      document.getElementById('dropzoneContent').classList.add('hidden');
      document.getElementById('previewContainer').classList.remove('hidden');
    } catch (e) {
      console.error("Failed to load front image:", e);
    }

    // 4. Load Side Image into selectedSideFile & Preview
    try {
      const sRes = await fetch(`/static/samples/sujit_dataset/${sId}/side_img.jpg`);
      const sB = await sRes.blob();
      selectedSideFile = new File([sB], `subject_${sId}_side.jpg`, { type: 'image/jpeg' });
      const sImg = document.getElementById('sidePreviewImg');
      sImg.src = URL.createObjectURL(sB);
      sImg.classList.remove('hidden');
      document.getElementById('sideDropzoneContent').classList.add('hidden');
      document.getElementById('sidePreviewContainer').classList.remove('hidden');
    } catch (e) {
      console.error("Failed to load side image:", e);
    }

    // 5. Pre-fill Biometrics (Metric Units from Dataset: cm & kg)
    const m = subData.measurements;
    const h = parseFloat(m.height || 0);
    const w = parseFloat(m.weight || 0);
    const g = (m.gender || 'auto').toLowerCase();

    const hInput = document.getElementById('knownHeightInput');
    const wInput = document.getElementById('knownWeightInput');
    const gSelect = document.getElementById('genderSelect');

    if (hInput && h > 0) {
      hInput.value = currentUnitSystem === 'in' ? (h * 0.393701).toFixed(1) : h.toFixed(1);
    }
    if (wInput && w > 0) {
      wInput.value = currentUnitSystem === 'in' ? (w * 2.20462).toFixed(1) : w.toFixed(1);
    }
    if (gSelect) {
      if (g.includes('female')) gSelect.value = 'female';
      else if (g.includes('male')) gSelect.value = 'male';
      else gSelect.value = 'auto';
    }

    const btnAnalyze = document.getElementById('btnAnalyze');
    if (btnAnalyze) btnAnalyze.disabled = false;

    console.log(`[Dataset] Subject ${sId} loaded with ground truth (cm/kg)`);
  } catch (err) {
    console.error("[Dataset] Error loading preset:", err);
  }
}

// === Dataset Ground-Truth vs AI Model Verification Table ===
function renderDatasetEvaluationTable() {
  const evalCard = document.getElementById('datasetEvalCard');
  const tbody = document.getElementById('evalTableBody');
  const accEl = document.getElementById('evalOverallAccuracy');
  const maeEl = document.getElementById('evalOverallMae');
  const metaEl = document.getElementById('evalSubjectMeta');

  if (!evalCard || !tbody || !currentGroundTruth || !currentMeasurements) return;

  evalCard.classList.remove('hidden');

  if (metaEl && currentSubjectId !== null) {
    metaEl.textContent = `Subject ${currentSubjectId} Benchmark Validation (Units: ${currentUnitSystem === 'in' ? 'Inches' : 'Centimeters'})`;
  }

  const metricDefs = [
    { key: 'height',                      label: 'Total Height (Stature)',  truthKey: 'height' },
    { key: 'shoulder_width_cm',          label: 'Shoulder Width',          truthKey: 'shoulder_width_cm' },
    { key: 'chest_circumference_cm',     label: 'Chest Circumference',     truthKey: 'chest_circumference_cm' },
    { key: 'under_chest_circumference_cm',label: 'Under-Chest (Band)',      truthKey: 'under_chest_circumference_cm' },
    { key: 'waist_circumference_cm',     label: 'Waist Circumference',     truthKey: 'waist_circumference_cm' },
    { key: 'hips_circumference_cm',      label: 'Hips Circumference',      truthKey: 'hips_circumference_cm' },
    { key: 'pelvis_circumference_cm',    label: 'Pelvis Circumference',    truthKey: 'pelvis_circumference_cm' },
    { key: 'front_build_cm',             label: 'Front Build',             truthKey: 'front_build_cm' },
    { key: 'neck_waist_length_front_cm', label: 'Neck-Waist (Front)',      truthKey: 'neck_waist_length_front_cm' },
    { key: 'arm_length_cm',              label: 'Arm Length',              truthKey: 'arm_length_cm' },
    { key: 'leg_length_cm',              label: 'Leg Length (Outseam)',    truthKey: 'leg_length_cm' },
    { key: 'thigh_circumference_cm',     label: 'Thigh Circumference',     truthKey: 'thigh_circumference_cm' },
    { key: 'neck_circumference_cm',      label: 'Neck Circumference',      truthKey: 'neck_circumference_cm' },
  ];

  let totalAcc = 0;
  let totalAbsErr = 0;
  let count = 0;
  let html = '';

  const scale = currentUnitSystem === 'in' ? 0.393701 : 1.0;
  const unitLabel = currentUnitSystem;

  metricDefs.forEach(item => {
    let rawTruth = currentGroundTruth[item.truthKey];
    if (rawTruth === undefined && item.truthKey === 'height') {
      rawTruth = currentGroundTruth['height_cm'];
    }
    if (typeof rawTruth === 'string') {
      rawTruth = rawTruth.replace('_tbr', '').trim();
    }
    const truthCm = parseFloat(rawTruth);
    const predCm = parseFloat(currentMeasurements[item.key]);

    if (!isNaN(truthCm) && truthCm > 0 && !isNaN(predCm) && predCm > 0) {
      const truthDisp = truthCm * scale;
      const predDisp = predCm * scale;
      const deltaDisp = predDisp - truthDisp;
      const absErrCm = Math.abs(predCm - truthCm);
      const acc = Math.max(0, 100 - (absErrCm / truthCm) * 100);

      totalAcc += acc;
      totalAbsErr += absErrCm;
      count++;

      const deltaClass = absErrCm <= 2.0 ? 'good' : (absErrCm <= 5.0 ? 'moderate' : 'warning');
      const accBadgeClass = acc >= 95 ? 'high' : (acc >= 90 ? 'medium' : 'low');
      const sign = deltaDisp > 0 ? '+' : '';

      html += `
        <tr class="eval-row">
          <td class="eval-metric-name">${item.label}</td>
          <td class="eval-truth-val">${truthDisp.toFixed(1)} <small>${unitLabel}</small></td>
          <td class="eval-pred-val">${predDisp.toFixed(1)} <small>${unitLabel}</small></td>
          <td class="eval-delta-val ${deltaClass}">${sign}${deltaDisp.toFixed(1)} <small>${unitLabel}</small></td>
          <td style="text-align: right;"><span class="eval-acc-badge ${accBadgeClass}">${acc.toFixed(1)}%</span></td>
        </tr>
      `;
    }
  });

  tbody.innerHTML = html;

  if (count > 0) {
    const meanAcc = totalAcc / count;
    const meanErr = (totalAbsErr / count) * scale;
    if (accEl) accEl.textContent = `${meanAcc.toFixed(1)}%`;
    if (maeEl) maeEl.textContent = `±${meanErr.toFixed(1)} ${unitLabel}`;
  }
}

// Export Comprehensive Biometric & Body Composition Data Report
function exportData() {
  if (!currentMeasurements) return;
  const datasetFormat = {
    arm_length_cm: String(currentMeasurements['arm_length_cm'] || ''),
    chest_circumference_cm: String(currentMeasurements['chest_circumference_cm'] || ''),
    front_build_cm: String(currentMeasurements['front_build_cm'] || ''),
    hips_circumference_cm: String(currentMeasurements['hips_circumference_cm'] || ''),
    leg_length_cm: String(currentMeasurements['leg_length_cm'] || ''),
    neck_circumference_cm: String(currentMeasurements['neck_circumference_cm'] || ''),
    neck_waist_length_front_cm: String(currentMeasurements['neck_waist_length_front_cm'] || ''),
    pelvis_circumference_cm: String(currentMeasurements['pelvis_circumference_cm'] || ''),
    shoulder_width_cm: String(currentMeasurements['shoulder_width_cm'] || ''),
    thigh_circumference_cm: String(currentMeasurements['thigh_circumference_cm'] || ''),
    under_chest_circumference_cm: String(currentMeasurements['under_chest_circumference_cm'] || ''),
    waist_circumference_cm: String(currentMeasurements['waist_circumference_cm'] || ''),
    height: String(currentMeasurements['height'] || currentMeasurements['stature_cm'] || ''),
    weight: String(document.getElementById('knownWeightInput')?.value || (currentGroundTruth?.weight || '')),
    gender: String(document.getElementById('genderSelect')?.value || (currentGroundTruth?.gender || '')),
    age: String(currentGroundTruth?.age || ''),
    race: String(currentGroundTruth?.race || ''),
    profession: String(currentGroundTruth?.profession || '')
  };

  const reportPayload = {
    timestamp: new Date().toISOString(),
    standard: "Body Measurements Dataset (sujit_dataset) / ISO 7250",
    measurement_units: "cm",
    weight_unit: "kg",
    subject_id: currentSubjectId,
    dataset_schema_measurements: datasetFormat,
    ground_truth_reference: currentGroundTruth || {},
    clinical_body_composition: currentBodyComp || {},
    validation_audit: currentValidation || {}
  };
  const jsonStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(reportPayload, null, 2));
  const downloadAnchor = document.createElement('a');
  downloadAnchor.setAttribute("href", jsonStr);
  downloadAnchor.setAttribute("download", `Human3D_Dataset_Report_${currentSubjectId || 'Custom'}.json`);
  document.body.appendChild(downloadAnchor);
  downloadAnchor.click();
  downloadAnchor.remove();
}

