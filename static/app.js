let currentMode = 'photo';
let selectedFile = null;
let currentMeasurements = null;

// Tab Switch
function switchMode(mode) {
  currentMode = mode;
  document.getElementById('tabPhoto').classList.toggle('active', mode === 'photo');
  document.getElementById('tabVideo').classList.toggle('active', mode === 'video');
  
  const hint = document.getElementById('inputHint');
  const input = document.getElementById('fileInput');
  const uploadIcon = document.getElementById('uploadIcon');

  if (mode === 'photo') {
    hint.textContent = 'JPG, PNG, WebP Supported';
    input.setAttribute('accept', 'image/*');
    uploadIcon.setAttribute('data-lucide', 'image-plus');
  } else {
    hint.textContent = 'MP4, AVI, MOV Supported';
    input.setAttribute('accept', 'video/*');
    uploadIcon.setAttribute('data-lucide', 'video');
  }
  lucide.createIcons();
  clearFile();
}

// Drag & Drop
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
    { pct: 10, text: 'Preprocessing Image...', sub: 'Resizing & YOLOv8 Human Detection' },
    { pct: 25, text: 'Extracting DINOv3 Features...', sub: 'Vision Transformer Forward Pass (CPU)' },
    { pct: 50, text: 'Running SAM 3D Body Decoder...', sub: '3D Pose & Shape Recovery (this is the slow step)' },
    { pct: 70, text: 'Computing 3D Mesh Vertices...', sub: 'MHR Rig — 10,475 Vertices' },
    { pct: 85, text: 'Extracting Body Measurements...', sub: 'Convex Hull Slicing & Circumferences' },
    { pct: 93, text: 'Finalizing Results...', sub: 'Rendering 3D Mesh Overlay' },
  ];
  let stageIdx = 0;

  // Fast progress: reaches ~93% over ~20 seconds
  const progressInterval = setInterval(() => {
    if (currentProgress < 93) {
      const increment = currentProgress < 30 ? 6 : currentProgress < 70 ? 4 : 2;
      currentProgress = Math.min(currentProgress + increment, 93);
      
      progressPercent.textContent = `${Math.round(currentProgress)}%`;
      progressBarFill.style.width = `${currentProgress}%`;

      // Update stage text
      while (stageIdx < stages.length - 1 && currentProgress >= stages[stageIdx + 1].pct) {
        stageIdx++;
      }
      loaderStatus.textContent = stages[stageIdx].text;
      loaderSub.textContent = stages[stageIdx].sub;
    }
  }, 1000);

  const formData = new FormData();
  formData.append('file', selectedFile);

  const endpoint = currentMode === 'photo' ? '/api/measure/photo' : '/api/measure/video';

  // Add 180-second timeout for CPU processing
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 180000);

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
    loaderSub.textContent = 'All measurements extracted successfully';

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
      alert('Request timed out after 2 minutes. The model may be too slow on CPU. Try a smaller image or check server logs.');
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
  
  // Flatten vertices
  const flatVerts = new Float32Array(vertices.length * 3);
  for (let i = 0; i < vertices.length; i++) {
    flatVerts[i * 3] = vertices[i][0];
    flatVerts[i * 3 + 1] = -vertices[i][1]; // Invert Y for standard 3D coordinate system
    flatVerts[i * 3 + 2] = -vertices[i][2];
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
  geometry.center();

  const material = new THREE.MeshStandardMaterial({
    color: 0x00e5ff,
    roughness: 0.35,
    metalness: 0.2,
    wireframe: isWireframe,
    side: THREE.DoubleSide
  });

  bodyMesh3D = new THREE.Mesh(geometry, material);
  scene3D.add(bodyMesh3D);

  resetCamera3D();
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

function toggleWireframe3D() {
  isWireframe = !isWireframe;
  const btn = document.getElementById('btnWireframe');
  if (btn) btn.classList.toggle('active', isWireframe);
  if (bodyMesh3D && bodyMesh3D.material) {
    bodyMesh3D.material.wireframe = isWireframe;
  }
}

// Display Results
function displayResults(data) {
  currentMeasurements = data.measurements;
  document.getElementById('emptyState').classList.add('hidden');
  document.getElementById('resultsContent').classList.remove('hidden');
  document.getElementById('btnExport').disabled = false;

  const renderBox = document.getElementById('renderBox');
  renderBox.classList.remove('hidden');

  // Render Interactive 3D Model Mesh
  if (data.mesh_3d && data.mesh_3d.vertices) {
    render3DMesh(data.mesh_3d.vertices, data.mesh_3d.faces);
  }

  const m = data.measurements;
  animateValue('mHeight', m['Height (cm)']);
  animateValue('mChest', m['Chest Circumference (cm)']);
  animateValue('mWaist', m['Waist Circumference (cm)']);
  animateValue('mHips', m['Hip Circumference (cm)']);
  animateValue('mShoulders', m['Shoulder Width (cm)']);
  animateValue('mInseam', m['Inseam (cm)']);
  animateValue('mArm', m['Arm Length (cm)']);
  if (m['Ankle Circumference (cm)'] !== undefined) animateValue('mAnkle', m['Ankle Circumference (cm)']);
  if (m['Foot Length (cm)'] !== undefined) animateValue('mFootLength', m['Foot Length (cm)']);
  if (m['Foot Width (cm)'] !== undefined) animateValue('mFootWidth', m['Foot Width (cm)']);
}

function animateValue(id, targetVal) {
  const el = document.getElementById(id);
  if (!el) return;
  let startVal = 0;
  const duration = 800;
  const stepTime = 20;
  const steps = duration / stepTime;
  const increment = (targetVal || 0) / steps;

  const timer = setInterval(() => {
    startVal += increment;
    if (startVal >= targetVal) {
      startVal = targetVal;
      clearInterval(timer);
    }
    el.innerHTML = `${startVal.toFixed(1)} <small>cm</small>`;
  }, stepTime);
}

// Export Data
function exportData() {
  if (!currentMeasurements) return;
  const jsonStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(currentMeasurements, null, 2));
  const downloadAnchor = document.createElement('a');
  downloadAnchor.setAttribute("href", jsonStr);
  downloadAnchor.setAttribute("download", "3D_Body_Measurements.json");
  document.body.appendChild(downloadAnchor);
  downloadAnchor.click();
  downloadAnchor.remove();
}
