import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { PhysiDrape, GARMENT_PARAMS } from './physidrape.js';

// Application State
let scene, camera, renderer, controls;
let avatarGroup = null;
let clothSim = null;
let clothMesh = null;
let particleSystem = null;

let currentGarment = 'shirt';
let currentGarmentColor = 0xff3366; // default pinkish-red

// Avatar stature cache for physics anchoring
let statureHeight = 1.75;
let shoulderWidth = 0.42;

// Holographic ShaderMaterial
const hologramMaterial = new THREE.ShaderMaterial({
  vertexShader: `
    varying vec3 vNormal;
    varying vec3 vViewDir;
    void main() {
      vNormal = normalize(normalMatrix * normal);
      vec4 worldPos = modelViewMatrix * vec4(position, 1.0);
      vViewDir = normalize(-worldPos.xyz);
      gl_Position = projectionMatrix * worldPos;
    }
  `,
  fragmentShader: `
    varying vec3 vNormal;
    varying vec3 vViewDir;
    uniform vec3 glowColor;
    uniform float glowIntensity;
    void main() {
      float fresnel = pow(1.0 - dot(vNormal, vViewDir), 3.0);
      vec3 color = mix(vec3(0.0), glowColor, fresnel * glowIntensity);
      gl_FragColor = vec4(color, fresnel * 0.85);
    }
  `,
  uniforms: {
    glowColor: { value: new THREE.Color(0x00d4ff) },
    glowIntensity: { value: 1.5 }
  },
  transparent: true,
  depthWrite: false,
  side: THREE.DoubleSide
});

// Initialize Three.js Scene
function initScene() {
  const container = document.getElementById('canvas-container');
  const w = container.clientWidth;
  const h = container.clientHeight;

  scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x0a0a0f, 0.08);

  // Camera Setup (Eye level is ~1.3m relative to floor, target centered)
  camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 100);
  camera.position.set(0, 1.3, 2.5);

  // Renderer Setup
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(w, h);
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.shadowMap.enabled = true;
  container.appendChild(renderer.domElement);

  // Controls Setup
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;
  controls.maxPolarAngle = Math.PI / 2 + 0.05; // don't go below floor
  controls.minDistance = 0.5;
  controls.maxDistance = 10;
  controls.target.set(0, 0.95, 0);

  // 3-Point Holographic Lighting Setup
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);
  keyLight.position.set(2, 4, 3);
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0x8888ff, 0.4);
  fillLight.position.set(-2, 2, 2);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0x00d4ff, 0.6);
  rimLight.position.set(0, 3, -3);
  scene.add(rimLight);

  const ambientLight = new THREE.AmbientLight(0x111122, 0.8);
  scene.add(ambientLight);

  // Floor Plane (Reflective style grid)
  const gridHelper = new THREE.GridHelper(20, 40, 0x00d4ff, 0x1a1a2e);
  gridHelper.position.y = 0;
  scene.add(gridHelper);

  const floorGeo = new THREE.PlaneGeometry(20, 20);
  const floorMat = new THREE.MeshStandardMaterial({
    color: 0x050508,
    roughness: 0.1,
    metalness: 0.8,
    side: THREE.DoubleSide
  });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  // Ambient Drift Particle Field
  const particleCount = 50;
  const particlesGeo = new THREE.BufferGeometry();
  const positions = new Float32Array(particleCount * 3);

  for (let i = 0; i < particleCount; i++) {
    positions[i * 3] = (Math.random() - 0.5) * 6;     // X
    positions[i * 3 + 1] = Math.random() * 3;          // Y
    positions[i * 3 + 2] = (Math.random() - 0.5) * 6; // Z
  }

  particlesGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const particleMat = new THREE.PointsMaterial({
    color: 0x00d4ff,
    size: 0.03,
    transparent: true,
    opacity: 0.6,
    blending: THREE.AdditiveBlending
  });

  particleSystem = new THREE.Points(particlesGeo, particleMat);
  scene.add(particleSystem);

  // Window Resize
  window.addEventListener('resize', onWindowResize);
}

function onWindowResize() {
  const container = document.getElementById('canvas-container');
  const w = container.clientWidth;
  const h = container.clientHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}

// Particle field animation
function animateParticles(t) {
  if (!particleSystem) return;
  const positionAttr = particleSystem.geometry.getAttribute('position');
  const positions = positionAttr.array;

  for (let i = 0; i < positions.length / 3; i++) {
    // slow upward drift and sine wave horizontal drift
    positions[i * 3 + 1] += 0.0015;
    positions[i * 3] += 0.0005 * Math.sin(t + i);
    
    // Reset particles if they float too high
    if (positions[i * 3 + 1] > 3) {
      positions[i * 3 + 1] = 0;
      positions[i * 3] = (Math.random() - 0.5) * 6;
      positions[i * 3 + 2] = (Math.random() - 0.5) * 6;
    }
  }
  positionAttr.needsUpdate = true;
}

// Procedural Gait Animation Loop
function animateWalkCycle(avatar, t) {
  const T = 1.2; // walking period in seconds
  const omega = (2 * Math.PI) / T;

  const leftHip = avatar.getObjectByName('leftHip') || avatar.getObjectByName('L_Hip');
  const rightHip = avatar.getObjectByName('rightHip') || avatar.getObjectByName('R_Hip');
  const leftKnee = avatar.getObjectByName('leftKnee') || avatar.getObjectByName('L_Knee');
  const rightKnee = avatar.getObjectByName('rightKnee') || avatar.getObjectByName('R_Knee');

  if (leftHip && rightHip) {
    // Real joint skeleton animation if SMPL-X exists
    leftHip.rotation.x = 0.18 * Math.sin(omega * t);
    rightHip.rotation.x = -0.18 * Math.sin(omega * t);
    
    if (leftKnee && rightKnee) {
      leftKnee.rotation.x = 0.22 * Math.max(0, Math.sin(omega * t + Math.PI / 4));
      rightKnee.rotation.x = 0.22 * Math.max(0, Math.sin(omega * t + Math.PI / 4 + Math.PI));
    }
  } else {
    // Fallback: Bob and rotate for placeholder ellipsoid
    avatar.position.y = 0.025 * Math.sin(omega * 2 * t);
    avatar.rotation.y = t * 0.15; // slow spin
  }
}

// Initialize / Update Garment Draping Physics
function updateGarmentDrape(garmentType = 'shirt') {
  if (clothMesh) {
    scene.remove(clothMesh);
    clothMesh.geometry.dispose();
  }

  clothSim = new PhysiDrape();
  window.currentGarmentType = garmentType;

  if (window.currentAvatar) {
    const avatarBox = new THREE.Box3().setFromObject(window.currentAvatar);
    const avatarHeight = avatarBox.max.y - avatarBox.min.y;
    const avatarFloorY = avatarBox.min.y;

    clothSim.initGarmentOnAvatar(garmentType, {
        shoulderY: avatarFloorY + avatarHeight * 0.85,
        hipY:      avatarFloorY + avatarHeight * 0.48,
        width:     avatarHeight * 0.30,
        depth:     avatarHeight * 0.14
    });
  } else {
    clothSim.initGarment(garmentType);
  }

  if (window.avatarMeasurements) {
    clothSim.updateCollidersFromBeta(
      window.avatarMeasurements.height,
      window.avatarMeasurements.shoulder
    );
  }

  window.clothSim = clothSim;

  const clothGeo = clothSim.toGeometry();
  const clothMat = new THREE.MeshStandardMaterial({
    color: currentGarmentColor,
    roughness: 0.7,
    metalness: 0.1,
    side: THREE.DoubleSide,
    flatShading: true // highlights PBD structure
  });

  clothMesh = new THREE.Mesh(clothGeo, clothMat);
  scene.add(clothMesh);
}

// Create Avatar from base64 image via Backend API
async function createAvatar(imageFile) {
  const uploadPanel = document.getElementById('dropzone');
  const scanStatus = document.getElementById('scan-status');
  const progressFill = document.getElementById('progress-fill');
  const statusText = document.getElementById('status-text');

  // 1. Enter scanning animation state
  uploadPanel.classList.add('hidden');
  scanStatus.classList.remove('hidden');
  progressFill.style.width = '0%';
  statusText.textContent = 'CONNECTING TO VERTO API...';
  statusText.parentElement.firstElementChild.className = 'status-dot orange';

  try {
    // Simulate progress bar scan line
    let progress = 0;
    const progressInterval = setInterval(() => {
      progress = Math.min(progress + 8, 90);
      progressFill.style.width = `${progress}%`;
    }, 150);

    const base64 = await fileToBase64(imageFile);
    
    // Create random user ID
    const userId = 'usr_' + Math.random().toString(36).substring(2, 9);
    
    statusText.textContent = 'EXTRACTING KEYPOINTS...';
    
    // POST request to backend API
    const response = await fetch('http://localhost:8000/api/mesh-lite', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: base64, user_id: userId })
    });

    if (!response.ok) {
      const errData = await response.json();
      throw new Error(errData.detail || 'Reconstruction failed.');
    }

    const data = await response.json();
    clearInterval(progressInterval);
    progressFill.style.width = '100%';
    statusText.textContent = 'CONSTRUCTING 3D MESH...';

    // Store measurements derived from beta or backend-computed measurements
    const b0 = data.beta[0] || 0.0;
    const b1 = data.beta[1] || 0.0;
    if (data.measurements) {
        window.avatarMeasurements = {
            height: data.measurements.stature_height_cm,
            shoulder: data.measurements.shoulder_width_cm
        };
    } else {
        window.avatarMeasurements = {
            height: (1.75 + b0 * 0.10) * 100,
            shoulder: (0.42 + b1 * 0.05) * 100
        };
    }

    // Load GLB avatar model
    loadAvatar(`http://localhost:8000${data.avatar_glb_url}`);

    // Update local proportions for physics alignment
    displayMeasurements(data.beta, data.measurements);

    // Hide scanning panel
    scanStatus.classList.add('hidden');
    uploadPanel.classList.remove('hidden');
    statusText.textContent = 'HOLO-RENDER RUNNING';
    statusText.parentElement.firstElementChild.className = 'status-dot green';
    
    // Update FitScore panel
    updateFitScore(data.beta);

  } catch (err) {
    console.error(err);
    alert(`Error: ${err.message}`);
    scanStatus.classList.add('hidden');
    uploadPanel.classList.remove('hidden');
    statusText.textContent = 'SYSTEM STANDBY';
    statusText.parentElement.firstElementChild.className = 'status-dot orange';
  }
}

function loadAvatar(glbUrl) {
    const loader = new GLTFLoader();
    loader.load(glbUrl,
        (gltf) => {
            const avatar = gltf.scene;

            // Force add a visible test mesh at avatar position to confirm scene placement
            const testGeo = new THREE.SphereGeometry(0.3, 8, 8);
            const testMat = new THREE.MeshBasicMaterial({ color: 0xff0000 });
            const testSphere = new THREE.Mesh(testGeo, testMat);
            testSphere.position.set(0, 1.0, 0);
            scene.add(testSphere);
            window.testSphere = testSphere;

            // Log every object in the loaded GLB
            let meshCount = 0;
            avatar.traverse(obj => {
                console.log('GLB object:', obj.type, obj.name, obj.isMesh);
                if (obj.isMesh) {
                    meshCount++;
                    obj.material = new THREE.MeshPhongMaterial({
                        color: new THREE.Color(0x00d4ff),
                        emissive: new THREE.Color(0x004455),
                        transparent: true,
                        opacity: 0.6,
                        side: THREE.DoubleSide,
                        depthWrite: false
                    });
                    obj.visible = true;
                    obj.frustumCulled = false;
                }
            });
            console.log('Total meshes found in GLB:', meshCount);

            const box = new THREE.Box3().setFromObject(avatar);
            const size = box.getSize(new THREE.Vector3());
            console.log('GLB size after upload:', size);
            console.log('GLB center:', box.getCenter(new THREE.Vector3()));

            if (size.y < 0.1) avatar.scale.setScalar(100);
            else if (size.y > 10) avatar.scale.setScalar(0.01);

            // Recompute after scale
            const box2 = new THREE.Box3().setFromObject(avatar);

            // Place feet on floor
            avatar.position.set(0, -box2.min.y, 0);
            avatar.frustumCulled = false;

            scene.add(avatar);

            // Get avatar feet position and height
            const avatarBox = new THREE.Box3().setFromObject(avatar);
            const avatarHeight = avatarBox.max.y - avatarBox.min.y;
            const avatarFloorY = avatarBox.min.y;

            console.log('Avatar height in scene:', avatarHeight);

            // Move removal and disposal of the old avatar to inside the loader success callback after the new one is added
            if (window.currentAvatar) {
                scene.remove(window.currentAvatar);
                window.currentAvatar.traverse(obj => {
                    if (obj.isMesh) {
                        obj.geometry.dispose();
                        obj.material.dispose();
                    }
                });
            }

            if (avatarGroup) {
                scene.remove(avatarGroup);
                avatarGroup.traverse(obj => {
                    if (obj.isMesh) {
                        obj.geometry.dispose();
                        obj.material.dispose();
                    }
                });
                avatarGroup = null;
            }

            window.currentAvatar = avatar;

            // Reinitialise garment drape to anchor correctly to this avatar
            const type = window.currentGarmentType || currentGarment || 'shirt';
            updateGarmentDrape(type);
        },
        undefined,
        (error) => {
            console.error('GLB failed to load:', error);
            // Keep whatever was showing before — do NOT clear the scene
        }
    );
}

// Convert files to base64 strings
function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.readAsDataURL(file);
    reader.onload = () => resolve(reader.result);
    reader.onerror = (error) => reject(error);
  });
}

// Map beta vector components to measurements and display them
function displayMeasurements(beta, measurements) {
  if (measurements) {
    statureHeight = measurements.stature_height_cm / 100;
    shoulderWidth = measurements.shoulder_width_cm / 100;
    const torsoHeight = measurements.torso_height_cm / 100;
    const inseam = measurements.leg_inseam_cm / 100;

    document.getElementById('m-height').textContent = `${measurements.stature_height_cm.toFixed(1)} cm`;
    document.getElementById('m-shoulder').textContent = `${measurements.shoulder_width_cm.toFixed(1)} cm`;
    document.getElementById('m-torso').textContent = `${measurements.torso_height_cm.toFixed(1)} cm`;
    document.getElementById('m-inseam').textContent = `${measurements.leg_inseam_cm.toFixed(1)} cm`;
    return;
  }
  // beta[0] height, beta[1] width, beta[2] depth
  const b0 = beta[0] || 0.0;
  const b1 = beta[1] || 0.0;
  
  statureHeight = 1.75 + b0 * 0.10;
  shoulderWidth = 0.42 + b1 * 0.05;
  const torsoHeight = statureHeight * 0.35;
  const inseam = statureHeight * 0.47;

  document.getElementById('m-height').textContent = `${(statureHeight * 100).toFixed(1)} cm`;
  document.getElementById('m-shoulder').textContent = `${(shoulderWidth * 100).toFixed(1)} cm`;
  document.getElementById('m-torso').textContent = `${(torsoHeight * 100).toFixed(1)} cm`;
  document.getElementById('m-inseam').textContent = `${(inseam * 100).toFixed(1)} cm`;
}

// Update the circular progress FitScore UI
function updateFitScore(beta) {
  const b0 = Math.abs(beta[0] || 0.0);
  const b1 = Math.abs(beta[1] || 0.0);

  let score = 92;
  let label = '✓ Great Fit';
  let strokeColor = '#00cc66';

  if (b0 > 1.5 || b1 > 1.0) {
    score = 45;
    label = '✗ Size Up';
    strokeColor = '#ff4444';
  } else if (b0 > 0.8 || b1 > 0.5) {
    score = 72;
    label = '~ Check Details';
    strokeColor = '#ffaa00';
  }

  // Animate SVG stroke fill
  const strokeDash = `${score}, 100`;
  const scoreFill = document.getElementById('score-fill');
  scoreFill.style.stroke = strokeColor;
  scoreFill.style.strokeDasharray = strokeDash;

  const scoreNumber = document.getElementById('score-number');
  scoreNumber.textContent = `${score}%`;
  scoreNumber.style.color = strokeColor;

  const scoreLabel = document.getElementById('score-label');
  scoreLabel.textContent = label;
  scoreLabel.style.color = strokeColor;
}

// Build list of color swatches dynamically
function setupColorSwatches() {
  const colors = [
    { hex: '#00d4ff', name: 'Cyan Glow' },
    { hex: '#ff3366', name: 'Coral Red' },
    { hex: '#e60067', name: 'Magenta' },
    { hex: '#ffaa00', name: 'Amber Gold' },
    { hex: '#8a2be2', name: 'Electric Violet' },
    { hex: '#f0f0f5', name: 'Platinum White' }
  ];

  const swatchesContainer = document.getElementById('color-swatches');
  swatchesContainer.innerHTML = '';

  colors.forEach((col, idx) => {
    const swatch = document.createElement('button');
    swatch.className = `swatch ${idx === 1 ? 'active' : ''}`;
    swatch.style.backgroundColor = col.hex;
    swatch.style.setProperty('--swatch-glow-color', col.hex);
    swatch.title = col.name;

    swatch.onclick = () => {
      // Toggle active states
      document.querySelectorAll('.swatch').forEach(s => s.classList.remove('active'));
      swatch.classList.add('active');

      currentGarmentColor = col.hex;
      if (clothMesh) {
        clothMesh.material.color.setHex(parseInt(col.hex.replace('#', '0x')));
      }
    };

    swatchesContainer.appendChild(swatch);
  });
}

// Drag and drop event setup for dropzone
function setupDropzone() {
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');

  dropzone.onclick = () => fileInput.click();

  fileInput.onchange = (e) => {
    if (fileInput.files.length > 0) {
      createAvatar(fileInput.files[0]);
    }
  };

  dropzone.ondragover = (e) => {
    e.preventDefault();
    dropzone.style.borderColor = '#00d4ff';
    dropzone.style.backgroundColor = 'rgba(0, 212, 255, 0.05)';
  };

  dropzone.ondragleave = (e) => {
    e.preventDefault();
    dropzone.style.borderColor = 'rgba(0, 212, 255, 0.15)';
    dropzone.style.backgroundColor = 'rgba(0, 0, 0, 0.2)';
  };

  dropzone.ondrop = (e) => {
    e.preventDefault();
    dropzone.style.borderColor = 'rgba(0, 212, 255, 0.15)';
    dropzone.style.backgroundColor = 'rgba(0, 0, 0, 0.2)';

    if (e.dataTransfer.files.length > 0) {
      createAvatar(e.dataTransfer.files[0]);
    }
  };
}

// Setup Garment selection button events
function setupGarmentButtons() {
  const buttons = document.querySelectorAll('.btn-garment');
  buttons.forEach((btn) => {
    btn.onclick = () => {
      buttons.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');

      currentGarment = btn.getAttribute('data-garment');
      updateGarmentDrape(currentGarment);
    };
  });
}

// Setup Buy button redirect
function setupBuyButton() {
  const btn = document.getElementById('btn-buy');
  btn.onclick = () => {
    window.open('https://www.myntra.com', '_blank');
  };
}

// Setup FPS counter
let fpsLastTime = performance.now();
let fpsFrames = 0;
function updateFPS() {
  fpsFrames++;
  const now = performance.now();
  if (now >= fpsLastTime + 1000) {
    const fps = Math.round((fpsFrames * 1000) / (now - fpsLastTime));
    document.getElementById('fps-counter').textContent = fps;
    fpsFrames = 0;
    fpsLastTime = now;
  }
}

// Main Animation loop
const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const t = clock.getElapsedTime();

  // 1. Procedural walking gait / fallback bobbing
  const targetAvatar = window.currentAvatar || avatarGroup;
  if (targetAvatar) {
    animateWalkCycle(targetAvatar, t);
  }

  // 2. Physics Cloth simulation step
  if (clothSim && clothMesh && targetAvatar) {
    const cols = clothSim.params.cols;
    const rows = clothSim.params.rows;
    const { width, depth, shoulderY } = clothSim.params;

    // Calculate scale factor relative to default avatar (height 1.75m, shoulder 0.42m)
    const currentHeight = window.avatarMeasurements ? window.avatarMeasurements.height / 100 : 1.75;
    const currentShoulder = window.avatarMeasurements ? window.avatarMeasurements.shoulder / 100 : 0.42;

    const scaleY = currentHeight / 1.75;
    const scaleX = currentShoulder / 0.42;

    const scaledShoulderY = shoulderY * scaleY;
    const scaledWidth = width * scaleX;

    const frontOffset = 0;
    const backOffset = rows * cols;

    // Align front pinned particles (row = 0) to follow moving avatar
    for (let c = 0; c < cols; c++) {
      const p = clothSim.particles[frontOffset + c];
      const localX = (c / (cols - 1) - 0.5) * scaledWidth;
      const localY = scaledShoulderY;
      const localZ = (depth / 2) * scaleX;

      const localPos = new THREE.Vector3(localX, localY, localZ);
      localPos.applyQuaternion(targetAvatar.quaternion);
      localPos.add(targetAvatar.position);

      p.x = localPos.x;
      p.y = localPos.y;
      p.z = localPos.z;
    }

    // Align back pinned particles (row = 0) to follow moving avatar
    for (let c = 0; c < cols; c++) {
      const p = clothSim.particles[backOffset + c];
      const localX = (c / (cols - 1) - 0.5) * scaledWidth;
      const localY = scaledShoulderY;
      const localZ = (-depth / 2) * scaleX;

      const localPos = new THREE.Vector3(localX, localY, localZ);
      localPos.applyQuaternion(targetAvatar.quaternion);
      localPos.add(targetAvatar.position);

      p.x = localPos.x;
      p.y = localPos.y;
      p.z = localPos.z;
    }

    // Solve step and update geometry
    clothSim.step(targetAvatar);
    clothSim.updateGeometry(clothMesh.geometry);
  }

  // 3. Ambient point drifts
  animateParticles(t);

  // 4. Render
  controls.update();
  renderer.render(scene, camera);
  updateFPS();
}

// Start App
window.onload = () => {
  initScene();
  setupColorSwatches();
  setupDropzone();
  setupGarmentButtons();
  setupBuyButton();
  
  // Set default fallback ellipse placeholder avatar
  avatarGroup = new THREE.Group();
  scene.add(avatarGroup);
  
  const ellipsoidGeo = new THREE.SphereGeometry(1, 32, 16);
  ellipsoidGeo.scale(0.25, 0.875, 0.15); // Stature height matches ~1.75m
  const placeholderMesh = new THREE.Mesh(ellipsoidGeo, hologramMaterial);
  placeholderMesh.position.y = 0.875;
  avatarGroup.add(placeholderMesh);
  
  // Create first drape
  updateGarmentDrape(currentGarment);
  
  // Launch render loop
  animate();
};
