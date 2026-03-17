import './style.css'
import * as THREE from 'three'
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision'

const MEDIAPIPE_VERSION = '0.10.32'
const WASM_ROOT = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`
const MODEL_ASSET_PATH =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'

const LEFT_EYE_OUTER = 33
const RIGHT_EYE_OUTER = 263

type TrackingSample = {
  x: number
  y: number
  z: number
}

type Baseline = {
  centerX: number
  centerY: number
  eyeDistance: number
}

const canvas = document.querySelector<HTMLCanvasElement>('#sceneCanvas')!
const video = document.querySelector<HTMLVideoElement>('#webcamPreview')!
const startButton = document.querySelector<HTMLButtonElement>('#startButton')!
const recenterButton = document.querySelector<HTMLButtonElement>('#recenterButton')!
const invertXCheckbox = document.querySelector<HTMLInputElement>('#invertXCheckbox')!
const sensitivitySlider = document.querySelector<HTMLInputElement>('#sensitivitySlider')!
const sensitivityValue = document.querySelector<HTMLOutputElement>('#sensitivityValue')!
const statusText = document.querySelector<HTMLElement>('#statusText')!
const trackingText = document.querySelector<HTMLElement>('#trackingText')!
const cameraText = document.querySelector<HTMLElement>('#cameraText')!

if (
  !canvas ||
  !video ||
  !startButton ||
  !recenterButton ||
  !invertXCheckbox ||
  !sensitivitySlider ||
  !sensitivityValue ||
  !statusText ||
  !trackingText ||
  !cameraText
) {
  throw new Error('Missing expected DOM nodes.')
}

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true })
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
renderer.outputColorSpace = THREE.SRGBColorSpace

const scene = new THREE.Scene()
scene.background = new THREE.Color(0x070a10)
scene.fog = new THREE.Fog(0x070a10, 9, 16)

const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 50)
const cameraTarget = new THREE.Vector3(0, 0, 0)
const defaultCameraZ = 4.8
camera.position.set(0, 0.2, defaultCameraZ)

const ambient = new THREE.AmbientLight(0xffffff, 0.85)
scene.add(ambient)

const dirA = new THREE.DirectionalLight(0xffffff, 2.3)
dirA.position.set(3, 4, 5)
scene.add(dirA)

const dirB = new THREE.DirectionalLight(0x88aaff, 1.2)
dirB.position.set(-3, 2, -4)
scene.add(dirB)

const subjectGroup = new THREE.Group()
scene.add(subjectGroup)

const pedestal = new THREE.Mesh(
  new THREE.CylinderGeometry(1.2, 1.35, 0.42, 64),
  new THREE.MeshStandardMaterial({ color: 0x1b2435, metalness: 0.45, roughness: 0.62 }),
)
pedestal.position.y = -1.2
subjectGroup.add(pedestal)

const knot = new THREE.Mesh(
  new THREE.TorusKnotGeometry(0.92, 0.26, 260, 36),
  new THREE.MeshStandardMaterial({ color: 0x8fa7ff, metalness: 0.55, roughness: 0.24 }),
)
subjectGroup.add(knot)

const wire = new THREE.LineSegments(
  new THREE.WireframeGeometry(new THREE.IcosahedronGeometry(1.55, 1)),
  new THREE.LineBasicMaterial({ color: 0x66ffd3, transparent: true, opacity: 0.34 }),
)
subjectGroup.add(wire)

const floor = new THREE.Mesh(
  new THREE.CircleGeometry(7, 80),
  new THREE.MeshStandardMaterial({ color: 0x0f1520, metalness: 0.12, roughness: 0.92 }),
)
floor.rotation.x = -Math.PI / 2
floor.position.y = -1.42
scene.add(floor)

let faceLandmarker: FaceLandmarker | null = null
let mediaStream: MediaStream | null = null
let isCameraRunning = false
let lastVideoTime = -1
let baseline: Baseline | null = null
let lastSeenAt = 0

const tracked: TrackingSample = { x: 0, y: 0, z: 0 }
const smoothed: TrackingSample = { x: 0, y: 0, z: 0 }

function updateStatus(text: string): void {
  statusText.textContent = text
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value))
}

function mapFaceToTracking(landmarks: Array<{ x: number; y: number }>): TrackingSample | null {
  const leftEye = landmarks[LEFT_EYE_OUTER]
  const rightEye = landmarks[RIGHT_EYE_OUTER]

  if (!leftEye || !rightEye) {
    return null
  }

  const centerX = (leftEye.x + rightEye.x) / 2
  const centerY = (leftEye.y + rightEye.y) / 2
  const eyeDistance = Math.hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y)

  if (!Number.isFinite(eyeDistance) || eyeDistance < 0.0001) {
    return null
  }

  if (!baseline) {
    baseline = { centerX, centerY, eyeDistance }
  }

  const sensitivity = Number(sensitivitySlider.value)
  const direction = invertXCheckbox.checked ? -1 : 1

  const normalizedX = direction * ((centerX - baseline.centerX) / Math.max(baseline.eyeDistance, 0.001)) * 3.2
  const normalizedY = ((centerY - baseline.centerY) / Math.max(baseline.eyeDistance, 0.001)) * 2.4
  const normalizedZ = ((eyeDistance / baseline.eyeDistance) - 1) * 5.0

  return {
    x: clamp(normalizedX * sensitivity, -1.5, 1.5),
    y: clamp(normalizedY * sensitivity, -1.25, 1.25),
    z: clamp(normalizedZ * sensitivity, -1.35, 1.35),
  }
}

async function createLandmarker(): Promise<FaceLandmarker> {
  const resolver = await FilesetResolver.forVisionTasks(WASM_ROOT)

  try {
    return await FaceLandmarker.createFromOptions(resolver, {
      baseOptions: {
        modelAssetPath: MODEL_ASSET_PATH,
        delegate: 'GPU',
      },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.6,
      minFacePresenceConfidence: 0.6,
      minTrackingConfidence: 0.6,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
    })
  } catch {
    updateStatus('GPU init failed, falling back to CPU…')
    return await FaceLandmarker.createFromOptions(resolver, {
      baseOptions: {
        modelAssetPath: MODEL_ASSET_PATH,
        delegate: 'CPU',
      },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.6,
      minFacePresenceConfidence: 0.6,
      minTrackingConfidence: 0.6,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
    })
  }
}

async function ensureLandmarker(): Promise<void> {
  if (faceLandmarker) {
    return
  }

  updateStatus('Loading face model…')
  faceLandmarker = await createLandmarker()
  updateStatus('Ready')
}

async function startCamera(): Promise<void> {
  await ensureLandmarker()

  if (isCameraRunning) {
    stopCamera()
    return
  }

  mediaStream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: 'user',
      width: { ideal: 1280 },
      height: { ideal: 720 },
    },
    audio: false,
  })

  video.srcObject = mediaStream
  await video.play()

  isCameraRunning = true
  startButton.textContent = 'Stop camera'
  recenterButton.disabled = false
  updateStatus('Camera live')
}

function stopCamera(): void {
  mediaStream?.getTracks().forEach((track) => track.stop())
  mediaStream = null
  video.srcObject = null
  isCameraRunning = false
  lastVideoTime = -1
  recenterButton.disabled = true
  trackingText.textContent = 'No face yet'
  updateStatus(faceLandmarker ? 'Ready' : 'Model not loaded')
  startButton.textContent = 'Start camera'
}

function recenter(): void {
  baseline = null
  updateStatus(isCameraRunning ? 'Baseline will reset on next tracked frame' : 'Ready')
}

function onResize(): void {
  const width = canvas.clientWidth
  const height = canvas.clientHeight
  renderer.setSize(width, height, false)
  camera.aspect = width / height
  camera.updateProjectionMatrix()
}

function animate(): void {
  requestAnimationFrame(animate)

  const now = performance.now()

  if (isCameraRunning && faceLandmarker && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    if (video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime
      const results = faceLandmarker.detectForVideo(video, now)
      const landmarks = results.faceLandmarks?.[0]

      if (landmarks) {
        const sample = mapFaceToTracking(landmarks)
        if (sample) {
          tracked.x = sample.x
          tracked.y = sample.y
          tracked.z = sample.z
          lastSeenAt = now
          trackingText.textContent = `x ${sample.x.toFixed(2)} • y ${sample.y.toFixed(2)} • z ${sample.z.toFixed(2)}`
        }
      }
    }
  }

  if (now - lastSeenAt > 450) {
    tracked.x *= 0.92
    tracked.y *= 0.92
    tracked.z *= 0.92

    if (isCameraRunning) {
      trackingText.textContent = 'No face detected'
    }
  }

  smoothed.x += (tracked.x - smoothed.x) * 0.12
  smoothed.y += (tracked.y - smoothed.y) * 0.12
  smoothed.z += (tracked.z - smoothed.z) * 0.1

  camera.position.x = smoothed.x * 1.75
  camera.position.y = 0.2 - smoothed.y * 1.2
  camera.position.z = defaultCameraZ - smoothed.z * 1.45
  camera.lookAt(cameraTarget)

  knot.rotation.x += 0.0065
  knot.rotation.y += 0.009
  wire.rotation.y -= 0.0035
  wire.rotation.x += 0.002
  subjectGroup.rotation.y = smoothed.x * 0.16
  subjectGroup.rotation.x = -smoothed.y * 0.08

  cameraText.textContent = `x ${camera.position.x.toFixed(2)} • y ${camera.position.y.toFixed(2)} • z ${camera.position.z.toFixed(2)}`
  renderer.render(scene, camera)
}

startButton.addEventListener('click', () => {
  void startCamera().catch((error: unknown) => {
    const message = error instanceof Error ? error.message : String(error)
    updateStatus(`Could not start camera: ${message}`)
  })
})

recenterButton.addEventListener('click', recenter)

sensitivitySlider.addEventListener('input', () => {
  sensitivityValue.textContent = `${Number(sensitivitySlider.value).toFixed(2)}x`
})

window.addEventListener('resize', onResize)

onResize()
animate()
void ensureLandmarker().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error)
  updateStatus(`Model load failed: ${message}`)
})
