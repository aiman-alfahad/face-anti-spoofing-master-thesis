const el = id => document.getElementById(id)
const video = el('video'), view = el('view')
const ctx = view.getContext('2d', {willReadFrequently:true})
const crop = document.createElement('canvas')
crop.width = crop.height = 224
const pixels = crop.getContext('2d', {willReadFrequently:true})
let engine, stream, pending, session = 0
let previous, blinks, closed, lastFrame, lastPrediction, prediction

function status(message, alert = false) {
  el('status').textContent = message
  el('status').dataset.alert = alert
}

function reset() {
  previous = prediction = null
  blinks = closed = lastPrediction = 0
  el('stats').textContent = 'EAR — · 0 / 3'
}

async function download(path) {
  const response = await fetch(path)
  if (!response.ok) throw Error(path)
  return response.arrayBuffer()
}

function makeModel(weights) {
  const layers = []
  let offset = 0, input = 3
  for (const [block, count] of [2,2,3,3,3].entries()) {
    const output = [64,128,256,512,512][block]
    for (let i = 0; i < count; i++) {
      const size = 9 * input * output
      const kernel = tf.tensor4d(weights.subarray(offset, offset + size), [3,3,input,output])
      offset += size
      const bias = tf.tensor1d(weights.subarray(offset, offset + output))
      offset += output
      layers.push({kernel, bias, pool:i === count-1})
      input = output
    }
  }
  if (offset !== weights.length) throw Error('Invalid model')
  return image => tf.tidy(() => {
    let features = image
    for (const layer of layers) {
      features = tf.relu(tf.add(tf.conv2d(features, layer.kernel, 1, 'same'), layer.bias))
      if (layer.pool) features = tf.maxPool(features, 2, 2, 'valid')
    }
    return features.mean([1,2]).dataSync()
  })
}

async function loadEngine() {
  const base = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304'
  const script = document.createElement('script')
  script.src = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js'
  const ready = new Promise((resolve,reject) => {
    script.onload = resolve
    script.onerror = reject
    document.head.append(script)
  })
  const [vision, weights, vectors, classes] = await Promise.all([
    import(base + '/vision_bundle.mjs'), download('vgg16.bin'), download('../lab/vectors.bin'),
    fetch('../lab/labels.json').then(r => r.json()), ready
  ])
  await tf.ready()
  const files = await vision.FilesetResolver.forVisionTasks(base + '/wasm')
  const detector = await vision.FaceLandmarker.createFromOptions(files, {
    baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'},
    runningMode:'VIDEO', numFaces:2
  })
  return {detector, model:makeModel(new Float32Array(weights)), vectors:new Float32Array(vectors), classes}
}

function predict(box) {
  pixels.drawImage(view, box.x, box.y, box.w, box.h, 0, 0, 224, 224)
  const rgba = pixels.getImageData(0,0,224,224).data
  const bgr = new Float32Array(224*224*3)
  for (let i = 0; i < bgr.length/3; i++) {
    for (let c = 0; c < 3; c++) bgr[3*i+c] = rgba[4*i+2-c] / 255
  }
  const features = tf.tidy(() => engine.model(tf.tensor4d(bgr,[1,224,224,3])))
  const norm = Math.hypot(...features)
  let best = -Infinity, index = -1
  for (let i = 0; i < engine.classes.length; i++) {
    let dot = 0
    for (let j = 0; j < 512; j++) dot += features[j] * engine.vectors[i*512+j]
    if (dot > best) {
      best = dot
      index = i
    }
  }
  if (!norm || index < 0) throw Error('Invalid features')
  return {mask:engine.classes[index] === 1, distance:1-best/norm}
}

function eye(points, ids) {
  const dist = (a,b) => Math.hypot(points[ids[a]].x-points[ids[b]].x, points[ids[a]].y-points[ids[b]].y)
  return (dist(1,5)+dist(2,4))/(2*dist(0,3))
}

function processFrame(now) {
  ctx.drawImage(video,0,0,view.width,view.height)
  const faces = engine.detector.detectForVideo(view, now).faceLandmarks
  if (faces.length !== 1) {
    reset()
    status(faces.length ? 'أظهر وجهًا واحدًا فقط' : 'لم يظهر وجه أمام الكاميرا')
    return
  }
  const points = faces[0].map(p => ({x:p.x*view.width,y:p.y*view.height}))
  const xs = points.map(p=>p.x), ys = points.map(p=>p.y)
  const x = Math.max(0,Math.min(...xs)), y = Math.max(0,Math.min(...ys))
  const box = {x,y,w:Math.min(view.width,Math.max(...xs))-x,h:Math.min(view.height,Math.max(...ys))-y}
  const eyes = [[33,160,158,133,153,144],[362,385,387,263,373,380]]
  const ear = (eye(points,eyes[0])+eye(points,eyes[1]))/2
  if (!Number.isFinite(ear) || box.w < 40 || box.h < 40) {
    reset()
    status('اقترب من الكاميرا وأظهر عينيك')
    return
  }
  if (previous && Math.hypot(previous.x-x,previous.y-y) > box.w*.4) reset()
  previous = box
  if (ear < .3) closed++
  else {
    if (closed >= 3) blinks = Math.min(3,blinks+1)
    closed = 0
  }
  if (blinks < 3) status('هجوم صورة · PHOTO ATTACK',true)
  else if (!prediction || now-lastPrediction > 1000) {
    prediction = predict(box)
    lastPrediction = now
    status(prediction.mask ? 'وجه مزيف · قناع' : 'وجه حقيقي', prediction.mask)
  }
  el('stats').textContent = 'EAR '+ear.toFixed(2)+' · '+blinks+' / 3'+(prediction?' · d '+prediction.distance.toFixed(3):'')
  ctx.strokeStyle = blinks < 3 || prediction?.mask ? '#ff914d' : '#50ffc0'
  ctx.lineWidth = 2
  ctx.strokeRect(x,y,box.w,box.h)
  ctx.fillStyle = '#ffe26d'
  for (const id of eyes.flat()) ctx.fillRect(points[id].x-1,points[id].y-1,3,3)
}

function stop() {
  session++
  cancelAnimationFrame(pending)
  stream?.getTracks().forEach(track=>track.stop())
  stream = video.srcObject = null
  ctx.clearRect(0,0,view.width,view.height)
  el('start').disabled = false
  el('reset').disabled = el('stop').disabled = true
  reset()
  status('الكاميرا متوقفة')
}

function loop(now) {
  try {
    if (video.currentTime !== lastFrame && video.readyState >= 2) {
      lastFrame = video.currentTime
      processFrame(now)
    }
    pending = requestAnimationFrame(loop)
  } catch (error) {
    stop()
    status('تعذّر تحليل الفيديو. جرّب متصفحًا حديثًا مع تسريع الرسومات.',true)
    console.error(error)
  }
}

el('start').onclick = async () => {
  const current = ++session
  el('start').disabled = true
  el('stop').disabled = false
  status('جارٍ تحميل النموذج…')
  try {
    engine ??= await loadEngine()
    if (current !== session) return
    status('اسمح باستخدام الكاميرا')
    const camera = await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'},audio:false})
    if (current !== session) {
      camera.getTracks().forEach(track=>track.stop())
      return
    }
    stream = video.srcObject = camera
    await video.play()
    if (current !== session) return
    view.height = Math.round(450*video.videoHeight/video.videoWidth)
    lastFrame = -1
    reset()
    el('reset').disabled = false
    pending = requestAnimationFrame(loop)
  } catch (error) {
    if (current !== session) return
    stop()
    status(engine ? 'تعذّر فتح الكاميرا. تحقق من الإذن وأغلق البرامج الأخرى التي تستخدمها.' : 'تعذّر تحميل النموذج. تحقق من الاتصال وأعد المحاولة.',true)
    console.error(error)
  }
}
el('reset').onclick = reset
el('stop').onclick = stop
window.addEventListener('pagehide',stop)
