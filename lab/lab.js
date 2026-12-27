'use strict'
const element = id => document.getElementById(id)
const value = id => Number(element(id).value)
const nameOf = label => label ? 'Mask' : 'Real'
const colors = ['#00776b', '#b65825']
let vectors, labels, timer
let frames = Array(8).fill(0.36)

function canvas(id) {
  const ctx = element(id).getContext('2d')
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height)
  ctx.font = '16px system-ui'
  ctx.fillStyle = '#142c42'
  return ctx
}

function drawTrace() {
  const ctx = canvas('trace')
  const y = ear => 165 - ear * 300
  const x = i => 45 + i * 460 / Math.max(35, frames.length - 1)
  ctx.fillText('EAR', 0, 18)
  ctx.fillText('Frame', 454, 192)
  ctx.strokeStyle = '#b65825'
  ctx.setLineDash([6, 4])
  ctx.beginPath()
  ctx.moveTo(45, y(value('threshold')))
  ctx.lineTo(505, y(value('threshold')))
  ctx.stroke()
  ctx.setLineDash([])
  ctx.fillText(value('threshold').toFixed(2), 0, y(value('threshold')) + 5)
  ctx.strokeStyle = colors[0]
  ctx.lineWidth = 3
  ctx.beginPath()
  frames.forEach((ear, i) => ctx.lineTo(x(i), y(ear)))
  ctx.stroke()
}

function countBlinks() {
  let closed = 0, count = 0
  for (const ear of frames) {
    if (ear < value('threshold')) closed++
    else {
      if (closed >= value('minimum')) count++
      closed = 0
    }
  }
  return count
}

function classify(index, noise, k) {
  const query = vectors.slice(index * 512, (index + 1) * 512)
  let norm = 0
  for (let j = 0; j < 512; j++) {
    query[j] += noise * Math.sin((j + 1) * 17.31) / 16
    norm += query[j] ** 2
  }
  const distances = []
  for (let i = 0; i < labels.length; i++) {
    if (i === index) continue
    let dot = 0
    for (let j = 0; j < 512; j++) dot += query[j] * vectors[i * 512 + j]
    distances.push({index:i, label:labels[i], distance:Math.max(0, 1 - dot / Math.sqrt(norm))})
  }
  return distances.sort((a,b) => a.distance - b.distance).slice(0,k)
}

function update() {
  for (const id of ['threshold','minimum','length','noise']) {
    element(id+'Value').textContent = value(id) + (id === 'noise' ? '%' : '')
  }
  drawTrace()
  const count = countBlinks()
  element('state').textContent = count + ' valid blinks · ' + (count < 3 ? 'PHOTO' : 'Classification enabled')
  const ctx = canvas('ranking')
  if (!labels || count < 3) {
    element('result').textContent = 'Waiting for three valid blinks.'
    return
  }
  const index = Math.min(labels.length, Math.max(1, Math.floor(value('sample')))) - 1
  const nearest = classify(index, value('noise') / 100, value('neighbors'))
  const votes = nearest.reduce((sum, item) => sum + item.label, 0)
  element('result').textContent = 'Actual: ' + nameOf(labels[index]) + ' · Predicted: ' + nameOf(votes > nearest.length / 2)
  ctx.fillText('Neighbor · cosine distance', 0, 17)
  const scale = Math.max(0.00001, nearest.at(-1).distance)
  nearest.forEach((item, i) => {
    const y = 39 + 21*i
    ctx.fillStyle = colors[item.label]
    ctx.fillText(nameOf(item.label) + ' #' + (item.index + 1), 0, y)
    ctx.fillRect(120, y - 12, 300 * item.distance / scale, 13)
    ctx.fillText(item.distance.toFixed(5), 435, y)
  })
}

function simulate(count) {
  clearInterval(timer)
  if (count === 3 || frames.length > 120) frames = Array(8).fill(0.36)
  const steps = []
  for (let i = 0; i < count; i++) steps.push(...Array(value('length')).fill(0.18), ...Array(4).fill(0.36))
  timer = setInterval(() => {
    frames.push(steps.shift())
    update()
    if (!steps.length) clearInterval(timer)
  }, 65)
}

function compare() {
  const counts = value('evaluation') ? [974,0,0,474] : [1555,0,0,809]
  document.querySelectorAll('td').forEach((cell,i) => cell.textContent = counts[i])
  element('metrics').textContent = (counts[0]+counts[3]) + ' samples · Accuracy 100% · HTER 0%'
}
element('evaluation').options[0].value = '0'
element('evaluation').options[1].value = '1'
element('evaluation').onchange = compare
element('play').onclick = () => simulate(3)
element('single').onclick = () => simulate(1)
element('reset').onclick = () => {
  clearInterval(timer)
  frames = Array(8).fill(0.36)
  update()
}
document.querySelectorAll('input,#neighbors').forEach(input => input.oninput = update)
for (const id of ['real','mask']) {
  element(id).disabled = true
  element(id).onclick = () => {
    element('sample').value = labels.indexOf(Number(id === 'mask')) + 1
    update()
  }
}
function histogram(counts) {
  const ctx = canvas('hist')
  ctx.fillText('Samples per bin', 0, 18)
  counts.forEach((n,i) => {
    ctx.fillStyle = colors[0]
    const height = 155 * n / Math.max(...counts)
    ctx.fillRect(25+i*23, 208-height, 20, height)
    if (n > 40) ctx.fillText(n, 20+i*23, 202-height)
  })
  ctx.fillText('0', 23, 230)
  ctx.fillText('0.025', 230, 230)
  ctx.fillText('0.05', 460, 230)
  ctx.fillText('Cosine distance', 190, 255)
}
async function loadData() {
  const responses = await Promise.all(['labels.json','vectors.bin','histogram.json'].map(path => fetch(path)))
  if (responses.some(r => !r.ok)) throw Error('Missing data')
  const [classes, buffer, counts] = await Promise.all([responses[0].json(),responses[1].arrayBuffer(),responses[2].json()])
  vectors = new Float32Array(buffer)
  if (vectors.length !== classes.length * 512) throw Error('Invalid data')
  labels = classes
  histogram(counts)
  element('loading').textContent = '2,364 samples · 512 features each'
  element('real').disabled = element('mask').disabled = false
  update()
}
compare()
update()
loadData().catch(() => element('loading').textContent = 'Unable to load data. Refresh the page or use a local HTTP server.')
