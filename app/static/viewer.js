// Display orientation is north up for all planes and contours received from /forward.
const size = 1024;
const palettes = {
  193: [
    [7, 8, 9],
    [29, 10, 5],
    [81, 21, 5],
    [158, 46, 6],
    [226, 89, 13],
    [255, 157, 48],
    [255, 211, 113],
    [255, 242, 196],
    [255, 255, 255],
  ],
  211: [
    [7, 8, 9],
    [18, 11, 30],
    [48, 25, 76],
    [94, 51, 131],
    [150, 93, 185],
    [190, 140, 225],
    [220, 182, 251],
    [240, 218, 255],
    [255, 255, 255],
  ],
};

function palette(wave, level) {
  const scale = (level * 8) / 255;
  const i = Math.min(7, Math.floor(scale));
  const table = palettes[wave];
  return table[i].map((c, k) => c + (table[i + 1][k] - c) * (scale - i));
}

async function baseImage(data, wave, high) {
  const tile = document.createElement('canvas');
  let pixels;
  if (high) {
    const source = new Image();
    source.src = '/static/observations/' + data.day + '-' + wave + '.webp';
    await source.decode();
    tile.width = tile.height = source.width;
    const context = tile.getContext('2d');
    context.drawImage(source, 0, 0);
    pixels = context.getImageData(0, 0, tile.width, tile.height);
  } else {
    tile.width = tile.height = 128;
    pixels = new ImageData(128, 128);
    data['intensity_' + wave].flat().forEach((value, i) => {
      pixels.data[4 * i] = value;
    });
  }
  const lookup = Array.from({ length: 256 }, (_, v) => palette(wave, v));
  const n = tile.width;
  for (let i = 0; i < n * n; i++) {
    const radius = Math.hypot((i % n) + 0.5 - n / 2, Math.floor(i / n) + 0.5 - n / 2) / (n * 0.45);
    const alpha = high ? Math.min(1, Math.max(0, (1.105 - radius) * 10)) : 1;
    const color = lookup[pixels.data[i * 4]];
    for (let j = 0; j < 3; j++) pixels.data[i * 4 + j] = color[j];
    pixels.data[i * 4 + 3] = 255 * alpha;
  }
  tile.getContext('2d').putImageData(pixels, 0, 0);
  return tile;
}

// Marching squares at level 0.5. Join diagonals to match 8-connected regions.
function outline(ctx, mask, reference) {
  const path = new Path2D();
  const sides = [
    [0.5, 0],
    [1, 0.5],
    [0.5, 1],
    [0, 0.5],
  ];
  const edges = [
    [],
    [3, 0],
    [0, 1],
    [3, 1],
    [1, 2],
    [0, 1, 2, 3],
    [0, 2],
    [3, 2],
    [2, 3],
    [2, 0],
    [0, 3, 1, 2],
    [2, 1],
    [1, 3],
    [1, 0],
    [0, 3],
    [],
  ];
  const unit = size / mask.length;
  for (let y = 0; y < mask.length - 1; y++) {
    for (let x = 0; x < mask.length - 1; x++) {
      const index = mask[y][x] + 2 * mask[y][x + 1] + 4 * mask[y + 1][x + 1] + 8 * mask[y + 1][x];
      edges[index].forEach((side, i) => {
        const [dx, dy] = sides[side];
        path[i % 2 ? 'lineTo' : 'moveTo']((x + 0.5 + dx) * unit, (y + 0.5 + dy) * unit);
      });
    }
  }
  ctx.lineCap = 'round';
  ctx.strokeStyle = '#0007';
  ctx.lineWidth = reference ? 4 : 6;
  ctx.stroke(path);
  ctx.strokeStyle = reference ? '#fff' : '#52ffdd';
  ctx.lineWidth = reference ? 2.3 : 4;
  ctx.stroke(path);
}

// Use the original binary masks, so the colour map reflects the actual pixel counts.
function differences(ctx, model, reference) {
  const step = size / model.length;
  const colors = [null, '#3af0c6', '#76b4ff', '#ff568a'];
  for (let y = 0; y < model.length; y++) {
    for (let x = 0; x < model[y].length; x++) {
      const code = model[y][x] ? (reference[y][x] ? 1 : 2) : reference[y][x] ? 3 : 0;
      if (!code) continue;
      ctx.fillStyle = colors[code];
      ctx.fillRect(x * step, y * step, step, step);
    }
  }
}

export class Viewer {
  wave = 193;
  errors = false;
  #images = {};
  #renderId = 0;
  #zoom = 1;
  #x = 0;
  #y = 0;
  constructor(canvas, predicted, reference) {
    this.canvas = canvas;
    this.predicted = predicted;
    this.reference = reference;
    predicted.onchange = reference.onchange = () => this.draw();
    const out = document.getElementById('zoomOut');
    const plus = document.getElementById('zoomIn');
    const reset = document.getElementById('zoomReset');
    const stage = canvas.parentElement;
    const move = (x, y) => {
      const dx = Math.max(0, (canvas.clientWidth * this.#zoom - stage.clientWidth) / 2);
      const dy = Math.max(0, (canvas.clientHeight * this.#zoom - stage.clientHeight) / 2);
      this.#x = Math.min(dx, Math.max(-dx, x));
      this.#y = Math.min(dy, Math.max(-dy, y));
      canvas.style.transform = 'translate(' + this.#x + 'px,' + this.#y + 'px) scale(' + this.#zoom + ')';
    };
    const zoom = (z) => {
      const ratio = z / this.#zoom;
      this.#zoom = z;
      reset.textContent = String(z).replace('.', ',') + '×';
      out.disabled = z === 1;
      plus.disabled = z === 4;
      canvas.classList.toggle('zoomed', z > 1);
      canvas.tabIndex = z > 1 ? 0 : -1;
      move(this.#x * ratio, this.#y * ratio);
    };
    out.onclick = () => zoom(Math.max(1, this.#zoom - 0.5));
    plus.onclick = () => zoom(Math.min(4, this.#zoom + 0.5));
    reset.onclick = () => zoom(1);
    let anchor;
    canvas.onpointerdown = (event) => {
      if (this.#zoom === 1 || !event.isPrimary) return;
      anchor = [event.clientX - this.#x, event.clientY - this.#y];
      canvas.setPointerCapture(event.pointerId);
    };
    canvas.onpointermove = (event) => {
      if (anchor && canvas.hasPointerCapture(event.pointerId))
        move(event.clientX - anchor[0], event.clientY - anchor[1]);
    };
    canvas.onlostpointercapture = () => {
      anchor = null;
    };
    canvas.onkeydown = (event) => {
      const delta = { ArrowUp: [0, 32], ArrowDown: [0, -32], ArrowLeft: [32, 0], ArrowRight: [-32, 0] }[
        event.key
      ];
      if (!delta || this.#zoom === 1) return;
      event.preventDefault();
      move(this.#x + delta[0], this.#y + delta[1]);
    };
    new ResizeObserver(() => {
      if (stage.clientWidth) move(this.#x, this.#y);
    }).observe(stage);
  }
  async set(data, observation) {
    this.data = data;
    this.observation = observation;
    this.#images = {};
    if (!data.reference) this.errors = false;
    await this.draw();
    const version = this.data;
    for (const thumb of document.querySelectorAll('[data-wave] canvas')) {
      const tile = await this.image(Number(thumb.parentElement.dataset.wave));
      if (this.data !== version) return;
      const ctx = thumb.getContext('2d');
      ctx.clearRect(0, 0, thumb.width, thumb.height);
      ctx.drawImage(tile, 0, 0, thumb.width, thumb.height);
    }
  }
  image(wave) {
    const data = this.data;
    this.#images[wave] ??= baseImage(data, wave, this.observation?.high_resolution).catch(() =>
      baseImage(data, wave, false),
    );
    return this.#images[wave];
  }
  async draw() {
    if (!this.data) return;
    const version = ++this.#renderId;
    const base = await this.image(this.wave);
    if (version !== this.#renderId) return;
    const ctx = this.canvas.getContext('2d');
    ctx.clearRect(0, 0, size, size);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(base, 0, 0, size, size);
    if (this.errors && this.data.reference) {
      ctx.fillStyle = '#07080970';
      ctx.fillRect(0, 0, size, size);
      differences(ctx, this.data.mask, this.data.reference);
      return;
    }
    if (this.reference.checked && this.data.reference) outline(ctx, this.data.reference, true);
    if (this.predicted.checked) outline(ctx, this.data.mask, false);
  }
}

export function saveMask(data) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(128, 128);
  data.mask.flat().forEach((v, i) => img.data.set([255 * v, 255 * v, 255 * v, 255], i * 4));
  ctx.putImageData(img, 0, 0);
  const a = document.createElement('a');
  a.download = ['mask', data.day || 'upload', data.model, data.threshold].join('-') + '.png';
  a.href = canvas.toDataURL();
  a.click();
}
