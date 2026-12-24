import { reveal } from './motion.js';
import { Viewer, saveMask } from './viewer.js';

const $ = (id) => document.getElementById(id);
const viewer = new Viewer($('solar'), $('prediction'), $('reference'));
const fmt = (x, decimals = 3) => (x == null ? '—' : x.toFixed(decimals).replace('.', ','));
const dayLabel = (day) =>
  new Date(day + 'T00:00:00Z')
    .toLocaleDateString('ru-RU', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' })
    .replace(' г.', '');
const names = {
  mean_iou: 'Средний IoU',
  dice: 'Dice',
  precision: 'Точность',
  recall: 'Полнота',
  object_f1: 'F1 по объектам',
  coverage_mae_pp: 'Ошибка площади, п. п.',
  tss: 'TSS',
};
const sections = ['analysis', 'comparison', 'experiments', 'history'];
let info,
  upload,
  token,
  result,
  busy = false;

function message(text) {
  const box = $('modal').open ? $('dialogError') : $('error');
  box.textContent = text;
  box.hidden = !text;
}
async function request(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (response.status === 401 && path !== '/token') {
    setToken(null);
    throw new Error('Войдите снова, чтобы продолжить.');
  }
  if (!response.ok)
    throw new Error(
      typeof data.detail === 'string' ? data.detail : 'Не удалось выполнить запрос. Проверьте параметры.',
    );
  return data;
}
function action(fn) {
  return async (event) => {
    event?.preventDefault();
    message('');
    try {
      await fn(event);
    } catch (error) {
      message(error.message);
    }
  };
}
function setToken(value) {
  token = value;
  $('access').querySelector('span').textContent = token ? 'Выйти' : 'Войти';
}
function dialog(title, html) {
  $('modalTitle').textContent = title;
  $('modalBody').innerHTML = html;
  $('dialogError').hidden = true;
  if (!$('modal').open) $('modal').showModal();
}
$('cancel').onclick = () => $('modal').close();
$('modal').onclose = () => {
  $('modalBody').replaceChildren();
};
function login(next) {
  dialog(
    'Вход исследователя',
    '<p>Введите логин и пароль из файла .env. Вход нужен для запуска экспериментов и очистки истории.</p>' +
      '<form id="auth"><div><label for="username">Логин</label><input id="username" name="username" autocomplete="username" required></div>' +
      '<div><label for="password">Пароль</label><input id="password" type="password" name="password" autocomplete="current-password" required></div>' +
      '<button class="primary">Войти</button></form>',
  );
  $('username').focus();
  $('auth').onsubmit = action(async () => {
    const data = await request('/token', { method: 'POST', body: new FormData($('auth')) });
    setToken(data.access_token);
    if (next) next();
    else $('modal').close();
  });
}
$('access').onclick = () => (token ? setToken(null) : login());

function metrics(entries) {
  return entries
    .map(([name, value]) => '<div><small>' + name + '</small><strong>' + value + '</strong></div>')
    .join('');
}
function updateCutoff() {
  const input = $('threshold');
  input.setAttribute('aria-valuetext', fmt(Number(input.value), 2));
  $('cutoff').value = fmt(Number(input.value), 2);
  input.style.setProperty('--fill', ((input.value - 0.01) / 0.98) * 100 + '%');
}
function modelLabel(model) {
  return info.models.find((m) => m.id === model).name;
}
const modelHints = {
  compact: '15 509 параметров · seed 13',
  scale: 'Ансамбль трёх сетей с отражением снимков',
  unet: 'Базовая сеть · seed 13',
  dilated: 'Расширенные свёртки · seed 13',
};
function defaultThreshold() {
  const net = $('network').value;
  $('threshold').value = info.models.find((m) => m.id === net).threshold;
  $('modelHint').textContent = modelHints[net];
  updateCutoff();
}
function timing() {
  const observation = viewer.observation;
  $('instrument').textContent = observation ? 'SDO / AIA' : 'Свой снимок';
  $('moment').textContent = observation
    ? observation['utc_' + viewer.wave].slice(11, 19) + ' UTC'
    : '128 × 128 px';
}
function updateIndex(index) {
  const net = info.models.find((m) => m.id === result?.model);
  const showingScores = net && net.threshold === result.threshold;
  const day = info.observations[index].day;
  const describe = (date) =>
    showingScores
      ? 'IoU ' + fmt(net.daily_iou[date])
      : 'Снимок ' + (index + 1) + ' из ' + info.observations.length;
  const label = (day === result?.day ? '' : dayLabel(day) + '  ·  ') + describe(day);
  $('timeline').value = index;
  $('position').value = label;
  $('timeline').setAttribute('aria-valuetext', dayLabel(day) + ' · ' + describe(day));
  $('ticks').classList.toggle('scores', Boolean(showingScores));
  $('timeline').title = showingScores ? 'IoU по датам при исходном пороге' : 'Выберите дату';
  $('ticks')
    .querySelectorAll('i')
    .forEach((tick, i) => {
      const score = showingScores ? net.daily_iou[info.observations[i].day] : null;
      tick.style.height = score == null ? '' : 3 + 22 * score + 'px';
      tick.classList.toggle('selected', i === index);
    });
}
function setupTimeline() {
  const days = info.observations;
  $('timeline').max = days.length - 1;
  $('timeline').setAttribute('aria-describedby', 'timelineHint');
  $('firstDay').textContent = dayLabel(days[0].day).slice(0, -5);
  $('lastDay').textContent = dayLabel(days.at(-1).day).slice(0, -5);
  days.forEach((entry) => {
    const tick = document.createElement('i');
    tick.title = dayLabel(entry.day);
    $('ticks').append(tick);
  });
  $('timeline').onpointermove = (event) => {
    if (busy || event.buttons) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const i = Math.max(
      0,
      Math.min(days.length - 1, Math.round(((event.clientX - rect.left) / rect.width) * (days.length - 1))),
    );
    const model = info.models.find((m) => m.id === result?.model);
    const score = model && model.threshold === result.threshold ? model.daily_iou[days[i].day] : null;
    $('position').value = dayLabel(days[i].day) + (score == null ? '' : ' · IoU ' + fmt(score));
    $('ticks')
      .querySelectorAll('i')
      .forEach((tick, j) => tick.classList.toggle('hover', j === i));
  };
  $('timeline').onpointerleave = () => {
    $('ticks').querySelector('.hover')?.classList.remove('hover');
    if (!busy) updateIndex(Number($('timeline').value));
  };
  $('timeline').oninput = () => updateIndex(Number($('timeline').value));
  $('timeline').onchange = action(() => {
    $('day').selectedIndex = Number($('timeline').value);
    return analyze();
  });
}
function syncLayers() {
  $('difference').hidden = !result.reference;
  $('layerSwitch').hidden = !result.reference;
  $('difference').setAttribute('aria-pressed', String(viewer.errors));
  $('layerSwitch').setAttribute('aria-pressed', String(viewer.errors));
  $('layerSwitch').title = viewer.errors ? 'Показать контуры' : 'Показать ошибки';
  $('layerSwitch').setAttribute('aria-label', $('layerSwitch').title);
  $('difference').querySelector('span').textContent = viewer.errors
    ? 'Показать контуры'
    : 'Показать ошибки';
  $('contourKey').hidden = viewer.errors;
  $('errorKey').hidden = !viewer.errors;
  if (result.reference) {
    const counts = [0, 0, 0];
    result.mask.forEach((row, y) =>
      row.forEach((v, x) => {
        const expected = result.reference[y][x];
        if (v || expected) counts[v ? (expected ? 0 : 1) : 2]++;
      }),
    );
    $('errorKey')
      .querySelectorAll('span')
      .forEach((el, i) => {
        el.title = counts[i] + ' пикс.';
        el.setAttribute('aria-label', el.textContent + ' ' + el.title);
      });
  }
  $('solar').setAttribute(
    'aria-label',
    viewer.errors
      ? 'Совпадения, ложные срабатывания и пропуски модели относительно SWPC'
      : 'Солнечный диск и контуры корональных дыр',
  );
}
$('layerSwitch').onclick = $('difference').onclick = action(async () => {
  viewer.errors = !viewer.errors;
  syncLayers();
  await viewer.draw();
  if (matchMedia('(max-width: 860px)').matches) $('viewer').scrollIntoView({ block: 'center' });
});
function caption() {
  if (!result) return;
  const changed = $('network').value !== result.model || +$('threshold').value !== result.threshold;
  const note = result.reference
    ? 'IoU и Dice показывают совпадение с разметкой NOAA SWPC.'
    : 'Для своего снимка нет эталонной разметки.';
  $('runLabel').textContent = changed ? 'Применить параметры' : 'Запустить анализ';
  $('applied').classList.toggle('stale', changed);
  $('run').setAttribute('aria-label', $('runLabel').textContent);
  $('applied').textContent =
    (changed ? 'На экране ' : '') + modelLabel(result.model) + ' · порог ' + fmt(result.threshold, 2);
  const standard = result.threshold === info.models.find((m) => m.id === result.model).threshold;
  $('timelineHint').textContent = standard
    ? 'Высота каждого столбца показывает IoU за день при исходном пороге.'
    : 'Каждая риска соответствует одной дате наблюдения.';
  $('caption').textContent =
    'Площадь указана с поправкой на проекцию в пределах 0,93 радиуса Солнца. ' + note;
}
function selectFile(file) {
  upload = file;
  $('archive').hidden = !!file;
  $('ownImage').hidden = !file;
  $('filename').textContent = file?.name || '';
}
function lock(value) {
  busy = value;
  $('loading').hidden = !value;
  document
    .querySelectorAll(
      '#configure button, #configure select, #configure input, #uploadOpen, #save, #day, #timeline, #removeFile, #difference',
    )
    .forEach((el) => {
      el.disabled = value;
    });
  $('prev').disabled = value || $('day').selectedIndex === 0;
  $('next').disabled = value || $('day').selectedIndex === $('day').length - 1;
  $('save').disabled = value || !result;
}
async function analyze() {
  if (busy) return;
  lock(true);
  updateIndex($('day').selectedIndex);
  try {
    const body = new FormData();
    if (upload) body.set('file', upload);
    else body.set('day', $('day').value);
    body.set('model', $('network').value);
    body.set('threshold', $('threshold').value);
    const data = await request('/forward', { method: 'POST', body });
    await viewer.set(
      data,
      info.observations.find((o) => o.day === data.day),
    );
    result = data;
    updateIndex($('day').selectedIndex);
    syncLayers();
    timing();
    $('refLabel').hidden = !data.reference;
    $('duration').textContent = fmt(data.elapsed_ms, 1) + ' мс';
    $('measures').innerHTML = metrics([
      ['Площадь дыр', fmt(data.area_pct, 2) + ' %'],
      ['Областей', data.regions],
      ['IoU', fmt(data.iou)],
      ['Dice', fmt(data.dice)],
    ]);
    reveal('metrics', $('measures').querySelectorAll('strong'));
    caption();
  } catch (error) {
    if (result?.day) {
      $('day').value = result.day;
      updateIndex($('day').selectedIndex);
      selectFile(null);
    }
    throw error;
  } finally {
    lock(false);
  }
}
$('configure').onsubmit = action(analyze);
$('day').onchange = action(analyze);
$('network').onchange = () => {
  defaultThreshold();
  caption();
};
$('threshold').oninput = () => {
  updateCutoff();
  caption();
};
$('save').onclick = () => saveMask(result);
$('prev').onclick = action(() => {
  $('day').selectedIndex--;
  return analyze();
});
$('next').onclick = action(() => {
  $('day').selectedIndex++;
  return analyze();
});
$('removeFile').onclick = action(() => {
  selectFile(null);
  return analyze();
});
$('resetParams').onclick = action(() => {
  selectFile(null);
  $('day').value = '2024-12-07';
  $('network').value = 'compact';
  defaultThreshold();
  return analyze();
});
document.querySelectorAll('[data-wave]').forEach((button) => {
  button.onclick = action(async () => {
    viewer.wave = Number(button.dataset.wave);
    document
      .querySelectorAll('[data-wave]')
      .forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
    timing();
    await viewer.draw();
  });
});
function expand(value) {
  $('viewer').classList.toggle('expanded', value);
  $('expandView').setAttribute('aria-expanded', String(value));
  document.querySelectorAll('header, .heading, aside, .note').forEach((el) => {
    el.inert = value;
  });
  $('expandView')
    .querySelector('use')
    .setAttribute('href', value ? '#close' : '#expand');
  document.body.style.overflow = value ? 'hidden' : '';
  $('expandView').title = value ? 'Свернуть снимок' : 'Развернуть снимок';
  $('expandView').setAttribute('aria-label', $('expandView').title);
}
$('expandView').onclick = () => expand(!$('viewer').classList.contains('expanded'));
window.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && $('viewer').classList.contains('expanded')) {
    expand(false);
    $('expandView').focus();
  }
});
$('uploadOpen').onclick = () => {
  dialog(
    'Загрузить снимок',
    '<p>Выберите один файл NumPy (.npy) с двумя совмещёнными каналами AIA. Сначала 193 Å, затем 211 Å. Форма массива (2, 128, 128), float32, север снизу.</p>' +
      '<p><a download href="/observations/' +
      $('day').value +
      '">Скачать пример .npy</a></p>' +
      '<form id="uploadForm"><input type="file" id="file" accept=".npy" required aria-label="Снимок в формате NPY"><button class="primary">Проанализировать</button></form>',
  );
  $('uploadForm').onsubmit = action(async () => {
    const previous = upload;
    const file = $('file').files[0];
    if (file.size > 132096) throw new Error('Файл слишком большой. Проверьте размер массива.');
    selectFile(file);
    try {
      await analyze();
      $('modal').close();
    } catch (error) {
      selectFile(previous);
      throw error;
    }
  });
};

const descriptions = {
  mean_iou: 'Среднее по датам отношение площади пересечения масок к площади их объединения.',
  dice: 'Удвоенное число совпавших пикселей, делённое на сумму размеров обеих масок.',
  precision: 'Доля верных среди всех пикселей, которые модель отнесла к корональным дырам.',
  recall: 'Доля пикселей эталонной маски, найденных моделью.',
  tss: 'Разность между полнотой и долей ложных срабатываний на фоне.',
  object_f1: 'Гармоническое среднее точности и полноты по областям при IoU не ниже 0,30.',
  coverage_mae_pp: 'Средняя абсолютная ошибка площади с поправкой на проекцию, в процентных пунктах.',
};
async function ranking() {
  const metric = $('metric').value,
    split = $('split').value;
  const data = await request('/models/compare?metric=' + metric + '&split=' + split);
  if (metric !== $('metric').value || split !== $('split').value) return;
  const base = data.rows.find((row) => row.method === 'U-Net');
  const scale = Math.max(...data.rows.map((r) => Math.abs(r.mean)), 0.0001);
  const marker = (100 * base.mean) / scale;
  $('direction').textContent = data.higher_is_better ? 'Чем выше, тем лучше' : 'Чем ниже, тем лучше';
  $('ranking').innerHTML = data.rows
    .map((r) => {
      const delta = r.mean - base.mean;
      const sign = delta > 0 ? '+' : '−';
      const direction = delta === 0 ? '' : delta > 0 === data.higher_is_better ? 'better' : 'worse';
      const change =
        r.method === base.method
          ? '<span class="delta">База</span>'
          : '<span class="delta ' +
            direction +
            '">' +
            (delta === 0 ? '0' : sign + fmt(Math.abs(delta), 4)) +
            '</span>';
      return (
        '<div class="rank"><span>' +
        r.method +
        '</span><div class="track" aria-hidden="true" style="--base:' +
        marker +
        '%"><div style="width:' +
        Math.max(0, (100 * r.mean) / scale) +
        '%"></div></div><strong>' +
        fmt(r.mean, 4) +
        (r.std == null ? '' : ' <small>± ' + fmt(r.std, 4) + '</small>') +
        '</strong>' +
        change +
        '</div>'
      );
    })
    .join('');
  $('interpretation').textContent =
    descriptions[metric] +
    ' ' +
    $('direction').textContent +
    '.' +
    ' Вертикальная линия показывает значение U-Net.';
  reveal('bars', $('ranking').querySelectorAll('.track div'), true);
}
$('metric').onchange = $('split').onchange = action(ranking);

function table(head, rows) {
  return (
    '<div class="table"><table><thead><tr>' +
    head.map((h) => '<th>' + h + '</th>').join('') +
    '</tr></thead><tbody>' +
    rows.map((row) => '<tr>' + row.map((v) => '<td>' + v + '</td>').join('') + '</tr>').join('') +
    '</tbody></table></div>'
  );
}
async function page(id, url, head, row, open, offset = 0) {
  const items = await request(url + 'limit=11&offset=' + offset);
  const target = $(id);
  if (!items.length) {
    target.innerHTML =
      id === 'records'
        ? '<p>История пуста. <a href="#analysis">Откройте снимок</a>, чтобы рассчитать маску.</p>'
        : '<p>Запусков для этого фильтра пока нет.</p>';
    return;
  }
  const rows = items.slice(0, 10).map((item, index) => row(item, index));
  target.innerHTML = table(head, rows);
  target.querySelectorAll('[data-row]').forEach((b) => {
    b.onclick = action(() => open(items[b.dataset.row]));
  });
  if (offset === 0 && items.length <= 10) return;
  target.insertAdjacentHTML(
    'beforeend',
    '<div class="pages"><button>Назад</button>' +
      (offset + 1) +
      '–' +
      (offset + rows.length) +
      '<button>Далее</button></div>',
  );
  const [back, next] = target.querySelectorAll('.pages button');
  back.disabled = offset === 0;
  next.disabled = items.length <= 10;
  back.onclick = action(() => page(id, url, head, row, open, offset - 10));
  next.onclick = action(() => page(id, url, head, row, open, offset + 10));
}

function details(d) {
  const p = d.parameters;
  let intro = d.dataset + ' · ' + (d.kind === 'benchmark' ? 'Исходный запуск' : 'Проверка порога');
  if (p.ensemble) intro += ' · ансамбль, seed ' + p.ensemble;
  if (p.seed) intro += ' · seed ' + p.seed;
  if (p.threshold != null) intro += ' · порог ' + fmt(p.threshold, 2);
  if (p.best_epoch) intro += ' · лучшая эпоха ' + p.best_epoch;
  if (p.seed_limit)
    intro += ' · seed_limit ' + p.seed_limit + ' · grow_limit ' + p.grow_limit + ' · margin ' + p.margin;
  let html =
    '<p>' +
    intro +
    '</p>' +
    table(
      ['Метрика', ...d.metrics.map((m) => (m.split === 'val' ? 'Валидация' : 'Тест'))],
      Object.entries(names)
        .filter(([k]) => d.metrics.some((m) => m[k] != null))
        .map(([k, label]) => [label, ...d.metrics.map((m) => fmt(m[k], 4))]),
    );
  if (d.epochs.length) {
    const points = d.epochs
      .map((e, i) => 16 + (435 * i) / (d.epochs.length - 1) + ',' + (113 - 185 * e.val_iou))
      .join(' ');
    html +=
      '<p>IoU на валидации по эпохам</p><svg class="curve" viewBox="0 0 470 135" role="img" aria-label="Динамика IoU по эпохам">' +
      '<path stroke="#d8dce2" d="M16 20V113H452M16 67H452M16 20H452"/><polyline stroke="#e9511a" points="' +
      points +
      '"/>' +
      '<g fill="#666" stroke="none" font-size="11"><text x="0" y="12">0,5</text><text x="0" y="115">0</text><text x="15" y="130">' +
      d.epochs[0].epoch +
      '</text><text x="442" y="130">' +
      d.epochs.at(-1).epoch +
      '</text></g></svg>';
  }
  dialog(d.method + ' · № ' + d.id, html);
}
function experiments() {
  const filter = $('kind').value;
  return page(
    'runs',
    '/experiments?' + (filter ? 'kind=' + filter + '&' : ''),
    ['№', 'Метод', 'Seed', 'Порог', 'Тип', 'Статус', ''],
    (r, i) => [
      r.id,
      r.method,
      r.parameters.seed ?? r.parameters.ensemble ?? '—',
      fmt(r.parameters.threshold, 2),
      r.kind === 'benchmark' ? 'Исходный запуск' : 'Проверка порога',
      'Завершён',
      '<button data-row="' + i + '">Метрики</button>',
    ],
    async (r) => details(await request('/experiments/' + r.id + '/metrics')),
  );
}
$('kind').onchange = action(experiments);
function trial() {
  dialog(
    'Проверить порог',
    '<p>Выбранная сеть обработает 55 валидационных дат за август и сентябрь 2024 года. Результат сохранится отдельно от исходного сравнения.</p>' +
      '<form id="trial"><div><label for="trialModel">Модель</label><select id="trialModel">' +
      $('network').innerHTML +
      '</select></div>' +
      '<div><label for="trialValue">Порог вероятности</label><input id="trialValue" type="number" step="0.01" min="0.01" max="0.99" required></div>' +
      '<button class="primary" id="submitTrial">Запустить эксперимент</button></form>',
  );
  $('trialModel').value = $('network').value;
  $('trialValue').value = $('threshold').value;
  $('trialModel').onchange = () => {
    $('trialValue').value = info.models.find((m) => m.id === $('trialModel').value).threshold;
  };
  $('trial').onsubmit = action(async () => {
    const button = $('submitTrial');
    button.disabled = true;
    button.textContent = 'Обработка 55 снимков…';
    try {
      const data = await request('/experiments', {
        method: 'POST',
        headers: { Authorization: 'Bearer ' + token, 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: $('trialModel').value, threshold: Number($('trialValue').value) }),
      });
      $('kind').value = '';
      if (button.isConnected) details(data);
      await experiments();
    } finally {
      button.disabled = false;
      button.textContent = 'Запустить эксперимент';
    }
  });
}
$('trialOpen').onclick = () => (token ? trial() : login(trial));

async function history() {
  const data = await request('/stats');
  $('stats').innerHTML = metrics([
    ['Анализов', data.calls],
    ['Медиана, мс', fmt(data.p50_ms, 1)],
    ['P95, мс', fmt(data.p95_ms, 1)],
    ['P99, мс', fmt(data.p99_ms, 1)],
  ]);
  $('clear').disabled = !data.calls;
  return page(
    'records',
    '/history?',
    ['№', 'Снимок', 'Модель', 'Порог', 'Площадь', 'IoU', 'Время', ''],
    (r, i) => [
      r.id,
      r.day ? dayLabel(r.day) : 'Свой файл',
      modelLabel(r.model),
      fmt(r.threshold, 2),
      fmt(r.area_pct, 2) + ' %',
      fmt(r.iou),
      fmt(r.elapsed_ms, 1) + ' мс',
      r.day ? '<button data-row="' + i + '">Повторить</button>' : '—',
    ],
    async (r) => {
      selectFile(null);
      $('day').value = r.day;
      $('network').value = r.model;
      defaultThreshold();
      $('threshold').value = r.threshold;
      updateCutoff();
      location.hash = 'analysis';
      await analyze();
    },
  );
}
function clearHistory() {
  dialog(
    'Очистить историю?',
    '<p>Все записи о предсказаниях будут удалены. Результаты экспериментов сохранятся.</p><button id="confirm">Удалить записи</button>',
  );
  $('confirm').onclick = action(async () => {
    await request('/history', { method: 'DELETE', headers: { Authorization: 'Bearer ' + token } });
    $('modal').close();
    await history();
  });
}
$('clear').onclick = () => (token ? clearHistory() : login(clearHistory));

async function route() {
  if ($('viewer').classList.contains('expanded')) expand(false);
  const name = sections.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'analysis';
  sections.forEach((id) => {
    $(id).hidden = id !== name;
  });
  document.querySelectorAll('nav a').forEach((a) => {
    if (a.hash === '#' + name) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  window.scrollTo(0, 0);
  if (name === 'analysis' && !result) await analyze();
  if (name === 'comparison') await ranking();
  if (name === 'experiments') await experiments();
  if (name === 'history') await history();
}
action(async () => {
  info = await request('/info');
  info.observations.forEach((o) => $('day').add(new Option(dayLabel(o.day), o.day)));
  info.models.forEach((m) => $('network').add(new Option(m.name, m.id)));
  $('network').value = 'compact';
  setupTimeline();
  Object.entries(names).forEach(([k, label]) => $('metric').add(new Option(label, k)));
  $('day').value = '2024-12-07';
  defaultThreshold();
  window.addEventListener('hashchange', action(route));
  await route();
})();
