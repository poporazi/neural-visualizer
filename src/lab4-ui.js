import { activationChart } from './learning-charts.js';
import { InputError, formatNumber, parseFiniteNumber } from './domain.js';
import { lab4Progress } from './training.js';
import { bindSliders, table } from './training-ui.js';

const $ = id => document.getElementById(id);
const fmt = value => formatNumber(Number(value.toPrecision(7)));
const vector = values => '(' + values.map(fmt).join('; ') + ')';
const pageSize = 100;

function drawCurve(history, threshold, updateActivation) {
  const svg = $('mseChart');
  const cursor = $('sigCursor');
  const count = history.length;
  const left = 60, right = 482, bottom = 194;
  const peak = history.reduce((max, h) => Math.max(max, h.mse), 0);
  const ceiling = Math.ceil(peak * 25) / 25 || .04;
  const x = epoch => count === 1 ? (left + right) / 2 : left + (epoch - 1) * (right - left) / (count - 1);
  const y = mse => bottom - 165 * mse / ceiling;
  const parts = ['<text x="10" y="15">MSE</text><text x="270" y="237" text-anchor="middle">Эпоха</text>'];
  for (let i = 0; i <= 4; i++) {
    const value = ceiling * i / 4;
    parts.push(`<path d="M${left} ${y(value)}H${right}" stroke="#e0e6f0"/>
      <text x="52" y="${y(value) + 4}" text-anchor="end">${fmt(value)}</text>`);
  }
  const ticks = Math.min(5, count);
  for (let i = 0; i < ticks; i++) {
    const epoch = 1 + Math.round(i * (count - 1) / Math.max(1, ticks - 1));
    parts.push(`<text x="${x(epoch)}" y="214" text-anchor="middle">${epoch}</text>`);
  }
  const points = history.map(h => x(h.epoch).toFixed(2) + ',' + y(h.mse).toFixed(2)).join(' ');
  parts.push(`<polyline points="${points}" fill="none" stroke="#526cf5" stroke-width="2.5"/>`);
  if (threshold <= ceiling) {
    parts.push(`<path d="M${left} ${y(threshold)}H${right}" stroke="#bd6b16" stroke-width="1.5" stroke-dasharray="6 4"/>`);
  }
  $('sigLegend').textContent = threshold <= ceiling
    ? 'Сплошная линия — MSE, пунктир — порог ' + formatNumber(threshold) + '. Ведите по графику или двигайте ползунок.'
    : 'Порог ' + formatNumber(threshold) + ' выше шкалы графика. Условие остановки выполнено на первой эпохе.';
  if (count === 1) {
    $('sigLegend').textContent = 'Обучение завершилось за одну эпоху. На графике показано одно значение MSE.';
  }
  svg.setAttribute('viewBox', '0 0 510 245');
  svg.innerHTML = parts.join('') + '<line id="sigGuide" y1="29" y2="194" stroke="#a2afed"/><circle id="sigDot" r="5" fill="#526cf5" stroke="white" stroke-width="2"/>';
  cursor.max = count;
  cursor.disabled = count === 1;
  function select(epoch) {
    const h = history[epoch - 1];
    cursor.value = epoch;
    updateActivation(h);
    $('sigDot').setAttribute('cx', x(epoch));
    $('sigDot').setAttribute('cy', y(h.mse));
    $('sigGuide').setAttribute('x1', x(epoch));
    $('sigGuide').setAttribute('x2', x(epoch));
    $('sigPoint').textContent = `Эпоха ${epoch} · MSE ${fmt(h.mse)} · ошибок ${h.mismatches}`;
  }
  cursor.oninput = () => select(cursor.valueAsNumber);
  svg.onpointermove = svg.onpointerdown = event => {
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    const ratio = Math.max(0, Math.min(1, (point.x - left) / (right - left)));
    select(1 + Math.round(ratio * (count - 1)));
  };
  select(count);
}

function showHistory(entries, headers, interval) {
  const pages = Math.ceil(entries.length / pageSize);
  $('sigFrequency').textContent = `Шаг вывода — ${interval}. Последняя эпоха включена всегда. Всего строк — ${entries.length}.`;
  $('sigPager').hidden = pages <= 1;
  function show(page) {
    const start = page * pageSize;
    const rows = entries.slice(start, start + pageSize);
    table($('sigHistory'), ['Эпоха', 'MSE', 'Ошибок', ...headers],
      rows.map(h => [h.epoch, fmt(h.mse), h.mismatches, ...[h.bias, ...h.weights].map(fmt)]));
    $('sigHistory').scrollTop = 0;
    $('sigPage').textContent = `${page + 1} из ${pages}`;
    $('sigBack').disabled = page === 0;
    $('sigNext').disabled = page === pages - 1;
    $('sigBack').onclick = () => show(page - 1);
    $('sigNext').onclick = () => show(page + 1);
  }
  show(0);
}

function render(result, subscript, runs) {
  const { settings, epochs, mse, rows, steps, lab3, firstPerfectEpoch, stopReason } = result;
  const { functionId, inputCount, eta, maxEpochs, interval, mseStop } = settings;
  const converged = stopReason === 'converged';
  const names = result.weights.map((_, i) => subscript(i + 1));
  const weights = ['w₀', ...names.map(i => 'w' + i)];
  $('sigResults').hidden = false;
  $('sigStatus').classList.toggle('mismatch', !converged || result.mismatches > 0);
  $('sigOutcome').textContent = (converged ? 'MSE ниже порога' : 'Достигнут лимит эпох') + ' · эпох завершено ' + epochs;
  $('sigSettings').textContent = `${functionId} · n = ${inputCount} · η = ${formatNumber(eta)} · лимит ${maxEpochs} · порог ${formatNumber(mseStop)} · шаг ${interval}`;
  $('sigAccuracy').textContent = `Верно ${rows.length - result.mismatches} из ${rows.length}`;
  $('sigMse').textContent = fmt(mse);
  $('sigMse').title = formatNumber(mse);
  $('sigPerfect').textContent = firstPerfectEpoch
    ? 'Первая эпоха со всеми верными классами — ' + firstPerfectEpoch + '.'
    : 'Пока ни одна эпоха не дала все верные классы.';
  $('sigWeights').replaceChildren(...[result.bias, ...result.weights].map((w, i) => {
    const label = document.createElement('span');
    label.textContent = weights[i] + ' = ' + fmt(w);
    label.title = formatNumber(w);
    return label;
  }));
  drawCurve(result.history, mseStop, activationChart(result, fmt));
  showHistory(result.tableHistory, weights, interval);
  table($('sigBaseline'), ['Модель', 'η', 'Лимит', 'Первая эпоха со 100%', 'Эпох', 'Причина остановки'], [
    ['ЛР3 · ступень', formatNumber(lab3.settings.eta), lab3.settings.maxEpochs, lab3.firstPerfectEpoch ?? 'Не достигнуто',
      lab3.epochs, lab3.stopReason === 'converged' ? 'Проход без ошибок' : 'Лимит'],
    ['ЛР4 · сигмоида', formatNumber(eta), maxEpochs, firstPerfectEpoch ?? 'Не достигнуто', epochs,
      converged ? 'MSE < ' + formatNumber(mseStop) : 'Лимит'],
  ]);
  table($('sigCheck'), [...names.map(i => 'x' + i), 'S', 'y', 'Класс', 'd', 'Проверка'],
    rows.map(r => [...r.inputs, fmt(r.sum), fmt(r.output), r.predicted, r.expected, r.matches ? 'Верно' : 'Ошибка']));
  table($('sigSteps'), ['Входы', 'S', 'y', 'd', 'δ', 'Поправки Δw', 'Веса после шага'],
    steps.map(s => [s.inputs.join(''), fmt(s.sum), fmt(s.output), s.expected, fmt(s.delta),
      vector([s.deltaBias, ...s.deltaWeights]), vector([s.bias, ...s.weights])]));
  runs.unshift([runs.length + 1, functionId, inputCount, formatNumber(eta), maxEpochs, formatNumber(mseStop),
    firstPerfectEpoch ?? 'Не достигнуто', epochs, fmt(mse), result.mismatches, converged ? 'Порог MSE' : 'Лимит']);
  $('sigClear').disabled = false;
  table($('sigRuns'), ['№', 'Задача', 'n', 'η', 'Лимит', 'Порог', 'Первая эпоха со 100%', 'Эпох', 'MSE', 'Ошибок', 'Остановка'], runs);
}

export function initLab4(subscript) {
  const form = $('sigForm');
  const runs = [];
  let active, lastSettings;
  const read = () => Object.fromEntries(new FormData(form));
  bindSliders($('sigCount'), $('sigCountSlider'), $('sigEta'), $('sigEtaSlider'));

  function cancel() {
    active?.return();
    active = null;
    $('sigProgress').hidden = true;
    $('sigStart').textContent = 'Обучить';
  }
  function changed() {
    cancel();
    $('sigError').hidden = true;
    form.querySelector('[aria-invalid]')?.removeAttribute('aria-invalid');
    $('sigPrevious').hidden = !lastSettings || JSON.stringify(read()) === lastSettings;
  }
  form.addEventListener('input', changed);
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (active) return cancel();
    changed();
    const settings = read();
    const run = lab4Progress(settings);
    active = run;
    try {
      // Bound the browser's stored history explicitly, without changing the requested limit.
      if (parseFiniteNumber(settings.maxEpochs, 'Лимит эпох') > 100000) {
        throw new InputError('Для графика и истории в браузере задайте не более 100 000 эпох.');
      }
      let deadline = performance.now() + 12;
      while (active === run) {
        const { done, value } = run.next();
        if (done) {
          cancel();
          lastSettings = JSON.stringify(settings);
          $('sigPrevious').hidden = true;
          render(value, subscript, runs);
          return;
        }
        if (performance.now() >= deadline) {
          $('sigStart').textContent = 'Отменить';
          $('sigProgress').hidden = false;
          $('sigProgress').textContent = 'Идёт обучение. Завершено эпох — ' + value + '.';
          await new Promise(resolve => requestAnimationFrame(resolve));
          deadline = performance.now() + 12;
        }
      }
    } catch (issue) {
      cancel();
      if (!(issue instanceof InputError)) throw issue;
      $('sigError').textContent = issue.message;
      $('sigError').hidden = false;
      const field = form.elements.namedItem(issue.field ?? 'maxEpochs');
      field.setAttribute('aria-invalid', 'true');
      field.focus();
    }
  });
  $('sigClear').onclick = () => {
    runs.length = 0;
    $('sigRuns').textContent = 'Список пуст. Запустите обучение, чтобы добавить результат.';
    $('sigClear').disabled = true;
  };
  function reset() {
    form.reset();
    lastSettings = null;
    changed();
    runs.length = 0;
    $('sigResults').hidden = true;
    $('sigResults').querySelectorAll('details').forEach(section => {
      section.open = !section.querySelector('#sigSteps');
    });
    $('sigCursor').oninput = $('mseChart').onpointerdown = $('mseChart').onpointermove = null;
    $('sigSample').onchange = null;
    $('sigSample').replaceChildren();
    $('sigBack').onclick = $('sigNext').onclick = null;
    for (const element of $('sigResults').querySelectorAll('.table-wrap, #mseChart, #sigWeights')) {
      element.replaceChildren();
    }
  }
  return { reset, cancel };
}
