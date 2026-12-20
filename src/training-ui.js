import { drawErrors } from './learning-charts.js';
import { formatNumber, InputError, parseFiniteNumber } from './domain.js';
import { trainLab3, EXPERIMENT_LIMIT } from './training.js';

const $ = selector => document.querySelector(selector);
const vector = values => '(' + values.map(formatNumber).join('; ') + ')';

export function table(target, headers, rows) {
  const element = document.createElement('table');
  element.setAttribute('aria-label', target.parentElement.querySelector('summary, h2').textContent);
  const head = element.createTHead().insertRow();
  for (const label of headers) head.appendChild(document.createElement('th')).textContent = label;
  const body = element.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) {
      const cell = row.insertCell();
      cell.textContent = value;
      if (value === 'Ошибка') cell.className = 'train-miss';
    }
  }
  target.replaceChildren(element);
}

function renderBars(history) {
  const peak = Math.max(1, ...history.map(h => h.errors));
  const chart = $('#errorBars');
  chart.replaceChildren();
  chart.scrollLeft = 0;
  for (const { epoch, errors } of history) {
    const column = document.createElement('div');
    column.title = `Эпоха ${epoch} · ошибок за проход ${errors}`;
    const bar = document.createElement('i');
    bar.style.height = 85 * errors / peak + 'px';
    const label = document.createElement('span');
    label.textContent = epoch;
    column.append(String(errors), bar, label);
    chart.append(column);
  }
  chart.setAttribute('aria-label', 'Ошибки по эпохам. ' + history.map(h => h.errors).join(', '));
}

function conditions(settings) {
  if (!settings.experimental) return 'По методичке';
  const start = settings.randomStart ? 'случайный старт' : 'нулевой старт';
  const order = settings.shuffle ? 'перемешивание' : 'по порядку';
  return `Опыт №${settings.seed} · ${start} · ${order}`;
}

function renderResult(result, subscript) {
  const { settings, rows, history, steps, comparison, epochs, firstPerfectEpoch, stopReason } = result;
  const { functionId, inputCount, eta, maxEpochs } = settings;
  const names = result.weights.map((_, i) => subscript(i + 1));
  const weights = ['w₀', ...names.map(i => 'w' + i)];
  const success = stopReason === 'converged';
  $('#trainResults').hidden = false;
  $('#trainStatus').classList.toggle('mismatch', !success);
  $('#trainOutcome').textContent = (success ? 'Пройдена эпоха без ошибок' : 'Достигнут лимит эпох') + ' · эпох завершено ' + epochs;
  $('#trainSettings').textContent = `${functionId} · n = ${inputCount} · η = ${formatNumber(eta)} · лимит ${maxEpochs} · ${conditions(settings)}`;
  $('#initialWeights').hidden = !settings.experimental;
  $('#initialWeights').textContent = 'Начальные веса с BIAS на первом месте — ' + vector([result.initial.bias, ...result.initial.weights]);
  $('#trainAccuracy').textContent = `Верно ${rows.length - result.mismatches} из ${rows.length}`;
  $('#firstPerfect').textContent = firstPerfectEpoch
    ? 'Первая эпоха со всеми верными ответами при проверке — ' + firstPerfectEpoch + '.'
    : 'Полного совпадения с эталоном пока нет.';
  $('#finalWeights').replaceChildren(...[result.bias, ...result.weights].map((w, i) => {
    const label = document.createElement('span');
    label.textContent = weights[i] + ' = ' + formatNumber(w);
    return label;
  }));
  renderBars(history);
  drawErrors(history);
  table($('#trainHistory'), ['Эпоха', ...weights, 'Ошибок за проход', 'Ошибок при проверке'],
    history.map(h => [h.epoch, ...[h.bias, ...h.weights].map(formatNumber), h.errors, h.mismatches]));
  $('#checkTitle').textContent = comparison ? 'Проверка всех входов и сравнение с ЛР2' : 'Проверка XOR';
  $('#checkInfo').textContent = comparison
    ? 'Сравните выход y с эталоном d и ручным примером A из ЛР2 для той же задачи. Разные веса могут давать одинаковые ответы.'
    : 'В ЛР2 нет ручного примера XOR. Здесь выход y сравнивается с эталоном d. Для точного решения нужна сеть с дополнительным слоем.';
  table($('#trainCheck'), [...names.map(i => 'x' + i), 'S', 'y', 'd', 'Проверка', ...(comparison ? ['y ЛР2', 'С ЛР2'] : [])],
    rows.map(r => [...r.inputs, formatNumber(r.sum), r.output, r.expected, r.matches ? 'Верно' : 'Ошибка',
      ...(comparison ? [comparison[r.index].manual, comparison[r.index].matches ? 'Совпадает' : 'Различается'] : [])]));
  table($('#trainSteps'), ['Эпоха', 'Входы', 'S', 'y', 'd', 'e', 'Поправки Δw', 'Веса после шага'],
    steps.map(s => [s.epoch, s.inputs.join(''), formatNumber(s.sum), s.output, s.expected, s.error,
      vector([s.deltaBias, ...s.deltaWeights]), vector([s.bias, ...s.weights])]));
}

export function initTraining(subscript) {
  const form = $('#trainingForm');
  const error = $('#trainError');
  const runs = [];
  const options = $('#experimentOptions');
  const task = $('#trainFunction');
  const xor = new Option('Исключающее ИЛИ · XOR', 'XOR');
  const seed = $('#experimentSeed');
  const standardHint = $('#runHint').textContent;
  const read = () => ({
    ...Object.fromEntries(new FormData(form)),
    experimental: !options.disabled,
    randomStart: !options.disabled && form.elements.randomStart.checked,
    shuffle: !options.disabled && form.elements.shuffle.checked,
  });
  let lastSettings;
  function changed() {
    error.hidden = true;
    form.querySelector('[aria-invalid]')?.removeAttribute('aria-invalid');
    $('#previousRun').hidden = !lastSettings || JSON.stringify(read()) === lastSettings;
  }

  bindSliders($('#trainCount'), $('#trainCountSlider'), $('#trainEta'), $('#etaSlider'));
  function setExperiment(active) {
    options.hidden = options.disabled = !active;
    if (active) task.add(xor);
    else {
      if (task.value === 'XOR') task.value = 'AND';
      xor.remove();
    }
    $('#xorHint').hidden = task.value !== 'XOR';
    $('#limitHint').textContent = active ? `От 1 до ${EXPERIMENT_LIMIT} эпох` : 'Целое число от 1';
    $('#runHint').textContent = active
      ? 'Сравните запуски с одинаковым номером при разных η. Случайные начальные веса могут изменить число эпох до сходимости.'
      : standardHint;
    changed();
  }
  task.oninput = () => { $('#xorHint').hidden = task.value !== 'XOR'; };
  $('#newSeed').onclick = () => {
    const current = Number(seed.value);
    seed.value = Number.isInteger(current) && current >= 1 && current < 999999 ? current + 1 : 1;
    changed();
  };
  form.addEventListener('input', event => {
    if (event.target.name === 'trainingMode') {
      lastSettings = null;
      $('#trainResults').hidden = true;
      setExperiment(event.target.value === 'experiment');
    } else changed();
  });
  form.addEventListener('submit', event => {
    event.preventDefault();
    changed();
    const settings = read();
    let result;
    try {
      result = trainLab3(settings);
    } catch (issue) {
      if (!(issue instanceof InputError)) throw issue;
      error.textContent = issue.message;
      error.hidden = false;
      const field = form.elements.namedItem(issue.field);
      field.setAttribute('aria-invalid', 'true');
      field.focus();
      return;
    }
    lastSettings = JSON.stringify(settings);
    $('#previousRun').hidden = true;
    renderResult(result, subscript);
    const { functionId, inputCount, eta: rate, maxEpochs } = result.settings;
    runs.unshift([runs.length + 1, conditions(result.settings), functionId, inputCount, formatNumber(rate), maxEpochs,
      result.firstPerfectEpoch ?? 'Не достигнуто', result.epochs, result.errors,
      result.stopReason === 'converged' ? 'Без ошибок' : 'Лимит']);
    $('#clearRuns').disabled = false;
    table($('#trainRuns'), ['№', 'Условия', 'Задача', 'n', 'η', 'Лимит', 'Первая эпоха со 100%', 'Эпох', 'Ошибок за проход', 'Остановка'], runs);
  });
  $('#clearRuns').onclick = () => {
    runs.length = 0;
    $('#trainRuns').textContent = 'Список пуст. Запустите обучение, чтобы добавить результат.';
    $('#clearRuns').disabled = true;
  };

  return function resetTraining() {
    form.reset();
    lastSettings = null;
    setExperiment(false);
    runs.length = 0;
    $('#trainResults').hidden = true;
    $('#trainResults').querySelectorAll('details').forEach(section => {
      section.open = !section.querySelector('#trainSteps');
    });
    for (const element of form.parentElement.querySelectorAll('.table-wrap, #errorBars, #finalWeights')) {
      element.replaceChildren();
    }
  };
}

export function bindSliders(count, countSlider, eta, etaSlider) {
  countSlider.oninput = () => { count.value = countSlider.value; };
  count.oninput = () => { countSlider.value = count.value; };
  etaSlider.oninput = () => { eta.value = formatNumber(etaSlider.valueAsNumber); };
  eta.oninput = () => {
    try { etaSlider.value = parseFiniteNumber(eta.value, 'η'); }
    catch { /* Leave incomplete input intact until submission. */ }
  };
}
