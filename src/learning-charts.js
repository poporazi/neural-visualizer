import { Sigmoid } from './domain.js';
import { activationAt } from './training.js';

const $ = id => document.getElementById(id);
const ticks = (max, count) => Array.from({ length: count + 1 }, (_, i) => i * max / count);

function axes(svg, x, y, xs, ys, xlabel, ylabel) {
  svg.setAttribute('viewBox', '0 0 510 245');
  svg.innerHTML = `<text x="12" y="16">${ylabel}</text>
    <text x="270" y="237" text-anchor="middle">${xlabel}</text>` +
    ys.map(v => `<path d="M48 ${y(v)}H482" stroke="#dee4ef"/>
      <text x="41" y="${y(v)+4}" text-anchor="end">${String(v).replace('.', ',')}</text>`).join('') +
    xs.map(v => `<text x="${x(v)}" y="214" text-anchor="middle">${v}</text>`).join('');
}

export function drawErrors(history) {
  const svg = $('errorLine');
  const count = history.length;
  const max = Math.max(1, ...history.map(h => h.errors));
  const x = e => count === 1 ? 265 : 48 + 434 * (e-1) / (count-1);
  const y = errors => 194 - 164 * errors / max;
  const xs = count === 1 ? [1] : ticks(count-1, Math.min(5,count-1)).map(v => 1 + Math.round(v));
  axes(svg, x, y, xs, ticks(max, Math.min(5,max)).map(Math.round), 'Эпоха', 'Ошибки');
  const points = history.map(h => x(h.epoch) + ',' + y(h.errors)).join(' ');
  svg.innerHTML += `<polyline points="${points}" stroke="#526cf5" stroke-width="2.5" fill="none"/>` +
    history.map(h => `<circle cx="${x(h.epoch)}" cy="${y(h.errors)}" r="${count <= 40 || h.epoch === count ? 4 : 1}" fill="#354fc4">
      <title>Эпоха ${h.epoch} · ошибок ${h.errors}</title></circle>`).join('');
  svg.setAttribute('aria-label', `Ошибки по эпохам. В конце — ${history.at(-1).errors}`);
}

export function activationChart(result, fmt) {
  const svg = $('activationPlot');
  const select = $('sigSample');
  select.replaceChildren(...result.rows.map(row => new Option(row.inputs.join(''), row.index)));
  select.value = String(result.rows.length - 1);
  // A fixed scale across epochs keeps the tangent movement comparable.
  const extent = result.history.reduce((bound, h) => {
    let low = h.bias, high = h.bias;
    for (const w of h.weights) {
      if (w < 0) low += w;
      else high += w;
    }
    const radius = Math.max(Math.abs(low), Math.abs(high));
    return Math.max(bound, Math.ceil(radius / 2) * 2 + 2);
  }, 8);
  const x = s => 265 + 217 * s / extent;
  const y = v => 194 - 164 * v;
  axes(svg, x, y, [-extent,-extent/2,0,extent/2,extent], [0,.25,.5,.75,1], 'Сумма S', 'y = σ(S)');
  const curve = ticks(2 * extent, 360).map(v => v - extent)
    .map(s => x(s) + ',' + y(Sigmoid.calculate(s))).join(' ');
  svg.innerHTML += `<path d="M265 30V194" stroke="#b5bfd2"/>
    <polyline points="${curve}" stroke="#526cf5" stroke-width="3" fill="none"/>
    <path id="tangent" stroke="#bb620f" stroke-width="2.5" stroke-dasharray="7 4"/>
    <circle id="activationDot" r="5.5" fill="#bb620f" stroke="white" stroke-width="2"/>`;
  let current;
  function update(h) {
    current = h;
    const { sum, output, slope } = activationAt(h, result.rows[select.value].inputs);
    const radius = Math.min(extent * .5, .45 / slope);
    const a = Math.max(-extent, sum - radius, slope ? sum - (output + .06) / slope : -extent);
    const b = Math.min(extent, sum + radius, slope ? sum + (1.06 - output) / slope : extent);
    const point = s => x(s) + ' ' + y(output + slope * (s - sum));
    $('tangent').setAttribute('d', 'M' + point(a) + 'L' + point(b));
    $('activationDot').setAttribute('cx', x(sum));
    $('activationDot').setAttribute('cy', y(output));
    const label = `Эпоха ${h.epoch} · S = ${fmt(sum)} · y = ${fmt(output)} · наклон ${fmt(slope)}`;
    $('slopeInfo').textContent = label;
    svg.setAttribute('aria-label', label);
  }
  select.onchange = () => update(current);
  return update;
}
