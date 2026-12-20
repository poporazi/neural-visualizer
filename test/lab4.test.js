import test from 'node:test';
import assert from 'node:assert/strict';
import { InputError, Sigmoid } from '../src/domain.js';
import { activationAt, lab4Progress, lab4Epochs, trainLab3, trainLab4 } from '../src/training.js';

const and = { functionId: 'AND', inputCount: 2 };
const close = (actual, expected, tolerance = 1e-9) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} ≠ ${expected}`);

test('Lab 4: sigmoid is stable and has the expected derivative at zero', () => {
  assert.equal(Sigmoid.calculate(0), .5);
  assert.equal(Sigmoid.derivativeFromOutput(.5), .25);
  assert.equal(Sigmoid.calculate(-1000), 0);
  assert.equal(Sigmoid.calculate(1000), 1);
  assert.ok(Sigmoid.calculate(-710) > 0);
});

test('Lab 4: first two AND examples match the hand calculation, including bias', () => {
  const { steps } = trainLab4({ ...and, eta: '0,5', maxEpochs: 1 });
  assert.equal(steps.length, 2);
  const [a, b] = steps;
  assert.deepEqual(a.inputs, [0, 0]);
  assert.deepEqual([a.sum, a.output, a.delta, a.bias, ...a.weights], [0, .5, -.125, -.0625, 0, 0]);
  assert.deepEqual(b.inputs, [0, 1]);
  assert.equal(b.sum, a.bias);
  close(b.output, .484380084277);
  close(b.delta, -.120976841160);
  close(b.bias, -.122988420580);
  assert.equal(b.weights[0], 0);
  close(b.weights[1], -.060488420580);
});

test('Lab 4: active weight and bias follow the numerical negative gradient', () => {
  for (const eta of [.1, .5, 1, 2]) {
    const [a, b] = trainLab4({ ...and, eta, maxEpochs: 1 }).steps;
    assert.equal(a.bias, -eta / 8);
    const loss = w => .5 * (1 / (1 + Math.exp(-(a.bias + w)))) ** 2;
    const h = 1e-5;
    const gradient = (loss(h) - loss(-h)) / (2 * h);
    close(b.deltaWeights[1], -eta * gradient);
    close(b.deltaBias, -eta * gradient);
    assert.equal(b.deltaWeights[0], 0);
  }
});

function checkRows(result) {
  const { inputCount, functionId } = result.settings;
  assert.equal(result.weights.length, inputCount);
  assert.equal(result.rows.length, 2 ** inputCount);
  let total = 0;
  let errors = 0;
  for (const [i, row] of result.rows.entries()) {
    const inputs = i.toString(2).padStart(inputCount, '0').split('').map(Number);
    const expected = Number(functionId === 'AND' ? inputs.every(Boolean) : inputs.some(Boolean));
    const sum = result.bias + result.weights.reduce((s, w, j) => s + w * inputs[j], 0);
    const output = 1 / (1 + Math.exp(-sum));
    assert.deepEqual(row.inputs, inputs);
    assert.equal(row.expected, expected);
    close(row.sum, sum, 1e-12);
    close(row.output, output, 1e-12);
    assert.equal(row.predicted, Number(output >= .5));
    assert.equal(row.matches, row.predicted === expected);
    if (!row.matches) errors++;
    total += (expected - output) ** 2;
  }
  assert.equal(result.mismatches, errors);
  close(result.mse, total / result.rows.length, 1e-13);
}

test('Lab 4: independent verification of final outputs, MSE and baseline for every task', () => {
  for (const functionId of ['AND', 'OR']) {
    for (let inputCount = 2; inputCount <= 5; inputCount++) {
      const config = { functionId, inputCount };
      const r = trainLab4(config);
      checkRows(r);
      assert.equal(r.mismatches, 0);
      assert.equal(r.history.length, r.epochs);
      assert.equal(r.firstPerfectEpoch, r.history.find(h => !h.mismatches).epoch);
      assert.equal(r.tableHistory.at(-1).epoch, r.epochs);
      assert.ok(r.history.slice(0, -1).every(h => h.mse >= .01));
      assert.equal(r.stopReason, r.mse < .01 ? 'converged' : 'limit');
      const baseline = trainLab3(config);
      assert.equal(r.lab3.firstPerfectEpoch, baseline.firstPerfectEpoch);
      assert.equal(r.lab3.epochs, baseline.epochs);
      assert.deepEqual(r.lab3.settings, baseline.settings);
    }
  }
});

test('Lab 4: perfect classification does not imply MSE convergence and vice versa', () => {
  const r = trainLab4({ ...and, inputCount: 5 });
  assert.equal(r.firstPerfectEpoch, 913);
  assert.equal(r.epochs, 1000);
  assert.equal(r.stopReason, 'limit');
  assert.ok(r.mse > .01);
  const longer = trainLab4({ ...and, inputCount: 5, maxEpochs: 5000 });
  assert.equal(longer.stopReason, 'converged');
  assert.ok(longer.mse < .01);
  const loose = trainLab4({ ...and, mseStop: .5 });
  assert.equal(loose.stopReason, 'converged');
  assert.equal(loose.firstPerfectEpoch, null);
  assert.ok(loose.mismatches > 0);
  checkRows(loose);
});

test('Lab 4: strict MSE threshold, success on final epoch, interval affects only the table', () => {
  const first = trainLab4({ ...and, maxEpochs: 1 });
  checkRows(first);
  const same = trainLab4({ ...and, maxEpochs: 1, mseStop: first.mse });
  assert.equal(same.stopReason, 'limit');
  const above = trainLab4({ ...and, maxEpochs: 1, mseStop: first.mse + Number.EPSILON });
  assert.equal(above.stopReason, 'converged');
  assert.deepEqual(above.tableHistory.map(h => h.epoch), [1]);
  const all = trainLab4({ ...and, interval: 1 });
  const sparse = trainLab4(and);
  assert.equal(all.tableHistory.length, all.epochs);
  assert.deepEqual(sparse.history, all.history);
  assert.deepEqual(sparse.rows, all.rows);
  assert.deepEqual(sparse.tableHistory, all.tableHistory.filter(h => h.epoch % 50 === 0 || h.epoch === all.epochs));
  assert.deepEqual(trainLab4(and), sparse);
});

test('Lab 4: long runs can be interrupted between epochs, new runs start from zero', () => {
  const run = lab4Epochs({ ...and, maxEpochs: Number.MAX_SAFE_INTEGER, mseStop: 1e-30 });
  assert.equal(run.next().value.epoch, 1);
  assert.equal(run.next().value.epoch, 2);
  run.return();
  assert.ok(run.next().done);
  const result = trainLab4({ functionId: 'OR', inputCount: 3, maxEpochs: 1 });
  assert.equal(result.steps[0].sum, 0);
  assert.equal(result.steps[0].output, .5);
  const tiny = trainLab4({ ...and, eta: Number.MIN_VALUE, maxEpochs: 1 });
  assert.ok(tiny.rows.every(row => row.output === .5 && row.predicted === 1));
});

test('Lab 4: validate each field and isolate experimental Lab 3 settings', () => {
  for (const [field, values] of Object.entries({
    functionId: ['XOR', ''], inputCount: [1, 6, 2.5], eta: [0, -1, 2.01, '', Infinity],
    maxEpochs: [0, 1.5, 2 ** 53], mseStop: [0, -1, NaN, '', Infinity],
    interval: [0, -2, '', .5, 2 ** 53],
  })) {
    for (const value of values) assert.throws(() => trainLab4({ ...and, experimental: true, [field]: value }),
      { name: InputError.name, field });
  }
  assert.deepEqual(trainLab4({ ...and, experimental: true, shuffle: true, randomStart: true }), trainLab4(and));
});

test('Lab 4: paused UI collection returns the same final result and supports cancellation', () => {
  const config = { ...and, maxEpochs: 3, interval: 2 };
  const run = lab4Progress(config);
  assert.deepEqual(run.next(), { done: false, value: 1 });
  assert.deepEqual(run.next(), { done: false, value: 2 });
  assert.deepEqual(run.next(), { done: true, value: trainLab4(config) });
  const cancelled = lab4Progress(and);
  cancelled.next();
  cancelled.return();
  assert.deepEqual(cancelled.next(), { done: true, value: undefined });
});

test('tangent uses the selected sample and the exact weights even between table entries', () => {
  const result = trainLab4({ ...and, maxEpochs: 51, interval: 50 });
  for (const h of result.history) {
    let squared = 0;
    for (const { inputs, expected } of result.rows) {
      const { sum, output, slope } = activationAt(h, inputs);
      close(sum, h.bias + inputs[0] * h.weights[0] + inputs[1] * h.weights[1]);
      close(slope, (Sigmoid.calculate(sum + 1e-5) - Sigmoid.calculate(sum - 1e-5)) / 2e-5);
      squared += (output - expected) ** 2;
    }
    close(h.mse, squared / 4);
  }
  assert.deepEqual(result.tableHistory.map(h => h.epoch), [50, 51]);
});
