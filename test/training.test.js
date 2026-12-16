import test from 'node:test';
import assert from 'node:assert/strict';
import { InputError } from '../src/domain.js';
import { trainLab3 } from '../src/training.js';

const and = { functionId: 'AND', inputCount: 2 };

test('Lab 3: AND updates bias and weights after each example in the first two epochs', () => {
  const result = trainLab3({ ...and, eta: '0,2', maxEpochs: 2 });
  assert.deepEqual(result.steps.map(s => [s.sum, s.output, s.error, s.bias, ...s.weights]), [
    [0, 1, -1, -.2, 0, 0],
    [-.2, 0, 0, -.2, 0, 0],
    [-.2, 0, 0, -.2, 0, 0],
    [-.2, 0, 1, 0, .2, .2],
    [0, 1, -1, -.2, .2, .2],
    [0, 1, -1, -.4, .2, 0],
    [-.2, 0, 0, -.4, .2, 0],
    [-.2, 0, 1, -.2, .4, .2],
  ]);
  assert.deepEqual(result.steps[5].deltaWeights, [0, -.2]);
  assert.equal(result.steps[5].deltaBias, -.2);
  assert.deepEqual(result.history.map(h => h.errors), [2, 3]);
  assert.equal(result.firstPerfectEpoch, null);
  assert.equal(result.mismatches, 2);
  assert.deepEqual(result.rows.map(row => row.sum), [-.2, 0, .2, .4]);
  assert.deepEqual(result.comparison.map(row => row.matches), [true, false, false, true]);
});

test('Lab 3: final verification and a full error-free epoch are distinct', () => {
  const limited = trainLab3({ ...and, maxEpochs: 5 });
  assert.equal(limited.stopReason, 'limit');
  assert.equal(limited.firstPerfectEpoch, 5);
  assert.equal(limited.mismatches, 0);
  assert.ok(limited.errors > 0);
  const completed = trainLab3({ ...and, maxEpochs: 6 });
  assert.equal(completed.stopReason, 'converged');
  assert.equal(completed.epochs, 6);
  assert.equal(completed.firstPerfectEpoch, 5);
  assert.equal(completed.errors, 0);
  assert.deepEqual(completed.rows, limited.rows);
  assert.equal(completed.bias, -.3);
});

test('Lab 3: full binary order, sums, reference classes and manual comparison for n=2…5', () => {
  for (const functionId of ['AND', 'OR']) {
    for (let inputCount = 2; inputCount <= 5; inputCount++) {
      const result = trainLab3({ functionId, inputCount });
      assert.equal(result.settings.eta, .1);
      assert.equal(result.settings.maxEpochs, 100);
      assert.equal(result.weights.length, inputCount);
      assert.equal(result.history.length, result.epochs);
      assert.equal(result.stopReason, 'converged');
      assert.equal(result.rows.length, 2 ** inputCount);
      for (const [i, row] of result.rows.entries()) {
        assert.equal(row.inputs.join(''), i.toString(2).padStart(inputCount, '0'));
        const expected = Number(functionId === 'AND' ? i === 2 ** inputCount - 1 : i > 0);
        const units = row.inputs.reduce((sum, bit, j) => sum + bit * Math.round(result.weights[j] * 10),
          Math.round(result.bias * 10));
        assert.equal(row.sum, units / 10);
        assert.equal(row.output, Number(units >= 0));
        assert.equal(row.expected, expected);
        assert.equal(row.matches, true);
        assert.deepEqual(result.comparison[i], { index: i, manual: expected, trained: expected, matches: true });
      }
    }
  }
});

test('Lab 3: positive η scales weights while preserving all decisions and repeatability', () => {
  for (const functionId of ['AND', 'OR']) {
    const config = { functionId, inputCount: 2 };
    const baseline = trainLab3({ ...config, eta: 1 });
    assert.equal(baseline.epochs, functionId === 'AND' ? 6 : 4);
    for (const eta of [Number.MIN_VALUE, .001, .1, .2, .3, 1]) {
      const run = trainLab3({ ...config, eta, maxEpochs: Number.MAX_SAFE_INTEGER });
      assert.deepEqual(run.history.map(h => h.errors), baseline.history.map(h => h.errors));
      assert.deepEqual(run.weights, baseline.weights.map(w => w * eta));
      assert.equal(run.firstPerfectEpoch, baseline.firstPerfectEpoch);
    }
    assert.deepEqual(trainLab3({ ...config, eta: 1 }), baseline);
  }
});

test('Lab 3: reject invalid settings before training', () => {
  for (const [field, values] of Object.entries({
    functionId: ['XOR', 'toString', ''],
    inputCount: [1, 6, 2.5, ''],
    eta: [0, -1, 1.01, '', 'abc', NaN, Infinity],
    maxEpochs: [0, -1, 1.5, '', Infinity, Number.MAX_SAFE_INTEGER + 1],
  })) {
    for (const value of values) assert.throws(() => trainLab3({ ...and, [field]: value }), { name: InputError.name, field });
  }
});

test('XOR is experimental only and never reaches perfect classification', () => {
  for (const inputCount of [2, 3, 4, 5]) {
    const result = trainLab3({ experimental: true, functionId: 'XOR', inputCount,
      randomStart: true, shuffle: true, maxEpochs: 30 });
    assert.equal(result.firstPerfectEpoch, null);
    assert.equal(result.stopReason, 'limit');
    assert.equal(result.comparison, null);
    assert.equal(result.epochs, 30);
    assert.ok(result.history.every(h => h.errors > 0 && h.mismatches > 0));
    assert.deepEqual(result.rows.slice(0, 4).map(r => r.expected), [0, 1, 1, 0]);
  }
});

test('experimental order is reproducible and includes every example once per pass', () => {
  const config = { ...and, inputCount: 4, experimental: true, seed: 83, randomStart: true, shuffle: true };
  const result = trainLab3(config);
  assert.deepEqual(result, trainLab3(config));
  assert.notDeepEqual(result.initial, trainLab3({ ...config, seed: 84 }).initial);
  assert.equal(result.stopReason, 'converged');
  const indices = result.steps.map(step => step.index);
  assert.deepEqual(indices, trainLab3({ ...config, randomStart: false }).steps.map(step => step.index));
  assert.notDeepEqual(indices.slice(0, 16), indices.slice(16));
  for (const offset of [0, 16]) {
    assert.deepEqual(indices.slice(offset, offset + 16).sort((a,b) => a-b), result.rows.map(r => r.index));
  }
  assert.deepEqual(trainLab3({ ...and, shuffle: true, randomStart: true }), trainLab3(and));
  assert.throws(() => trainLab3({ ...config, seed: 0 }), InputError);
  assert.throws(() => trainLab3({ ...config, maxEpochs: 1001 }), InputError);
});

test('fixed starting weights expose the effect of η with the same shuffle sequence', () => {
  const config = { ...and, experimental: true, randomStart: true, shuffle: true, seed: 42 };
  const slow = trainLab3({ ...config, eta: .001 });
  const fast = trainLab3({ ...config, eta: .1 });
  assert.deepEqual(slow.initial, fast.initial);
  assert.deepEqual(slow.steps.map(s => s.index), fast.steps.map(s => s.index));
  assert.equal(slow.stopReason, 'limit');
  assert.equal(slow.mismatches, 2);
  assert.equal(fast.epochs, 8);
  assert.equal(fast.mismatches, 0);
});
