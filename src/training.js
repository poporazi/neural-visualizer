import { InputError, LOGICAL_FUNCTIONS, Threshold, enumerateBinaryInputs, parseFiniteNumber } from './domain.js';
import { buildExperiment, lab2Preset } from './experiment.js';

export const EXPERIMENT_LIMIT = 1000;

function readSettings({ functionId, inputCount, eta = .1, maxEpochs = 100, experimental = false,
  randomStart = false, shuffle = false, seed = 42 }) {
  let field = 'functionId';
  try {
    if (!(experimental === true && functionId === 'XOR') && !['AND', 'OR'].includes(functionId)) throw new InputError('Для обучения выберите AND или OR.');
    field = 'inputCount';
    inputCount = parseFiniteNumber(inputCount, 'Количество входов');
    if (!Number.isInteger(inputCount) || inputCount < 2 || inputCount > 5) {
      throw new InputError('Количество входов должно быть целым числом от 2 до 5.');
    }
    field = 'eta';
    eta = parseFiniteNumber(eta, 'Скорость обучения η');
    if (eta <= 0 || eta > 1) throw new InputError('Скорость обучения должна удовлетворять 0 < η ≤ 1.');
    field = 'maxEpochs';
    maxEpochs = parseFiniteNumber(maxEpochs, 'Лимит эпох');
    if (!Number.isSafeInteger(maxEpochs) || maxEpochs < 1) {
      throw new InputError('Лимит эпох должен быть положительным целым числом в безопасном диапазоне.');
    }
    const settings = { functionId, inputCount, eta, maxEpochs };
    if (experimental !== true) return settings;
    if (maxEpochs > EXPERIMENT_LIMIT) throw new InputError(`В эксперименте доступно до ${EXPERIMENT_LIMIT} эпох.`);
    field = 'seed';
    seed = parseFiniteNumber(seed, 'Номер эксперимента');
    if (!Number.isInteger(seed) || seed < 1 || seed > 999999) {
      throw new InputError('Номер эксперимента должен быть целым числом от 1 до 999999.');
    }
    return { ...settings, experimental, seed, randomStart: randomStart === true, shuffle: shuffle === true };
  } catch (error) {
    if (error instanceof InputError) error.field = field;
    throw error;
  }
}

// Independent deterministic streams keep the order reproducible when changing initialization.
function generator(seed) {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

function shuffled(samples, random) {
  const order = samples.slice();
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

// Express both η and the initial hundredths in common decimal units.
// Keep integer arithmetic until reporting, including when a sum cancels to zero.
function createModel({ eta, inputCount, randomStart, seed }) {
  const [mantissa, exponent = '0'] = String(eta).split('e');
  const [whole, fraction = ''] = mantissa.split('.');
  const power = Number(exponent) - fraction.length;
  const unit = Math.min(power, -2);
  const step = BigInt(whole + fraction) * 10n ** BigInt(power - unit);
  const hundredth = 10n ** BigInt(-2 - unit);
  const random = generator(seed);
  const weights = Array.from({ length: inputCount + 1 }, () =>
    randomStart ? BigInt(Math.floor(random() * 101) - 50) * hundredth : 0n);
  const value = units => Number(`${units}e${unit}`);
  return {
    snapshot: () => ({ bias: value(weights[0]), weights: weights.slice(1).map(value) }),
    calculate(inputs) {
      const sum = inputs.reduce((total, bit, i) => bit ? total + weights[i + 1] : total, weights[0]);
      const score = value(sum);
      return { sum: score, output: Threshold.calculate(score, 0) };
    },
    update(inputs, error) {
      const delta = BigInt(error) * step;
      weights[0] += delta;
      inputs.forEach((bit, i) => { if (bit) weights[i + 1] += delta; });
    },
  };
}

export function trainLab3(config) {
  const settings = readSettings(config);
  const { functionId, inputCount, eta, maxEpochs } = settings;
  const neuron = createModel(settings);
  const initial = neuron.snapshot();
  const random = generator(settings.seed ^ 0x9e3779b9);
  const samples = enumerateBinaryInputs(inputCount).map((inputs, index) => ({
    index, inputs, expected: LOGICAL_FUNCTIONS[functionId].calculate(inputs),
  }));

  const history = [];
  const steps = [];
  let firstPerfectEpoch = null;
  let stopReason = 'limit';
  let rows;

  for (let epoch = 1; epoch <= maxEpochs; epoch++) {
    let errors = 0;
    const order = settings.shuffle ? shuffled(samples, random) : samples;
    for (const { index, inputs, expected } of order) {
      const { sum, output } = neuron.calculate(inputs);
      const error = expected - output;
      errors += Math.abs(error);
      neuron.update(inputs, error);

      // Keep the first two passes for the worked example in Lab 3.
      if (epoch <= 2) {
        steps.push({ epoch, index, inputs, expected, sum, output, error,
          deltaBias: eta * error, deltaWeights: inputs.map(bit => bit && error ? eta * error : 0), ...neuron.snapshot() });
      }
    }

    // Evaluate the entire sample with the same final weights for this epoch.
    rows = samples.map(sample => {
      const { sum, output } = neuron.calculate(sample.inputs);
      return { ...sample, sum, output, matches: output === sample.expected };
    });
    const mismatches = rows.filter(row => !row.matches).length;
    history.push({ epoch, errors, mismatches, ...neuron.snapshot() });
    if (mismatches === 0 && firstPerfectEpoch === null) firstPerfectEpoch = epoch;
    if (errors === 0) {
      stopReason = 'converged';
      break;
    }
  }

  const manual = functionId === 'XOR' ? null : buildExperiment({ functionId, inputCount, mode: 'lab2', ...lab2Preset(functionId, inputCount) });
  const comparison = manual && rows.map(({ index, output }) => ({
    index, trained: output, manual: manual.rows[index].output, matches: output === manual.rows[index].output,
  }));
  return { settings, initial, epochs: history.length, stopReason, firstPerfectEpoch, ...neuron.snapshot(),
    errors: history.at(-1).errors, mismatches: history.at(-1).mismatches, history, steps, rows, comparison };
}
