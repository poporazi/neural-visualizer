import { InputError, LOGICAL_FUNCTIONS, Sigmoid, Threshold, enumerateBinaryInputs, parseFiniteNumber } from './domain.js';
import { buildExperiment, lab2Preset } from './experiment.js';

export const EXPERIMENT_LIMIT = 1000;

function readSettings(config, lab) {
  const experimental = lab === 3 && config.experimental === true;
  const maxEta = lab === 4 ? 2 : 1;
  let { functionId, inputCount, eta = lab === 4 ? .5 : .1, maxEpochs = lab === 4 ? 1000 : 100,
    randomStart = false, shuffle = false, seed = 42, mseStop = .01, interval = 50 } = config;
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
    if (eta <= 0 || eta > maxEta) throw new InputError(`Скорость обучения должна удовлетворять 0 < η ≤ ${maxEta}.`);
    field = 'maxEpochs';
    maxEpochs = parseFiniteNumber(maxEpochs, 'Лимит эпох');
    if (!Number.isSafeInteger(maxEpochs) || maxEpochs < 1) {
      throw new InputError('Лимит эпох должен быть положительным целым числом в безопасном диапазоне.');
    }
    const settings = { functionId, inputCount, eta, maxEpochs };
    if (lab === 4) {
      field = 'mseStop';
      mseStop = parseFiniteNumber(mseStop, 'Порог MSE');
      if (mseStop <= 0) throw new InputError('Порог MSE должен быть положительным.');
      field = 'interval';
      interval = parseFiniteNumber(interval, 'Интервал вывода');
      if (!Number.isSafeInteger(interval) || interval < 1) {
        throw new InputError('Интервал вывода должен быть положительным целым числом в безопасном диапазоне.');
      }
      return { ...settings, mseStop, interval };
    }
    if (!experimental) return settings;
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

function trainingSamples({ inputCount, functionId }) {
  return enumerateBinaryInputs(inputCount).map((inputs, index) => ({
    index, inputs, expected: LOGICAL_FUNCTIONS[functionId].calculate(inputs),
  }));
}

export function trainLab3(config) {
  const settings = readSettings(config, 3);
  const { functionId, inputCount, eta, maxEpochs } = settings;
  const neuron = createModel(settings);
  const initial = neuron.snapshot();
  const random = generator(settings.seed ^ 0x9e3779b9);
  const samples = trainingSamples(settings);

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

// Lab 4 uses continuous outputs for learning and MSE. Only verification uses classes.
function forward(inputs, weights, bias) {
  const sum = inputs.reduce((total, bit, i) => total + bit * weights[i], bias);
  return { sum, output: Sigmoid.calculate(sum) };
}

// Yield after each completed epoch so a browser can pause or cancel long runs.
export function* lab4Epochs(config) {
  const settings = readSettings(config, 4);
  const { inputCount, eta, maxEpochs, mseStop, interval } = settings;
  const samples = trainingSamples(settings);
  const weights = Array(inputCount).fill(0);
  let bias = 0;
  let firstPerfectEpoch = null;
  const steps = [];

  for (let epoch = 1; epoch <= maxEpochs; epoch++) {
    for (const sample of samples) {
      const { inputs, expected } = sample;
      const { sum, output } = forward(inputs, weights, bias);
      const error = expected - output;
      const delta = error * Sigmoid.derivativeFromOutput(output);
      const deltaBias = eta * delta;
      bias += deltaBias;
      for (let i = 0; i < inputCount; i++) {
        if (inputs[i]) weights[i] += deltaBias;
      }
      if (epoch === 1 && sample.index < 2) {
        steps.push({ ...sample, epoch, sum, output, error, delta, deltaBias,
          deltaWeights: inputs.map(bit => bit ? deltaBias : 0), bias, weights: [...weights] });
      }
    }

    // Freeze the model for the whole evaluation pass.
    let squaredError = 0;
    let mismatches = 0;
    const rows = samples.map(sample => {
      const { sum, output } = forward(sample.inputs, weights, bias);
      const predicted = Threshold.calculate(output, .5);
      const matches = predicted === sample.expected;
      if (!matches) mismatches++;
      squaredError += (sample.expected - output) ** 2;
      return { ...sample, sum, output, predicted, matches };
    });
    const mse = squaredError / samples.length;
    if (!mismatches && firstPerfectEpoch === null) firstPerfectEpoch = epoch;
    const stopReason = mse < mseStop ? 'converged' : epoch === maxEpochs ? 'limit' : null;
    const entry = { epoch, mse, mismatches, weights: [...weights], bias,
      includeInTable: Boolean(stopReason) || epoch % interval === 0 };
    if (stopReason) {
      const { settings: baseline, epochs, firstPerfectEpoch: firstPerfect, stopReason: reason } =
        trainLab3({ functionId: settings.functionId, inputCount });
      const lab3 = { settings: baseline, epochs, firstPerfectEpoch: firstPerfect, stopReason: reason };
      yield { ...entry, stopReason, settings, firstPerfectEpoch, steps, rows, lab3 };
      return;
    }
    yield entry;
  }
}

export function* lab4Progress(config) {
  const history = [];
  const tableHistory = [];
  for (const entry of lab4Epochs(config)) {
    const { epoch, mse, mismatches, weights, bias } = entry;
    history.push({ epoch, mse, mismatches, weights, bias });
    if (entry.includeInTable) tableHistory.push(history.at(-1));
    if (entry.stopReason) return { ...entry, epochs: epoch, history, tableHistory };
    yield epoch;
  }
}

export function trainLab4(config) {
  const run = lab4Progress(config);
  let progress;
  do { progress = run.next(); } while (!progress.done);
  return progress.value;
}

export function activationAt(snapshot, inputs) {
  const { sum, output } = forward(inputs, snapshot.weights, snapshot.bias);
  return { sum, output, slope: Sigmoid.derivativeFromOutput(output) };
}
