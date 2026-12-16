import { InputError, LOGICAL_FUNCTIONS, Neuron, enumerateBinaryInputs, parseFiniteNumber } from './domain.js';
import { buildExperiment, lab2Preset } from './experiment.js';

function readSettings({ functionId, inputCount, eta = .1, maxEpochs = 100 }) {
  let field = 'functionId';
  try {
    if (!['AND', 'OR'].includes(functionId)) throw new InputError('Для обучения выберите AND или OR.');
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
    return { functionId, inputCount, eta, maxEpochs };
  } catch (error) {
    if (error instanceof InputError) error.field = field;
    throw error;
  }
}

// With zero initialization every weight is an integer multiple of positive η.
// Scale only when reporting, preserving decimal values such as 3 × 0.1 = 0.3.
function decimalScale(eta) {
  const [mantissa, exponent = '0'] = String(eta).split('e');
  const [whole, fraction = ''] = mantissa.split('.');
  const digits = BigInt(whole + fraction);
  const power = Number(exponent) - fraction.length;
  return units => Number(`${BigInt(units) * digits}e${power}`);
}

export function trainLab3(config) {
  const settings = readSettings(config);
  const { functionId, inputCount, eta, maxEpochs } = settings;
  const scale = decimalScale(eta);
  const neuron = new Neuron({ weights: Array(inputCount).fill(0), threshold: 0 });
  const samples = enumerateBinaryInputs(inputCount).map((inputs, index) => ({
    index, inputs, expected: LOGICAL_FUNCTIONS[functionId].calculate(inputs),
  }));
  const snapshot = () => ({ bias: scale(neuron.bias), weights: neuron.weights.map(scale) });
  const history = [];
  const steps = [];
  let firstPerfectEpoch = null;
  let stopReason = 'limit';
  let rows;

  for (let epoch = 1; epoch <= maxEpochs; epoch++) {
    let errors = 0;
    for (const { index, inputs, expected } of samples) {
      const { sum, output } = neuron.calculate(inputs);
      const error = expected - output;
      errors += Math.abs(error);
      neuron.bias += error; // x₀ = 1
      inputs.forEach((bit, i) => { neuron.weights[i] += error * bit; });

      // Keep the first two passes for the worked example in Lab 3.
      if (epoch <= 2) {
        steps.push({ epoch, index, inputs, expected, sum: scale(sum), output, error,
          deltaBias: scale(error), deltaWeights: inputs.map(bit => scale(error * bit)), ...snapshot() });
      }
    }

    // Evaluate the entire sample with the same final weights for this epoch.
    rows = samples.map(sample => {
      const { sum, output } = neuron.calculate(sample.inputs);
      return { ...sample, sum: scale(sum), output, matches: output === sample.expected };
    });
    const mismatches = rows.filter(row => !row.matches).length;
    history.push({ epoch, errors, mismatches, ...snapshot() });
    if (mismatches === 0 && firstPerfectEpoch === null) firstPerfectEpoch = epoch;
    if (errors === 0) {
      stopReason = 'converged';
      break;
    }
  }

  const manual = buildExperiment({ functionId, inputCount, mode: 'lab2', ...lab2Preset(functionId, inputCount) });
  const comparison = rows.map(({ index, output }) => ({
    index, trained: output, manual: manual.rows[index].output, matches: output === manual.rows[index].output,
  }));
  return { settings, epochs: history.length, stopReason, firstPerfectEpoch, ...snapshot(),
    errors: history.at(-1).errors, mismatches: history.at(-1).mismatches, history, steps, rows, comparison };
}
