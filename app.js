const dataset = [
  { sleep_hours: 6, screen_time: 5, tasks_completed: 5, productivity_score: 60 },
  { sleep_hours: 8, screen_time: 2, tasks_completed: 9, productivity_score: 90 },
  { sleep_hours: 5, screen_time: 6, tasks_completed: 3, productivity_score: 40 },
  { sleep_hours: 7, screen_time: 3, tasks_completed: 7, productivity_score: 75 },
  { sleep_hours: 4, screen_time: 7, tasks_completed: 2, productivity_score: 30 },
  { sleep_hours: 7.5, screen_time: 2.5, tasks_completed: 8, productivity_score: 84 },
  { sleep_hours: 6.5, screen_time: 4, tasks_completed: 6, productivity_score: 68 },
  { sleep_hours: 5.5, screen_time: 6.5, tasks_completed: 4, productivity_score: 45 },
  { sleep_hours: 8.5, screen_time: 1.5, tasks_completed: 10, productivity_score: 95 },
  { sleep_hours: 4.5, screen_time: 8, tasks_completed: 1, productivity_score: 25 },
];

const features = ["sleep_hours", "screen_time", "tasks_completed"];
const target = "productivity_score";

const sleepInput = document.querySelector("#sleepHours");
const screenInput = document.querySelector("#screenTime");
const tasksInput = document.querySelector("#tasksCompleted");
const sleepNumber = document.querySelector("#sleepNumber");
const screenNumber = document.querySelector("#screenNumber");
const tasksNumber = document.querySelector("#tasksNumber");
const predictionValue = document.querySelector("#predictionValue");
const scoreBand = document.querySelector("#scoreBand");
const maeValue = document.querySelector("#maeValue");
const trainRows = document.querySelector("#trainRows");
const testRows = document.querySelector("#testRows");
const equationOutput = document.querySelector("#equationOutput");
const datasetBody = document.querySelector("#datasetBody");
const testBody = document.querySelector("#testBody");
const importanceList = document.querySelector("#importanceList");

function splitData(rows, testRatio = 0.3) {
  const splitIndex = Math.round(rows.length * (1 - testRatio));
  return {
    train: rows.slice(0, splitIndex),
    test: rows.slice(splitIndex),
  };
}

function getStats(rows) {
  return Object.fromEntries(
    features.map((feature) => {
      const values = rows.map((row) => row[feature]);
      const mean = average(values);
      const variance = average(values.map((value) => (value - mean) ** 2));
      return [feature, { mean, std: Math.sqrt(variance) || 1 }];
    }),
  );
}

function normalize(row, stats) {
  return features.map((feature) => (row[feature] - stats[feature].mean) / stats[feature].std);
}

function trainLinearRegression(rows, learningRate = 0.03, epochs = 2500) {
  const stats = getStats(rows);
  let weights = features.map(() => 0);
  let bias = 0;

  for (let epoch = 0; epoch < epochs; epoch += 1) {
    const gradients = features.map(() => 0);
    let biasGradient = 0;

    rows.forEach((row) => {
      const x = normalize(row, stats);
      const prediction = predictRaw(x, weights, bias);
      const error = prediction - row[target];
      x.forEach((value, index) => {
        gradients[index] += error * value;
      });
      biasGradient += error;
    });

    weights = weights.map((weight, index) => weight - learningRate * (gradients[index] / rows.length));
    bias -= learningRate * (biasGradient / rows.length);
  }

  return { weights, bias, stats };
}

function predictRaw(values, weights, bias) {
  return bias + values.reduce((sum, value, index) => sum + value * weights[index], 0);
}

function predictProductivity(model, input) {
  const normalized = normalize(input, model.stats);
  const prediction = predictRaw(normalized, model.weights, model.bias);
  return clamp(Number(prediction.toFixed(2)), 0, 100);
}

function average(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function meanAbsoluteError(rows, model) {
  return average(rows.map((row) => Math.abs(predictProductivity(model, row) - row[target])));
}

function renderDataset() {
  datasetBody.innerHTML = dataset
    .map(
      (row) => `
        <tr>
          <td>${row.sleep_hours}</td>
          <td>${row.screen_time}</td>
          <td>${row.tasks_completed}</td>
          <td>${row.productivity_score}</td>
        </tr>
      `,
    )
    .join("");
}

function renderTestResults(test, model) {
  testBody.innerHTML = test
    .map((row) => {
      const prediction = predictProductivity(model, row);
      const error = Math.abs(prediction - row[target]).toFixed(2);
      return `
        <tr>
          <td>${row[target]}</td>
          <td>${prediction}</td>
          <td>${error}</td>
        </tr>
      `;
    })
    .join("");
}

function renderImportance(model) {
  const maxImpact = Math.max(...model.weights.map((weight) => Math.abs(weight)));
  importanceList.innerHTML = features
    .map((feature, index) => {
      const weight = model.weights[index];
      const width = Math.max(8, Math.round((Math.abs(weight) / maxImpact) * 100));
      const direction = weight >= 0 ? "positive" : "negative";
      return `
        <div class="importance-row">
          <div class="importance-label">
            <span>${humanize(feature)}</span>
            <strong>${weight.toFixed(2)}</strong>
          </div>
          <div class="bar"><span class="${direction}" style="width:${width}%"></span></div>
        </div>
      `;
    })
    .join("");
}

function renderEquation(model) {
  const terms = features
    .map((feature, index) => `${model.weights[index].toFixed(2)} * normalized_${feature}`)
    .join(" + ");
  equationOutput.textContent = `productivity_score = ${terms} + ${model.bias.toFixed(2)}`;
}

function scoreLabel(score) {
  if (score >= 85) return "Excellent";
  if (score >= 70) return "Strong";
  if (score >= 50) return "Moderate";
  return "Low";
}

function humanize(value) {
  return value.replaceAll("_", " ").replace(/^./, (letter) => letter.toUpperCase());
}

function updatePrediction(model) {
  const input = {
    sleep_hours: Number(sleepInput.value),
    screen_time: Number(screenInput.value),
    tasks_completed: Number(tasksInput.value),
  };

  sleepNumber.value = input.sleep_hours;
  screenNumber.value = input.screen_time;
  tasksNumber.value = input.tasks_completed;

  const prediction = predictProductivity(model, input);
  predictionValue.textContent = Math.round(prediction);
  scoreBand.textContent = scoreLabel(prediction);
}

function syncNumberToSlider(numberInput, sliderInput, model) {
  const min = Number(numberInput.min);
  const max = Number(numberInput.max);
  const nextValue = clamp(Number(numberInput.value), min, max);
  numberInput.value = nextValue;
  sliderInput.value = nextValue;
  updatePrediction(model);
}

const { train, test } = splitData(dataset);
const model = trainLinearRegression(train);
const mae = meanAbsoluteError(test, model);

trainRows.textContent = train.length;
testRows.textContent = test.length;
maeValue.textContent = `MAE: ${mae.toFixed(2)}`;

renderDataset();
renderTestResults(test, model);
renderImportance(model);
renderEquation(model);
updatePrediction(model);

[sleepInput, screenInput, tasksInput].forEach((input) => {
  input.addEventListener("input", () => updatePrediction(model));
});

[
  [sleepNumber, sleepInput],
  [screenNumber, screenInput],
  [tasksNumber, tasksInput],
].forEach(([numberInput, sliderInput]) => {
  numberInput.addEventListener("input", () => syncNumberToSlider(numberInput, sliderInput, model));
});
