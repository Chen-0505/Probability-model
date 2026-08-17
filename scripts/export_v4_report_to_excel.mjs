import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const inputPath = process.argv[2] || "output/probability_backtest_v4_report.json";
const outputDir = process.argv[3] || "outputs/probability_model_v4";
const outputPath = `${outputDir}/probability_model_v4_report.xlsx`;

const report = JSON.parse(await fs.readFile(inputPath, "utf8"));

function pct(value) {
  return value === null || value === undefined ? null : value / 100;
}

function rate(value) {
  return value === null || value === undefined ? null : value;
}

function round(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(value)) return null;
  return Number(value.toFixed(digits));
}

function addRowsSheet(workbook, name, headers, rows, formats = {}) {
  const sheet = workbook.worksheets.add(name);
  sheet.showGridLines = false;
  const matrix = [headers, ...rows];
  sheet.getRangeByIndexes(0, 0, matrix.length, headers.length).values = matrix;
  const used = sheet.getRangeByIndexes(0, 0, matrix.length, headers.length);
  used.format.font.name = "Aptos";
  used.format.font.size = 10;
  const header = sheet.getRangeByIndexes(0, 0, 1, headers.length);
  header.format.fill.color = "#17365D";
  header.format.font.color = "#FFFFFF";
  header.format.font.bold = true;
  header.format.wrapText = true;
  header.format.borders = { preset: "outside", style: "thin", color: "#17365D" };
  if (rows.length > 0) {
    const body = sheet.getRangeByIndexes(1, 0, rows.length, headers.length);
    body.format.borders = { preset: "inside", style: "thin", color: "#E6EAF0" };
  }
  for (const [colName, format] of Object.entries(formats)) {
    const idx = headers.indexOf(colName);
    if (idx >= 0 && rows.length > 0) {
      sheet.getRangeByIndexes(1, idx, rows.length, 1).format.numberFormat = [[format]];
    }
  }
  sheet.freezePanes.freezeRows(1);
  used.format.autofitColumns();
  used.format.autofitRows();
  for (let col = 0; col < headers.length; col += 1) {
    const colRange = sheet.getRangeByIndexes(0, col, matrix.length, 1);
    if (colRange.format.columnWidth > 24) colRange.format.columnWidth = 24;
  }
  return sheet;
}

function addTitleBlock(workbook) {
  const sheet = workbook.worksheets.add("Cover");
  sheet.showGridLines = false;
  const definition = report.definition;
  const rows = [
    ["Probability Model V4 Report", null, null, null],
    ["Generated UTC", `'${report.as_of_utc}`, null, null],
    ["Source JSON", inputPath, null, null],
    ["Target Return", definition.target_return, null, null],
    ["Horizon Days", definition.horizon_days, null, null],
    ["Sample Step", definition.sample_step, null, null],
    ["Purge Days", definition.purge_days, null, null],
    ["Signal Threshold", definition.signal_threshold, null, null],
    ["Bootstrap Count", definition.bootstrap_count, null, null],
    ["Bootstrap Block Size", definition.bootstrap_block_size, null, null],
    [null, null, null, null],
    ["Model", "Label Mode", "Regime", "Pooled"],
    ...definition.models.map((model) => [
      model.name,
      model.label_mode,
      model.include_regime ? "Yes" : "No",
      model.pooled ? "Yes" : "No",
    ]),
    [null, null, null, null],
    ["Core Features", definition.core_features.join(", "), null, null],
    ["Regime Features", definition.regime_features.join(", "), null, null],
  ];
  sheet.getRangeByIndexes(0, 0, rows.length, 4).values = rows;
  sheet.getRange("A1:D1").merge();
  sheet.getRange("A1:D1").format.fill.color = "#17365D";
  sheet.getRange("A1:D1").format.font.color = "#FFFFFF";
  sheet.getRange("A1:D1").format.font.bold = true;
  sheet.getRange("A1:D1").format.font.size = 16;
  sheet.getRange("A12:D12").format.fill.color = "#D9EAF7";
  sheet.getRange("A12:D12").format.font.bold = true;
  sheet.getRange("A1:D20").format.font.name = "Aptos";
  sheet.getRange("B4:B4").format.numberFormat = [["0.0%"]];
  sheet.getRange("B8:B8").format.numberFormat = [["0.0%"]];
  sheet.getRange("A1:D20").format.autofitColumns();
  sheet.getRange("B17:B18").format.wrapText = true;
  sheet.getRange("B17:B18").format.columnWidth = 60;
  return sheet;
}

function allScopes() {
  return Object.keys(report.comparison);
}

function metricsFor(result, scope) {
  return scope === "POOLED" ? result.summary : result.by_ticker[scope];
}

const workbook = Workbook.create();
addTitleBlock(workbook);

const comparisonHeaders = [
  "Scope",
  "Model",
  "AUC",
  "AUC CI Lower",
  "AUC CI Upper",
  "Brier",
  "Q5-Q1 Return Spread",
  "Sharpe",
  "Max Drawdown",
  "Trades",
  "Predictions",
  "Signals",
  "Signal Rate",
];
const comparisonRows = [];
for (const scope of allScopes()) {
  for (const row of report.comparison[scope]) {
    comparisonRows.push([
      scope,
      row.model,
      row.auc,
      row.auc_95_ci?.[0] ?? null,
      row.auc_95_ci?.[1] ?? null,
      row.brier,
      pct(row.q5_q1_return_spread_pct),
      row.sharpe,
      pct(row.max_drawdown_pct),
      row.trades,
      row.predictions,
      row.signals,
      row.predictions ? row.signals / row.predictions : null,
    ]);
  }
}
addRowsSheet(workbook, "Comparison", comparisonHeaders, comparisonRows, {
  AUC: "0.0000",
  "AUC CI Lower": "0.0000",
  "AUC CI Upper": "0.0000",
  Brier: "0.0000",
  "Q5-Q1 Return Spread": "0.0%",
  Sharpe: "0.00",
  "Max Drawdown": "0.0%;[Red](0.0%)",
  "Signal Rate": "0.0%",
});

const tradeHeaders = [
  "Scope",
  "Model",
  "Prediction Count",
  "Signal Count",
  "Signal Rate",
  "Actual Trade Count",
  "Trade Hit Rate",
  "Avg Trade Return",
  "Median Trade Return",
  "Total Return",
  "Annualized Return",
  "Sharpe Ratio",
  "Max Drawdown",
  "Win/Loss Ratio",
];
const tradeRows = [];
for (const result of report.results) {
  for (const scope of allScopes()) {
    const metrics = metricsFor(result, scope);
    const trade = metrics.trade_backtest;
    tradeRows.push([
      scope,
      result.model,
      trade.prediction_count,
      trade.signal_count,
      trade.prediction_count ? trade.signal_count / trade.prediction_count : null,
      trade.actual_trade_count,
      rate(trade.trade_hit_rate),
      pct(trade.avg_trade_return_pct),
      pct(trade.median_trade_return_pct),
      pct(trade.total_return_pct),
      pct(trade.annualized_return_pct),
      trade.sharpe_ratio,
      pct(trade.max_drawdown_pct),
      trade.win_loss_ratio,
    ]);
  }
}
addRowsSheet(workbook, "Trade Metrics", tradeHeaders, tradeRows, {
  "Signal Rate": "0.0%",
  "Trade Hit Rate": "0.0%",
  "Avg Trade Return": "0.0%",
  "Median Trade Return": "0.0%",
  "Total Return": "0.0%",
  "Annualized Return": "0.0%",
  "Sharpe Ratio": "0.00",
  "Max Drawdown": "0.0%;[Red](0.0%)",
  "Win/Loss Ratio": "0.00",
});

const calibrationHeaders = [
  "Scope",
  "Model",
  "Probability Bin",
  "Sample Count",
  "Mean Probability",
  "Actual Hit Rate",
  "Mean Forward Return",
  "Median Forward Return",
];
const calibrationRows = [];
for (const result of report.results) {
  for (const scope of allScopes()) {
    for (const item of metricsFor(result, scope).calibration) {
      calibrationRows.push([
        scope,
        result.model,
        item.bucket,
        item.sample_count,
        item.mean_probability,
        item.actual_hit_rate,
        pct(item.mean_forward_return_pct),
        pct(item.median_forward_return_pct),
      ]);
    }
  }
}
addRowsSheet(workbook, "Calibration", calibrationHeaders, calibrationRows, {
  "Mean Probability": "0.0%",
  "Actual Hit Rate": "0.0%",
  "Mean Forward Return": "0.0%",
  "Median Forward Return": "0.0%",
});

const bucketHeaders = [
  "Scope",
  "Model",
  "Quintile",
  "Sample Count",
  "Mean Probability",
  "Actual Hit Rate",
  "Mean Forward Return",
  "Median Forward Return",
];
const bucketRows = [];
for (const result of report.results) {
  for (const scope of allScopes()) {
    for (const item of metricsFor(result, scope).probability_buckets) {
      bucketRows.push([
        scope,
        result.model,
        item.bucket,
        item.sample_count,
        item.mean_probability,
        item.actual_hit_rate,
        pct(item.mean_forward_return_pct),
        pct(item.median_forward_return_pct),
      ]);
    }
  }
}
addRowsSheet(workbook, "Probability Buckets", bucketHeaders, bucketRows, {
  "Mean Probability": "0.0%",
  "Actual Hit Rate": "0.0%",
  "Mean Forward Return": "0.0%",
  "Median Forward Return": "0.0%",
});

const yearHeaders = [
  "Scope",
  "Model",
  "Year",
  "Sample Count",
  "AUC",
  "Brier",
  "Hit Rate",
  "Avg Forward Return",
  "Trade Count",
];
const yearRows = [];
for (const result of report.results) {
  for (const scope of allScopes()) {
    for (const item of metricsFor(result, scope).year_stability) {
      yearRows.push([
        scope,
        result.model,
        item.group,
        item.sample_count,
        item.auc,
        item.brier,
        item.hit_rate,
        pct(item.avg_forward_return_pct),
        item.trade_count,
      ]);
    }
  }
}
addRowsSheet(workbook, "Year Stability", yearHeaders, yearRows, {
  AUC: "0.0000",
  Brier: "0.0000",
  "Hit Rate": "0.0%",
  "Avg Forward Return": "0.0%",
});

const regimeHeaders = [
  "Scope",
  "Model",
  "Regime",
  "Sample Count",
  "AUC",
  "Brier",
  "Hit Rate",
  "Avg Forward Return",
  "Trade Count",
];
const regimeRows = [];
for (const result of report.results) {
  for (const scope of allScopes()) {
    for (const item of metricsFor(result, scope).regime_stability) {
      regimeRows.push([
        scope,
        result.model,
        item.group,
        item.sample_count,
        item.auc,
        item.brier,
        item.hit_rate,
        pct(item.avg_forward_return_pct),
        item.trade_count,
      ]);
    }
  }
}
addRowsSheet(workbook, "Regime Stability", regimeHeaders, regimeRows, {
  AUC: "0.0000",
  Brier: "0.0000",
  "Hit Rate": "0.0%",
  "Avg Forward Return": "0.0%",
});

const coeffHeaders = [
  "Scope",
  "Model",
  "Feature",
  "Fold Count",
  "Mean Coefficient",
  "Median Coefficient",
  "Std Coefficient",
  "Positive Ratio",
  "Negative Ratio",
];
const coeffRows = [];
for (const result of report.results) {
  for (const scope of allScopes()) {
    for (const item of metricsFor(result, scope).coefficient_stability) {
      coeffRows.push([
        scope,
        result.model,
        item.feature,
        item.fold_count,
        item.mean_coefficient,
        item.median_coefficient,
        item.std_coefficient,
        item.positive_ratio,
        item.negative_ratio,
      ]);
    }
  }
}
addRowsSheet(workbook, "Coeff Stability", coeffHeaders, coeffRows, {
  "Mean Coefficient": "0.0000",
  "Median Coefficient": "0.0000",
  "Std Coefficient": "0.0000",
  "Positive Ratio": "0.0%",
  "Negative Ratio": "0.0%",
});

const featureRows = [
  ...report.definition.core_features.map((feature, idx) => ["Core", idx + 1, feature]),
  ...report.definition.regime_features.map((feature, idx) => ["Regime", idx + 1, feature]),
];
addRowsSheet(
  workbook,
  "Feature Definitions",
  ["Feature Set", "Order", "Feature"],
  featureRows,
);

const checksRows = [
  ["Check", "Status", "Notes"],
  ["Source JSON loaded", "OK", inputPath],
  ["Models exported", report.results.length === report.definition.models.length ? "OK" : "Review", `${report.results.length} result blocks`],
  ["Comparison sections", Object.keys(report.comparison).length >= 5 ? "OK" : "Review", Object.keys(report.comparison).join(", ")],
  ["Sheets include nested diagnostics", "OK", "Calibration, buckets, year, regime, coefficient stability"],
];
const checks = workbook.worksheets.add("Checks");
checks.showGridLines = false;
checks.getRangeByIndexes(0, 0, checksRows.length, 3).values = checksRows;
checks.getRange("A1:C1").format.fill.color = "#17365D";
checks.getRange("A1:C1").format.font.color = "#FFFFFF";
checks.getRange("A1:C1").format.font.bold = true;
checks.getRange("A1:C5").format.autofitColumns();

await fs.mkdir(outputDir, { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);

const inspect = await workbook.inspect({
  kind: "sheet,table",
  maxChars: 5000,
  tableMaxRows: 4,
  tableMaxCols: 8,
});
console.log(inspect.ndjson);

const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "formula error scan",
});
console.log(errors.ndjson);

for (const sheetName of [
  "Cover",
  "Comparison",
  "Trade Metrics",
  "Calibration",
  "Probability Buckets",
  "Year Stability",
  "Regime Stability",
  "Coeff Stability",
  "Feature Definitions",
  "Checks",
]) {
  const blob = await workbook.render({ sheetName, autoCrop: "all", scale: 1, format: "png" });
  const bytes = new Uint8Array(await blob.arrayBuffer());
  await fs.writeFile(`${outputDir}/preview_${sheetName.replaceAll(" ", "_")}.png`, bytes);
}

console.log(`WROTE ${outputPath}`);
