import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = "E:/GYS/GenDataCode/Meta7Standalone";
const outDir = `${root}/outputs/consolidated/current_results_20260914`;
const data = JSON.parse(await fs.readFile(`${outDir}/consolidated.json`, "utf8"));
const wb = Workbook.create();
const font = "Arial";
const header = { fill: "#1F4E78", font: { name: font, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", verticalAlignment: "center" };
const title = { font: { name: font, bold: true, size: 16, color: "#1F1F1F" } };

const groups = new Map();
for (const row of data.rows) {
  const k = `${row.dataset}\0${row.downstream_model}`;
  if (!groups.has(k)) groups.set(k, []);
  groups.get(k).push(row);
}

const summary = wb.worksheets.add("汇总");
summary.showGridLines = false;
summary.getRange("A2").values = [["当前可用生成数据下游评估汇总"]];
summary.getRange("A2").format = title;
summary.getRange("A3").values = [[`整理时间：${data.generated_at}。同一数据集、模型和方法使用最新高优先级结果。`]];
summary.getRange("A3").format = { font: { name: font, italic: true, color: "#595959" } };
summary.getRange("A5:J5").values = [["数据集", "下游模型", "结果数", "有效数", "最低 MAE 方法", "最低 MAE", "Ours MAE", "RealOnly MAE", "Ours-RealOnly", "当前来源"]];
summary.getRange("A5:J5").format = header;
const summaryRows = [];
for (const [k, rows] of [...groups].sort()) {
  const [dataset, model] = k.split("\0");
  const ok = rows.filter(r => r.status === "OK" && typeof r.test_mae === "number");
  const best = ok.length ? ok.reduce((a, b) => a.test_mae <= b.test_mae ? a : b) : null;
  const ours = ok.find(r => r.generation_method === "Ours");
  const real = ok.find(r => r.generation_method === "RealOnly");
  const sources = [...new Set(ok.map(r => r.source_group))].join(", ");
  summaryRows.push([dataset, model, rows.length, ok.length, best?.generation_method ?? "", best?.test_mae ?? null,
    ours?.test_mae ?? null, real?.test_mae ?? null, ours && real ? ours.test_mae - real.test_mae : null, sources]);
}
summary.getRange("A6").write(summaryRows);
const summaryEnd = 5 + summaryRows.length;
summary.getRange(`C6:D${summaryEnd}`).format.numberFormat = "0";
summary.getRange(`F6:I${summaryEnd}`).format.numberFormat = "0.0000";
summary.getRange(`I6:I${summaryEnd}`).conditionalFormats.add("colorScale", { colors: ["#C6EFCE", "#FFEB9C", "#FFC7CE"], thresholds: ["min", { type: "percentile", value: 50 }, "max"] });
summary.getRange(`A5:J${summaryEnd}`).format.font = { name: font, size: 10 };
for (const col of ["A", "E", "J"]) summary.getRange(`${col}1:${col}${summaryEnd}`).format.columnWidth = col === "J" ? 42 : 22;
for (const col of ["B", "C", "D", "F", "G", "H", "I"]) summary.getRange(`${col}1:${col}${summaryEnd}`).format.columnWidth = 15;
summary.getRange(`J6:J${summaryEnd}`).format.wrapText = true;
summary.freezePanes.freezeRows(5);
summary.tables.add(`A5:J${summaryEnd}`, true, "SummaryTable").style = "TableStyleMedium2";

const detail = wb.worksheets.add("合并结果");
detail.showGridLines = false;
const detailHeaders = ["数据集", "下游模型", "生成方法", "状态", "随机种子", "真实样本数", "生成样本数", "序列长度", "预测长度", "训练损失", "测试 MAE", "测试 RMSE", "测试 MAPE", "算法版本", "来源组", "来源文件", "错误"];
detail.getRange("A1:Q1").values = [detailHeaders];
detail.getRange("A1:Q1").format = header;
const detailRows = data.rows.map(r => [r.dataset, r.downstream_model, r.generation_method, r.status, r.seed, r.n_real, r.n_gen, r.seq_len, r.pred_len, r.train_loss, r.test_mae, r.test_rmse, r.test_mape, r.algorithm_version, r.source_group, r.source_file, r.error]);
detail.getRange("A2").write(detailRows);
const detailEnd = detailRows.length + 1;
detail.getRange(`E2:I${detailEnd}`).format.numberFormat = "0";
detail.getRange(`J2:M${detailEnd}`).format.numberFormat = "0.000000";
detail.getRange(`A1:Q${detailEnd}`).format.font = { name: font, size: 9 };
for (const col of ["A", "B", "C", "N", "O"]) detail.getRange(`${col}1:${col}${detailEnd}`).format.columnWidth = 18;
detail.getRange(`D1:M${detailEnd}`).format.columnWidth = 12;
detail.getRange(`P1:P${detailEnd}`).format.columnWidth = 70;
detail.getRange(`Q1:Q${detailEnd}`).format.columnWidth = 42;
detail.getRange(`P2:Q${detailEnd}`).format.wrapText = true;
detail.freezePanes.freezeRows(1);
detail.freezePanes.freezeColumns(3);
detail.tables.add(`A1:Q${detailEnd}`, true, "MergedResultsTable").style = "TableStyleMedium2";

const sweep = wb.worksheets.add("轮次扫描");
sweep.showGridLines = false;
sweep.getRange("A2").values = [["Italian LSTM 生成轮次扫描"]];
sweep.getRange("A2").format = title;
sweep.getRange("A4:F4").values = [["生成轮次", "训练损失", "测试 MAE", "测试 RMSE", "测试 MAPE", "来源文件"]];
sweep.getRange("A4:F4").format = header;
const sweepRows = data.epoch_sweep.map(r => [r.generation_epoch, r.train_loss, r.test_mae, r.test_rmse, r.test_mape, r.generated_file]);
if (sweepRows.length) sweep.getRange("A5").write(sweepRows);
const sweepEnd = 4 + sweepRows.length;
sweep.getRange(`A5:A${sweepEnd}`).format.numberFormat = "0";
sweep.getRange(`B5:E${sweepEnd}`).format.numberFormat = "0.000000";
sweep.getRange(`A4:F${sweepEnd}`).format.font = { name: font, size: 10 };
sweep.getRange(`A1:E${sweepEnd}`).format.columnWidth = 16;
sweep.getRange(`F1:F${sweepEnd}`).format.columnWidth = 80;
if (sweepRows.length) sweep.tables.add(`A4:F${sweepEnd}`, true, "EpochSweepTable").style = "TableStyleMedium2";

const sources = wb.worksheets.add("来源文件");
sources.showGridLines = false;
sources.getRange("A1:F1").values = [["原始文件", "本地副本", "存在", "大小（字节）", "SHA-256", "说明"]];
sources.getRange("A1:F1").format = header;
const sourceRows = data.copied_files.map(r => [r.source_file, r.local_copy, r.exists, r.size, r.sha256, "已复制，原文件未移动"]);
sources.getRange("A2").write(sourceRows);
const sourceEnd = sourceRows.length + 1;
sources.getRange(`D2:D${sourceEnd}`).format.numberFormat = "#,##0";
sources.getRange(`A1:F${sourceEnd}`).format.font = { name: font, size: 9 };
sources.getRange(`A1:B${sourceEnd}`).format.columnWidth = 75;
sources.getRange(`C1:D${sourceEnd}`).format.columnWidth = 14;
sources.getRange(`E1:E${sourceEnd}`).format.columnWidth = 66;
sources.getRange(`F1:F${sourceEnd}`).format.columnWidth = 22;
sources.freezePanes.freezeRows(1);
sources.tables.add(`A1:F${sourceEnd}`, true, "SourceFilesTable").style = "TableStyleMedium2";

wb.recalculate();
console.log((await wb.inspect({ kind: "table", range: "汇总!A1:J20", include: "values,formulas", tableMaxRows: 20, tableMaxCols: 10 })).ndjson);
console.log((await wb.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!", options: { useRegex: true, maxResults: 300 }, summary: "final formula error scan" })).ndjson);
const output = await SpreadsheetFile.exportXlsx(wb);
await output.save(`${outDir}/当前可用结果统一汇总.xlsx`);
const preview = await wb.render({ sheetName: "汇总", range: "A1:J20", scale: 1, format: "png" });
await fs.writeFile(`${outDir}/preview.png`, new Uint8Array(await preview.arrayBuffer()));
