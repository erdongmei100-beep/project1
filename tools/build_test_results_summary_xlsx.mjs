import fs from "node:fs/promises";
import path from "node:path";

import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const PROJECT_ROOT = "C:\\Users\\20444\\Desktop\\myproject\\project1";
const OUTPUTS_DIR = path.join(PROJECT_ROOT, "data", "outputs");
const OUTPUT_XLSX = path.join(PROJECT_ROOT, "docs", "测试结果统计_20260420.xlsx");

function parseVideoName(name) {
  const match = /^(\d{3})([01])(\d{2})(\d)\.mp4$/i.exec(name);
  if (!match) {
    return null;
  }
  const [, clipId, sampleFlag, markedEvents, difficultyCode] = match;
  return {
    clipId,
    videoName: `${clipId}${sampleFlag}${markedEvents}${difficultyCode}`,
    isHard: sampleFlag === "1",
    markedEvents: Number.parseInt(markedEvents, 10),
  };
}

async function countCsvRows(csvPath) {
  try {
    const text = await fs.readFile(csvPath, "utf8");
    const lines = text
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => line.length > 0);
    if (lines.length <= 1) {
      return 0;
    }
    return lines.length - 1;
  } catch {
    return 0;
  }
}

function toCsvCell(value) {
  const text = String(value ?? "");
  if (/[",\r\n]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

async function collectRows() {
  const entries = await fs.readdir(OUTPUTS_DIR, { withFileTypes: true });
  const rows = [];

  for (const entry of entries) {
    if (!entry.isDirectory()) {
      continue;
    }
    if (!/^\d{7}$/.test(entry.name)) {
      continue;
    }

    const parsed = parseVideoName(`${entry.name}.mp4`);
    if (!parsed) {
      continue;
    }

    const csvPath = path.join(OUTPUTS_DIR, entry.name, `${entry.name}.csv`);
    const testedEvents = await countCsvRows(csvPath);
    rows.push({
      视频名字: parsed.videoName,
      是否困难样本: parsed.isHard ? "是" : "否",
      标定事件数: parsed.markedEvents,
      测试事件数: testedEvents,
    });
  }

  rows.sort((a, b) => a.视频名字.localeCompare(b.视频名字, "zh-CN"));
  return rows;
}

async function buildWorkbook() {
  const rows = await collectRows();
  const totalVideos = rows.length;
  const hardVideos = rows.filter((row) => row.是否困难样本 === "是").length;
  const normalVideos = totalVideos - hardVideos;
  const markedTotal = rows.reduce((sum, row) => sum + row.标定事件数, 0);
  const testedTotal = rows.reduce((sum, row) => sum + row.测试事件数, 0);

  const header = ["视频名字", "是否困难样本", "标定事件数", "测试事件数"];
  const dataRows = rows.map((row) => [
    row.视频名字,
    row.是否困难样本,
    row.标定事件数,
    row.测试事件数,
  ]);
  dataRows.push([
    "合计",
    `总视频${totalVideos}段（困难${hardVideos} / 正常${normalVideos}）`,
    markedTotal,
    testedTotal,
  ]);

  const csvText = [header, ...dataRows]
    .map((row) => row.map(toCsvCell).join(","))
    .join("\n");

  const workbook = await Workbook.fromCSV(csvText, { sheetName: "测试结果统计" });

  const tableInspect = await workbook.inspect({
    kind: "table",
    range: "测试结果统计!A1:D25",
    include: "values",
    tableMaxRows: 25,
    tableMaxCols: 4,
  });
  console.log(tableInspect.ndjson);

  await workbook.render({ sheetName: "测试结果统计", range: "A1:D25", scale: 1.5 });

  await fs.mkdir(path.dirname(OUTPUT_XLSX), { recursive: true });
  const output = await SpreadsheetFile.exportXlsx(workbook);
  await output.save(OUTPUT_XLSX);

  console.log(JSON.stringify({ output: OUTPUT_XLSX, totalVideos, markedTotal, testedTotal }));
}

await buildWorkbook();
