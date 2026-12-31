import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const defaultSource = path.resolve(rootDir, '..', 'cs408-lab');
const sourceDir = process.argv[2] ? path.resolve(process.argv[2]) : defaultSource;
const outFile = path.join(rootDir, 'data', 'corpus.json');

function loadVars(files, varNames) {
  const sandbox = {};
  vm.createContext(sandbox);
  for (const rel of files) {
    const full = path.join(sourceDir, rel);
    const code = fs.readFileSync(full, 'utf8');
    // Convert top-level const/let to var so vm exposes them on sandbox.
    const normalized = code.replace(/^(?:const|let)\s+/gm, 'var ');
    vm.runInContext(normalized, sandbox, { filename: rel });
  }
  const result = {};
  for (const name of varNames) {
    result[name] = sandbox[name];
  }
  return result;
}

const { subjects, chapters } = loadVars(['guide.js'], ['subjects', 'chapters']);
const {
  EXAM_DS,
  EXAM_ARCH,
  EXAM_OS,
  EXAM_NET,
  PROMPTS_DS,
  PROMPTS_ARCH,
  PROMPTS_OS,
  PROMPTS_NET,
  EXAM_RUNS,
} = loadVars(
  [
    'exams/ds.js',
    'exams/arch.js',
    'exams/os.js',
    'exams/net.js',
    'exams/prompts-ds.js',
    'exams/prompts-arch.js',
    'exams/prompts-os.js',
    'exams/prompts-net.js',
    'exams/runs.js',
  ],
  [
    'EXAM_DS',
    'EXAM_ARCH',
    'EXAM_OS',
    'EXAM_NET',
    'PROMPTS_DS',
    'PROMPTS_ARCH',
    'PROMPTS_OS',
    'PROMPTS_NET',
    'EXAM_RUNS',
  ],
);

const chapterMeta = chapters.map((ch, idx) => ({
  index: idx + 1,
  subject_index: ch.subject,
  subject: subjects[ch.subject],
  name: ch.name,
}));

const docs = [];

// 1) Revision notes (chapters[i].notes)
chapters.forEach((ch, idx) => {
  const subj = subjects[ch.subject];
  const chapNo = idx + 1;
  ch.notes.forEach((raw, noteIdx) => {
    const [head, body] = raw.includes('｜') ? raw.split('｜', 2) : [ch.name, raw];
    docs.push({
      id: `note:${chapNo}-${noteIdx + 1}`,
      kind: 'note',
      subject: subj,
      chapter: ch.name,
      chapter_no: chapNo,
      year: null,
      number: null,
      title: `${subj} · ${ch.name} · ${head.trim()}`,
      topic: head.trim(),
      prompt: '',
      body: `${head.trim()}：${body.trim()}`,
      steps: [],
      lab_id: '',
      lab_url: `https://oxwwxo.github.io/cs408-lab/#map`,
      run_params: null,
    });
  });
});

// 2) Exams (470 total across 4 subjects)
const examGroups = [
  ['数据结构', EXAM_DS, PROMPTS_DS],
  ['计算机组成原理', EXAM_ARCH, PROMPTS_ARCH],
  ['操作系统', EXAM_OS, PROMPTS_OS],
  ['计算机网络', EXAM_NET, PROMPTS_NET],
];

for (const [subj, examMap, promptMap] of examGroups) {
  for (const [examKey, entry] of Object.entries(examMap)) {
    const [chapNo, labId, topic, ...steps] = entry;
    const [yearStr, numStr] = examKey.split('-');
    const year = Number(yearStr);
    const number = Number(numStr);
    const chapInfo = chapterMeta[chapNo - 1] || { name: '' };
    const prompt = promptMap[examKey] || '';
    const runParams = Object.prototype.hasOwnProperty.call(EXAM_RUNS, examKey)
      ? EXAM_RUNS[examKey]
      : null;
    docs.push({
      id: `exam:${examKey}`,
      kind: 'exam',
      subject: subj,
      chapter: chapInfo.name,
      chapter_no: chapNo,
      year,
      number,
      title: `${year} 年第 ${number} 题 · ${topic}`,
      topic,
      prompt,
      body: [topic, prompt, ...steps].filter(Boolean).join('\n'),
      steps,
      lab_id: labId || '',
      lab_url: `https://oxwwxo.github.io/cs408-lab/#exam/${year}/${number}`,
      run_params: runParams,
    });
  }
}

docs.sort((a, b) => a.id.localeCompare(b.id));

fs.mkdirSync(path.dirname(outFile), { recursive: true });
const payload = {
  schema: 1,
  source: 'https://github.com/OXWWXO/cs408-lab',
  counts: {
    total: docs.length,
    exams: docs.filter((d) => d.kind === 'exam').length,
    notes: docs.filter((d) => d.kind === 'note').length,
    runnable_exams: docs.filter((d) => d.run_params !== null).length,
  },
  documents: docs,
};
fs.writeFileSync(outFile, JSON.stringify(payload, null, 2), 'utf8');
console.log('Exported:', outFile, payload.counts);
