const fs = require('fs');
const path = require('path');

const out = process.argv[2] || path.join(__dirname, '..', '..', 'FA23-BCS-138.pdf');
const pages = [
  { title: 'CSC334  |  PDC Assignment 2', sub: 'FA23-BCS-138  •  Fall 2026  •  ZAIN ALI', lines: ['Food-101 classification with Kaggle multi-GPU training,', 'a Flask prediction API, Docker serving, and Jenkins retraining.', '', 'EVIDENCE STATUS', 'This is a report template. No Kaggle run, measured score,', 'deployment, or Jenkins build is claimed as completed.', '', 'PIPELINE ARCHITECTURE', 'GitHub batch push → webhook → Jenkins Freestyle → Kaggle T4 x2', 'Food-101 image IDs → train/evaluate → accuracy gate', 'Improved model → checkpoint dataset + Docker Hub → cloud VM', 'REST service: GET /accuracy  |  POST /predict'], slots: ['01 Architecture diagram', '02 Repository and required files'] },
  { title: 'Architecture', sub: 'Data flow and reproducibility', lines: ['Dataset: dansbecker/food-101 (images stay in Kaggle).', 'Seed: 955086399. Stratified split: 70% train, 20% test,', '10% reserved for instructor grading. No image files belong in Git.', '', 'Initial training uses ImageNet-pretrained ResNet-50 for 15 epochs.', 'Retraining uses the incoming batch plus up to 30,000 train IDs', 'for five epochs. Top-1 accuracy is measured only on test.txt.', '', 'The model API reads the same packaged model and metrics so', 'the reported version, accuracy, and prediction weights stay aligned.', '', 'Insert a genuine screenshot of your final system architecture.'], slots: ['03 Kaggle split and dataset inputs', '04 First training run and GPU count'] },
  { title: 'Jenkins', sub: 'Freestyle job and automatic retraining', lines: ['Configure GitHub SCM and “GitHub hook trigger for GITScm polling”.', 'Webhook: http://<jenkins-ip>:8080/github-webhook/', 'Use an Execute shell build step with scripts/jenkins-build.sh.', '', 'Store Kaggle JSON, Docker Hub token, VM host/user/SSH key,', 'and APP_URL as Jenkins credentials or masked environment values.', 'The script uploads only the changed batch, runs Kaggle, checks the', 'new accuracy against the live app, and deploys only an improvement.', '', 'Configure Jenkins anonymous read access only as required by the', 'course, on a dedicated server with no unrelated jobs or secrets.'], slots: ['05 Freestyle SCM and webhook trigger', '06 Execute shell build step'] },
  { title: 'Console log', sub: 'One complete Jenkins build', lines: ['A real test push must start a build without manual intervention.', 'The build must end with exactly one observed result:', '“model deployed” when measured accuracy improves, or', '“model rejected” when it does not.', '', 'Capture the complete console output. Redact tokens, private keys,', 'and credential values before placing screenshots in the report.', '', 'No Jenkins server or build log was available when this template', 'was generated. Insert your own genuine evidence in the slots.'], slots: ['07 Complete successful build console', '08 Accuracy gate and deployment/rejection result'] },
  { title: 'Dockerfile', sub: 'Containerized model serving', lines: ['Build only after Kaggle creates model.pt, classes.txt, and a', 'measured metrics.json. Publish public :latest and :build-N tags.', 'The VM serves port 8000 and restarts the container automatically.', '', 'GET /accuracy returns accuracy, model_version, trained_on_batch,', 'gpus, train_minutes, and student_id.', 'POST /predict accepts multipart field “image” and returns label', 'and confidence. Test against 200 images from test.txt.', '', 'Do not report placeholder metrics as measurements.'], slots: ['09 Dockerfile and Kaggle kernel metadata', '10 Live /accuracy and /predict responses'] },
  { title: 'Speedup', sub: 'Measured results only', lines: ['Record values from actual Kaggle logs after the full first run.', '', 'First full training (15–20 epochs): PENDING minutes', 'Retraining (five epochs + evaluation): PENDING minutes', 'Single-GPU epoch time: PENDING seconds', 'Two-GPU epoch time: PENDING seconds', 'Speedup = single-GPU epoch time / two-GPU epoch time', '', 'Evidence sources: Kaggle output and Jenkins console. The timing', 'values remain blank until measured in the student’s Kaggle account.', '', 'Final check: report ≤ 6 pages; replace all 10 evidence slots with', 'genuine screenshots; submit as FA23-BCS-138.pdf.'], slots: ['11 Single-GPU and two-GPU timing comparison', '12 Test-set evaluation and public Docker tags'] }
];

const esc = s => s.replace(/\\/g, '\\\\').replace(/\(/g, '\\(').replace(/\)/g, '\\)').replace(/[^\x20-\x7e]/g, '-');
const objects = [];
const add = s => (objects.push(Buffer.from(s, 'ascii')), objects.length);
const catalog = add('');
const pagesObj = add('');
const font = add('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>');
const kids = [];
for (let p = 0; p < pages.length; p++) {
  const page = pages[p];
  const ops = ['0.04 0.10 0.18 rg 0 0 595 842 re f', '0.10 0.78 0.68 rg 42 790 6 34 re f', 'BT /F1 23 Tf 60 802 Td (' + esc(page.title) + ') Tj ET', '0.68 0.80 0.87 rg', 'BT /F1 10 Tf 60 778 Td (' + esc(page.sub) + ') Tj ET', '0.82 0.88 0.92 rg'];
  let y = 740;
  for (const line of page.lines) {
    if (line === '') { y -= 10; continue; }
    ops.push('BT /F1 10 Tf 60 ' + y + ' Td (' + esc(line) + ') Tj ET');
    y -= 18;
  }
  y -= 8;
  for (const label of page.slots) {
    ops.push('0.14 0.21 0.30 rg 48 ' + (y - 56) + ' 499 50 re f');
    ops.push('0.10 0.78 0.68 RG 48 ' + (y - 56) + ' 499 50 re S');
    ops.push('0.88 0.93 0.96 rg BT /F1 10 Tf 60 ' + (y - 23) + ' Td (' + esc(label + '  |  PENDING - insert genuine screenshot') + ') Tj ET');
    y -= 66;
  }
  ops.push('0.50 0.65 0.75 rg BT /F1 9 Tf 520 28 Td (' + (p + 1) + ' / 6) Tj ET');
  const stream = ops.join('\n');
  const content = add('<< /Length ' + Buffer.byteLength(stream, 'ascii') + ' >>\nstream\n' + stream + '\nendstream');
  const pageObj = add('<< /Type /Page /Parent ' + pagesObj + ' 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 ' + font + ' 0 R >> >> /Contents ' + content + ' 0 R >>');
  kids.push(pageObj + ' 0 R');
}
objects[catalog - 1] = Buffer.from('<< /Type /Catalog /Pages ' + pagesObj + ' 0 R >>', 'ascii');
objects[pagesObj - 1] = Buffer.from('<< /Type /Pages /Kids [' + kids.join(' ') + '] /Count ' + kids.length + ' >>', 'ascii');
let pdf = Buffer.from('%PDF-1.4\n%FAKE\n', 'ascii');
const offsets = [0];
for (let i = 0; i < objects.length; i++) {
  offsets.push(pdf.length);
  pdf = Buffer.concat([pdf, Buffer.from((i + 1) + ' 0 obj\n', 'ascii'), objects[i], Buffer.from('\nendobj\n', 'ascii')]);
}
const xref = pdf.length;
let table = 'xref\n0 ' + (objects.length + 1) + '\n0000000000 65535 f \n';
for (let i = 1; i < offsets.length; i++) table += String(offsets[i]).padStart(10, '0') + ' 00000 n \n';
table += 'trailer\n<< /Size ' + (objects.length + 1) + ' /Root ' + catalog + ' 0 R >>\nstartxref\n' + xref + '\n%%EOF\n';
pdf = Buffer.concat([pdf, Buffer.from(table, 'ascii')]);
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, pdf);
console.log('Wrote six-page evidence template: ' + out);
