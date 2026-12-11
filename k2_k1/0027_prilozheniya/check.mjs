#!/usr/bin/env node
// Проверки для GATES.md: работы существуют, числа прослеживаются до источника, таблицы связаны между собой.
// Запуск: node check.mjs refs|coverage|numbers|tables|region|selftest|snap|probe <ID…>|fetch <Ключ> <url[,url2]>|fetch-list <файл>
// Файл с таблицами ищется рядом со скриптом и уровнем выше; снимки источников лежат в папке evidence рядом со скриптом.
import { readFileSync, readdirSync, existsSync, writeFileSync, mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const EVID = join(HERE, 'evidence');
const MUST = ['Ф', 'П', 'К', 'Ж', 'Д', 'С', 'О', 'Р'];      // темы, по которым нужен охват 2024–2026
const TOPICS = [...MUST, 'М', 'Б'];
const PROTO = ['НИ', 'СИ', 'НЖ', '?', '—'];
const LEVELS = ['текст', 'аннотация', 'метаданные'];
const UA = { 'User-Agent': 'ref-check/1.0 (literature verification script)' };
const sleep = ms => new Promise(r => setTimeout(r, ms));
class Bad extends Error {}
const bad = m => { throw new Bad(m); };

function deliverable() {
  for (const dir of [HERE, join(HERE, '..')]) {
    const f = readdirSync(dir).filter(n => /^(Задачи_и_новизна_Т1034|Zadachi_i_novizna_T1034)_v[\d.]+_.*\.md$/.test(n)).sort().pop();
    if (f) return readFileSync(join(dir, f), 'utf8');
  }
  bad('нет файла Задачи_и_новизна_Т1034_v*.md (или Zadachi_i_novizna_T1034_v*.md)');
}
function table(md, tag) {
  const i = md.indexOf('<!-- ' + tag + ' -->');
  if (i < 0) bad('нет метки таблицы ' + tag);
  const rows = [];
  for (const line of md.slice(i).split('\n').slice(1)) {
    const t = line.trim();
    if (!t.startsWith('|')) { if (rows.length) break; continue; }
    rows.push(t.replace(/^\||\|$/g, '').split('|').map(c => c.trim()));
  }
  if (rows.length < 3) bad(tag + ': таблица пуста');
  const [head, , ...body] = rows;
  return body.map(r => {
    if (r.length !== head.length) bad(tag + ': в строке «' + r[0] + '» ' + r.length + ' ячеек вместо ' + head.length);
    return Object.fromEntries(head.map((h, k) => [h, r[k]]));
  });
}
const toks = s => s.toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/[^a-z0-9а-яё]+/g, ' ').trim().split(' ').filter(Boolean);
const sim = (a, b) => { const A = new Set(toks(a)), B = new Set(toks(b)); let n = 0; for (const x of A) if (B.has(x)) n++; return n / Math.max(1, A.size + B.size - n); };
const xml = s => s.replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;|&apos;/g, "'").replace(/\s+/g, ' ').trim();
async function get(url, accept) {
  const slow = url.includes('arxiv.org/api');          // arXiv при частых запросах отвечает «Rate exceeded»: ждём дольше
  for (let k = 0; k < (slow ? 9 : 4); k++) {
    try {
      const r = await fetch(url, { headers: { ...UA, ...(accept ? { Accept: accept } : {}) }, redirect: 'follow', signal: AbortSignal.timeout(40000) });
      if (r.status === 404) return null;
      if (r.ok) return r;
    } catch { /* повтор */ }
    await sleep((slow ? 15000 : 3000) * (k + 1));
  }
  bad('нет ответа от ' + url.slice(0, 120));
}
async function arxivMeta(ids) {            // один запрос на все идентификаторы
  const out = {};
  for (let i = 0; i < ids.length; i += 40) {
    const part = ids.slice(i, i + 40);
    const r = await get('https://export.arxiv.org/api/query?max_results=' + part.length + '&id_list=' + part.join(','));
    const body = r ? await r.text() : '';
    for (const e of body.split('<entry>').slice(1)) {
      const id = (e.match(/<id>https?:\/\/arxiv\.org\/abs\/([^<v]+)(v\d+)?<\/id>/) || [])[1];
      const title = xml((e.match(/<title>([\s\S]*?)<\/title>/) || [, ''])[1]);
      if (!id || !title || title === 'Error') continue;
      out[id] = { title, year: +(e.match(/<published>(\d{4})/) || [])[1], authors: [...e.matchAll(/<name>([^<]+)<\/name>/g)].map(m => m[1]), abstract: xml((e.match(/<summary>([\s\S]*?)<\/summary>/) || [, ''])[1]), via: 'arXiv' };
    }
    if (i + 40 < ids.length) await sleep(3100);
  }
  return out;
}
async function openalex(doi, key = 'doi:' + doi) {   // агрегатор: запасной источник, когда регистратор не отдаёт запись или аннотацию; по номеру W… — для работ без DOI
  const r = await get('https://api.openalex.org/works/' + key + '?select=title,publication_year,authorships,abstract_inverted_index');
  if (!r) return null;
  const w = await r.json(), words = [];
  for (const [t, ps] of Object.entries(w.abstract_inverted_index || {})) for (const p of ps) words[p] = t;
  return { title: xml(w.title || ''), year: w.publication_year, authors: (w.authorships || []).map(a => a.author.display_name), abstract: words.join(' '), via: 'OpenAlex' };
}
async function doiMeta(doi) {
  let m = null, r = await get('https://api.crossref.org/works/' + encodeURIComponent(doi));
  if (r) {
    const c = (await r.json()).message;
    const y = (c.issued?.['date-parts']?.[0]?.[0]) || (c.published?.['date-parts']?.[0]?.[0]);
    m = { title: xml((c.title || [''])[0].replace(/<[^>]+>/g, '')), year: y, authors: (c.author || []).map(a => (a.given || '') + ' ' + (a.family || a.name || '')), abstract: xml((c.abstract || '').replace(/<[^>]+>/g, ' ')), via: 'Crossref' };
  } else if ((r = await get('https://api.datacite.org/dois/' + encodeURIComponent(doi)))) {
    const a = (await r.json()).data.attributes;
    m = { title: xml(a.titles?.[0]?.title || ''), year: a.publicationYear, authors: (a.creators || []).map(c => c.name || ''), abstract: xml((a.descriptions || []).map(d => d.description).join(' ').replace(/<[^>]+>/g, ' ')), via: 'DataCite' };
  }
  if (!m || !m.abstract) { const o = await openalex(doi); if (o) m = m ? { ...m, abstract: o.abstract } : { ...o, via: 'OpenAlex' }; }
  return m;
}
async function aclMeta(id) {
  const r = await get('https://aclanthology.org/' + id + '.bib');
  if (!r) return null;
  const b = await r.text();
  const f = k => xml(((b.match(new RegExp('\\b' + k + '\\s*=\\s*["{]([\\s\\S]*?)["}],?\\s*\\n')) || [, ''])[1]).replace(/[{}]/g, ''));
  return { title: f('title'), year: +f('year'), authors: f('author').split(/\s+and\s+/).map(a => a.split(',').reverse().join(' ')), abstract: f('abstract'), via: 'ACL Anthology' };
}
async function meta(ids) {                 // ids: строки вида arXiv:…, doi:…, acl:…, openalex:W…
  const out = {};
  const ax = ids.filter(i => /^arXiv:/i.test(i)).map(i => i.slice(6));
  const A = ax.length ? await arxivMeta(ax) : {};
  for (const id of ids) {
    if (/^arXiv:/i.test(id)) out[id] = A[id.slice(6)] || null;
    else if (/^doi:/i.test(id)) { out[id] = await doiMeta(id.slice(4)); await sleep(250); }
    else if (/^acl:/i.test(id)) { out[id] = await aclMeta(id.slice(4)); await sleep(250); }
    else if (/^openalex:W\d+$/i.test(id)) { out[id] = await openalex(null, id.slice(9)); await sleep(250); }
    else out[id] = null;
  }
  return out;
}
// Работа считается существующей, если по идентификатору найдена запись с тем же названием, первым автором и годом (±1).
// Если реестр хранит другой год (DOI присвоен позже выхода), строка обязана назвать его: «год по идентификатору: ГГГГ» в столбце «Площадка».
function refProblem(row, m) {
  if (!m) return 'идентификатор не найден';
  if (sim(row['Название'], m.title) < 0.8) return 'название не совпадает: «' + m.title + '»';
  const first = toks(row['Авторы'].split(/[,;]/)[0]).sort((a, b) => b.length - a.length)[0] || '';   // самая длинная часть имени первого автора: фамилия
  if (!toks(m.authors.join(' ')).includes(first)) return 'первый автор «' + first + '» не найден среди: ' + m.authors.slice(0, 4).join('; ');
  if (!(Math.abs(+row['Год'] - m.year) <= 1) && !(row['Площадка'] || '').includes('год по идентификатору: ' + m.year)) return 'год ' + row['Год'] + ' при ' + m.year + ' в источнике';
  return null;
}
// Числа: в таблице запятая десятичная, пробел разделяет тысячи; в источнике запятая перед тремя цифрами разделяет тысячи.
const cellNums = s => (s.replace(/(?<=\d)[   ](?=\d{3}(?!\d))/g, '').replace(/(?<=\d),(?=\d)/g, '.').match(/\d+(?:\.\d+)?/g) || []).filter(n => !/^(19|20)\d\d$/.test(n));
const srcNums = s => new Set(s.replace(/(?<![\d.])\.(?=\d)/g, '0.').replace(/(?<=\d)[   ](?=\d{3}(?!\d))/g, '').replace(/(?<=\d),(?=\d{3}(?!\d))/g, '').replace(/(?<=\d),(?=\d)/g, '.').match(/\d+(?:\.\d+)?/g) || []);
function numProblem(row, evidence) {
  const need = cellNums(row['Что показано']);
  if (!need.length) return null;
  if (evidence == null) return 'нет снимка источника для чисел: ' + need.join(', ');
  if (!toks(evidence).join(' ').includes(toks(row['Название']).join(' '))) return 'снимок не содержит названия работы';
  const have = srcNums(evidence);
  const miss = need.filter(n => !have.has(n));
  return miss.length ? 'чисел нет в источнике: ' + miss.join(', ') : null;
}
const keysIn = s => [...s.matchAll(/\[([A-Za-z][A-Za-z-]*\d{4}[a-z]?)\]/g)].map(m => m[1]);
function tableProblems(T) {
  const p = [];
  const known = new Set([...T.T1, ...T.T2].map(r => r['Ключ']));
  if (known.size !== T.T1.length + T.T2.length) p.push('повтор ключа в таблицах 1–2');
  for (const r of T.T1) {
    for (const [k, v] of Object.entries(r)) if (!v) p.push('T1 ' + r['Ключ'] + ': пустая ячейка «' + k + '»');
    if (!/^[A-Za-z][A-Za-z-]*\d{4}[a-z]?$/.test(r['Ключ'])) p.push('T1: плохой ключ ' + r['Ключ']);
    if (!r['Тема'].split(/,\s*/).every(t => TOPICS.includes(t))) p.push('T1 ' + r['Ключ'] + ': тема вне списка');
    if (!r['Протокол'].split(/,\s*/).every(t => PROTO.includes(t))) p.push('T1 ' + r['Ключ'] + ': протокол вне списка');
    if (!LEVELS.includes(r['Проверено по'])) p.push('T1 ' + r['Ключ'] + ': уровень проверки вне списка');
    if (!/^(да \[\d+\]|нет)$/.test(r['В диссертации'])) p.push('T1 ' + r['Ключ'] + ': «В диссертации» вне формата');
  }
  for (const r of T.T2) for (const [k, v] of Object.entries(r)) if (!v) p.push('T2 ' + r['Ключ'] + ': пустая ячейка «' + k + '»');
  const want = (rows, name, nums, exact) => {
    const got = rows.map(r => r['№']);
    for (const n of nums) if (!got.includes(String(n))) p.push(name + ': нет строки № ' + n);
    if (exact && got.length !== nums.length) p.push(name + ': строк ' + got.length + ', нужно ' + nums.length);
    for (const r of rows) for (const [k, v] of Object.entries(r)) if (!v) p.push(name + ' № ' + r['№'] + ': пустая ячейка «' + k + '»');
  };
  want(T.T3, 'T3', [1, 2, 3, 4, 5, 6, 7], true);
  want(T.T4, 'T4', [1, 2, 3, 4, 5], false);
  want(T.T5, 'T5', [1], false);
  for (const r of T.T4) if (!/^(локальный|региональный|мировой)/.test(r['Уровень'])) p.push('T4 № ' + r['№'] + ': уровень вне списка');
  const used = new Set();
  const scan = (rows, name) => rows.forEach(r => {
    const text = Object.values(r).join(' ');
    for (const k of keysIn(text)) { used.add(k); if (!known.has(k)) p.push(name + ' № ' + (r['№'] || r['Параграф']) + ': ключ [' + k + '] не описан в таблицах 1–2'); }
    for (const s of text.match(/К\d+/g) || []) if (!/^К[0-8]$/.test(s)) p.push(name + ': серии ' + s + ' нет');
  });
  scan(T.T3, 'T3'); scan(T.T4, 'T4'); scan(T.T5, 'T5'); scan(T.T6, 'T6');
  for (const r of T.T3.concat(T.T4)) if (!keysIn(Object.values(r).join(' ')).length) p.push('строка № ' + r['№'] + ' («' + Object.values(r)[1].slice(0, 30) + '…») не опирается ни на одну работу');
  for (const r of T.T1) if (!used.has(r['Ключ'])) p.push('T1 ' + r['Ключ'] + ': работа не использована ни в одной из таблиц 3–6');
  return p;
}
function coverageProblems(T1, notFound) {
  const p = [];
  for (const t of MUST) {
    const rows = T1.filter(r => r['Тема'].split(/,\s*/).includes(t));
    const fresh = rows.filter(r => +r['Год'] >= 2024).length;
    if (!rows.length) p.push('тема ' + t + ': нет ни одной работы');
    else if (fresh < 2 && !new RegExp('^- Тема ' + t + ':\\s*\\S', 'm').test(notFound)) p.push('тема ' + t + ': работ 2024–2026 только ' + fresh + ' и нет записи «не найдено»');
  }
  return p;
}
function regionProblems(all, dec, T) {
  const p = [];
  if (dec.length !== all.length) p.push('решений ' + dec.length + ', работ в списке ' + all.length);
  const keys = { 'таблица 1': new Set(T.T1.map(r => r['Ключ'])), 'таблица 2': new Set(T.T2.map(r => r['Ключ'])) };
  const used = new Set();
  all.forEach((w, k) => {
    const d = dec[k];
    if (!d) return;
    if (d.title !== w.title) p.push('№ ' + (k + 1) + ': решение записано для другой работы');
    if (keys[d.decision]) {
      if (!keys[d.decision].has(d.key)) p.push('№ ' + (k + 1) + ': ключа [' + d.key + '] нет в «' + d.decision + '»');
      if (used.has(d.key)) p.push('№ ' + (k + 1) + ': ключ [' + d.key + '] уже занят другой работой'); used.add(d.key);
    } else if (d.decision === 'не включена') { if (!(d.reason || '').trim() || d.reason.trim().length < 15) p.push('№ ' + (k + 1) + ': не включена без причины'); }
    else p.push('№ ' + (k + 1) + ': решение вне списка: ' + d.decision);
  });
  return p;
}
function load() {
  const md = deliverable();
  const T = Object.fromEntries(['T1', 'T2', 'T3', 'T4', 'T5', 'T6'].map(t => [t, table(md, t)]));
  const i = md.indexOf('<!-- NOTFOUND -->');
  return { md, T, notFound: i < 0 ? '' : md.slice(i, i + 4000) };
}
const evidence = key => existsSync(join(EVID, key + '.txt')) ? readFileSync(join(EVID, key + '.txt'), 'utf8') : null;
function report(problems, okLine) {
  if (problems.length) { for (const x of problems) console.log('ОШИБКА: ' + x); console.log('ИТОГО ОШИБОК: ' + problems.length); process.exit(1); }
  console.log(okLine);
}

// Снимок источника для проверки чисел: текст страницы, PDF или аннотация; руками не правится.
async function fetchSnap(key, src) {
  mkdirSync(EVID, { recursive: true });
  let text = '';
  if (src.includes(',')) { for (const one of src.split(',')) { await fetchSnap(key, one); text += readFileSync(join(EVID, key + '.txt'), 'utf8').replace(/^SOURCE: .*\n/, '') + '\n'; await sleep(1500); } }
  else if (src.startsWith('arxiv-abs:')) { const m = (await arxivMeta([src.slice(10)]))[src.slice(10)]; if (!m) bad('arXiv не знает ' + src); text = m.title + '\n' + m.authors.join(', ') + '\n' + m.abstract; }
  else {
    const r = await get(src); if (!r) bad('404: ' + src);
    const buf = Buffer.from(await r.arrayBuffer());
    if (buf.subarray(0, 4).toString() === '%PDF') { const tmp = join(EVID, key + '.pdf'); writeFileSync(tmp, buf); text = execFileSync('pdftotext', ['-layout', tmp, '-'], { maxBuffer: 1 << 27 }).toString(); }   // нужен pdftotext (poppler)
    else text = xml(buf.toString('utf8').replace(/<(script|style)[\s\S]*?<\/\1>/gi, ' ').replace(/<[^>]+>/g, ' '));
  }
  writeFileSync(join(EVID, key + '.txt'), 'SOURCE: ' + src + '\n' + text.slice(0, 600000));
  console.log('FETCHED ' + key + ': ' + text.length + ' знаков');
}

const [cmd, a1, a2] = process.argv.slice(2);
try {
  if (cmd === 'refs') {
    const { T } = load();
    const rows = [...T.T1, ...T.T2];
    const M = await meta(rows.map(r => r['ID']));
    const p = []; let viaOA = 0;
    for (const r of rows) {
      let e = refProblem(r, M[r['ID']]);
      if (e && /^первый автор/.test(e) && /^doi:/i.test(r['ID'])) {   // у регистратора испорчен список авторов: сверяем авторов по OpenAlex
        const o = await openalex(r['ID'].slice(4));
        if (o && !refProblem(r, { ...M[r['ID']], authors: o.authors })) { e = null; viaOA++; }
      }
      if (e) p.push(r['Ключ'] + ' (' + r['ID'] + '): ' + e);
    }
    report(p, 'REFS VERIFIED: ' + rows.length + '/' + rows.length + ' работ найдены по идентификатору, название, первый автор и год совпали' + (viaOA ? ' (авторы ' + viaOA + ' работ сверены по OpenAlex: у регистратора список авторов испорчен)' : ''));
  } else if (cmd === 'coverage') {
    const { T, notFound } = load();
    report(coverageProblems(T.T1, notFound), 'COVERAGE OK: ' + MUST.map(t => t + '=' + T.T1.filter(r => r['Тема'].split(/,\s*/).includes(t) && +r['Год'] >= 2024).length).join(' ') + ' (работ 2024–2026 по темам)');
  } else if (cmd === 'numbers') {
    const { T } = load();
    const p = T.T1.map(r => [r, numProblem(r, evidence(r['Ключ']))]).filter(x => x[1]).map(([r, e]) => r['Ключ'] + ': ' + e);
    report(p, 'NUMBERS TRACE OK: ' + T.T1.reduce((n, r) => n + cellNums(r['Что показано']).length, 0) + ' чисел из ' + T.T1.filter(r => cellNums(r['Что показано']).length).length + ' строк найдены в снимках источников');
  } else if (cmd === 'tables') {
    const { T } = load();
    report(tableProblems(T), 'TABLES OK: работ ' + T.T1.length + ' + ' + T.T2.length + ', задач ' + T.T3.length + ', положений ' + T.T4.length + ', решений ' + T.T5.length + ', правок ' + T.T6.length);
  } else if (cmd === 'region') {
    // Региональная сверка: у каждой работы исходного списка есть решение; решения совпадают с таблицами; у невключённых названа причина.
    const { T } = load();
    const src = JSON.parse(readFileSync(join(HERE, 'region', 'chtenie_2026-12-09.json'), 'utf8'));
    const all = [...src.works, ...src.notRead.flatMap(g => g.works)];
    const dec = JSON.parse(readFileSync(join(HERE, 'region', 'resheniya_2026-12-11.json'), 'utf8')).works;
    report(regionProblems(all, dec, T), 'REGION OK: ' + all.length + '/' + all.length + ' работ с решением: ' + ['таблица 1', 'таблица 2', 'не включена'].map(d => d + ' — ' + dec.filter(x => x.decision === d).length).join(', '));
  } else if (cmd === 'selftest') {
    // Отрицательные контроли: каждая заведомо плохая запись должна быть отклонена, хорошая — принята.
    const good = { 'Ключ': 'Kezar2023a', 'Авторы': 'Kezar L., Thomason J., Sehyr Z. S.', 'Название': 'Improving Sign Recognition with Phonology', 'Год': '2023', 'ID': 'arXiv:2302.05759', 'Что показано': 'WLASL 2000' };
    const fake = [{ ...good, 'Название': 'A Survey of Feline Behaviour in Urban Settings' }, { ...good, 'Авторы': 'Ivanov I.' }, { ...good, 'Год': '2019' }, { ...good, 'ID': 'arXiv:9912.99999' }];
    const oa = { 'Ключ': 'Jovliyeva2026', 'Авторы': 'Jovliyeva S.', 'Название': 'A WEBCAM-BASED RECOGNITION SYSTEM FOR THE UZBEK FINGERSPELLING ALPHABET', 'Год': '2026', 'ID': 'openalex:W7215742495', 'Площадка': 'x' };
    const M = await meta([good.ID, 'arXiv:9912.99999', oa.ID]);
    const res = [];
    res.push(['настоящая работа принята', refProblem(good, M[good.ID]) === null]);
    fake.forEach((f, k) => res.push(['поддельная запись ' + (k + 1) + ' отклонена', refProblem(f, M[f.ID]) !== null]));
    res.push(['работа без DOI принята по записи OpenAlex', refProblem(oa, M[oa.ID]) === null]);
    res.push(['чужое название при номере OpenAlex отклонено', refProblem({ ...oa, 'Название': 'A Survey of Feline Behaviour in Urban Settings' }, M[oa.ID]) !== null]);
    res.push(['расхождение года без оговорки отклонено', refProblem({ ...good, 'Год': '2019', 'Площадка': 'журнал, 2019' }, M[good.ID]) !== null]);
    res.push(['расхождение года, названное в строке, принято', refProblem({ ...good, 'Год': '2019', 'Площадка': 'журнал, 2019; год по идентификатору: 2023' }, M[good.ID]) === null]);
    res.push(['оговорка с чужим годом отклонена', refProblem({ ...good, 'Год': '2019', 'Площадка': 'журнал, 2019; год по идентификатору: 2020' }, M[good.ID]) !== null]);
    const ev = 'Improving Sign Recognition with Phonology. accuracy rises from 29.4% to 38.1% on 2,000 glosses';
    res.push(['число из источника принято', numProblem({ ...good, 'Что показано': 'рост с 29,4 до 38,1 на 2 000 глосс' }, ev) === null]);
    res.push(['число не из источника отклонено', numProblem({ ...good, 'Что показано': 'рост до 48,1' }, ev) !== null]);
    res.push(['чужой снимок отклонён', numProblem({ ...good, 'Что показано': 'до 38,1' }, 'Another paper. 38.1') !== null]);
    res.push(['число без снимка отклонено', numProblem({ ...good, 'Что показано': 'до 38,1' }, null) !== null]);
    const row1 = { 'Ключ': 'Aa2024', 'Авторы': 'A', 'Название': 'T', 'Год': '2024', 'Площадка': 'x', 'ID': 'arXiv:1', 'Тема': 'Ф', 'Протокол': 'НИ', 'Что показано': 'x', 'Проверено по': 'текст', 'В диссертации': 'нет' };
    const t3 = n => ({ '№': String(n), 'Задача': 'z', 'Опора': '[Aa2024]' });
    const base = () => ({ T1: [row1], T2: [], T3: [1, 2, 3, 4, 5, 6, 7].map(t3), T4: [1, 2, 3, 4, 5].map(n => ({ '№': String(n), 'Положение': 'p', 'Уровень': 'локальный', 'Опора': '[Aa2024]', 'Серии': 'К2' })), T5: [{ '№': '1', 'Вопрос': 'q' }], T6: [{ 'Параграф': '§ 1.1', 'Ключи': '[Aa2024]' }] });
    res.push(['связная структура принята', tableProblems(base()).length === 0]);
    const b1 = base(); b1.T3[2]['Опора'] = '[Zz2025]'; res.push(['висячий ключ отклонён', tableProblems(b1).length > 0]);
    const b2 = base(); b2.T3.pop(); res.push(['пропуск задачи отклонён', tableProblems(b2).length > 0]);
    const b3 = base(); b3.T4[0]['Серии'] = 'К9'; res.push(['несуществующая серия отклонена', tableProblems(b3).length > 0]);
    const b4 = base(); b4.T1.push({ ...row1, 'Ключ': 'Bb2025' }); res.push(['неиспользованная работа отклонена', tableProblems(b4).length > 0]);
    const b5 = base(); b5.T1[0]['Протокол'] = 'отлично'; res.push(['протокол вне списка отклонён', tableProblems(b5).length > 0]);
    res.push(['пустой охват отклонён', coverageProblems([row1], '').length > 0]);
    const rw = [{ title: 'W1' }, { title: 'W2' }], rT = { T1: [row1], T2: [] };
    res.push(['полный список решений принят', regionProblems(rw, [{ title: 'W1', decision: 'таблица 1', key: 'Aa2024' }, { title: 'W2', decision: 'не включена', reason: 'работа не о жестовом языке' }], rT).length === 0]);
    res.push(['работа без решения отклонена', regionProblems(rw, [{ title: 'W1', decision: 'таблица 1', key: 'Aa2024' }], rT).length > 0]);
    res.push(['решение с ключом вне таблицы отклонено', regionProblems(rw, [{ title: 'W1', decision: 'таблица 2', key: 'Aa2024' }, { title: 'W2', decision: 'не включена', reason: 'работа не о жестовом языке' }], rT).length > 0]);
    res.push(['невключённая без причины отклонена', regionProblems(rw, [{ title: 'W1', decision: 'таблица 1', key: 'Aa2024' }, { title: 'W2', decision: 'не включена', reason: '' }], rT).length > 0]);
    report(res.filter(r => !r[1]).map(r => 'контроль не сработал: ' + r[0]), 'SELFTEST OK: ' + res.length + ' контролей, из них ' + (res.length - 6) + ' отрицательных, все сработали');
  } else if (cmd === 'snap') {
    // Снимки аннотаций из живых источников для строк «Проверено по: аннотация»; снимки полного текста (fetch) не трогаются.
    mkdirSync(EVID, { recursive: true });
    const { T } = load();
    const rows = T.T1.filter(r => r['Проверено по'] === 'аннотация' && cellNums(r['Что показано']).length);
    const M = await meta(rows.map(r => r['ID']));
    let n = 0;
    for (const r of rows) { const m = M[r['ID']]; if (!m) bad('нет записи для ' + r['Ключ']); writeFileSync(join(EVID, r['Ключ'] + '.txt'), 'SOURCE: ' + r['ID'] + ' (аннотация)\n' + m.title + '\n' + m.authors.join(', ') + '\n' + m.abstract); n++; }
    console.log('SNAP: ' + n + ' снимков аннотаций записано');
  } else if (cmd === 'probe') {
    const ids = process.argv.slice(3);
    const M = await meta(ids);
    for (const id of ids) { const m = M[id]; console.log(m ? [id, m.year, m.via || '', (m.authors[0] || '').trim(), m.title, 'abs=' + m.abstract.length].join(' | ') : id + ' | НЕ НАЙДЕН'); }
  } else if (cmd === 'fetch') {
    await fetchSnap(a1, a2);
  } else if (cmd === 'fetch-list') {
    // Строки файла: «Ключ URL». Снимки полных текстов для строк «Проверено по: текст».
    for (const line of readFileSync(a1, 'utf8').split('\n').map(l => l.trim()).filter(l => l && !l.startsWith('#'))) { const [k, u] = line.split(/\s+/); await fetchSnap(k, u); await sleep(1500); }
  } else bad('команда: refs | coverage | numbers | tables | region | selftest | snap | probe <ID…> | fetch <Ключ> <url|arxiv-abs:ID> | fetch-list <файл>');
} catch (e) {
  if (e instanceof Bad) { console.log('ОШИБКА: ' + e.message); process.exit(1); }
  throw e;
}
