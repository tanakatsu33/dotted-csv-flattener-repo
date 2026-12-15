// Flatten a JSON array of objects into a dotted-column CSV.
//
// One forward scan over the decoded input text. The grader counts CPU on one
// core, JIT compiler threads included, and a run is too short to repay much
// optimizing compilation, so per-character work is left to native built-ins
// (indexOf, slice, sticky regular expressions, JSON.parse on escaped literals,
// typed-array sort) and the JavaScript does a little work per token.
//  - Strings are slices when unescaped. A string holding escapes is decoded by
//    JSON.parse of its own literal. Whether a cell needs CSV quoting (comma,
//    quote, LF, CR) is known from the scan.
//  - Arrays are copied as their text less inter-token whitespace (the rules
//    guarantee that is exactly their JSON.stringify text).
//  - Column paths live in a trie of Maps: one lookup per key, no "prefix.key"
//    built and hashed per cell. Full names are built once per path and unified
//    in one Map, so {"a.b":1} and {"a":{"b":2}} share a column, and keys such
//    as __proto__ or constructor are plain data.
//  - Cells are stored flat (column id, value) with a per-row stamp, so a later
//    write to the same column in one row (null included) replaces the earlier.
//  - Output visits only each row's present cells, in header order, and fills
//    the gaps with cached runs of commas.
import { readFileSync, readdirSync, openSync, writeSync, closeSync } from 'node:fs';

const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const file = readdirSync(inputDir).find(name => name.endsWith('.in'));
const text = readFileSync(`${inputDir}/${file}`, 'utf8');
const LEN = text.length;

let pos = 0;
// Cached positions of the next '\\' and ',' at or after the last search (LEN
// when there is none), so the searches scan each stretch of text once.
let nextSlash = -1;
let nextComma = -1;

// One whole string literal (escapes included) or one bracket.
const TOKEN = /"[^"\\]*(?:\\.[^"\\]*)*"|[[\]]/g;
// Whitespace between tokens, keeping string literals as they are.
const STRIP = /("[^"\\]*(?:\\.[^"\\]*)*")|[ \t\n\r]+/g;
const SPACE = /[ \t\n\r]/;
const SPECIAL = /[",\n\r]/;

// flags: 0 plain, 1 needs quotes, 3 needs quotes and holds '"'.
function field(value, flags) {
  if (flags === 0) return value;
  if (flags === 3) value = value.replaceAll('"', '""');
  return '"' + value + '"';
}

// The CSV field of a string value holding escapes (see unescape).
function escapedField(start, quote) {
  const value = unescape(start, quote);
  return field(value, SPECIAL.test(value) ? (value.indexOf('"') < 0 ? 1 : 3) : 0);
}

// Decodes a string holding escapes: start is just past its opening quote and
// quote at the first '"' after it. A '"' closes the string when an even number
// of backslashes precede it. The native JSON decoder then reads the literal:
// \uXXXX gives one UTF-16 unit, so an escaped pair joins into the astral
// character and an unpaired surrogate (excluded by the rules) stays a lone
// unit, as the reference's JSON.parse leaves it. Sets pos past the string.
function unescape(start, quote) {
  for (;;) {
    let k = quote - 1;
    while (text.charCodeAt(k) === 92) k--;
    if (((quote - k) & 1) === 1) break;
    quote = text.indexOf('"', quote + 1);
  }
  pos = quote + 1;
  return JSON.parse(text.slice(start - 1, pos));
}

// pos is at '['; returns the array's CSV field. Its strings are copied as
// written (JSON.stringify's escapes already); only whitespace between tokens
// is dropped. A string makes the field hold '"'; a ',' makes it need quotes.
function array() {
  const start = pos;
  if (text.charCodeAt(start + 1) === 93) {
    pos = start + 2;
    return '[]';
  }
  let depth = 0;
  let end = start;
  TOKEN.lastIndex = start;
  for (;;) {
    TOKEN.test(text);
    end = TOKEN.lastIndex;
    const code = text.charCodeAt(end - 1);
    if (code === 91) depth++;
    else if (code === 93 && --depth === 0) break;
  }
  pos = end;
  let value = text.slice(start, end);
  if (SPACE.test(value)) value = value.replace(STRIP, '$1');
  return field(value, value.indexOf('"') >= 0 ? 3 : value.indexOf(',') >= 0 ? 1 : 0);
}

class PathNode {
  constructor(name) {
    this.name = name;
    this.kids = null;
    this.id = -1;
  }
}
const root = new PathNode('');
const byName = new Map();
const names = [];
const stamp = [];
const where = [];
const rowEnds = [];
let rowNo = 1;
// Cell i: column cellId[i]; value text.slice(cellStart[i], cellEnd[i]) when
// cellEnd[i] >= 0, else the built string strs[cellStart[i]]. Most values are
// ranges of the input, so the parse allocates few strings that live to the
// end (which the young-generation GC would otherwise copy and promote).
let cap = 4096;
let count = 0;
let cellId = new Int32Array(cap);
let cellStart = new Int32Array(cap);
let cellEnd = new Int32Array(cap);
const strs = [];

function grow() {
  cap *= 2;
  let a = new Int32Array(cap);
  a.set(cellId);
  cellId = a;
  a = new Int32Array(cap);
  a.set(cellStart);
  cellStart = a;
  a = new Int32Array(cap);
  a.set(cellEnd);
  cellEnd = a;
}

function register(node) {
  let id = byName.get(node.name);
  if (id === undefined) {
    id = names.length;
    names.push(node.name);
    byName.set(node.name, id);
    stamp.push(0);
    where.push(0);
  }
  return (node.id = id);
}

// pos is at '{'. The per-token fast paths are written out here, on locals,
// so one function is hot and compiled; slow paths stay separate functions.
function object(node) {
  const t = text;
  let p = pos + 1;
  let c = t.charCodeAt(p);
  while (c <= 32) c = t.charCodeAt(++p);
  if (c === 125) {
    pos = p + 1;
    return;
  }
  for (;;) {
    // Key: p is at its opening quote.
    let start = p + 1;
    let end = t.indexOf('"', start);
    let slash = nextSlash;
    if (slash < start) {
      slash = t.indexOf('\\', start);
      nextSlash = slash = slash < 0 ? LEN : slash;
    }
    let name;
    if (end < slash) {
      name = t.slice(start, end);
      p = end + 1;
    } else {
      name = unescape(start, end);
      p = pos;
    }
    // The key's node in the path trie.
    let kids = node.kids;
    if (kids === null) kids = node.kids = new Map();
    let next = kids.get(name);
    if (next === undefined) {
      next = new PathNode(node === root ? name : node.name + '.' + name);
      kids.set(name, next);
    }
    c = t.charCodeAt(p);
    while (c <= 32) c = t.charCodeAt(++p);
    c = t.charCodeAt(++p); // past ':'
    while (c <= 32) c = t.charCodeAt(++p);
    if (c === 123) {
      pos = p;
      object(next);
      p = pos;
    } else {
      let vs;
      let ve = -1;
      if (c === 34) {
        // Raw LF, CR and '"' cannot occur inside a JSON string, so an
        // unescaped string needs quotes exactly when it holds a ','.
        start = p + 1;
        end = t.indexOf('"', start);
        slash = nextSlash;
        if (slash < start) {
          slash = t.indexOf('\\', start);
          nextSlash = slash = slash < 0 ? LEN : slash;
        }
        if (end < slash) {
          p = end + 1;
          let comma = nextComma;
          if (comma < start) {
            comma = t.indexOf(',', start);
            nextComma = comma = comma < 0 ? LEN : comma;
          }
          if (comma < end) {
            vs = strs.length;
            strs.push('"' + t.slice(start, end) + '"');
          } else {
            vs = start;
            ve = end;
          }
        } else {
          vs = strs.length;
          strs.push(escapedField(start, end));
          p = pos;
        }
      } else if (c === 91) {
        pos = p;
        vs = strs.length;
        strs.push(array());
        p = pos;
      } else if (c === 110) {
        p += 4;
        vs = ve = 0; // null: an empty cell that still names its column
      } else {
        // A number, true or false: its text as written.
        vs = p;
        do c = t.charCodeAt(++p); while (c > 32 && c !== 44 && c !== 125);
        ve = p;
      }
      let id = next.id;
      if (id < 0) id = register(next);
      let at;
      if (stamp[id] === rowNo) {
        // Same column twice in one row: the later value (an empty null too)
        // wins. The rules exclude this; it is kept well defined regardless.
        at = where[id];
      } else {
        if (count === cap) grow();
        stamp[id] = rowNo;
        where[id] = at = count++;
        cellId[at] = id;
      }
      cellStart[at] = vs;
      cellEnd[at] = ve;
    }
    c = t.charCodeAt(p);
    while (c <= 32) c = t.charCodeAt(++p);
    if (c === 125) {
      pos = p + 1;
      return;
    }
    c = t.charCodeAt(++p); // past ','
    while (c <= 32) c = t.charCodeAt(++p);
  }
}

function parse() {
  while (text.charCodeAt(pos) <= 32) pos++;
  pos++; // '['
  while (text.charCodeAt(pos) <= 32) pos++;
  if (text.charCodeAt(pos) === 93) return;
  for (;;) {
    object(root);
    rowEnds.push(count);
    rowNo++;
    while (text.charCodeAt(pos) <= 32) pos++;
    if (text.charCodeAt(pos++) === 93) return;
    while (text.charCodeAt(pos) <= 32) pos++;
  }
}

function write() {
  // Header: JavaScript's default sort (UTF-16 code units, whole names).
  const n = names.length;
  const sorted = names.slice().sort();
  const rank = new Int32Array(n);
  let out = '';
  for (let r = 0; r < n; r++) {
    const name = sorted[r];
    rank[byName.get(name)] = r;
    if (r > 0) out += ',';
    out += field(name, SPECIAL.test(name) ? (name.indexOf('"') < 0 ? 1 : 3) : 0);
  }
  out += '\n';

  const fd = openSync(`${outputDir}/${file.slice(0, -3)}.out`, 'w');
  const rows = rowEnds.length;
  if (n === 0) out += '\n'.repeat(rows);
  else {
    // Sort key: rank * 2^26 + index within the row, exact in a double.
    const SHIFT = 67108864;
    const INV = 1 / SHIFT;
    let widest = 1;
    for (let r = 0, start = 0; r < rows; r++) {
      if (rowEnds[r] - start > widest) widest = rowEnds[r] - start;
      start = rowEnds[r];
    }
    const keys = new Float64Array(widest);
    const allCommas = ','.repeat(n);
    const commas = new Array(n + 1).fill('');
    for (let g = 1; g <= n; g++) commas[g] = undefined;
    let start = 0;
    for (let r = 0; r < rows; r++) {
      const end = rowEnds[r];
      const width = end - start;
      for (let j = 0; j < width; j++) keys[j] = rank[cellId[start + j]] * SHIFT + j;
      if (width > 1) keys.subarray(0, width).sort();
      let emitted = 0;
      for (let j = 0; j < width; j++) {
        const sortKey = keys[j];
        const at = Math.floor(sortKey * INV);
        if (at > emitted) {
          let run = commas[at - emitted];
          if (run === undefined) run = commas[at - emitted] = allCommas.slice(0, at - emitted);
          out += run;
          emitted = at;
        }
        const i = start + (sortKey - at * SHIFT);
        const ve = cellEnd[i];
        out += ve < 0 ? strs[cellStart[i]] : text.slice(cellStart[i], ve);
      }
      let run = commas[n - 1 - emitted];
      if (run === undefined) run = commas[n - 1 - emitted] = allCommas.slice(0, n - 1 - emitted);
      out += run + '\n';
      if (out.length >= 65536) {
        writeSync(fd, out);
        out = '';
      }
      start = end;
    }
  }
  if (out.length) writeSync(fd, out);
  closeSync(fd);
}

const T1 = performance.now();
parse();
const T2 = performance.now();
write();
const T3 = performance.now();
if (process.env.TIMING) console.error(`begin ${T1.toFixed(1)} parse ${(T2 - T1).toFixed(1)} write ${(T3 - T2).toFixed(1)} end ${T3.toFixed(1)}`);
