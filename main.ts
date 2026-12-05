// Undervisited Radar: rank the games under 25,000 visits most likely to pass
// 100,000 visits within the next 30 days.
//
// Reads every *.in snapshot in MAKEFUN_INPUT_DIR (default /input) and writes
// <id>.out to MAKEFUN_OUTPUT_DIR (default /output). Node built-ins only, fully
// deterministic, no clock, no randomness.

import {
  readdirSync,
  readFileSync,
  writeFileSync,
  mkdirSync,
  statSync,
} from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const ELIGIBLE_VISITS = 25000;
const BREAKOUT_VISITS = 100000;
const MAX_PICKS = 10;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  sess: number;
  daysSinceRelease: number;
  daily: number[];
};

type Features = {
  slope: number;
  r2: number;
  tlvl: number;
  lvl: number;
  nz: number;
  nDays: number;
};

const num = (v: unknown, fallback = 0): number => {
  const n = typeof v === 'number' ? v : typeof v === 'string' ? Number(v) : NaN;
  return Number.isFinite(n) ? n : fallback;
};

const median = (xs: number[]): number => {
  if (xs.length === 0) return 0;
  const s = xs.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
};

// Least-squares fit of log(max(1, v)) against the day index, using only the
// days whose count is above zero.
const features = (daily: number[], nDays: number): Features => {
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < daily.length; i++) {
    const v = daily[i];
    if (v > 0) {
      xs.push(i);
      ys.push(Math.log(Math.max(1, v)));
    }
  }
  const nz = xs.length;

  let slope = 0;
  let intercept = 0;
  let r2 = 0;
  const n = nDays > 0 ? nDays : daily.length;

  if (nz >= 2) {
    let sx = 0;
    let sy = 0;
    for (let i = 0; i < nz; i++) {
      sx += xs[i];
      sy += ys[i];
    }
    const mx = sx / nz;
    const my = sy / nz;
    let sxx = 0;
    let sxy = 0;
    for (let i = 0; i < nz; i++) {
      const dx = xs[i] - mx;
      sxx += dx * dx;
      sxy += dx * (ys[i] - my);
    }
    if (sxx > 0) {
      slope = sxy / sxx;
      intercept = my - slope * mx;

      let ssTot = 0;
      let ssRes = 0;
      for (let i = 0; i < nz; i++) {
        const dy = ys[i] - my;
        const fit = intercept + slope * xs[i];
        const res = ys[i] - fit;
        ssTot += dy * dy;
        ssRes += res * res;
      }
      r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
      if (!Number.isFinite(r2)) r2 = 0;
      if (r2 < 0) r2 = 0;
      if (r2 > 1) r2 = 1;
    }
  } else if (nz === 1) {
    intercept = ys[0];
  }

  const lastIndex = n > 0 ? n - 1 : 0;
  const fittedLast = intercept + slope * lastIndex;
  const tlvl = Number.isFinite(fittedLast) ? Math.exp(fittedLast) : 0;

  // Median of the last three non-zero days; fall back to the peak, then 1.
  const lastNonZero: number[] = [];
  for (let i = daily.length - 1; i >= 0 && lastNonZero.length < 3; i--) {
    if (daily[i] > 0) lastNonZero.push(daily[i]);
  }
  let lvl: number;
  if (lastNonZero.length > 0) {
    lvl = median(lastNonZero);
  } else {
    let peak = 0;
    for (const v of daily) if (v > peak) peak = v;
    lvl = peak > 0 ? peak : 1;
  }

  return { slope, r2, tlvl, lvl, nz, nDays: n };
};

const project30 = (tlvl: number, gRaw: number): number => {
  const g = gRaw < 0 ? 0 : gRaw > 0.4 ? 0.4 : gRaw;
  if (g === 0) return 30 * tlvl;
  return (tlvl * (Math.exp(30 * g) - 1)) / g;
};

type Ranked = { id: string; score: number; numericId: number };

const numericIdOf = (id: string): number => {
  const m = id.match(/\d+/);
  if (!m) return Number.POSITIVE_INFINITY;
  const n = Number(m[0]);
  return Number.isFinite(n) ? n : Number.POSITIVE_INFINITY;
};

const analyze = (rawGames: unknown[]): string[] => {
  const games: Game[] = [];
  const seenIds = new Set<string>();

  for (const raw of rawGames) {
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) continue;
    const r = raw as Record<string, unknown>;
    const id = typeof r.id === 'string' ? r.id : '';
    if (id.length === 0) continue;
    if (seenIds.has(id)) continue;

    const visitsRaw = num(r.visits, NaN);
    if (!Number.isFinite(visitsRaw)) continue;
    const visits = visitsRaw;

    const dailyRaw = Array.isArray(r.daily_visits) ? r.daily_visits : [];
    const daily: number[] = dailyRaw.map((v) => {
      const n = num(v, 0);
      return n > 0 ? n : 0;
    });

    games.push({
      id,
      visits,
      favorites: num(r.favorites, 0),
      sess: num(r.avg_session_min, 0),
      daysSinceRelease: num(r.days_since_release, 0),
      daily,
    });
    seenIds.add(id);
  }

  // Week context: share of established games whose fitted trend is rising.
  const established: number[] = [];
  const fallback: number[] = [];
  for (const g of games) {
    const f = features(g.daily, g.daily.length);
    if (g.visits >= ELIGIBLE_VISITS && g.daysSinceRelease >= 14 && f.nz >= 8) {
      established.push(f.slope);
    }
    if (f.nz >= 8) fallback.push(f.slope);
  }

  let samples: number[] = established;
  if (samples.length < 8) samples = fallback;
  let shareUp = 0.5;
  if (samples.length >= 5) {
    let up = 0;
    for (const s of samples) if (s > 0) up++;
    shareUp = up / samples.length;
  }

  let target: number;
  if (shareUp < 0.22) target = 0;
  else if (shareUp < 0.45) target = 3;
  else if (shareUp < 0.7) target = 6;
  else target = MAX_PICKS;

  const picks: Ranked[] = [];
  for (const g of games) {
    if (!(g.visits < ELIGIBLE_VISITS)) continue;

    const f = features(g.daily, g.daily.length);
    if (!(f.r2 >= 0.7) || !(f.slope > 0.05)) continue;

    const gRate =
      f.nz <= 2 ? 0 : Math.max(0, f.slope) * f.r2 * f.r2 * (f.nz / (f.nz + 2));
    const proj = project30(f.tlvl, gRate);
    const need = Math.max(1, BREAKOUT_VISITS - g.visits);
    const sess = Math.min(30, Math.max(0, g.sess));

    const score =
      Math.log(Math.max(1, proj)) +
      0.5 * Math.log(Math.max(1, proj) / need) +
      0.5 * ((sess - 13) / 10);

    if (!Number.isFinite(score)) continue;
    picks.push({ id: g.id, score, numericId: numericIdOf(g.id) });
  }

  picks.sort((a, b) => {
    if (a.score !== b.score) return b.score - a.score;
    if (a.numericId !== b.numericId) return a.numericId - b.numericId;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });

  const out: string[] = [];
  for (const p of picks) {
    if (out.length >= Math.min(target, MAX_PICKS)) break;
    out.push(p.id);
  }
  return out;
};

const answerFor = (filePath: string): string[] => {
  let text: string;
  try {
    text = readFileSync(filePath, 'utf8');
  } catch {
    return [];
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return [];
  }
  if (parsed === null || typeof parsed !== 'object') return [];
  const games = (parsed as Record<string, unknown>).games;
  if (!Array.isArray(games)) return [];
  try {
    return analyze(games);
  } catch {
    return [];
  }
};

const main = (): void => {
  let entries: string[];
  try {
    entries = readdirSync(INPUT_DIR);
  } catch {
    return;
  }

  // Create the output directory one level at a time. mkdirSync's recursive
  // option can spin forever on some pseudo filesystems, so walk the ancestors
  // and create only the missing ones, each with a plain mkdir.
  const ensureDir = (dir: string): void => {
    const missing: string[] = [];
    let cur = dir;
    for (;;) {
      try {
        if (statSync(cur).isDirectory()) break;
        return;
      } catch {
        missing.push(cur);
      }
      const parent = join(cur, '..');
      if (parent === cur) break;
      cur = parent;
    }
    for (let i = missing.length - 1; i >= 0; i--) {
      try {
        mkdirSync(missing[i]);
      } catch {
        // The writes below will fail quietly if this directory is unusable.
      }
    }
  };
  ensureDir(OUTPUT_DIR);

  entries.sort();
  for (const entry of entries) {
    if (!entry.endsWith('.in')) continue;
    const id = entry.slice(0, -3);
    if (id.length === 0) continue;
    const ranked = answerFor(join(INPUT_DIR, entry));
    const payload = JSON.stringify({ ranked }) + '\n';
    try {
      writeFileSync(join(OUTPUT_DIR, id + '.out'), payload, 'utf8');
    } catch {
      // A missing or unwritable output directory loses that case, nothing more.
    }
  }
};

main();
