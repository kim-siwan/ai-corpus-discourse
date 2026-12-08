// The Voices view (HW4): one dot per submission, rings for one Plan action.
// Everything is precomputed by training/hw4_voices.py into public/voices/voices.json,
// so the view works without the backend. Offsets in it are code points into
// the paragraph, as everywhere else; the view only passes them on to the reader.

let cache = null

export function loadVoices() {
  if (!cache) {
    cache = fetch('/voices/voices.json').then((res) => {
      if (!res.ok) throw new Error(`voices.json: HTTP ${res.status}`)
      return res.json()
    })
    cache.catch(() => {
      cache = null // let a later visit try again
    })
  }
  return cache
}

// Organization types in the docket's wording -> CSS colour variable (index.css).
// Fixed per type, never by rank, so a filter never repaints a dot.
export const TYPE_COLOR = {
  'Private sector': 'var(--org-private)',
  'Non-profit': 'var(--org-nonprofit)',
  'Industry/professional/scientific association': 'var(--org-assoc)',
  Academia: 'var(--org-academia)',
  'Non-federal government': 'var(--org-gov)',
}

// The dark centre of each dot, same hue family as its ring (TYPE_COLOR). The
// ring carries identity; the centre only gives the dot body.
export const TYPE_CORE = {
  'Private sector': 'var(--org-private-in)',
  'Non-profit': 'var(--org-nonprofit-in)',
  'Industry/professional/scientific association': 'var(--org-assoc-in)',
  Academia: 'var(--org-academia-in)',
  'Non-federal government': 'var(--org-gov-in)',
}

// Short names for the screen. The docket's own wording stays in the data and is
// shown in help text and tooltips.
export const TYPE_SHORT = {
  'Industry/professional/scientific association': 'Associations',
}
export const typeLabel = (t) => TYPE_SHORT[t] ?? t

// Short action names for the action picker; the panel shows the Plan's full title.
export const ACTION_SHORT = {
  W1: 'AI skills funding',
  W2: 'Tax rules for AI training',
  W3: 'Labor market tracking',
  W4: 'Workforce research hub',
  W5: 'Retraining for displaced workers',
  W6: 'Workforce transition pilots',
}

/** What a reader sees of a PDF sentence: broken words joined, whitespace collapsed. */
export function readable(text) {
  return text.replace(/(?<=[a-z])-\n(?=[a-z])/g, '').split(/\s+/).join(' ').trim()
}

export function median(values) {
  const v = [...values].sort((a, b) => a - b)
  if (!v.length) return null
  const m = Math.floor(v.length / 2)
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2
}

// Full texts, fetched once per submission (the same files the Corpus reader uses).
const textCache = new Map()

export function loadFullText(docId) {
  if (!textCache.has(docId)) {
    const p = fetch(`/fulltext/${docId}.txt`).then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      return res.text()
    })
    p.catch(() => textCache.delete(docId))
    textCache.set(docId, p)
  }
  return textCache.get(docId)
}

/** UTF-16 index of code point `cp` in `text` (offsets in the data are code points). */
function utf16Index(text, cp, from = 0, fromCp = 0) {
  let i = from
  for (let n = fromCp; n < cp && i < text.length; n++) {
    const c = text.charCodeAt(i)
    i += c >= 0xd800 && c <= 0xdbff ? 2 : 1
  }
  return i
}

/**
 * One evidence sentence inside its paragraph, cut from the full text:
 * { before, sentence, after } as display strings. `ev` carries the paragraph's
 * code-point offsets in the document (p_start, p_end) and the sentence's
 * offsets in the paragraph (start, end).
 */
export function cutParagraph(text, ev) {
  const a = utf16Index(text, ev.p_start)
  const b = utf16Index(text, ev.p_end, a, ev.p_start)
  const para = text.slice(a, b)
  const s = utf16Index(para, ev.start)
  const e = utf16Index(para, ev.end, s, ev.start)
  return { before: readable(para.slice(0, s)), sentence: readable(para.slice(s, e)), after: readable(para.slice(e)) }
}
