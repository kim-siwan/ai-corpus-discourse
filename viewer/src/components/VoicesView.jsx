import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  cutParagraph,
  loadFullText,
  loadVoices,
  median,
  readable,
  TYPE_COLOR,
  TYPE_CORE,
  typeLabel,
} from '../lib/voices.js'

// The Voices tab (HW4). One fixed map, two questions:
//   1. which submissions make similar demands, and how do organization types mix?
//      -> a dot per submission, placed by the mean MiniLM embedding of the sentences
//         the model labels policy (t-SNE; coordinates never change)
//   2. which submissions come closest to one workforce action of the Plan?
//      -> "Compare with Action Plan": for the chosen action (W1-W6), the 10
//         submissions whose closest detected demand sentence is most similar to
//         the action text get a dotted candidate mark
// A candidate is a sentence to read next to the action, not evidence of uptake.
//
// Layout: filters | map | reading panel. The reading panel is always there (a
// short guide when nothing is selected), so selecting, closing, Compare and the
// action picker never change the map's size: dots stay where the reader left them.
// Below 860px the three stack; the panel sits under the map.
//
// Encodings, each with one job:
//   ring colour (dark centre of the same hue) -> organization type
//   six white dots around a dot               -> one of the 10 candidates
//   violet glow + name label                  -> the submission being read
// The type filter hides dots and candidates; it never re-ranks the 10.
//
// Map navigation: wheel zooms around the cursor, drag pans, +/-/Fit buttons.
// The SVG's viewBox is its own pixel size, so marks keep their screen size at
// every zoom. A click takes the nearest visible dot within PICK px (a candidate
// within CAND_PICK px first), not only an exact hit.

const PAD = 26 // px kept free around the point cloud at zoom 1
const R = 4.5 // dot radius used for hit and hover rings, px
const DOT_R = R - 1 // drawn radius: with the 2px ring centred on it the dot is 9px across
const CAND_R = 7 // radius of the circle the six candidate dots sit on, px
const CAND_DOT = 1.7 // candidate dot radius: overall mark ~17px across
const PICK = 14
const CAND_PICK = 18
const K_MIN = 1
const K_MAX = 24
const DRAG_PX = 4 // pointer travel that turns a click into a pan
const EDGE = 28 // a selected dot closer than this to the map edge is panned into view
const ORDINAL = ['Nearest', '2nd nearest', '3rd nearest', '4th nearest', '5th nearest']
const CAND_OFFSETS = Array.from({ length: 6 }, (_, i) => {
  const a = (i * Math.PI) / 3 - Math.PI / 2
  return [Math.cos(a) * CAND_R, Math.sin(a) * CAND_R]
})

// Pan (never zoom) so that dot `d` sits well inside a map of size `sz`.
function keepInView(v, d, b, sz) {
  if (!d) return v
  const x = (b.ox + d.x * b.s) * v.k + v.tx
  const y = (b.oy - d.y * b.s) * v.k + v.ty
  if (x >= EDGE && x <= sz.w - EDGE && y >= EDGE + 16 && y <= sz.h - EDGE) return v
  return { ...v, tx: v.tx + sz.w / 2 - x, ty: v.ty + sz.h / 2 - y }
}

export default function VoicesView({ active = true, onOpenParagraph, onOpenDoc }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [hiddenTypes, setHiddenTypes] = useState(() => new Set())
  const [compare, setCompare] = useState(false)
  const [actionId, setActionId] = useState(null)
  const [selected, setSelected] = useState(null) // doc_id being read
  const [partner, setPartner] = useState(null) // doc_id compared with `selected` (Compare off)
  const [picking, setPicking] = useState(false) // next map click sets the partner
  const [query, setQuery] = useState('')
  const [findOpen, setFindOpen] = useState(false) // match list shown under the search box
  const [hover, setHover] = useState(null) // { doc, left, top } from the map
  const [rowHover, setRowHover] = useState(null) // doc_id hovered in the candidate list
  const stageRef = useRef(null)
  const svgRef = useRef(null)
  const panelRef = useRef(null)
  const drag = useRef(null) // { x, y, tx, ty, moved }
  const sizeRef = useRef(null) // the size the current view was drawn with
  const [size, setSize] = useState({ w: 800, h: 520 }) // svg size in px
  const [view, setView] = useState({ k: 1, tx: 0, ty: 0 }) // zoom and pan

  useEffect(() => {
    let cancelled = false
    loadVoices()
      .then((d) => {
        if (cancelled) return
        setData(d)
        setActionId(d.actions[0]?.id ?? null)
      })
      .catch((e) => !cancelled && setError(e.message))
    return () => {
      cancelled = true
    }
  }, [])

  const docsById = useMemo(() => new Map((data?.docs ?? []).map((d) => [d.doc_id, d])), [data])
  const typeCounts = useMemo(() => {
    const m = new Map()
    for (const d of data?.docs ?? []) m.set(d.type, (m.get(d.type) ?? 0) + 1)
    return m
  }, [data])
  const medianAll = useMemo(() => median((data?.docs ?? []).map((d) => d.n_policy)), [data])
  const matches = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q || !data) return []
    return data.docs.filter((d) => d.org.toLowerCase().includes(q)).slice(0, 8)
  }, [query, data])

  // Fit the cloud's bounding box to the svg at zoom 1. The svg changes size only
  // when the window does (the panel is always there), so fitting to the current
  // size never moves dots on a click.
  const base = useMemo(() => {
    const docs = data?.docs ?? []
    if (!docs.length) return { s: 1, ox: 0, oy: 0 }
    const xs = docs.map((d) => d.x)
    const ys = docs.map((d) => d.y)
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
    const s = Math.max(1e-6, Math.min((size.w - 2 * PAD) / (x1 - x0 || 1), (size.h - 2 * PAD) / (y1 - y0 || 1)))
    return { s, ox: size.w / 2 - ((x0 + x1) / 2) * s, oy: size.h / 2 + ((y0 + y1) / 2) * s }
  }, [data, size])

  // The svg's pixel size, kept current.
  useEffect(() => {
    const el = svgRef.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      if (width > 0 && height > 0) setSize({ w: Math.round(width), h: Math.round(height) })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [data])

  // After a window resize, a zoomed view keeps its zoom and pans so the selected
  // dot stays in view. Runs before paint.
  useLayoutEffect(() => {
    const prev = sizeRef.current
    sizeRef.current = size
    if (!prev || (prev.w === size.w && prev.h === size.h)) return
    setView((v) => (v.k === 1 && !v.tx && !v.ty ? v : keepInView(v, docsById.get(selected), base, size)))
    // only on size changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [size])

  const zoomAt = useCallback((mx, my, factor) => {
    setView((v) => {
      const k = Math.min(K_MAX, Math.max(K_MIN, v.k * factor))
      const f = k / v.k
      return k === K_MIN ? { k, tx: 0, ty: 0 } : { k, tx: mx - (mx - v.tx) * f, ty: my - (my - v.ty) * f }
    })
  }, [])

  // Wheel zoom needs a non-passive listener to stop the page from scrolling.
  useEffect(() => {
    const el = svgRef.current
    if (!el) return
    const onWheel = (e) => {
      e.preventDefault()
      const box = el.getBoundingClientRect()
      zoomAt(e.clientX - box.left, e.clientY - box.top, Math.exp(-e.deltaY * 0.0018))
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [data, zoomAt])

  // Escape: stop picking, else go back from a selection (only while the tab is shown).
  useEffect(() => {
    if (!active) return
    const onKey = (e) => {
      if (e.key !== 'Escape' || e.defaultPrevented) return
      if (picking) setPicking(false)
      else if (selected) setSelected(null)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [active, picking, selected])

  if (error) return <div className="panel voices-msg"><p className="backend-off">Voices data unavailable: {error}</p></div>
  if (!data) return <div className="panel voices-msg"><p className="vo-hint">Loading the map…</p></div>

  const nDocs = data.docs.length
  const action = data.actions.find((a) => a.id === actionId) ?? data.actions[0]
  const visible = (d) => !hiddenTypes.has(d.type)
  const candidates = compare ? action.rings : []
  const candShown = candidates.filter((r) => visible(docsById.get(r.doc_id)))
  const candByDoc = new Map(candShown.map((r) => [r.doc_id, r]))
  const candMedian = median(action.rings.map((r) => r.n_policy))
  const matchIds = new Set(matches.map((d) => d.doc_id))

  const sel = selected ? docsById.get(selected) : null
  const selCand = sel && compare ? action.rings.find((r) => r.doc_id === sel.doc_id) : null
  const part = !compare && sel ? docsById.get(partner ?? sel.neighbours[0]?.doc_id) : null
  const neighbourIds = new Set(!compare && sel ? sel.neighbours.map((n) => n.doc_id) : [])

  // data coordinates -> svg px: fit (base), then zoom and pan (view)
  const bx = (d) => base.ox + d.x * base.s
  const by = (d) => base.oy - d.y * base.s
  const px = (d) => bx(d) * view.k + view.tx
  const py = (d) => by(d) * view.k + view.ty

  // Nearest visible dot to a point in svg px; candidates first when shown.
  function pickAt(mx, my) {
    let best = null
    let bestD = Infinity
    for (const id of candByDoc.keys()) {
      const d = docsById.get(id)
      const dd = (px(d) - mx) ** 2 + (py(d) - my) ** 2
      if (dd < bestD) [best, bestD] = [d, dd]
    }
    if (bestD <= CAND_PICK ** 2) return best
    best = null
    bestD = Infinity
    for (const d of data.docs) {
      if (!visible(d)) continue
      const dd = (px(d) - mx) ** 2 + (py(d) - my) ** 2
      if (dd < bestD) [best, bestD] = [d, dd]
    }
    return bestD <= PICK ** 2 ? best : null
  }

  // Select a submission (null = back to the guide or the candidate list). The
  // dot is panned into view if it sits outside the map; the panel scrolls to top.
  function select(docId, { focusPanel = false } = {}) {
    setSelected(docId)
    setPartner(null)
    setPicking(false)
    if (docId) {
      const d = docsById.get(docId)
      if (d && hiddenTypes.has(d.type)) {
        setHiddenTypes((prev) => {
          const next = new Set(prev)
          next.delete(d.type)
          return next
        })
      }
      setView((v) => keepInView(v, d, base, size))
    }
    const el = panelRef.current
    if (el) {
      el.scrollTop = 0
      if (focusPanel) el.focus({ preventScroll: true })
      // stacked layout (narrow screens): bring the panel's top back into view
      if (el.getBoundingClientRect().top < el.parentElement.getBoundingClientRect().top) el.scrollIntoView({ block: 'start' })
    }
  }
  function clickDot(d) {
    if (picking && sel && d.doc_id !== sel.doc_id) {
      setPartner(d.doc_id)
      setPicking(false)
      return
    }
    select(d.doc_id === selected ? null : d.doc_id)
  }
  function toggleCompare() {
    setCompare((c) => !c)
    setSelected(null)
    setPartner(null)
    setPicking(false)
  }
  function changeAction(id) {
    setActionId(id)
    setSelected(null)
  }
  function toggleType(t) {
    setHiddenTypes((prev) => {
      const next = new Set(prev)
      if (next.has(t)) next.delete(t)
      else next.add(t)
      return next
    })
  }

  function svgPoint(e) {
    const box = svgRef.current.getBoundingClientRect()
    return [e.clientX - box.left, e.clientY - box.top]
  }
  function onPointerDown(e) {
    if (e.button !== 0) return
    e.currentTarget.setPointerCapture(e.pointerId)
    drag.current = { x: e.clientX, y: e.clientY, tx: view.tx, ty: view.ty, moved: false }
  }
  function onPointerMove(e) {
    const g = drag.current
    if (g) {
      const dx = e.clientX - g.x
      const dy = e.clientY - g.y
      if (!g.moved && dx * dx + dy * dy > DRAG_PX ** 2) g.moved = true
      if (g.moved) {
        setHover(null)
        setView((v) => ({ ...v, tx: g.tx + dx, ty: g.ty + dy }))
        return
      }
    }
    const [mx, my] = svgPoint(e)
    const d = pickAt(mx, my)
    if (!d) return setHover(null)
    const box = stageRef.current.getBoundingClientRect()
    setHover({ doc: d, left: e.clientX - box.left, top: e.clientY - box.top })
  }
  function onPointerUp(e) {
    const g = drag.current
    drag.current = null
    if (!g || g.moved) return
    const [mx, my] = svgPoint(e)
    const d = pickAt(mx, my)
    if (d) clickDot(d)
  }

  // Draw order: hidden types, the rest, search hits, candidates, partner, selection.
  const layer = (d) =>
    !visible(d)
      ? 0
      : d.doc_id === selected
        ? 5
        : d.doc_id === part?.doc_id
          ? 4
          : candByDoc.has(d.doc_id)
            ? 3
            : matchIds.has(d.doc_id)
              ? 2
              : 1
  const ordered = [...data.docs].sort((a, b) => layer(a) - layer(b))

  // Name label of the selected dot: right of it, else left of it, else (a long
  // name on a narrow map) centred over it; always inside the map. Below the dot
  // when it sits near the top edge.
  const label =
    sel && visible(sel)
      ? (() => {
          const x = px(sel)
          const y = py(sel)
          const ly = y - 12 < 14 ? y + 22 : y - 12
          const w = sel.org.length * 6.9 // estimated text width at 12.5px
          if (x + 14 + w <= size.w - 6) return { x: x + 14, y: ly, anchor: 'start' }
          if (x - 14 - w >= 6) return { x: x - 14, y: ly, anchor: 'end' }
          return { x: Math.min(Math.max(x, 6 + w / 2), size.w - 6 - w / 2), y: ly, anchor: 'middle' }
        })()
      : null

  const ringDoc = rowHover ? docsById.get(rowHover) : hover?.doc
  const candIndex = selCand ? candShown.findIndex((r) => r.doc_id === selCand.doc_id) : -1
  const step = (k) => {
    const r = candShown[candIndex + k]
    if (r) select(r.doc_id)
  }

  return (
    <div className="voices">
      {/* ---------- left: search and the type filter, which is also the legend */}
      <aside className="panel vo-left" aria-label="Find and filter">
        <h2 className="vo-title">Organization voices</h2>
        <p className="vo-lede">
          {nDocs} organizational submissions to the 2025 AI Action Plan request for information, placed by what
          they ask for.
        </p>

        <div className="vo-typegroup">
          <div className="vo-label" id="vo-types-label">
          Org type <span className="vo-label-note">· dot colour</span>
        </div>
        <ul className="vo-types" aria-labelledby="vo-types-label">
          {data.types.map((t) => (
            <li key={t}>
              <label title={t}>
                <input type="checkbox" checked={!hiddenTypes.has(t)} onChange={() => toggleType(t)} />
                <span className="vo-swatch" style={{ '--sw': TYPE_COLOR[t], '--sw-in': TYPE_CORE[t] }} />
                <span className="vo-type-name">{typeLabel(t)}</span>
                <i>{typeCounts.get(t)}</i>
              </label>
            </li>
          ))}
        </ul>
        </div>
        <p className="vo-hint vo-small">
          Untick a type to hide its dots. Types as recorded in the docket; <i>Associations</i> =
          Industry/professional/scientific association.
        </p>
        {hiddenTypes.size > 0 && (
          <button type="button" className="vo-link" onClick={() => setHiddenTypes(new Set())}>
            Show all types
          </button>
        )}

      </aside>

      {/* ---------- middle: the map, with zoom and search floating on it */}
      <section className="vo-center" aria-label="Map">
        <div className="panel vo-map">
          <div className="vo-stage" ref={stageRef}>
            {picking && <div className="vo-banner">Click another dot to compare it with {sel?.org} · Esc to cancel</div>}
            <svg
              ref={svgRef}
              viewBox={`0 0 ${size.w} ${size.h}`}
              className={`${hover ? 'is-over' : ''}${compare ? ' is-compare' : ''}`}
              role="img"
              aria-label={`Map of ${nDocs} submissions`}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              onPointerLeave={() => setHover(null)}
              onPointerCancel={() => (drag.current = null)}
            >
              <defs>
                <radialGradient id="vo-glow">
                  <stop offset="0%" stopColor="var(--vo-glow)" stopOpacity="0.75" />
                  <stop offset="45%" stopColor="var(--vo-glow)" stopOpacity="0.32" />
                  <stop offset="100%" stopColor="var(--vo-glow)" stopOpacity="0" />
                </radialGradient>
              </defs>

              {/* lines to the 5 nearest submissions (Compare off), under the dots */}
              {sel &&
                !compare &&
                [...sel.neighbours.map((n) => docsById.get(n.doc_id)), ...(part && !neighbourIds.has(part.doc_id) ? [part] : [])].map(
                  (o) => (
                    <line
                      key={o.doc_id}
                      className={`vo-link-line${o.doc_id === part?.doc_id ? ' vo-link-line--on' : ''}`}
                      x1={px(sel)}
                      y1={py(sel)}
                      x2={px(o)}
                      y2={py(o)}
                    />
                  ),
                )}

              {ordered.map((d) => {
                const x = px(d)
                const y = py(d)
                const hidden = !visible(d)
                const isCand = candByDoc.has(d.doc_id)
                const isSel = d.doc_id === selected && !hidden
                const cls = [
                  'vo-dot',
                  hidden && 'vo-dot--hidden',
                  compare && !hidden && !isCand && !isSel && 'vo-dot--muted',
                  d.doc_id === part?.doc_id && 'vo-dot--part',
                  neighbourIds.has(d.doc_id) && 'vo-dot--nb',
                ]
                  .filter(Boolean)
                  .join(' ')
                return (
                  <g key={d.doc_id}>
                    {isSel && <circle className="vo-glow" cx={x} cy={y} r={22} fill="url(#vo-glow)" />}
                    {isCand &&
                      CAND_OFFSETS.map(([ox, oy], i) => (
                        <circle key={i} className="vo-cand" cx={x + ox} cy={y + oy} r={CAND_DOT} />
                      ))}
                    <circle
                      className={cls}
                      cx={x}
                      cy={y}
                      r={DOT_R}
                      style={{ '--ring': TYPE_COLOR[d.type], '--core': TYPE_CORE[d.type] }}
                    />
                    {matchIds.has(d.doc_id) && !hidden && <circle className="vo-match" cx={x} cy={y} r={CAND_R + 6} />}
                  </g>
                )
              })}

              {ringDoc && visible(ringDoc) && <circle className="vo-hover" cx={px(ringDoc)} cy={py(ringDoc)} r={R + 4} />}
              {label && (
                <text className="vo-sel-label" x={label.x} y={label.y} textAnchor={label.anchor}>
                  {sel.org}
                </text>
              )}
            </svg>

            <div className="vo-zoom" role="group" aria-label="Zoom">
              <button type="button" aria-label="Zoom in" title="Zoom in" onClick={() => zoomAt(size.w / 2, size.h / 2, 1.6)}>
                +
              </button>
              <button type="button" aria-label="Zoom out" title="Zoom out" onClick={() => zoomAt(size.w / 2, size.h / 2, 1 / 1.6)}>
                −
              </button>
              <button
                type="button"
                aria-label="Fit all submissions"
                title="Show all submissions"
                disabled={view.k === 1 && !view.tx && !view.ty}
                onClick={() => setView({ k: 1, tx: 0, ty: 0 })}
              >
                Fit
              </button>
            </div>

            <div
              className="vo-find vo-find--float"
              onBlur={(e) => {
                if (!e.currentTarget.contains(e.relatedTarget)) setFindOpen(false)
              }}
            >
              <input
                id="vo-search"
                className="vo-search"
                type="search"
                aria-label="Find an organization"
                placeholder="Find an organization"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value)
                  setFindOpen(true)
                }}
                onFocus={() => setFindOpen(true)}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') {
                    e.preventDefault()
                    setQuery('')
                    setFindOpen(false)
                  }
                }}
              />
              {findOpen && matches.length > 0 && (
                <ul className="vo-matches">
                  {matches.map((d) => (
                    <li key={d.doc_id}>
                      <button
                        type="button"
                        onClick={() => {
                          setFindOpen(false)
                          select(d.doc_id)
                        }}
                        aria-pressed={selected === d.doc_id}
                      >
                        <span className="vo-swatch" style={{ '--sw': TYPE_COLOR[d.type], '--sw-in': TYPE_CORE[d.type] }} />
                        {d.org}
                      </button>
                    </li>
                  ))}
                  <li className="vo-matches-note">Matches are outlined with a dashed ring on the map.</li>
                </ul>
              )}
              {findOpen && query.trim() && matches.length === 0 && <p className="vo-hint vo-nomatch">No organization matches.</p>}
            </div>

            {hover && (
              <div className="vo-tip" style={{ left: hover.left, top: hover.top }}>
                <b>{hover.doc.org}</b>
                <br />
                {typeLabel(hover.doc.type)} · {hover.doc.n_policy} detected demand sentences
                {candByDoc.has(hover.doc.doc_id) && (
                  <>
                    <br />
                    Candidate {candByDoc.get(hover.doc.doc_id).rank} of 10 for {action.id}
                  </>
                )}
                <br />
                <span className="vo-tip-hint">Click to read</span>
              </div>
            )}
          </div>

          <div className="vo-legend" aria-label="Legend">
            {compare && (
              <span className="vo-key">
                <svg className="vo-key-mark" viewBox="-10 -10 20 20" aria-hidden="true">
                  {CAND_OFFSETS.map(([ox, oy], i) => (
                    <circle key={i} className="vo-cand" cx={ox} cy={oy} r={CAND_DOT} />
                  ))}
                  <circle cx="0" cy="0" r={DOT_R} className="vo-key-dot" />
                </svg>
                <span className="vo-key-text">Candidate for {action.id}</span>
              </span>
            )}
            {sel && (
              <span className="vo-key">
                <svg className="vo-key-mark" viewBox="-10 -10 20 20" aria-hidden="true">
                  <circle cx="0" cy="0" r="10" fill="url(#vo-glow)" />
                  <circle cx="0" cy="0" r={DOT_R} className="vo-key-dot" />
                </svg>
                <span className="vo-key-text">Selected</span>
              </span>
            )}
            <span className="vo-key vo-key--help">
              <span className="vo-key-text">Scroll to zoom · drag to move</span>
            </span>
          </div>
        </div>
      </section>

      {/* ---------- right: what to read. Always present, so the map never resizes. */}
      <aside className="panel vo-panel" aria-label="Reading panel" ref={panelRef} tabIndex={-1}>
        {/* what the panel shows: the map alone, or one Plan action and its candidates */}
        <div className="vo-mode">
          <button type="button" className="vo-toggle" role="switch" aria-checked={compare} onClick={toggleCompare}>
            <span className="vo-toggle-track" aria-hidden="true" />
            Compare with Action Plan
          </button>
          {compare && (
            <ActionPicker actions={data.actions} value={action.id} onChange={changeAction} />
          )}
        </div>

        {!compare && !sel && (
          <>
            <Guide nDocs={nDocs} />
            <AboutMap actionId={action.id} candMedian={candMedian} medianAll={medianAll} />
          </>
        )}

        {!compare && sel && (
          <>
            <PanelHead onBack={() => select(null)} backLabel="Back to the guide">
              Selected submission
            </PanelHead>
            <OrgLine doc={sel} big />
            <Section title="Its most typical demands" note="The 3 detected demand sentences closest to its position.">
              <Reps doc={sel} onOpenParagraph={onOpenParagraph} />
              <button type="button" className="vo-link" onClick={() => onOpenDoc(sel.doc_id)}>
                Open the whole submission in Corpus →
              </button>
            </Section>
            <Section
              title="Compare with a neighbour"
              note="Dashed lines on the map lead to its 5 nearest submissions (most similar average demand); the one shown below has a white ring and a solid line."
            >
              <select
                className="vo-select"
                aria-label="Submission to compare with"
                value={part?.doc_id ?? ''}
                onChange={(e) => setPartner(e.target.value)}
              >
                {sel.neighbours.map((n, i) => (
                  <option key={n.doc_id} value={n.doc_id}>
                    {ORDINAL[i]} · {docsById.get(n.doc_id).org} (similarity {n.sim.toFixed(2)})
                  </option>
                ))}
                {part && !neighbourIds.has(part.doc_id) && <option value={part.doc_id}>Picked on map · {part.org}</option>}
              </select>
              <button type="button" className="vo-link" aria-pressed={picking} onClick={() => setPicking((p) => !p)}>
                {picking ? 'Cancel picking' : 'Or pick any other dot on the map'}
              </button>
              {part && (
                <>
                  <OrgLine doc={part} />
                  <Reps doc={part} onOpenParagraph={onOpenParagraph} />
                  <button type="button" className="vo-link" onClick={() => onOpenDoc(part.doc_id)}>
                    Open the whole submission in Corpus →
                  </button>
                </>
              )}
              <p className="vo-aux-line">
                A near neighbour can sit a little further away on the map: the 2-D layout keeps most, not all,
                neighbours together.
              </p>
            </Section>
          </>
        )}

        {compare && !sel && (
          <ActionOverview
            action={action}
            types={data.types}
            typeCounts={typeCounts}
            nDocs={nDocs}
            docsById={docsById}
            hiddenTypes={hiddenTypes}
            candShown={candShown}
            onPick={(id) => select(id, { focusPanel: true })}
            onHoverRow={setRowHover}
          />
        )}
        {compare && !sel && <AboutMap actionId={action.id} candMedian={candMedian} medianAll={medianAll} />}

        {compare && sel && (
          <>
            <PanelHead onBack={() => select(null)} backLabel={`All candidates for ${action.id}`}>
              {selCand ? (
                <span className="vo-stepper">
                  Candidate {selCand.rank} of 10
                  <button type="button" className="vo-step" aria-label="Previous candidate" disabled={candIndex <= 0} onClick={() => step(-1)}>
                    ‹
                  </button>
                  <button
                    type="button"
                    className="vo-step"
                    aria-label="Next candidate"
                    disabled={candIndex < 0 || candIndex >= candShown.length - 1}
                    onClick={() => step(1)}
                  >
                    ›
                  </button>
                </span>
              ) : (
                'Selected submission'
              )}
            </PanelHead>
            <OrgLine doc={sel} big />
            <ActionCard action={action} collapsed />
            {selCand ? (
              <Section title="Its sentence closest to this action">
                <Evidence
                  key={`${sel.doc_id}:${action.id}`}
                  ev={selCand}
                  docId={sel.doc_id}
                  onOpenParagraph={onOpenParagraph}
                  aux={`similarity to the action text ${selCand.score.toFixed(2)} (1 = same meaning)`}
                />
                <p className="vo-aux-line">
                  Read it next to the action: a close sentence can still ask for something different, or only share
                  the topic.
                </p>
              </Section>
            ) : (
              <Section title="Its most typical demands" note={`Not among the 10 candidates for ${action.id}.`}>
                <Reps doc={sel} onOpenParagraph={onOpenParagraph} />
              </Section>
            )}
            <button type="button" className="vo-link" onClick={() => onOpenDoc(sel.doc_id)}>
              Open the whole submission in Corpus →
            </button>
          </>
        )}
      </aside>
    </div>
  )
}

// The Plan action choice. A custom list rather than <select>, so the full action titles wrap instead of
// being cut off at the panel's width.
function ActionPicker({ actions, value, onChange }) {
  const [open, setOpen] = useState(false)
  const cur = actions.find((a) => a.id === value)
  return (
    <div
      className="vo-action-pick"
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false)
      }}
      onKeyDown={(e) => {
        if (e.key === 'Escape' && open) {
          e.stopPropagation()
          setOpen(false)
        }
      }}
    >
      <span className="vo-label" id="vo-action-label">
        AI Action on Empowering Workers
      </span>
      <button
        type="button"
        className="vo-action-btn"
        aria-haspopup="true"
        aria-expanded={open}
        aria-labelledby="vo-action-label vo-action-cur"
        onClick={() => setOpen((o) => !o)}
      >
        <span id="vo-action-cur">
          <b>{cur.id}</b> {cur.label}
        </span>
        <span className="vo-action-caret" aria-hidden="true">
          ▾
        </span>
      </button>
      {open && (
        <ul className="vo-action-list" aria-labelledby="vo-action-label">
          {actions.map((a) => (
            <li key={a.id}>
              <button
                type="button"
                aria-pressed={a.id === value}
                onClick={() => {
                  setOpen(false)
                  onChange(a.id)
                }}
              >
                <b>{a.id}</b> {a.label}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

// Shown when nothing is selected and Compare is off: what the screen is and what to do.
function Guide({ nDocs }) {
  return (
    <>
      <h3 className="vo-panel-title">How to read this map</h3>
      <ol className="vo-steps">
        <li>
          <b>Each dot is one organization’s submission</b> to the RFI ({nDocs} in all).
        </li>
        <li>
          <b>Dots close together make similar demands.</b> Position comes from the sentences the model labels as
          demands; the axes themselves have no meaning.
        </li>
        <li>
          <b>The ring colour is the organization type.</b> Untick a type in the type list to hide it, or use the
          search box on the map to find an organization by name.
        </li>
        <li>
          <b>Click a dot</b> to read its most typical demands and compare it with its nearest neighbours.
        </li>
        <li>
          <b>Turn on Compare with Action Plan</b> (top of this panel) to pick one of six worker actions and see which 10 submissions hold a
          demand sentence closest to it.
        </li>
      </ol>
      <p className="vo-aux-line">
        Demands are detected by a model, not by hand: it finds about half of them. Read the sentences before drawing
        conclusions.
      </p>
    </>
  )
}

// Compare on, nothing selected: the action, then its 10 candidates as a list.
function ActionOverview({ action, types, typeCounts, nDocs, docsById, hiddenTypes, candShown, onPick, onHoverRow }) {
  const nCand = action.rings.length
  const candCounts = new Map()
  for (const r of action.rings) {
    const t = docsById.get(r.doc_id).type
    candCounts.set(t, (candCounts.get(t) ?? 0) + 1)
  }
  const pct = (n, of) => `${Math.round((100 * n) / of)}%`
  const nHidden = nCand - candShown.length
  return (
    <>
      <ActionCard key={action.id} action={action} />
      <Section
        title={`${nCand} candidate submissions`}
        note="Ranked by how close their closest demand sentence is to the action text. Select one to read that sentence."
      >
        <ol className="vo-cands" onMouseLeave={() => onHoverRow(null)}>
          {candShown.map((r) => {
            const d = docsById.get(r.doc_id)
            return (
              <li key={r.doc_id}>
                <button
                  type="button"
                  className="vo-cand-row"
                  onClick={() => onPick(r.doc_id)}
                  onMouseEnter={() => onHoverRow(r.doc_id)}
                  onFocus={() => onHoverRow(r.doc_id)}
                  onBlur={() => onHoverRow(null)}
                >
                  <span className="vo-cand-rank">{r.rank}</span>
                  <span className="vo-cand-main">
                    <span className="vo-cand-org">
                      <span className="vo-swatch" style={{ '--sw': TYPE_COLOR[d.type], '--sw-in': TYPE_CORE[d.type] }} />
                      {d.org}
                    </span>
                    <span className="vo-cand-quote">{readable(r.quote)}</span>
                    <span className="vo-cand-meta">
                      {typeLabel(d.type)} · similarity {r.score.toFixed(2)}
                    </span>
                  </span>
                </button>
              </li>
            )
          })}
        </ol>
        {nHidden > 0 && <p className="vo-hint">{nHidden} of the 10 are hidden by the type filter.</p>}
      </Section>
      <details className="vo-more">
        <summary>Which organization types are the candidates?</summary>
        <table className="vo-comp">
          <thead>
            <tr>
              <th>Type</th>
              <th>Candidates</th>
              <th>All submissions</th>
            </tr>
          </thead>
          <tbody>
            {types.map((t) => {
              const c = candCounts.get(t) ?? 0
              const a = typeCounts.get(t) ?? 0
              return (
                <tr key={t} className={hiddenTypes.has(t) ? 'is-hidden' : ''}>
                  <th scope="row" title={t}>
                    <span className="vo-swatch" style={{ '--sw': TYPE_COLOR[t], '--sw-in': TYPE_CORE[t] }} /> {typeLabel(t)}
                    {hiddenTypes.has(t) && <em className="vo-tag">hidden</em>}
                  </th>
                  <td>
                    <span className="vo-frac">
                      <b>
                        {c}/{nCand}
                      </b>{' '}
                      {pct(c, nCand)}
                    </span>
                    <span className="vo-bar" aria-hidden="true">
                      <span style={{ width: pct(c, nCand), background: TYPE_COLOR[t] }} />
                    </span>
                  </td>
                  <td>
                    <span className="vo-frac">
                      <b>
                        {a}/{nDocs}
                      </b>{' '}
                      {pct(a, nDocs)}
                    </span>
                    <span className="vo-bar vo-bar--all" aria-hidden="true">
                      <span style={{ width: pct(a, nDocs), background: TYPE_COLOR[t] }} />
                    </span>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
        <p className="vo-aux-line">Counts include types hidden by the filter.</p>
      </details>
      <p className="vo-aux-line">
        A candidate is a sentence to read next to the action, not evidence that the Plan took the demand up.
      </p>
    </>
  )
}

// How the map and the candidates are made, and what they cannot show.
function AboutMap({ actionId, candMedian, medianAll }) {
  return (
    <details className="vo-about">
      <summary>How the map is made</summary>
      <p>
        A model labels every sentence of every submission; the sentences it labels as demands are turned into
        topic vectors (MiniLM), averaged per submission and laid out in 2-D (t-SNE). Coordinates stay fixed when
        you filter. Nearby dots are similar; distances between far-apart groups and the size of a group mean
        little.
      </p>
      <p>
        <i>Compare with Action Plan</i> marks the 10 submissions whose single closest demand sentence is most
        similar to the chosen action. That is a sentence to read next to the action, not evidence that the Plan
        took the demand up. The type filter hides candidates; it never picks new ones.
      </p>
      <p>
        The model finds about half of the demands on held-out submissions and misses necessity statements and
        list items more often. Long submissions have more chances to hold one close sentence: candidates for{' '}
        {actionId} have a median of {candMedian} detected demand sentences, against {medianAll} for all
        submissions.
      </p>
    </details>
  )
}

function PanelHead({ children, onBack, backLabel }) {
  return (
    <div className="vo-panel-head">
      <button type="button" className="vo-link vo-back" onClick={onBack}>
        ← {backLabel}
      </button>
      <span className="vo-eyebrow">{children}</span>
    </div>
  )
}

// The Plan's action: title always; the text folded (detail view) or cut to a
// few lines with a toggle (overview), so the candidate list stays in sight.
function ActionCard({ action, collapsed = false }) {
  const [full, setFull] = useState(false)
  return (
    <div className="vo-action">
      <span className="vo-eyebrow">
        Plan action {action.id} · {action.section} · p. {action.page}
      </span>
      <p className="vo-card-title">{action.label}</p>
      {collapsed ? (
        <details className="vo-action-text">
          <summary>Show the action text</summary>
          <p className="vo-text">{action.text}</p>
        </details>
      ) : (
        <>
          <p className={`vo-text${full ? '' : ' vo-clamp'}`}>{action.text}</p>
          <button type="button" className="vo-link" aria-expanded={full} onClick={() => setFull((f) => !f)}>
            {full ? 'Show less' : 'Show the full action text'}
          </button>
        </>
      )}
    </div>
  )
}

function Section({ title, note, children }) {
  return (
    <section className="vo-box">
      <h4>{title}</h4>
      {note && <p className="vo-aux-line">{note}</p>}
      <div className="vo-box-body">{children}</div>
    </section>
  )
}

function OrgLine({ doc, big = false }) {
  return (
    <p className={`vo-org${big ? ' vo-org--big' : ''}`}>
      <span className="vo-swatch" style={{ '--sw': TYPE_COLOR[doc.type], '--sw-in': TYPE_CORE[doc.type] }} />
      <b>{doc.org}</b>
      <span className="vo-org-type" title={doc.type}>
        {typeLabel(doc.type)} · {doc.n_policy} detected demand sentences
      </span>
    </p>
  )
}

function Reps({ doc, onOpenParagraph }) {
  return (
    <ol className="vo-reps">
      {doc.reps.map((ev) => (
        <li key={`${doc.doc_id}:${ev.segment_id}:${ev.start}`}>
          <Evidence ev={ev} docId={doc.doc_id} onOpenParagraph={onOpenParagraph} />
        </li>
      ))}
    </ol>
  )
}

// One sentence; "Show paragraph" opens its paragraph in place, the sentence marked.
function Evidence({ ev, docId, onOpenParagraph, aux }) {
  const [open, setOpen] = useState(false)
  const [para, setPara] = useState(null) // { before, sentence, after } | { error: true }

  useEffect(() => {
    if (!open || para) return
    let cancelled = false
    loadFullText(docId)
      .then((text) => !cancelled && setPara(cutParagraph(text, ev)))
      .catch(() => !cancelled && setPara({ error: true }))
    return () => {
      cancelled = true
    }
  }, [open, para, docId, ev])

  const showPara = open && para && !para.error
  return (
    <div className="vo-ev">
      {showPara ? (
        <p className="vo-text vo-para">
          {para.before} <mark>{para.sentence}</mark> {para.after}
        </p>
      ) : (
        <p className="vo-text vo-sentence">“{readable(ev.quote)}”</p>
      )}
      {aux && <p className="vo-aux-line">{aux}</p>}
      {open && para?.error && <p className="vo-hint">Paragraph text unavailable.</p>}
      <div className="vo-ev-links">
        <button type="button" className="vo-link" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
          {open ? 'Hide paragraph' : 'Show paragraph'}
        </button>
        <button type="button" className="vo-link" onClick={() => onOpenParagraph(docId, ev.segment_id)}>
          Open at this paragraph in Corpus →
        </button>
      </div>
    </div>
  )
}
