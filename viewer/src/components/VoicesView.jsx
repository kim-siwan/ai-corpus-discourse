import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ACTION_SHORT,
  cutParagraph,
  loadFullText,
  loadVoices,
  median,
  readable,
  TYPE_COLOR,
  typeLabel,
} from '../lib/voices.js'

// The Voices tab (HW4). One fixed map, two questions:
//   1. which submissions make similar demands, and how do organization types mix?
//      -> a dot per submission, placed by the mean MiniLM embedding of the sentences
//         the model labels policy (t-SNE; coordinates never change)
//   2. do submissions that sit apart make similar demands on one workforce action?
//      -> "Compare with Action Plan" layer: for the chosen action (W1-W6), the 10
//         submissions over all submissions whose closest detected demand sentence
//         is most similar to the action text get a dotted candidate mark
// A candidate is a sentence to read next to the action, not evidence of uptake.
//
// Encodings, each with one job:
//   dot fill        -> organization type (same colour in filters, table, panel)
//   six ivory dots  -> one of the 10 candidates for the chosen action
//   amber glow+name -> the one submission currently selected
// The type filter hides dots and candidates; it never re-ranks the 10.
//
// The detail panel floats over the right of the map and the candidate table (the
// table narrows beside it, at a fixed height), so opening it never resizes the
// map: coordinates, zoom and pan stay where the reader left them.
//
// Map navigation: wheel zooms around the cursor, drag pans, +/-/Fit buttons.
// The SVG's viewBox is its own pixel size, so marks keep their screen size at
// every zoom. A click takes the nearest visible dot within PICK px (a candidate
// within CAND_PICK px first), not only an exact hit.

const PAD = 26 // px kept free around the point cloud at zoom 1
const R = 4.5 // dot radius, px
const CAND_R = 7 // radius of the circle the six candidate dots sit on, px
const CAND_DOT = 1.7 // candidate dot radius: overall mark ~17px across
const PICK = 14
const CAND_PICK = 18
const K_MIN = 1
const K_MAX = 24
const DRAG_PX = 4 // pointer travel that turns a click into a pan
const PANEL_W = 380 // floating panel width, px (CSS: min(380px, 45%))
const PANEL_FRAC = 0.45
const ORDINAL = ['Nearest', '2nd nearest', '3rd nearest', '4th nearest', '5th nearest']
const CAND_OFFSETS = Array.from({ length: 6 }, (_, i) => {
  const a = (i * Math.PI) / 3 - Math.PI / 2
  return [Math.cos(a) * CAND_R, Math.sin(a) * CAND_R]
})

export default function VoicesView({ onOpenParagraph, onOpenDoc }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [hiddenTypes, setHiddenTypes] = useState(() => new Set())
  const [compare, setCompare] = useState(false)
  const [actionId, setActionId] = useState(null)
  const [selected, setSelected] = useState(null) // doc_id
  const [partner, setPartner] = useState(null) // doc_id compared with `selected` (comparison off)
  const [picking, setPicking] = useState(false) // next map click sets the partner
  const [panel, setPanel] = useState(null) // null | 'overview' | 'detail'
  const [query, setQuery] = useState('')
  const [tableOpen, setTableOpen] = useState(false)
  const [hover, setHover] = useState(null) // { doc, left, top }
  const stageRef = useRef(null)
  const svgRef = useRef(null)
  const drag = useRef(null) // { x, y, tx, ty, moved }
  const [size, setSize] = useState({ w: 800, h: 520 }) // svg size in px
  // Size the cloud was fitted to. Fixed after the first measurement, so the map
  // does not rescale when the table bar or a panel changes the svg's height;
  // "Fit" refits to the current size.
  const [fitSize, setFitSize] = useState(null)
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

  // Fit the cloud's bounding box to the svg at zoom 1.
  const base = useMemo(() => {
    const docs = data?.docs ?? []
    const fit = fitSize ?? size
    if (!docs.length) return { s: 1, ox: 0, oy: 0 }
    const xs = docs.map((d) => d.x)
    const ys = docs.map((d) => d.y)
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
    const s = Math.max(1e-6, Math.min((fit.w - 2 * PAD) / (x1 - x0 || 1), (fit.h - 2 * PAD) / (y1 - y0 || 1)))
    return { s, ox: fit.w / 2 - ((x0 + x1) / 2) * s, oy: fit.h / 2 + ((y0 + y1) / 2) * s }
  }, [data, size, fitSize])

  // The svg's pixel size, kept current.
  useEffect(() => {
    const el = svgRef.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      if (width > 0 && height > 0) {
        setSize({ w: width, h: height })
        setFitSize((f) => f ?? { w: width, h: height })
      }
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [data])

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

  // Keep a selected dot out from under the floating panel: pan (never zoom),
  // and only when it would be hidden or at the very edge.
  function ensureVisible(docId) {
    const d = docsById.get(docId)
    if (!d) return
    const right = size.w - Math.min(PANEL_W, PANEL_FRAC * size.w) - 12
    const [x, y] = [px(d), py(d)]
    const m = 28
    if (x >= m && x <= right - m && y >= m && y <= size.h - m) return
    setView((v) => ({ ...v, tx: v.tx + (right / 2 - x), ty: v.ty + (size.h / 2 - y) }))
  }

  function select(docId) {
    setSelected(docId)
    setPartner(null)
    setPicking(false)
    setPanel(docId ? 'detail' : compare ? 'overview' : null)
    if (docId) ensureVisible(docId)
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
    const next = !compare
    setCompare(next)
    setSelected(null)
    setPartner(null)
    setPicking(false)
    setPanel(next ? 'overview' : null)
  }
  function changeAction(id) {
    setActionId(id)
    setSelected(null)
    setPanel('overview')
  }
  function backToOverview() {
    setSelected(null)
    setPanel('overview')
  }
  function closePanel() {
    setSelected(null)
    setPicking(false)
    setPanel(null)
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

  // Selected name label: right of the dot, or left of it near the right edge
  // (the panel's edge when it is open).
  const visibleRight = panel ? size.w - Math.min(PANEL_W, PANEL_FRAC * size.w) - 12 : size.w
  const label =
    sel && visible(sel)
      ? (() => {
          const x = px(sel)
          const y = py(sel)
          const left = x + 14 + sel.org.length * 6.9 > visibleRight
          return { x: left ? x - 14 : x + 14, y: y - 12, anchor: left ? 'end' : 'start' }
        })()
      : null

  return (
    <div className="voices">
      {/* ---------- left: search and the type filter, which is also the legend */}
      <aside className="panel vo-left">
        <div className="dtype">Voices · HW4</div>
        <h2 className="vo-title">Organization voices</h2>

        <label className="vo-label" htmlFor="vo-search">
          Find an organization
        </label>
        <input
          id="vo-search"
          className="vo-search"
          type="search"
          placeholder="e.g. Microsoft"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        {matches.length > 0 && (
          <ul className="vo-matches">
            {matches.map((d) => (
              <li key={d.doc_id}>
                <button type="button" onClick={() => select(d.doc_id)} aria-pressed={selected === d.doc_id}>
                  <span className="vo-swatch" style={{ '--sw': TYPE_COLOR[d.type] }} />
                  {d.org}
                </button>
              </li>
            ))}
          </ul>
        )}
        {query.trim() && matches.length === 0 && <p className="vo-hint">No organization matches.</p>}

        <div className="vo-label" id="vo-types-label">
          Organization type
        </div>
        <ul className="vo-types" aria-labelledby="vo-types-label">
          {data.types.map((t) => (
            <li key={t}>
              <label title={t}>
                <input type="checkbox" checked={!hiddenTypes.has(t)} onChange={() => toggleType(t)} />
                <span className="vo-swatch" style={{ '--sw': TYPE_COLOR[t] }} />
                <span className="vo-type-name">{typeLabel(t)}</span>
                <i>{typeCounts.get(t)}</i>
              </label>
            </li>
          ))}
        </ul>
        <p className="vo-hint vo-small">
          Types as recorded in the docket. <i>Associations</i> = Industry/professional/scientific association.
        </p>
        {hiddenTypes.size > 0 && (
          <button type="button" className="vo-link" onClick={() => setHiddenTypes(new Set())}>
            Show all types
          </button>
        )}

        <details className="vo-about">
          <summary>About this map</summary>
          <p>
            Each dot is placed by the topics of the sentences the model labels as demands (MiniLM sentence embeddings,
            t-SNE); coordinates stay fixed when you filter. Distances between distant groups and the size of a group
            are not meaningful.
          </p>
          <p>
            With <i>Compare with Action Plan</i> on, six small dots mark the 10 submissions, over all submissions, whose
            closest detected demand sentence is most similar to the chosen action: a sentence to read next to the
            action, not evidence that the Plan took the demand up. The type filter hides candidates; it never picks new
            ones.
          </p>
          <p>
            Candidates come only from sentences the model labels policy; on held-out submissions it finds about half of
            the demands, and misses necessity statements and list items more often. Long submissions have more chances
            to hold one sentence close to an action: candidates for {action.id} have a median of {candMedian} detected
            demand sentences, against {medianAll} for all submissions.
          </p>
        </details>
      </aside>

      {/* ---------- middle: toolbar, map (+ floating detail panel), candidate table */}
      <section className="vo-center">
        <div className="panel vo-toolbar">
            <p className="vo-info">
              <b>{nDocs} submissions.</b> Each dot is one submission. Nearby submissions discuss similar policy demands.
            </p>
            <div className="vo-tools">
              <button type="button" className="vo-toggle" role="switch" aria-checked={compare} onClick={toggleCompare}>
                <span className="vo-toggle-track" aria-hidden="true" />
                Compare with Action Plan
              </button>
              {compare && (
                <>
                  <select
                    className="vo-select vo-select--action"
                    aria-label="Plan action"
                    value={action.id}
                    onChange={(e) => changeAction(e.target.value)}
                  >
                    <optgroup label={action.section}>
                      {data.actions.map((a) => (
                        <option key={a.id} value={a.id}>
                          {a.id} · {ACTION_SHORT[a.id] ?? a.label}
                        </option>
                      ))}
                    </optgroup>
                  </select>
                  <span className="vo-status" aria-live="polite">
                    {candShown.length} of {candidates.length} candidates visible
                  </span>
                  {panel === null && (
                    <button type="button" className="vo-link" onClick={() => setPanel('overview')}>
                      Overview
                    </button>
                  )}
                </>
              )}
            </div>
        </div>

        <div className="vo-body">
          <div className="panel vo-map">
            <div className="vo-stage" ref={stageRef}>
              {picking && <div className="vo-banner">Click another dot to compare it with {sel?.org}.</div>}
              <svg
                ref={svgRef}
                viewBox={`0 0 ${size.w} ${size.h}`}
                className={`${hover ? 'is-over' : ''}${compare ? ' is-compare' : ''}`}
                role="img"
                aria-label={`Map of ${nDocs} submissions`}
                onPointerDown={onPointerDown}
                onPointerMove={onPointerMove}
                onPointerUp={onPointerUp}
                onPointerLeave={() => !drag.current && setHover(null)}
                onPointerCancel={() => (drag.current = null)}
              >
                <defs>
                  <radialGradient id="vo-glow">
                    <stop offset="0%" stopColor="var(--vo-glow)" stopOpacity="0.75" />
                    <stop offset="45%" stopColor="var(--vo-glow)" stopOpacity="0.32" />
                    <stop offset="100%" stopColor="var(--vo-glow)" stopOpacity="0" />
                  </radialGradient>
                </defs>

                {/* lines to the 5 nearest submissions (comparison off), under the dots */}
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
                    isSel && 'vo-dot--sel',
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
                      <circle className={cls} cx={x} cy={y} r={R} style={{ fill: TYPE_COLOR[d.type] }} />
                      {matchIds.has(d.doc_id) && !hidden && <circle className="vo-match" cx={x} cy={y} r={CAND_R + 6} />}
                    </g>
                  )
                })}

                {hover && <circle className="vo-hover" cx={px(hover.doc)} cy={py(hover.doc)} r={R + 3} />}
                {label && (
                  <text className="vo-sel-label" x={label.x} y={label.y} textAnchor={label.anchor}>
                    {sel.org}
                  </text>
                )}
              </svg>

              <div className="vo-zoom" role="group" aria-label="Zoom">
                <button type="button" aria-label="Zoom in" onClick={() => zoomAt(size.w / 2, size.h / 2, 1.6)}>
                  +
                </button>
                <button type="button" aria-label="Zoom out" onClick={() => zoomAt(size.w / 2, size.h / 2, 1 / 1.6)}>
                  −
                </button>
                <button
                  type="button"
                  aria-label="Fit all submissions"
                  disabled={view.k === 1 && !view.tx && !view.ty && fitSize?.w === size.w && fitSize?.h === size.h}
                  onClick={() => {
                    setFitSize(size)
                    setView({ k: 1, tx: 0, ty: 0 })
                  }}
                >
                  Fit
                </button>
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
                    <circle cx="0" cy="0" r={R} className="vo-key-dot" />
                  </svg>
                  10 candidate submissions
                </span>
              )}
              {sel && (
                <span className="vo-key">
                  <svg className="vo-key-mark" viewBox="-10 -10 20 20" aria-hidden="true">
                    <circle cx="0" cy="0" r="10" fill="url(#vo-glow)" />
                    <circle cx="0" cy="0" r={R} className="vo-key-dot" />
                  </svg>
                  Selected
                </span>
              )}
              <span className="vo-key vo-key--help">Scroll to zoom · drag to move · colours as in the type list</span>
            </div>
          </div>

          {compare && (
            <div className={`panel vo-table-wrap${tableOpen ? ' is-open' : ''}${panel ? ' is-beside' : ''}`}>
              <button type="button" className="vo-table-toggle" aria-expanded={tableOpen} onClick={() => setTableOpen((o) => !o)}>
                <span aria-hidden="true">{tableOpen ? '▾' : '▸'}</span> View {action.rings.length} candidate submissions for{' '}
                {action.id}
                <span className="vo-count-inline">
                  {candShown.length} of {action.rings.length} visible
                </span>
              </button>
              {tableOpen && (
                <div className="vo-table-scroll">
                  <table className="vo-table">
                    <thead>
                      <tr>
                        <th>Rank</th>
                        <th>Organization</th>
                        <th>Type</th>
                        <th>Closest detected sentence</th>
                        <th className="vo-aux">Similarity</th>
                        <th className="vo-aux" title="Sentences the model labels as demands">
                          Demands
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {candShown.map((r) => {
                        const d = docsById.get(r.doc_id)
                        const isSel = selected === r.doc_id
                        return (
                          <tr key={r.doc_id} className={isSel ? 'is-sel' : ''} onClick={() => select(isSel ? null : r.doc_id)}>
                            <td className="vo-num">{r.rank}</td>
                            <td>
                              <button
                                type="button"
                                className="vo-row-btn"
                                aria-pressed={isSel}
                                aria-label={`Read candidate ${r.rank}: ${d.org}`}
                              >
                                {d.org}
                              </button>
                            </td>
                            <td className="vo-type-cell" title={d.type}>
                              <span className="vo-swatch" style={{ '--sw': TYPE_COLOR[d.type] }} /> {typeLabel(d.type)}
                            </td>
                            <td className="vo-quote">{readable(r.quote)}</td>
                            <td className="vo-aux vo-num">{r.score.toFixed(2)}</td>
                            <td className="vo-aux vo-num">{r.n_policy}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                  {candShown.length < action.rings.length && (
                    <p className="vo-hint vo-pad">
                      {action.rings.length - candShown.length} of the 10 are hidden by the type filter.
                    </p>
                  )}
                </div>
              )}
            </div>
          )}
          {panel && (
            <aside className="vo-panel" aria-label="Details">
              <button type="button" className="vo-close" aria-label="Close panel" onClick={closePanel}>
                ×
              </button>
              {panel === 'overview' && compare ? (
                <Overview
                  action={action}
                  types={data.types}
                  typeCounts={typeCounts}
                  nDocs={nDocs}
                  docsById={docsById}
                  hiddenTypes={hiddenTypes}
                  nVisible={candShown.length}
                />
              ) : sel && compare ? (
                <>
                  <button type="button" className="vo-link vo-back" onClick={backToOverview}>
                    ← Back to overview
                  </button>
                  <ActionCard action={action} />
                  {selCand ? (
                    <Card title={`Closest detected sentence · candidate ${selCand.rank} of 10`}>
                      <OrgLine doc={sel} />
                      <Evidence
                        key={`${sel.doc_id}:${action.id}`}
                        ev={selCand}
                        docId={sel.doc_id}
                        onOpenParagraph={onOpenParagraph}
                        aux={`similarity ${selCand.score.toFixed(2)} · ${sel.n_policy} detected demand sentences in this submission`}
                      />
                    </Card>
                  ) : (
                    <Card title="Selected submission">
                      <OrgLine doc={sel} />
                      <p className="vo-aux-line">
                        Not among the 10 candidates for {action.id}. Its most typical detected demands:
                      </p>
                      <Reps doc={sel} onOpenParagraph={onOpenParagraph} />
                    </Card>
                  )}
                </>
              ) : sel ? (
                <>
                  {part && (
                    <div className="vo-pair" aria-label="Submissions being compared">
                      <OrgLine doc={sel} />
                      <p className="vo-pair-vs">
                        compared with
                        {sel.neighbours.find((n) => n.doc_id === part.doc_id) &&
                          ` · similarity ${sel.neighbours.find((n) => n.doc_id === part.doc_id).sim.toFixed(2)}`}
                      </p>
                      <OrgLine doc={part} />
                    </div>
                  )}
                  <Card title="Selected submission">
                    <OrgLine doc={sel} />
                    <p className="vo-aux-line">Its most typical detected demands (closest to its position):</p>
                    <Reps doc={sel} onOpenParagraph={onOpenParagraph} />
                    <button type="button" className="vo-link" onClick={() => onOpenDoc(sel.doc_id)}>
                      Open submission in Corpus →
                    </button>
                  </Card>
                  <Card title="Compared with">
                    <select
                      className="vo-select"
                      aria-label="Submission to compare with"
                      value={part?.doc_id ?? ''}
                      onChange={(e) => setPartner(e.target.value)}
                    >
                      {sel.neighbours.map((n, i) => (
                        <option key={n.doc_id} value={n.doc_id}>
                          {ORDINAL[i]} · {docsById.get(n.doc_id).org} ({n.sim.toFixed(2)})
                        </option>
                      ))}
                      {part && !neighbourIds.has(part.doc_id) && (
                        <option value={part.doc_id}>Picked on map · {part.org}</option>
                      )}
                    </select>
                    <button type="button" className="vo-link" aria-pressed={picking} onClick={() => setPicking((p) => !p)}>
                      {picking ? 'Cancel picking' : 'Or pick another dot on the map'}
                    </button>
                    {part && (
                      <>
                        <OrgLine doc={part} />
                        <Reps doc={part} onOpenParagraph={onOpenParagraph} />
                        <button type="button" className="vo-link" onClick={() => onOpenDoc(part.doc_id)}>
                          Open submission in Corpus →
                        </button>
                      </>
                    )}
                    <p className="vo-aux-line">
                      Nearest = closest average demand embedding. On the map a near neighbour can sit further away:
                      t-SNE keeps most, not all, neighbours together.
                    </p>
                  </Card>
                </>
              ) : null}
            </aside>
          )}
        </div>
      </section>
    </div>
  )
}

// Who the 10 candidates are, by type, next to all mapped submissions.
// Counts include types the filter hides; the filter only changes what is visible.
function Overview({ action, types, typeCounts, nDocs, docsById, hiddenTypes, nVisible }) {
  const nCand = action.rings.length
  const candCounts = new Map()
  for (const r of action.rings) {
    const t = docsById.get(r.doc_id).type
    candCounts.set(t, (candCounts.get(t) ?? 0) + 1)
  }
  const pct = (n, of) => `${Math.round((100 * n) / of)}%`
  return (
    <>
      <ActionCard action={action} collapsed />
      <Card title={`Who the ${nCand} candidates are`}>
        <table className="vo-comp">
          <thead>
            <tr>
              <th>Type</th>
              <th>Action candidates</th>
              <th>All mapped submissions</th>
            </tr>
          </thead>
          <tbody>
            {types.map((t) => {
              const c = candCounts.get(t) ?? 0
              const a = typeCounts.get(t) ?? 0
              return (
                <tr key={t} className={hiddenTypes.has(t) ? 'is-hidden' : ''}>
                  <th scope="row" title={t}>
                    <span className="vo-swatch" style={{ '--sw': TYPE_COLOR[t] }} /> {typeLabel(t)}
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
        <p className="vo-aux-line">
          Counts cover all {nCand} candidates and all {nDocs} mapped submissions, including types hidden by the filter.
          Visible on the map now: {nVisible} of {nCand}.
        </p>
      </Card>
      <p className="vo-hint">
        Select a dotted candidate on the map, or a row in the candidate list below it, to read its closest sentence next
        to the action. A candidate is a sentence to read, not evidence that the Plan took the demand up.
      </p>
    </>
  )
}

function ActionCard({ action, collapsed = false }) {
  return (
    <Card title={`Plan action ${action.id} · p. ${action.page}`}>
      <p className="vo-card-title">{action.label}</p>
      {collapsed ? (
        <details className="vo-action-text">
          <summary>Action text</summary>
          <p className="vo-text">{action.text}</p>
        </details>
      ) : (
        <p className="vo-text">{action.text}</p>
      )}
    </Card>
  )
}

function Card({ title, children }) {
  return (
    <div className="vo-box">
      <h4>{title}</h4>
      <div className="vo-box-body">{children}</div>
    </div>
  )
}

function OrgLine({ doc }) {
  return (
    <p className="vo-org">
      <span className="vo-swatch" style={{ '--sw': TYPE_COLOR[doc.type] }} />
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

// One sentence; "Read surrounding paragraph" opens its paragraph in place, the sentence marked.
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
        <p className="vo-text vo-sentence">{readable(ev.quote)}</p>
      )}
      {aux && <p className="vo-aux-line">{aux}</p>}
      {open && para?.error && <p className="vo-hint">Paragraph text unavailable.</p>}
      <div className="vo-ev-links">
        <button type="button" className="vo-link" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
          {open ? 'Hide paragraph' : `Read surrounding paragraph (${ev.para_index})`}
        </button>
        <button type="button" className="vo-link" onClick={() => onOpenParagraph(docId, ev.segment_id)}>
          Open in Corpus →
        </button>
      </div>
    </div>
  )
}
